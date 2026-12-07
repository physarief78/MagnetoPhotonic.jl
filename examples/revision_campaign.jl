# Revision campaign for the J. Phys. D resubmission (December 2026).
#
#   julia -t 12 --project=. examples/revision_campaign.jl <tier> [<tier> ...]
#
# Physics changes against the v0.2.0 runs, all chosen here and not by package defaults:
#   - GdFeCo optics from Khorsand et al. (2012) (GDFECO_OPTICS_KHORSAND2012), passive pole fits
#     at 800 nm and 532 nm (the v0.2.0 runs used three hard-coded pump poles, eps = -15.9 + 2.0i);
#   - heating from the pole dissipation (absorption_model = :dissipation; v0.2.0 integrated the
#     positive part of E.J, which counts reversible oscillator work);
#   - film rasterised with sub-cell x fill, so the film is 8 nm thick (12 nm in v0.2.0);
#   - lattice cooling to the substrate tau_sub = 50 ps (v0.2.0: 2 ps);
#   - joint diagonal + magneto-optic update in the probe (mo_scheme = :joint, the new default).
#
# Tiers
#   pump_ez, pump_ey  GPU pump with the magneto-optics off, absorbed-power history, plane fluxes for
#                     the energy budget, and a 15.2 ps in-run cool-down from +M (replay check)
#   replay_ez, replay_ey  CPU replays of a recorded pump (check against the in-run cool-down,
#                     fluence series from both starts, switching curve, written maps at the
#                     operating point OP_MULT, zero starts, cooling and latch variants)
#   probe_reference   bare waveguide, 0.75 ps, readouts that stop at 0.6 ps and 0.75 ps
#   probe_written     written maps from the +M and -M starts at the operating point, 0.75 ps
#   probe_uniform     uniform +M, zero and -M, 0.6 ps
#   probe_textures    two zero-start textures and their sign reversals, 0.6 ps
#   probe_ey          written map of the Ey pump at the absorbed energy of the Ez operating point, 0.6 ps
#   probe_absorption  written map from +M, 0.6 ps, with the probe absorption of every film cell
#                     (opt-in, not part of the queue; writes probe_absorption.h5)
#   queue            pump_ez replay_ez probe_reference probe_written probe_uniform pump_ey
#                     replay_ey probe_ey probe_textures
#
# Every 532 nm shot carries two readout plane pairs (33/48 um and 31/52 um). The Jones amplitudes
# are projected onto the source profile centred on the output guide (READ_Y_CENTER), and the
# centre-bin plane fields are stored with each readout for offline re-projection. A pump or probe
# product that already exists is not recomputed. Output: PAPER_DATA_DIR/revision_2026_12/.

const LAB_DIR_REV = normpath(joinpath(@__DIR__, "..", ".."))
const PAPER_DATA_DIR_REV = get(ENV, "PAPER_DATA_DIR", joinpath(LAB_DIR_REV, "PaperData"))
# REV_DEBUG=1 runs every tier with short pump, relax, replay and probe durations into
# revision_2026_12/debug (a plumbing test; the numbers it writes mean nothing).
const REV_DEBUG = get(ENV, "REV_DEBUG", "") == "1"
const REV_DIR = REV_DEBUG ? joinpath(PAPER_DATA_DIR_REV, "revision_2026_12", "debug") :
                joinpath(PAPER_DATA_DIR_REV, "revision_2026_12")
mkpath(REV_DIR)
ENV["PACKAGE_VALIDATION_DIR"] = REV_DIR

const REV_TIERS = isempty(ARGS) ? String[] : String.(ARGS)
const REV_NEEDS_GPU = any(t -> startswith(t, "pump") || startswith(t, "probe") || t == "queue", REV_TIERS)
if REV_NEEDS_GPU
    try
        @eval using CUDA
    catch err
        @warn "CUDA could not be loaded; the GPU tiers will error" exception = (err, catch_backtrace())
    end
end
using HDF5
include(joinpath(@__DIR__, "replicate_production.jl"))
using MagnetoPhotonic
using Printf
using Random
using Logging
using KernelAbstractions: @kernel, @index, @localmem, @synchronize, @Const
const MP = MagnetoPhotonic

# Flush after every log record, so a redirected log can be followed during a long run.
struct FlushingLogger <: AbstractLogger
    inner::ConsoleLogger
end
Logging.handle_message(l::FlushingLogger, args...; kw...) =
    (Logging.handle_message(l.inner, args...; kw...); flush(stderr); nothing)
Logging.shouldlog(l::FlushingLogger, args...) = Logging.shouldlog(l.inner, args...)
Logging.min_enabled_level(l::FlushingLogger) = Logging.min_enabled_level(l.inner)
Logging.catch_exceptions(l::FlushingLogger) = Logging.catch_exceptions(l.inner)
global_logger(FlushingLogger(ConsoleLogger(stderr)))

# ---------------------------------------------------------------- configuration
const TAU_SUB_REV = 50e-12
const PHYS_SUBCYCLE_REV = 8
const PUMP_UNTIL_REV = REV_DEBUG ? 600 * REF_DT : PUMP_DURATION_S
const EQUIL_STEPS_REV = REV_DEBUG ? 200 : EQUIL_STEPS
const RELAX_STEPS_REV = REV_DEBUG ? 200 : RELAX_STEPS
const PROBE_SHORT_S = REV_DEBUG ? 500 * REF_DT : 0.6e-12
const PROBE_LONG_S = REV_DEBUG ? 700 * REF_DT : 0.75e-12
const READ_TIME_S = REV_DEBUG ? 2e-12 : 500e-12      # written maps are read 0.5 ns after the pump
const PUMP_SCALES = REV_DEBUG ? (1.00, 1.27) : (1.00, 1.15, 1.27, 1.40, 1.55)   # v0.2.0 pump_E_scale values
const ZERO_SEEDS = REV_DEBUG ? (1001:1002) : (1001:1016)
const SPLIT_SEEDS = REV_DEBUG ? [(1001, 2001)] : [(1001, 2001), (1001, 2002), (2001, 1001), (2002, 1001)]
# absorbed-energy multipliers of the reference pump (scale 1.27) for the switching curve (from +M)
const SCAN_MULTS = REV_DEBUG ? (0.5, 2.0) :
                   (0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.16, 0.18, 0.20,
                    0.22, 0.25, 0.35, 0.5, 0.6, 0.7, 0.8, 0.9, 1.1, 1.25, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0)
# Operating point for the written maps, zero starts and variants: the largest multiplier of the
# scan at which no film cell heats its lattice to T_Curie (examples/replay_window.jl). The v0.2.0
# reference scale 1.27 heats 83% of the film above T_Curie with the corrected absorption.
const OP_MULT = 0.12
const READOUTS = ((name="main", pre=33.0e-6, post=48.0e-6), (name="shift", pre=31.0e-6, post=52.0e-6))
# The readout planes lie in the output guide, centred at y = 0 for x > 30 um. The Jones amplitudes
# are projected onto the analytic cos-taper profile of the source, centred on that guide. The
# v0.2.0 production driver (examples/replicate_production.jl) and the first probe queue of this
# campaign (kept as probe_shots_armweight.h5) centred the readout profile on the probe input arm
# at y = -0.75 um, beside the output guide, so their polarization readout sampled light outside
# the core. Energies (T, R, A) use full-plane fluxes and were not affected.
const READ_Y_CENTER = 0.0
const FLUX_PLANES = (4.0e-6, 33.0e-6, 39.5e-6, 40.5e-6, 48.0e-6)
const FLUX_EVERY = 4

rev_model(; tau_sub=TAU_SUB_REV, kw...) =
    MagnetoOpticModel(; GDFECO_OPTICS_KHORSAND2012..., tau_sub=tau_sub, kw...)

function rev_config(; device=:cuda)
    base = tier_config("production"; backend_device=device, multiphysics_subcycle=PHYS_SUBCYCLE_REV)
    m = ModelConfig(; multiphysics_subcycle=PHYS_SUBCYCLE_REV, absorption_model=:dissipation,
                    brillouin_iters=2, Hsw0=0.0, pump_E_scale=1.0)
    return SimConfig(; grid=base.grid, source=base.source, probe=base.probe, device=base.device,
                     pml=base.pml, model=m, output=base.output, steps=base.steps,
                     backend=base.backend, precision=base.precision)
end

rev_geometry(cfg, lambda; bare=false) =
    not_gate_reference_geometry(MP.grid_from_config(cfg.grid), FDTDParams(lambda);
                                film_disabled=bare, film_x_subpixel=true)

rev_path(name) = joinpath(REV_DIR, name)

function rev_mode_source(state; amplitude, lambda, sigma, y_center, component::Symbol)
    p = FDTDParams(lambda)
    dt_ref = reference_dt_ref(state.grid, p)
    pulse = CarrierGaussianPulse(amplitude=Float64(amplitude) * (state.dt / dt_ref),
                                 t0=4.0 * Float64(sigma), sigma=Float64(sigma),
                                 omega=2pi * p.c0 / Float64(lambda))
    prof = reference_mode_profile(state.grid; y_center=y_center)
    return ModeSource(adapt_backend(state.backend, state.compute_T.(prof)); pulse=pulse,
                      neff=sqrt(p.epsr_si3n4) * 0.75, axis=:x, position=SOURCE_X, component=component)
end

# ---------------------------------------------------------------- plane fluxes (energy budget)
mutable struct PlaneFluxLog
    xs::Vector{Float64}
    idx::Vector{Int}
    t::Vector{Float64}
    full::Vector{Vector{Float64}}
    core::Vector{Vector{Float64}}
    area::Matrix{Float64}
    inwin::Vector{Matrix{Bool}}
    dev::Any    # plane indices, areas, windows and sum buffers on the device (first record)
end

function PlaneFluxLog(grid, xs)
    Ny, Nz = length(grid.y.centers), length(grid.z.centers)
    area = [(grid.y.edges[j + 1] - grid.y.edges[j]) * (grid.z.edges[k + 1] - grid.z.edges[k]) for j in 1:Ny, k in 1:Nz]
    idx = [argmin(abs.(grid.x.edges[1:end-1] .- x)) for x in xs]
    # guided-light window: 0.4 um around the core in y and z (core 0.4 x 0.4 um)
    inwin = Matrix{Bool}[]
    for x in xs
        yc = x < 25e-6 ? PUMP_ARM_Y : 0.0
        push!(inwin, [abs(grid.y.centers[j] - yc) <= 0.6e-6 && -0.2e-6 <= grid.z.centers[k] <= 0.6e-6
                      for j in 1:Ny, k in 1:Nz])
    end
    return PlaneFluxLog(collect(Float64, xs), idx, Float64[], [Float64[] for _ in xs],
                        [Float64[] for _ in xs], area, inwin, nothing)
end

# x-directed Poynting flux through each plane and through its guided-light window, with H averaged
# over the two H planes beside the E plane at x index i. One workgroup sums one plane on the device
# in a fixed order, so a record costs one kernel and a copy of 2 x nplanes numbers, and a rerun
# gives the same sums. They agree with a sequential host sum to rounding.
const FLUX_WG = 256

@kernel function plane_flux_sums_kernel!(out, @Const(Ey), @Const(Ez), @Const(Hy), @Const(Hz),
                                         @Const(idx), @Const(area), @Const(win))
    p = @index(Group, Linear)
    t = @index(Local, Linear)
    sf = @localmem Float64 (FLUX_WG,)
    sc = @localmem Float64 (FLUX_WG,)
    i = idx[p]
    Ny = size(area, 1)
    n = length(area)
    af = 0.0
    ac = 0.0
    q = t
    while q <= n
        j = (q - 1) % Ny + 1
        k = (q - 1) ÷ Ny + 1
        hz = 0.5 * (Float64(Hz[i - 1, j, k]) + Float64(Hz[i, j, k]))
        hy = 0.5 * (Float64(Hy[i - 1, j, k]) + Float64(Hy[i, j, k]))
        s = (Float64(Ey[i, j, k]) * hz - Float64(Ez[i, j, k]) * hy) * area[j, k]
        af += s
        if win[j, k, p]
            ac += s
        end
        q += FLUX_WG
    end
    sf[t] = af
    sc[t] = ac
    # Tree reduction over the FLUX_WG = 256 partial sums. After each @synchronize only the
    # indices and the shared arrays are used, as KernelAbstractions requires on the CPU.
    @synchronize
    if t <= 128
        sf[t] += sf[t + 128]; sc[t] += sc[t + 128]
    end
    @synchronize
    if t <= 64
        sf[t] += sf[t + 64]; sc[t] += sc[t + 64]
    end
    @synchronize
    if t <= 32
        sf[t] += sf[t + 32]; sc[t] += sc[t + 32]
    end
    @synchronize
    if t <= 16
        sf[t] += sf[t + 16]; sc[t] += sc[t + 16]
    end
    @synchronize
    if t <= 8
        sf[t] += sf[t + 8]; sc[t] += sc[t + 8]
    end
    @synchronize
    if t <= 4
        sf[t] += sf[t + 4]; sc[t] += sc[t + 4]
    end
    @synchronize
    if t <= 2
        sf[t] += sf[t + 2]; sc[t] += sc[t + 2]
    end
    @synchronize
    if t == 1
        out[1, p] = sf[1] + sf[2]
        out[2, p] = sc[1] + sc[2]
    end
end

function record_plane_fluxes!(log::PlaneFluxLog, sim)
    push!(log.t, sim.t)
    d = log.dev === nothing ? (log.dev = plane_flux_buffers(log, sim.state.backend)) : log.dev
    return add_plane_fluxes!(log, d, sim.state.fields)
end

function plane_flux_buffers(log::PlaneFluxLog, backend)
    Ny, Nz = size(log.area)
    win = Array{Bool}(undef, Ny, Nz, length(log.idx))
    for p in eachindex(log.idx)
        win[:, :, p] .= log.inwin[p]
    end
    return (; backend, host=zeros(2, length(log.idx)),
            out=MP.adapt_backend(backend, zeros(2, length(log.idx))),
            idx=MP.adapt_backend(backend, Int32.(log.idx)), area=MP.adapt_backend(backend, log.area),
            win=MP.adapt_backend(backend, win),
            kernel=plane_flux_sums_kernel!(MP.ka_device(backend), FLUX_WG))
end

function add_plane_fluxes!(log::PlaneFluxLog, d, f)
    d.kernel(d.out, f.Ey, f.Ez, f.Hy, f.Hz, d.idx, d.area, d.win; ndrange=FLUX_WG * length(log.idx))
    MP.synchronize(d.backend)
    copyto!(d.host, d.out)
    for p in eachindex(log.idx)
        push!(log.full[p], d.host[1, p]); push!(log.core[p], d.host[2, p])
    end
    return log
end

function release_flux_buffers!(log::PlaneFluxLog)
    d = log.dev
    d === nothing || foreach(MP.free_device!, (d.out, d.idx, d.area, d.win))
    log.dev = nothing
    return log
end

# EM energy 0.5 (eps |E|^2 + mu0 |H|^2) per x layer, summed over y and z (inv_eps carries 1/eps0;
# film polarisation energy not included, it is small at the end of the pump). One host copy.
function stored_em_profile(state)
    g = state.grid
    p = state.params
    F = to_host(state.fields)
    ie = (to_host(state.inv_eps_x), to_host(state.inv_eps_y), to_host(state.inv_eps_z))
    Nx, Ny, Nz = length(g.x.centers), length(g.y.centers), length(g.z.centers)
    Ux = zeros(Nx)
    @inbounds for k in 1:Nz, j in 1:Ny
        dyz = (g.y.edges[j + 1] - g.y.edges[j]) * (g.z.edges[k + 1] - g.z.edges[k])
        for i in 1:Nx
            dv = (g.x.edges[i + 1] - g.x.edges[i]) * dyz
            ue = Float64(F.Ex[i, j, k])^2 / Float64(ie[1][i, j, k]) + Float64(F.Ey[i, j, k])^2 / Float64(ie[2][i, j, k]) +
                 Float64(F.Ez[i, j, k])^2 / Float64(ie[3][i, j, k])
            uh = p.mu0 * (Float64(F.Hx[i, j, k])^2 + Float64(F.Hy[i, j, k])^2 + Float64(F.Hz[i, j, k])^2)
            Ux[i] += 0.5 * (ue + uh) * dv
        end
    end
    F = nothing; ie = nothing
    GC.gc()
    return Ux
end

stored_between(Ux, g, xlo, xhi) = sum(Ux[i] for i in eachindex(Ux) if xlo <= g.x.centers[i] <= xhi)

function material_coordinates(state)
    g = state.grid
    cells = Int.(to_host(state.region.material_cells))
    Nx, Ny = length(g.x.centers), length(g.y.centers)
    ii = [(li - 1) % Nx + 1 for li in cells]
    jj = [((li - 1) ÷ Nx) % Ny + 1 for li in cells]
    kk = [(li - 1) ÷ (Nx * Ny) + 1 for li in cells]
    return (i=ii, j=jj, k=kk, x=g.x.edges[ii], y=g.y.centers[jj], z=g.z.centers[kk])
end

# ---------------------------------------------------------------- pump
function rev_pump(component::Symbol)
    out = rev_path("pump_$(lowercase(String(component))).h5")
    if isfile(out)
        @info "pump product exists; skipped" out
        return out
    end
    ensure_cuda()
    model = rev_model()
    gd = model.params
    dev = production_device(; model=model)
    cfg = rev_config()
    geo = rev_geometry(cfg, PUMP_LAMBDA)
    state = init_state(cfg; model=model, scene=dev, enable_magneto_optic=false, geo=geo,
                       cpml_psi_T=_cpml_psi_T(Float32), switching_model=:physical_calibrated,
                       initial_magnetization=:up, record_pabs_history=true)
    try
        log_cuda_memory_after_init(state)
        m0 = magnetization_snapshot(state)
        @info "equilibration dry-run" steps = EQUIL_STEPS_REV dt_fs = EQUIL_DT * 1e15
        for _ in 1:EQUIL_STEPS_REV
            relax_step!(state, EQUIL_DT; subcycles=1)
        end
        MP.synchronize(state.backend)
        m_eq = magnetization_snapshot(state)
        flux = PlaneFluxLog(state.grid, FLUX_PLANES)
        pump_avg = FilmAverage(every=100)
        monitors = Any[pump_avg, NaNGuard([5000, 20000, 40000, 60000]),
                       CallbackMonitor(sim -> record_plane_fluxes!(flux, sim); every=FLUX_EVERY)]
        src = rev_mode_source(state; amplitude=E_AMPLITUDE, lambda=PUMP_LAMBDA, sigma=PUMP_SIGMA,
                              y_center=PUMP_ARM_Y, component=component)
        t0 = time()
        run_phase!(state, Pump(until=PUMP_UNTIL_REV, source=src, monitors=monitors, log_every=1000), cfg)
        MP.synchronize(state.backend)
        pump_wall = time() - t0
        release_flux_buffers!(flux)
        snap_pump = film_active_snapshot(state)
        U_abs = Float64.(to_host(state.absorption.U_abs))
        peak = Float64.(to_host(state.absorption.peak))
        P, dur = pabs_history_matrix(state.pabs_history)
        t_end = copy(state.pabs_history.t_end)
        Vfilm = Float64.(state.region.film_volumes)
        Vcell = Float64.(state.region.cell_volumes)
        frep = Float64.(to_host(state.region.f_rep))
        coords = material_coordinates(state)
        @info "pump done; computing stored energy"
        Ux = stored_em_profile(state)
        S_mid = stored_between(Ux, state.grid, FLUX_PLANES[1], FLUX_PLANES[end])
        S_all = sum(Ux)

        relax_avg = FilmAverage(every=10)
        swf = SwitchedFraction(every=10)
        run_phase!(state, Relax(steps=RELAX_STEPS_REV, dt=RELAX_DT, subcycles=1, monitors=[relax_avg, swf]), cfg)
        MP.synchronize(state.backend)
        m_end = magnetization_snapshot(state)
        snap_end = film_active_snapshot(state)

        budget = energy_budget(flux, U_abs, Vfilm, S_mid, state.dt)
        @info "energy budget" budget...
        h5open(out * ".part", "w") do f
            g = create_group(f, "metadata")
            g["component"] = String(component)
            g["optics"] = "Khorsand et al. PRL 108, 127205 (2012), Gd26Fe65Co9"
            g["eps_pump"] = [gd.eps_real_pump, gd.eps_imag_pump]
            g["eps_probe"] = [gd.eps_real_probe, gd.eps_imag_probe]
            g["Q_voigt_TM_RE"] = [gd.Q_voigt_TM, gd.Q_voigt_RE]
            g["tau_sub_s"] = Float64(gd.tau_sub)
            g["absorption_model"] = "dissipation"
            g["film_x_subpixel"] = 1
            g["E_amplitude_V_m"] = E_AMPLITUDE
            g["dt_s"] = state.dt
            g["window_steps"] = PHYS_SUBCYCLE_REV
            g["pump_wall_s"] = pump_wall
            g["pump_duration_s"] = PUMP_UNTIL_REV
            gg = create_group(f, "geometry")
            gg["material_cells"] = Int.(to_host(state.region.material_cells))
            gg["cell_volume_m3"] = Vcell
            gg["film_volume_m3"] = Vfilm
            gg["f_rep"] = frep
            for (k, v) in pairs(coords); gg[String(k)] = collect(v); end
            gp = create_group(f, "pump")
            gp["U_abs_J_m3"] = U_abs
            gp["pabs_peak_W_m3"] = peak
            gp["pabs_W_m3"] = P
            gp["window_duration_s"] = dur
            gp["window_t_end_s"] = t_end
            for (k, v) in pairs(snap_pump)
                v isa AbstractArray{<:Real} && (gp["end_" * String(k)] = Float64.(collect(v)))
            end
            for (k, v) in pairs(monitor_data(pump_avg))
                v isa AbstractVector{<:Real} && (gp["avg_" * String(k)] = Float64.(v))
            end
            gf = create_group(f, "flux")
            gf["t_s"] = flux.t
            gf["x_planes_m"] = flux.xs
            gf["full_W"] = reduce(hcat, flux.full)
            gf["core_W"] = reduce(hcat, flux.core)
            gb = create_group(f, "energy_budget")
            for (k, v) in pairs(budget); gb[String(k)] = v; end
            gb["stored_em_all_J"] = S_all
            gb["stored_em_per_x_layer_J"] = Ux
            gb["x_centers_m"] = collect(state.grid.x.centers)
            gi = create_group(f, "initial")
            for k in (:m_TM_x, :m_TM_y, :m_TM_z, :m_RE_x, :m_RE_y, :m_RE_z)
                gi[String(k)] = Float64.(getproperty(m0, k))
                gi["equilibrated_" * String(k)] = Float64.(getproperty(m_eq, k))
            end
            gr = create_group(f, "relax")
            gr["steps"] = RELAX_STEPS_REV
            gr["dt_s"] = RELAX_DT
            for k in (:m_TM_x, :m_TM_y, :m_TM_z, :m_RE_x, :m_RE_y, :m_RE_z)
                gr[String(k)] = Float64.(getproperty(m_end, k))
            end
            for (k, v) in pairs(snap_end)
                v isa AbstractArray{<:Real} && (gr["end_" * String(k)] = Float64.(collect(v)))
            end
            for (k, v) in pairs(monitor_data(relax_avg))
                v isa AbstractVector{<:Real} && (gr["avg_" * String(k)] = Float64.(v))
            end
        end
        mv(out * ".part", out; force=true)
        @info "pump product written" out
    finally
        MP.free_state!(state)
        GC.gc(true)
        MP.reclaim_device_memory!(MP.CUDABackend())
    end
    return out
end

# Energy that crossed the x = 4 um plane forward before the reflection returned (the maximum of
# the running integral), energy that went back through it afterwards, transmitted energy past
# 48 um, dissipation in the film from the poles and from the flux difference across the film,
# and the EM energy left between 4 and 48 um. The remainder left through the side boundaries.
function energy_budget(flux::PlaneFluxLog, U_abs, Vfilm, S_mid, dt)
    dts = FLUX_EVERY * dt
    run(v) = cumsum(v) .* dts
    c4 = run(flux.full[1])
    E_inc = maximum(c4)
    E_back = E_inc - c4[end]
    T48 = sum(flux.full[5]) * dts
    T48_core = sum(flux.core[5]) * dts
    T33 = sum(flux.full[2]) * dts
    A_box = (sum(flux.full[3]) - sum(flux.full[4])) * dts
    A_diss = sum(U_abs .* Vfilm)
    rest = E_inc - E_back - T48 - A_diss - S_mid
    return (E_incident_J=E_inc, E_back_through_4um_J=E_back, E_net_33um_J=T33,
            E_transmitted_48um_J=T48, E_transmitted_48um_core_J=T48_core,
            A_dissipation_J=A_diss, A_flux_box_J=A_box, stored_4_to_48um_J=S_mid,
            remainder_side_losses_J=rest,
            frac_back=E_back / E_inc, frac_transmitted=T48 / E_inc, frac_transmitted_core=T48_core / E_inc,
            frac_absorbed=A_diss / E_inc, frac_absorbed_flux_box=A_box / E_inc,
            frac_stored=S_mid / E_inc, frac_side_losses=rest / E_inc)
end

# ---------------------------------------------------------------- replay
function load_pump(component::Symbol)
    path = rev_path("pump_$(lowercase(String(component))).h5")
    isfile(path) || error("pump product missing: run pump_$(lowercase(String(component))) first")
    return h5open(path, "r") do f
        d = Dict{String,Any}()
        for grp in ("geometry", "pump", "initial", "relax", "metadata", "energy_budget")
            for k in keys(f[grp]); d["$grp/$k"] = read(f[grp][k]); end
        end
        d
    end
end

# Window-averaged absorbed power for the replay. The last window of a pump can be shorter; its
# energy is spread over a full window so the deposited energy is unchanged.
function replay_pabs(d)
    P = d["pump/pabs_W_m3"]
    dur = d["pump/window_duration_s"]
    dtw = PHYS_SUBCYCLE_REV * d["metadata/dt_s"]
    Q = copy(P)
    for w in axes(Q, 2)
        Q[:, w] .*= dur[w] / dtw
    end
    return Q, dtw
end

relax_steps_to(t) = round(Int, t / RELAX_DT)

state_switched(r) = [(r.m_TM_x[i] * r.m_TM_x0[i] < 0) && abs(r.m_TM_x[i]) > 0.5 for i in eachindex(r.m_TM_x)]

function replay_summary(r, d, gd; label)
    Vf = d["geometry/film_volume_m3"]
    sw = state_switched(r)
    hot = r.peak_Tl .>= gd.T_Curie
    w = Vf ./ sum(Vf)
    return (label=label, switched=sum(w .* sw), multidomain=sum(w .* hot),
            switched_not_multidomain=sum(w .* (sw .& .!hot)), latched=sum(w .* (r.latch .!= 0)),
            neg_TM=sum(w .* (r.m_TM_x .< -0.5)), small=sum(w .* (abs.(r.m_TM_x) .<= 0.5)),
            peak_Tl_max=maximum(r.peak_Tl), peak_Te_max=maximum(r.peak_Te))
end

function save_map!(f, name, r)
    g = create_group(f, name)
    for k in (:m_TM_x, :m_TM_y, :m_TM_z, :m_RE_x, :m_RE_y, :m_RE_z, :m_TM_x0, :m_RE_x0, :Te, :Tl,
              :peak_Te, :peak_Tl, :latch, :latch_time)
        g[String(k)] = getproperty(r, k)
    end
    return g
end

function rev_replay(component::Symbol; energy_scale=nothing)
    tag = lowercase(String(component))
    d = load_pump(component)
    model = rev_model()
    gd = model.params
    P, dtw = replay_pabs(d)
    N, W = size(P)
    Vc = d["geometry/cell_volume_m3"]
    Vf = d["geometry/film_volume_m3"]
    E_abs = sum(d["pump/U_abs_J_m3"] .* Vf)
    # the Langevin field acts on the film moment of each cell, so the noise uses film volumes
    common = (subcycles=PHYS_SUBCYCLE_REV, switching_model=:physical_calibrated, V_cell=Vf,
              equilibrate_dt=EQUIL_DT, relax_dt=RELAX_DT)
    # saturated starts carry the same Langevin field as the zero starts (one fixed seed); the
    # check against the deterministic GPU cool-down below runs without it
    noisy = (stochastic_noise=true, langevin_seed=1, noise_refresh=:substep)
    rows = String[]
    out = rev_path("replay_$(tag).h5")
    isfile(out) && rm(out)
    isfile(out * ".part") && rm(out * ".part")
    # 1. replay of the in-run cool-down (check of the offline path)
    r = replay_cells(gd, P, dtw; common..., initial_magnetization=:up, equilibrate_steps=EQUIL_STEPS_REV,
                     relax_steps=RELAX_STEPS_REV)
    dev_m = d["relax/m_TM_x"]
    chk = (max_abs_dm_TM_x=maximum(abs.(r.m_TM_x .- dev_m)),
           max_abs_dm_RE_x=maximum(abs.(r.m_RE_x .- d["relax/m_RE_x"])),
           switched_device=sum((dev_m .* d["initial/m_TM_x"] .< 0) .& (abs.(dev_m) .> 0.5)) / N,
           switched_replay=sum(state_switched(r)) / N)
    @info "replay check against the in-run 15.2 ps cool-down" chk...
    # Ey pump: scale to the absorbed energy of the Ez pump unless a scale is given
    s_eq = 1.0
    if component === :Ey
        dz = load_pump(:Ez)
        E_ez = sum(dz["pump/U_abs_J_m3"] .* dz["geometry/film_volume_m3"])
        s_eq = energy_scale !== nothing ? Float64(energy_scale) : (E_abs > 0 ? E_ez / E_abs : 1.0)
        @info "Ey pump scaled to the Ez absorbed energy" s_eq
    end
    h5open(out * ".part", "w") do f
        gm = create_group(f, "metadata")
        gm["component"] = String(component)
        gm["read_time_s"] = READ_TIME_S
        gm["E_abs_J_at_reference"] = E_abs
        gm["energy_scale_equal_absorption"] = s_eq
        gm["operating_multiplier"] = OP_MULT
        gc = create_group(f, "check_15ps")
        for (k, v) in pairs(chk); gc[String(k)] = v; end
        save_map!(f, "check_15ps/map", r)
        nrel = relax_steps_to(READ_TIME_S)
        # per-cell final m_TM_x and peak lattice temperature of every run, for cell-level comparisons
        fin_label = String[]; fin_mx = Vector{Float64}[]; fin_tl = Vector{Float64}[]
        keep!(label, rr) = (push!(fin_label, label); push!(fin_mx, copy(rr.m_TM_x)); push!(fin_tl, copy(rr.peak_Tl)))
        # 2. fluence series, both starts
        for sc in PUMP_SCALES, start in (:up, :down)
            s = (sc / PUMP_E_SCALE)^2 * s_eq
            rr = replay_cells(gd, s .* P, dtw; common..., noisy..., initial_magnetization=start,
                              equilibrate_steps=EQUIL_STEPS_REV, relax_steps=nrel)
            F_abs = s * E_abs / (sum(Vf) / 8e-9) / 10.0   # mJ cm^-2
            sm = replay_summary(rr, d, gd; label=@sprintf("scale %.2f %s", sc, start))
            push!(rows, @sprintf("%s,fluence,%.2f,%s,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.1f,%.1f",
                                 tag, sc, start, F_abs, sm.switched, sm.multidomain, sm.switched_not_multidomain,
                                 sm.latched, sm.neg_TM, sm.small, sm.peak_Tl_max, sm.peak_Te_max))
            @info rows[end]
            keep!(@sprintf("fluence %.2f %s", sc, start), rr)
            if sc == PUMP_E_SCALE
                save_map!(f, "scale127_$(start)", rr)
            end
        end
        # 2a. written maps at the operating point, both starts (probed by probe_written, probe_ey)
        s_ref = OP_MULT * s_eq
        for start in (:up, :down)
            rr = replay_cells(gd, s_ref .* P, dtw; common..., noisy..., initial_magnetization=start,
                              equilibrate_steps=EQUIL_STEPS_REV, relax_steps=nrel)
            F_abs = s_ref * E_abs / (sum(Vf) / 8e-9) / 10.0
            sm = replay_summary(rr, d, gd; label="written $(start)")
            push!(rows, @sprintf("%s,written,%.3f,%s,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.1f,%.1f",
                                 tag, OP_MULT, start, F_abs, sm.switched, sm.multidomain, sm.switched_not_multidomain,
                                 sm.latched, sm.neg_TM, sm.small, sm.peak_Tl_max, sm.peak_Te_max))
            @info rows[end]
            keep!("written $(start)", rr)
            save_map!(f, "written_$(start)", rr)
        end
        # 2b. finer scan from +M in units of the reference absorbed energy (switching curve)
        for mult in SCAN_MULTS
            s = mult * s_eq
            rr = replay_cells(gd, s .* P, dtw; common..., noisy..., initial_magnetization=:up,
                              equilibrate_steps=EQUIL_STEPS_REV, relax_steps=nrel)
            F_abs = s * E_abs / (sum(Vf) / 8e-9) / 10.0
            sm = replay_summary(rr, d, gd; label=@sprintf("scan %.2f", mult))
            push!(rows, @sprintf("%s,scan,%.3f,up,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.1f,%.1f",
                                 tag, mult, F_abs, sm.switched, sm.multidomain, sm.switched_not_multidomain,
                                 sm.latched, sm.neg_TM, sm.small, sm.peak_Tl_max, sm.peak_Te_max))
            @info rows[end]
            keep!(@sprintf("scan %.3f up", mult), rr)
        end
        # 3. zero starts at the operating point: initial seed and Langevin seed varied together and apart
        for (is, ls) in vcat([(k, k) for k in ZERO_SEEDS], SPLIT_SEEDS)
            rr = replay_cells(gd, s_ref .* P, dtw; common..., initial_magnetization=:zero, init_seed=is,
                              stochastic_noise=true, langevin_seed=ls, noise_refresh=:substep,
                              equilibrate_steps=0, relax_steps=nrel)
            sm = replay_summary(rr, d, gd; label="zero")
            push!(rows, @sprintf("%s,zero_start,%d,%d,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.1f,%.1f",
                                 tag, is, ls, NaN, sm.switched, sm.multidomain, sm.switched_not_multidomain,
                                 sm.latched, sm.neg_TM, sm.small, sm.peak_Tl_max, sm.peak_Te_max))
            @info rows[end]
            keep!(@sprintf("zero init %d langevin %d", is, ls), rr)
            (is == ls && is in (1001, 1002)) && save_map!(f, "texture_seed$(is)", rr)
        end
        # 4. cooling time and latch variants at the operating point from +M
        variants = Any[("tau_sub 2 ps", (tau_sub=2e-12,)), ("tau_sub 20 ps", (tau_sub=20e-12,)),
                       ("tau_sub 100 ps", (tau_sub=100e-12,)), ("latch removed", (latch_enabled=false,))]
        for (name, v) in pairs((latch_hot_w_min=0.5, latch_tm_quench_max=0.25, latch_tm_to_re_ratio=0.35,
                                latch_re_memory_min=0.30)), fct in (0.8, 1.2)
            push!(variants, (@sprintf("%s x%.1f", name, fct), NamedTuple{(name,)}((v * fct,))))
        end
        REV_DEBUG && (variants = variants[[1, 4, 5]])
        for (name, kw) in variants
            gdv = rev_model(; kw...).params
            rr = replay_cells(gdv, s_ref .* P, dtw; common..., noisy..., initial_magnetization=:up,
                              equilibrate_steps=EQUIL_STEPS_REV, relax_steps=nrel)
            sm = replay_summary(rr, d, gdv; label=name)
            push!(rows, @sprintf("%s,variant,%s,up,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.1f,%.1f",
                                 tag, name, NaN, sm.switched, sm.multidomain, sm.switched_not_multidomain,
                                 sm.latched, sm.neg_TM, sm.small, sm.peak_Tl_max, sm.peak_Te_max))
            @info rows[end]
            keep!("variant " * name, rr)
        end
        gf = create_group(f, "finals")
        gf["label"] = fin_label
        gf["m_TM_x"] = reduce(hcat, fin_mx)
        gf["peak_Tl_K"] = reduce(hcat, fin_tl)
    end
    csv = rev_path("replay_$(tag)_summary.csv")
    open(csv, "w") do io
        println(io, "pump,kind,a,b,F_abs_mJcm2,switched,multidomain,switched_not_multidomain,latched,neg_TM,small_mx,peak_Tl_max_K,peak_Te_max_K")
        foreach(l -> println(io, l), rows)
    end
    mv(out * ".part", out; force=true)   # the .h5 appears only when the tier is complete
    @info "replay products written" out csv
    return out
end

# ---------------------------------------------------------------- probe
struct WindowedReadout <: MP.AbstractMonitor
    inner::ProbeReadout
    n_stop::Int
end
MP._monitor_due(m::WindowedReadout, n::Integer) = n <= m.n_stop
MP._monitor_needs_sync(::WindowedReadout, n::Integer) = false
MP.record!(m::WindowedReadout, sim) = MP.record!(m.inner, sim)

const SHOT_SCALARS = (:T, :R, :A, :T_plus_R_plus_A, :theta_faraday_deg, :ellipticity_faraday_deg,
                      :theta_kerr_reflected_deg, :ellipticity_kerr_reflected_deg, :theta_kerr_deg,
                      :ellipticity_kerr_deg, :incident_energy_J, :transmitted_energy_J, :reflected_energy_J,
                      :absorbed_energy_J, :net_energy_pre_J, :net_energy_post_J, :x_pre_um, :x_post_um,
                      :kerr_reflected_mode_amplitude_ratio)
const SHOT_VECTORS = (:jones_faraday_Ey_re_im, :jones_faraday_Ez_re_im, :jones_kerr_Ey_re_im,
                      :jones_kerr_Ez_re_im, :jones_kerr_reflected_Ey_re_im, :jones_kerr_reflected_Ez_re_im,
                      :Sx_incident_re, :Sx_incident_im, :Sx_pre_net_re, :Sx_pre_net_im,
                      :Sx_post_net_re, :Sx_post_net_im, :T_omega, :R_omega)

const SHOT_PLANES = (:plane_Ey_pre, :plane_Ez_pre, :plane_Hy_pre, :plane_Hz_pre,
                     :plane_Ey_post, :plane_Ez_post, :plane_Hy_post, :plane_Hz_post)

"""
Centre-bin DFT fields of one readout (Ey, Ez, Hy, Hz at the pre- and post-planes, y x z), so the
Jones projection can be repeated offline with another weight. The plane grid and the readout
weight are in probe_plane_grid.h5.
"""
function plane_fields(r)
    buf = MP._probe_host_buffers(r)
    buf === nothing && return (;)
    q = r.center_bin
    return (; plane_Ey_pre=buf.dft_Ey_pre[:, :, q], plane_Ez_pre=buf.dft_Ez_pre[:, :, q],
            plane_Hy_pre=buf.dft_Hy_pre[:, :, q], plane_Hz_pre=buf.dft_Hz_pre[:, :, q],
            plane_Ey_post=buf.dft_Ey_post[:, :, q], plane_Ez_post=buf.dft_Ez_post[:, :, q],
            plane_Hy_post=buf.dft_Hy_post[:, :, q], plane_Hz_post=buf.dft_Hz_post[:, :, q])
end

function write_plane_grid!(path)
    isfile(path) && return
    grid = MP.grid_from_config(rev_config().grid)
    h5open(path, "w") do f
        f["y_m"] = Float64.(collect(grid.y.centers))
        f["z_m"] = Float64.(collect(grid.z.centers))
        f["dy_m"] = Float64.(diff(collect(grid.y.edges)))
        f["dz_m"] = Float64.(diff(collect(grid.z.edges)))
        f["readout_weight"] = reference_mode_profile(grid; y_center=READ_Y_CENTER)
        f["read_y_center_m"] = READ_Y_CENTER
    end
end

function write_shot!(path, label, shots::Dict)
    h5open(path, isfile(path) ? "r+" : "w") do f
        haskey(f, label) && delete_object(f, label)
        g = create_group(f, label)
        for (key, s) in shots
            gk = create_group(g, key)
            for k in SHOT_SCALARS
                hasproperty(s, k) && (gk[String(k)] = Float64(getproperty(s, k)))
            end
            for k in SHOT_VECTORS
                hasproperty(s, k) && (gk[String(k)] = Float64.(collect(getproperty(s, k))))
            end
            for k in SHOT_PLANES
                hasproperty(s, k) || continue
                A = getproperty(s, k)
                gk[String(k) * "_re"] = Float64.(real.(A))
                gk[String(k) * "_im"] = Float64.(imag.(A))
            end
        end
    end
end

"""
One 532 nm shot. `windows` lists the readout stop times; every readout plane pair in READOUTS is
recorded for every window. `incident` maps "<readout>_<window index>" to the bare-reference shot.
Returns Dict("<readout>_<window index>" => probe_shot NamedTuple). If `absorption_maps` is a Dict,
it receives the absorbed energy density of every film cell at each stop step (key: the step), the
film raster (keys "material_cells", "film_volume_m3", "coords") and "dt_s".
"""
function rev_probe_shot(cfg, model; label, bare=false, magdata=nothing, uniform=nothing,
                        windows=(PROBE_SHORT_S,), incident=nothing, absorption_maps=nothing)
    psi_T = _cpml_psi_T(Float32)
    geo = rev_geometry(cfg, PROBE_LAMBDA; bare=bare)
    dev = production_device(; model=model, lambda=PROBE_LAMBDA, bare=bare)
    state = init_state(cfg; model=model, scene=dev, enable_magneto_optic=!bare, geo=geo, cpml_psi_T=psi_T)
    shots = Dict{String,Any}()
    try
        log_cuda_memory_after_init(state)
        if magdata !== nothing
            apply_magnetization!(state, align_map(state, magdata))
        elseif uniform !== nothing && state.mag !== nothing
            CT = state.compute_T
            fill!(state.mag.m_TM_x, CT(uniform[1])); fill!(state.mag.m_TM_y, CT(0)); fill!(state.mag.m_TM_z, CT(0))
            fill!(state.mag.m_RE_x, CT(uniform[2])); fill!(state.mag.m_RE_y, CT(0)); fill!(state.mag.m_RE_z, CT(0))
        end
        dt = state.dt
        steps = round(Int, maximum(windows) / dt)
        stops = [round(Int, w / dt) for w in windows]
        prof = reference_mode_profile(state.grid; y_center=READ_Y_CENTER)
        readers = Dict{String,ProbeReadout}()
        monitors = Any[NaNGuard(filter(n -> n <= steps, [5000, 20000, 40000, 60000]))]
        absorbed_at = Dict{Int,Float64}()
        Vfilm = Float64.(state.region.film_volumes)
        if absorption_maps !== nothing
            absorption_maps["material_cells"] = Int.(to_host(state.region.material_cells))
            absorption_maps["film_volume_m3"] = Vfilm
            absorption_maps["coords"] = material_coordinates(state)
            absorption_maps["dt_s"] = dt
        end
        for (wi, ns) in enumerate(stops)
            for ro in READOUTS
                r = ProbeReadout(pre=ro.pre, post=ro.post, mode=prof, lambda0=PROBE_LAMBDA, spectrum_bins=5,
                                 trace_stride=10, frame_target=0, store_frames=false,
                                 slice_z_position=WG_Z_CENTER, final_step=ns,
                                 probe_amplitude=cfg.probe.amplitude, probe_tau=cfg.probe.tau)
                readers["$(ro.name)_$(wi)"] = r
                push!(monitors, ns == steps ? r : WindowedReadout(r, ns))
            end
            push!(monitors, CallbackMonitor(function (sim)
                                                if state.absorption === nothing
                                                    absorbed_at[ns] = 0.0
                                                    return
                                                end
                                                U = Float64.(to_host(state.absorption.U_abs))
                                                absorbed_at[ns] = sum(U .* Vfilm)
                                                absorption_maps === nothing || (absorption_maps[ns] = U)
                                            end; every=ns))
        end
        src = reference_mode_source(state; amplitude=cfg.probe.amplitude, lambda=PROBE_LAMBDA,
                                    sigma=PROBE_SIGMA, y_center=PROBE_ARM_Y)
        phase = Probe(lambda0=PROBE_LAMBDA, steps=steps, source=src, monitors=monitors,
                      freeze_magnetization=true, enable_magneto_optic=!bare, log_every=1000)
        t0 = time()
        run_phase!(state, phase, cfg)
        MP.synchronize(state.backend)
        @info "probe shot done" label wall_s = round(time() - t0; digits=0)
        for (key, r) in readers
            wi = parse(Int, split(key, "_")[end])
            ref = incident === nothing ? nothing : incident[key]
            s = probe_shot(r; state_label=label, is_reference=bare,
                           incident_energy=ref === nothing ? nothing : ref.incident_energy_J,
                           incident_sx=ref === nothing ? nothing : ref.Sx_inc,
                           incident_jones_kerr=ref === nothing ? nothing : ref.jones_kerr,
                           dt=dt, steps_probe=stops[wi], absorbed_energy=get(absorbed_at, stops[wi], 0.0))
            shots[key] = merge(s, plane_fields(r))
        end
    finally
        MP.free_state!(state)
        GC.gc(true)
        MP.reclaim_device_memory!(MP.CUDABackend())
    end
    return shots
end

const PROBE_H5 = rev_path("probe_shots.h5")

function read_reference_shots()
    isfile(PROBE_H5) || error("run probe_reference first")
    return h5open(PROBE_H5, "r") do f
        haskey(f, "reference") || error("run probe_reference first")
        g = f["reference"]
        Dict(k => (incident_energy_J=read(g[k]["incident_energy_J"]),
                   Sx_inc=complex.(read(g[k]["Sx_incident_re"]), read(g[k]["Sx_incident_im"])),
                   jones_kerr=(complex(read(g[k]["jones_kerr_Ey_re_im"])...),
                               complex(read(g[k]["jones_kerr_Ez_re_im"])...))) for k in keys(g))
    end
end

# The 0.6 ps shots use the reference readouts that stop at 0.6 ps (window index 1 of the
# two-window reference shot).
short_incident(ref) = Dict(k => ref[k] for k in keys(ref) if endswith(k, "_1"))

shot_done(label) = isfile(PROBE_H5) && h5open(f -> haskey(f, label), PROBE_H5, "r")

function run_shot!(label; kw...)
    if shot_done(label)
        @info "probe shot exists; skipped" label
        return
    end
    ensure_cuda()
    shots = rev_probe_shot(rev_config(), rev_model(); label=label, kw...)
    write_plane_grid!(rev_path("probe_plane_grid.h5"))
    write_shot!(PROBE_H5, label, shots)
    for (k, s) in sort(collect(shots); by=first)
        @info @sprintf("%s %s: T=%.5f R=%.5f A=%.5f F=%.5f/%.5f deg K=%.5f/%.5f deg", label, k, s.T, s.R, s.A,
                       s.theta_faraday_deg, s.ellipticity_faraday_deg, s.theta_kerr_reflected_deg,
                       s.ellipticity_kerr_reflected_deg)
    end
end

function load_map(component::Symbol, name::AbstractString; flip=false)
    path = rev_path("replay_$(lowercase(String(component))).h5")
    isfile(path) || error("replay product missing: $path")
    return h5open(path, "r") do f
        g = f[name]
        sgn = flip ? -1.0 : 1.0
        d = Dict{Symbol,Any}(k => sgn .* read(g[String(k)]) for k in (:m_TM_x, :m_TM_y, :m_TM_z, :m_RE_x, :m_RE_y, :m_RE_z))
        d[:material_cells] = h5open(p -> Int.(read(p["geometry"]["material_cells"])),
                                    rev_path("pump_$(lowercase(String(component))).h5"), "r")
        d
    end
end

# Put a replayed map into the cell order of the probe state (same film raster, so the same cell
# set; the order is checked, not assumed).
function align_map(state, magdata)
    cells = Int.(to_host(state.region.material_cells))
    src = magdata[:material_cells]
    sort(cells) == sort(src) || error("probe and pump film rasters hold different cells")
    cells == src && return magdata
    pos = Dict(c => i for (i, c) in enumerate(src))
    perm = [pos[c] for c in cells]
    @warn "material cell order differs between pump and probe; map reordered"
    return Dict{Symbol,Any}(k => (k === :material_cells ? cells : v[perm]) for (k, v) in magdata)
end

function equilibrium_moments_rev()
    gd = rev_model().params
    tm, re, Tmin, invdT, nT = build_m_eq_lut(gd)
    return (lookup_m_eq_lut(tm, gd.T0, Tmin, invdT, nT), lookup_m_eq_lut(re, gd.T0, Tmin, invdT, nT))
end

probe_reference() = run_shot!("reference"; bare=true, windows=(PROBE_SHORT_S, PROBE_LONG_S))

# Replay tiers run in their own CPU process in queue mode, so the GPU keeps working; the probe
# tiers that read a replay product wait for that process.
const ASYNC_TIERS = Dict{String,Any}()

function spawn_tier(s)
    logpath = rev_path("$(s).log")
    io = open(logpath, "w")
    cmd = `$(Base.julia_cmd()) -t 8 --project=$(dirname(@__DIR__)) $(@__FILE__) $(s)`
    proc = run(pipeline(cmd; stdout=io, stderr=io); wait=false)
    ASYNC_TIERS[s] = (proc=proc, io=io)
    @info "tier $s started in a separate process" logpath
end

function await_tier(s)
    t = get(ASYNC_TIERS, s, nothing)
    t === nothing && return nothing
    wait(t.proc)
    close(t.io)
    delete!(ASYNC_TIERS, s)
    success(t.proc) || error("tier $s failed; see $(rev_path("$(s).log"))")
    @info "tier $s finished in its own process"
end

function probe_written()
    await_tier("replay_ez")
    ref = read_reference_shots()
    for start in ("up", "down")
        run_shot!("written_$(start)"; magdata=load_map(:Ez, "written_$(start)"),
                  windows=(PROBE_SHORT_S, PROBE_LONG_S), incident=ref)
    end
end

function probe_uniform()
    ref = short_incident(read_reference_shots())
    mtm, mre = equilibrium_moments_rev()
    for (label, s) in (("uniform_plus", 1.0), ("uniform_zero", 0.0), ("uniform_minus", -1.0))
        run_shot!(label; uniform=(s * abs(mtm), -s * abs(mre)), incident=ref)
    end
end

function probe_textures()
    await_tier("replay_ez")
    ref = short_incident(read_reference_shots())
    for seed in (1001, 1002), flip in (false, true)
        run_shot!("texture_seed$(seed)" * (flip ? "_reversed" : "");
                  magdata=load_map(:Ez, "texture_seed$(seed)"; flip=flip), incident=ref)
    end
end

function probe_ey()
    await_tier("replay_ey")
    ref = short_incident(read_reference_shots())
    run_shot!("written_up_eypump"; magdata=load_map(:Ey, "written_up"), incident=ref)
end

# Probe absorption map (opt-in, not in QUEUE): the written map from +M, probed for 0.6 ps as in
# probe_written, with the absorbed energy density of every film cell kept. The absorbed energy of
# written_up agrees at 0.6 and 0.75 ps to 1e-6, so one window holds the whole pulse. The readouts
# repeat written_up main_1 and shift_1 of probe_shots.h5 as a check; that file is not touched.
# Output: probe_absorption.h5.
function probe_absorption()
    out = rev_path("probe_absorption.h5")
    if isfile(out)
        @info "probe absorption product exists; skipped" out
        return
    end
    ensure_cuda()
    ref = short_incident(read_reference_shots())
    maps = Dict{Any,Any}()
    shots = rev_probe_shot(rev_config(), rev_model(); label="written_up", magdata=load_map(:Ez, "written_up"),
                           incident=ref, absorption_maps=maps)
    stop = maximum(k for k in keys(maps) if k isa Integer)
    U = maps[stop]
    V = maps["film_volume_m3"]
    W_inc = ref["main_1"].incident_energy_J
    h5open(out * ".part", "w") do f
        f["state"] = "written_up"
        f["stop_step"] = stop
        f["dt_s"] = maps["dt_s"]
        f["U_abs_J_m3"] = U
        f["film_volume_m3"] = V
        f["material_cells"] = maps["material_cells"]
        for (k, v) in pairs(maps["coords"]); f["coord_" * String(k)] = collect(v); end
        f["incident_energy_J"] = W_inc
        f["absorbed_energy_J"] = sum(U .* V)
        for (key, s) in shots
            g = create_group(f, "check_" * key)
            for k in (:T, :R, :A, :theta_faraday_deg, :ellipticity_faraday_deg, :theta_kerr_reflected_deg,
                      :ellipticity_kerr_reflected_deg)
                hasproperty(s, k) && (g[String(k)] = Float64(getproperty(s, k)))
            end
            for k in (:jones_faraday_Ey_re_im, :jones_faraday_Ez_re_im, :jones_kerr_reflected_Ey_re_im,
                      :jones_kerr_reflected_Ez_re_im)
                hasproperty(s, k) && (g[String(k)] = Float64.(collect(getproperty(s, k))))
            end
        end
    end
    mv(out * ".part", out; force=true)
    Ubar = sum(U .* V) / sum(V)
    @info @sprintf("probe absorption: A=%.5f, max/mean %.3f, mean %.4e J/m3 per J incident",
                   sum(U .* V) / W_inc, maximum(U) / Ubar, Ubar / W_inc) out
end

# ---------------------------------------------------------------- dispatch
const TIER_FUNCS = Dict(
    "pump_ez" => () -> rev_pump(:Ez), "pump_ey" => () -> rev_pump(:Ey),
    "replay_ez" => () -> rev_replay(:Ez), "replay_ey" => () -> rev_replay(:Ey),
    "probe_reference" => probe_reference, "probe_written" => probe_written,
    "probe_uniform" => probe_uniform, "probe_textures" => probe_textures, "probe_ey" => probe_ey,
    "probe_absorption" => probe_absorption)
# "&" marks a CPU tier that runs in its own process while the GPU tiers continue.
const QUEUE = ["pump_ez", "replay_ez&", "probe_reference", "probe_uniform", "probe_written",
               "pump_ey", "replay_ey&", "probe_textures", "probe_ey"]

if abspath(PROGRAM_FILE) == @__FILE__
    tiers = isempty(REV_TIERS) ? ["queue"] : REV_TIERS
    for t in tiers
        list = t == "queue" ? QUEUE : [t]
        for entry in list
            s = rstrip(entry, '&')
            haskey(TIER_FUNCS, s) || error("unknown tier $s")
            if endswith(entry, "&")
                spawn_tier(s)
                continue
            end
            @info "=== tier $s ===" time = Libc.strftime("%Y-%m-%d %H:%M:%S", time())
            wall = @elapsed TIER_FUNCS[s]()
            @info "=== tier $s done ===" wall_h = round(wall / 3600; digits=2)
        end
    end
    for s in collect(keys(ASYNC_TIERS))
        await_tier(s)
    end
end
