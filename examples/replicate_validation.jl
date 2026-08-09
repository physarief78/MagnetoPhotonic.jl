# Package-side P1–P6 AOS switching-campaign validation.
#
# This mirrors the engine's Main_Research/run_validation.jl one-tag-per-run structure, but
# drives the MagnetoPhotonic.jl PACKAGE through the SAME production reference mesh
# (4099x190x100), reference dt, reference pump poles/source, and production fluence
# (E_amplitude = 2.8448e8 V/m, the validated 1.27 scale) — so each phase can be compared
# number-for-number against the engine's reference output.
#
# It reuses the reference-config machinery in replicate_production.jl (run_pump_relax,
# run_probe_shot, reference_geometry/poles/source, production_device, tier_config), which is
# `include`d as a library (its tier dispatch is guarded and does NOT run on include).
#
# Run ONE tag per invocation — each is a full production-scale GPU job:
#
#   julia --project=<pkg> examples/replicate_validation.jl P1
#   julia --project=<pkg> examples/replicate_validation.jl P2          # noise sanity, no pump light
#   julia --project=<pkg> examples/replicate_validation.jl P2off
#   julia --project=<pkg> examples/replicate_validation.jl P3up   [pump_debug_steps]
#   julia --project=<pkg> examples/replicate_validation.jl P3down [pump_debug_steps]
#   julia --project=<pkg> examples/replicate_validation.jl P3rawup   [pump_debug_steps]
#   julia --project=<pkg> examples/replicate_validation.jl P3rawdown [pump_debug_steps]
#   julia --project=<pkg> examples/replicate_validation.jl P4 [n_seeds]      # default 2
#   julia --project=<pkg> examples/replicate_validation.jl P5 [pump_debug_steps]
#   julia --project=<pkg> examples/replicate_validation.jl P6 1.00 1.15 1.40 1.55
#
# The optional second arg on P3*/P5 truncates the pump to that many steps (fast smoke; the
# engine's PUMP_DEBUG_KW). On P4 it is the seed count. Requires CUDA + HDF5 in the active
# environment. Outputs land in Lab/PaperData by default (or $PACKAGE_VALIDATION_DIR),
# suffixed *_package.h5. Override with PAPER_DATA_DIR or
# PACKAGE_VALIDATION_DIR; the latter remains the package-level compatibility name.

const TAG = get(ARGS, 1, "")

# Paper campaign outputs are isolated from the older PackageValidation directory. Set this
# before including replicate_production.jl, which constructs OUTDIR at include time.
const LAB_DIR = normpath(joinpath(@__DIR__, "..", ".."))
const PAPER_DATA_DIR = get(ENV, "PAPER_DATA_DIR", joinpath(LAB_DIR, "PaperData"))
haskey(ENV, "PACKAGE_VALIDATION_DIR") ||
    (ENV["PACKAGE_VALIDATION_DIR"] = PAPER_DATA_DIR)

# Load CUDA at TOP LEVEL (world-age) before any GPU code and BEFORE the include below —
# replicate_production.jl only auto-loads CUDA for its own tier names, not these tags.
try
    @eval using CUDA
catch err
    @warn "CUDA could not be loaded; the GPU phases will error" exception = (err, catch_backtrace())
end

include(joinpath(@__DIR__, "replicate_production.jl"))

using MagnetoPhotonic
using Printf

const PHYS_SUBCYCLE = 8   # engine PHYSICAL_FAST_SUBCYCLE for the physical / calibrated models
const PUMP_DIAG_EVERY = 100
const RELAX_DIAG_EVERY = 10

function _mean_norm(mx, my, mz)
    n = length(mx)
    n == 0 && return NaN
    s = 0.0
    @inbounds for i in 1:n
        s += sqrt(mx[i]^2 + my[i]^2 + mz[i]^2)
    end
    return s / n
end

# Full production pump + relax with the reference geometry / poles / source, driven by the
# requested campaign switching flags. `pump_debug_steps > 0` truncates the pump.
function _switching_pump_relax(; switching_model, initial_magnetization, stochastic_noise,
                               noise_seed, subcycle, pump_debug_steps=0,
                               pump_E_scale::Real=PUMP_E_SCALE)
    ensure_cuda()
    model = MagnetoOpticModel(preset=:gdfeco)
    dev = production_device(; model=model)
    cfg = tier_config("production"; backend_device=:cuda, multiphysics_subcycle=subcycle)
    dt = package_dt(cfg)
    geo = reference_geometry(cfg, PUMP_LAMBDA)
    pump_kw = pump_debug_steps > 0 ? (; pump_steps=pump_debug_steps) : (; pump_until=PUMP_DURATION_S)
    pump_diag_every = pump_debug_steps > 0 ? min(PUMP_DIAG_EVERY, max(1, pump_debug_steps)) : PUMP_DIAG_EVERY
    # Match the engine's protocol: skip the equilibration dry-run for M=0 starts. Equilibrating
    # a demagnetized state grows m_RE off zero with noise-random signs before the pump, which
    # spuriously satisfies the latch memory gate (|m_RE|>0.30) — the engine skips it for :zero
    # (pump_probe_switching_empirical_params.jl skip_equilibration_effective) so the branch is
    # selected purely by the Langevin field during recovery (latch_decided ≈ 0).
    res = run_pump_relax(cfg, dev, model;
        relax_steps=RELAX_STEPS, relax_dt=RELAX_DT, relax_subcycles=1,
        pump_every=pump_diag_every, relax_every=RELAX_DIAG_EVERY,
        equilibrate=(initial_magnetization != :zero),
        switching_model=switching_model, initial_magnetization=initial_magnetization,
        stochastic_noise=stochastic_noise, noise_seed=noise_seed,
        diag_poles=reference_pump_poles(dt), geo=geo,
        nan_guard=NaNGuard([5000, 20000, 40000, 60000]),
        log_every=1000, on_init=log_cuda_memory_after_init,
        pump_source_fn=state -> reference_mode_source(state;
            amplitude=E_AMPLITUDE_BASE * Float64(pump_E_scale),
            lambda=PUMP_LAMBDA, sigma=PUMP_SIGMA, y_center=PUMP_ARM_Y),
        pump_kw...)
    return res, cfg, model, dev
end

function _trajectory_report(res)
    pump = res.pump_data
    relax = res.relax_data
    return (;
        time_s=vcat(Float64.(pump.mag_time), Float64.(relax.mag_time)),
        m_TM_x=vcat(Float64.(pump.m_TM_x_reduced), Float64.(relax.m_TM_x_reduced)),
        m_RE_x=vcat(Float64.(pump.m_RE_x_reduced), Float64.(relax.m_RE_x_reduced)),
        Te_K=vcat(Float64.(pump.Te_avg), Float64.(relax.Te_avg)),
    )
end

# State-relative switching diagnostics + latch statistics + fluence, from a completed run.
function _switching_report(res; initial_magnetization)
    st = res.state
    m_TM = Float64.(to_host(st.mag.m_TM_x))
    m_RE = Float64.(to_host(st.mag.m_RE_x))
    diag = switching_diagnostics(m_TM, m_RE, res.m_TM_x0_active, res.m_RE_x0_active;
                                 initial_magnetization=initial_magnetization)
    latch = st.calib_latch === nothing ? Float64[] : Float64.(to_host(st.calib_latch))
    ln = length(latch)
    latch_decided = ln == 0 ? NaN : count(!=(0.0), latch) / ln
    latch_pos     = ln == 0 ? NaN : count(>(0.0), latch) / ln
    Te_peak = isempty(res.pump_data.Te_avg) ? NaN : maximum(res.pump_data.Te_avg)
    fl = fluence_diagnostic(res.U_abs, active_cell_volumes(st); film_thickness=8e-9)
    trajectory = _trajectory_report(res)
    return (; diag, latch_decided, latch_pos, Te_peak, F_abs=fl.F_abs_mJcm2,
            m_TM, m_RE, latch, trajectory)
end

function _print_report(label, rep; initial_magnetization)
    ref = rep.diag.switch_reference
    println("\n----- $label : package results -----")
    @printf("initial_magnetization = %-11s  reference: init_sign_TM=%+0.0f  target_sign_TM=%+0.0f  zero_start=%s\n",
            string(initial_magnetization), ref.initial_sign_TM, ref.target_sign_TM, ref.zero_start)
    if ref.zero_start
        @printf("branch_occupancy (TM- & RE+)  = %.4f     (engine M=0 8-seed mean ≈ 0.5016)\n",
                rep.diag.branch_occupancy)
    else
        @printf("switched_fraction             = %.4f     (engine: P1 forced ≈ 0.783 ; P3 calibrated ≈ 0.859)\n",
                rep.diag.switched_fraction)
    end
    @printf("tm_reversed_fraction=%.4f   re_reversed_fraction=%.4f\n",
            rep.diag.tm_reversed_fraction, rep.diag.re_reversed_fraction)
    @printf("latch_decided_fraction=%.4f  latch_tm_plus_fraction=%.4f\n", rep.latch_decided, rep.latch_pos)
    @printf("Te_peak=%.1f K   F_abs=%.4f mJ/cm^2     (engine F_abs ≈ 0.813)\n", rep.Te_peak, rep.F_abs)
end

function _save_diag_h5(out, tag, rep; switching_model, initial_magnetization, noise_seed,
                       pump_E_scale::Real=PUMP_E_SCALE)
    remove_existing_output(out)
    HDF5.h5open(out, "w") do f
        g = HDF5.create_group(f, "validation")
        g["tag"] = String(tag)
        g["switching_model"] = String(switching_model)
        g["initial_magnetization"] = String(initial_magnetization)
        g["noise_seed"] = Int64(noise_seed)
        g["pump_E_scale"] = Float64(pump_E_scale)
        g["fluence_relative_to_production"] = (Float64(pump_E_scale) / PUMP_E_SCALE)^2
        g["source_amplitude_V_m"] = E_AMPLITUDE_BASE * Float64(pump_E_scale)
        g["switched_fraction"] = Float64(rep.diag.switched_fraction)
        g["branch_occupancy"] = Float64(rep.diag.branch_occupancy)
        g["tm_reversed_fraction"] = Float64(rep.diag.tm_reversed_fraction)
        g["re_reversed_fraction"] = Float64(rep.diag.re_reversed_fraction)
        g["latch_decided_fraction"] = Float64(rep.latch_decided)
        g["latch_tm_plus_fraction"] = Float64(rep.latch_pos)
        g["initial_sign_TM"] = Float64(rep.diag.switch_reference.initial_sign_TM)
        g["target_sign_TM"] = Float64(rep.diag.switch_reference.target_sign_TM)
        g["Te_peak_K"] = Float64(rep.Te_peak)
        g["F_abs_mJcm2"] = Float64(rep.F_abs)
        g["final_m_TM_x"] = rep.m_TM
        g["final_m_RE_x"] = rep.m_RE
        length(rep.latch) > 0 && (g["calib_latch"] = rep.latch)
        tr = HDF5.create_group(f, "trajectory")
        tr["time_s"] = rep.trajectory.time_s
        tr["m_TM_x"] = rep.trajectory.m_TM_x
        tr["m_RE_x"] = rep.trajectory.m_RE_x
        tr["Te_K"] = rep.trajectory.Te_K
        tr["note"] = "Film-averaged pump and relaxation traces concatenated in simulation-time order."
    end
    @info "wrote package validation diagnostics" out = public_path_label(out)
end

# ---------------------------------------------------------------- phases

# P1 — forced + noise OFF must reproduce the deterministic reference (switch ≈ 0.783).
function phase_P1(; pump_debug_steps::Integer=0)
    res, = _switching_pump_relax(switching_model=:forced, initial_magnetization=:equilibrium,
        stochastic_noise=false, noise_seed=1, subcycle=1,
        pump_debug_steps=pump_debug_steps)
    rep = _switching_report(res; initial_magnetization=:equilibrium)
    _print_report("P1 (forced regression)", rep; initial_magnetization=:equilibrium)
    _save_diag_h5(outpath("reg_forced_noiseoff_package.h5"), "P1", rep;
                  switching_model=:forced, initial_magnetization=:equilibrium, noise_seed=1)
    MagnetoPhotonic.free_state!(res.state)
end

# P2 / P2off — fixed-temperature noise calibration just above T_Curie, with NO pump light.
function phase_P2(noise_on::Bool)
    ensure_cuda()
    model = MagnetoOpticModel(preset=:gdfeco)
    dev = production_device(; model=model)
    cfg = tier_config("production"; backend_device=:cuda, multiphysics_subcycle=1)
    geo = reference_geometry(cfg, PUMP_LAMBDA)
    # Use the direct multiphysics Relax path rather than an empty Maxwell pump. Relax explicitly
    # refreshes the Langevin array on every step and therefore makes the on/off comparison a
    # decisive test of the stochastic path.
    #
    # WHY AN ELEVATED TEMPERATURE, NOT 300 K: llb_step's radial-saturation damper
    # (damp_radial_growth, limit 0.990, width 0.55) zeroes the ENTIRE dm vector — noise torque
    # included — whenever |m| > limit-width AND dm has a positive radial component. At the
    # saturated 300 K equilibrium (|m| = 0.992, antiferromagnetic exchange field parallel to m)
    # that holds on every step, so noise-on is bitwise identical to noise-off BY DESIGN
    # (verbatim engine behavior; verified 2026-07-12 by direct llb_step bisection: at |m|=0.95
    # the same noise moves m by exactly damper-scale x torque, at |m|=1.0 by exactly zero).
    # The saturated ground state of this model carries no thermal fluctuations.
    #
    # And there is no usable sub-Curie window either: the mean-field ferrimagnet LUT keeps
    # m_eq ~ 1 until essentially T_Curie (verified: m_eq(0.963 T_C) = 1.0), so any sub-Curie
    # pin leaves the state saturated and damper-frozen.
    #
    # The decisive FDT exposure therefore runs JUST ABOVE T_Curie (T_CALIB = 1.02 T_C): a
    # paramagnetic Langevin thermometer. There
    #   noise OFF => |m| decays deterministically toward 0 and sits (zero spread);
    #   noise ON  => |m| is sustained at a noise floor set by the FDT amplitude, with clearly
    #                nonzero transverse RMS and cell-to-cell spread.
    # (|m| stays far below the damper window and the latch/forced machinery is inactive for
    # :physical, so the stochastic term is the only on/off difference.)
    dt_calib = 0.5e-15
    nsteps = 8000
    T_CALIB = 1.02 * model.params.T_Curie   # 550.8 K for the gdfeco preset (T_C = 540 K)
    st = init_state(cfg; model=model, scene=dev, enable_magneto_optic=false,
        diag_poles=reference_pump_poles(package_dt(cfg)), geo=geo, cpml_psi_T=_cpml_psi_T(Float32),
        switching_model=:physical, initial_magnetization=:equilibrium,
        stochastic_noise=noise_on, noise_seed=1)
    log_cuda_memory_after_init(st)
    # Pin all four reservoirs at T_CALIB. The relax path has no optical heating and with all
    # baths equal the 4TM exchange terms vanish, so the temperature stays put for the whole run.
    fill!(st.thermal.Te, T_CALIB)
    fill!(st.thermal.Tl, T_CALIB)
    fill!(st.thermal.Ts_TM, T_CALIB)
    fill!(st.thermal.Ts_RE, T_CALIB)
    initial_Te = sum(Float64.(to_host(st.thermal.Te))) / length(st.thermal.Te)
    initial_mx = Float64.(to_host(st.mag.m_TM_x))
    initial_my = Float64.(to_host(st.mag.m_TM_y))
    initial_mz = Float64.(to_host(st.mag.m_TM_z))
    # Brillouin reference at T_CALIB from the state's own LUT (host-side lookup).
    T_CALIB > model.params.T_Curie || @warn "T_CALIB is not above T_Curie: the state stays " *
        "saturated and the radial damper hides the noise" T_CALIB model.params.T_Curie
    t_start = time_ns()
    # Hand-rolled fixed-temperature loop: the 4TM lattice bath relaxes toward T0 with
    # tau = 2 ps (update_4tm), so a one-shot fill would drift the run back below T_Curie
    # within picoseconds. Re-pinning every step gives true fixed-T Langevin statistics.
    for _ in 1:nsteps
        MagnetoPhotonic.relax_step!(st, dt_calib; subcycles=1)
        fill!(st.thermal.Te, T_CALIB)
        fill!(st.thermal.Tl, T_CALIB)
        fill!(st.thermal.Ts_TM, T_CALIB)
        fill!(st.thermal.Ts_RE, T_CALIB)
    end
    MagnetoPhotonic.synchronize(st.backend)
    elapsed_s = (time_ns() - t_start) / 1e9
    mx = Float64.(to_host(st.mag.m_TM_x))
    my = Float64.(to_host(st.mag.m_TM_y))
    mz = Float64.(to_host(st.mag.m_TM_z))
    (all(isfinite, mx) && all(isfinite, my) && all(isfinite, mz)) ||
        error("P2: non-finite magnetization after the fixed-T loop")
    final_Te = sum(Float64.(to_host(st.thermal.Te))) / length(st.thermal.Te)
    mm = _mean_norm(mx, my, mz)
    mean_mx = sum(mx) / length(mx)
    cell_std_mx = sqrt(sum((mx .- mean_mx) .^ 2) / max(1, length(mx) - 1))
    transverse_rms = sqrt(sum(my .^ 2 .+ mz .^ 2) / length(my))
    state_change_rms = sqrt(sum((mx .- initial_mx) .^ 2 .+
                                (my .- initial_my) .^ 2 .+
                                (mz .- initial_mz) .^ 2) / length(mx))
    gd = model.params
    vols = Float64.(active_cell_volumes(st))
    sigma_TM = [thermal_field_sigma(gd.alpha0_TM, T_CALIB, gd.Ms_TM, gd.mu_TM,
                                    v, dt_calib, gd.gamma_gyro, gd.kb) for v in vols]
    @printf("\n----- P2%s : package results (T_calib = %.0f K = 1.02 T_Curie, paramagnetic) -----\n",
            noise_on ? "" : "off", T_CALIB)
    @printf("mean |m_TM| after %d direct 0.5 fs steps (noise %s) = %.6f   (deterministic target: 0)\n",
            nsteps, noise_on ? "ON" : "OFF", mm)
    @printf("mean m_TM,x=%.6f   cell-to-cell std=%.6e   transverse RMS=%.6e   state-change RMS=%.6e\n",
            mean_mx, cell_std_mx, transverse_rms, state_change_rms)
    @printf("mean Te: initial=%.2f K final=%.2f K   elapsed=%.3f s\n",
            initial_Te, final_Te, elapsed_s)
    @printf("FDT sigma_TM at %.0f K and dt=%.4e s: mean=%.4f T  range=[%.4f, %.4f] T\n",
            T_CALIB, dt_calib, sum(sigma_TM) / length(sigma_TM), minimum(sigma_TM), maximum(sigma_TM))
    if noise_on
        println("PASS criteria: mean |m_TM| sustained at a CLEAR noise floor above the off-run; " *
                "transverse RMS and cell-to-cell std clearly nonzero.")
    else
        println("PASS criteria: |m_TM| decayed toward 0 with transverse RMS ~ 0 and cell-to-cell std ~ 0.")
    end
    out = outpath(@sprintf("calib_noise_%dK_%s_package.h5", round(Int, T_CALIB), noise_on ? "on" : "off"))
    remove_existing_output(out)
    HDF5.h5open(out, "w") do f
        g = HDF5.create_group(f, "validation")
        g["tag"] = noise_on ? "P2" : "P2off"
        g["noise_on"] = Int8(noise_on)
        g["calibration_protocol"] = "production-grid direct Relax; $(nsteps) steps at 0.5 fs; " *
            "all 4TM reservoirs pinned at $(T_CALIB) K = 1.02 T_Curie (paramagnetic regime: " *
            "|m| below the radial-damper window, latch inactive, so the Langevin term is the " *
            "only on/off difference); no optical field update"
        g["n_steps"] = Int64(nsteps)
        g["T_calib_K"] = Float64(T_CALIB)
        g["mean_abs_m_TM"] = mm
        g["mean_m_TM_x"] = mean_mx
        g["cell_std_m_TM_x"] = cell_std_mx
        g["transverse_rms_m_TM"] = transverse_rms
        g["state_change_rms_m_TM"] = state_change_rms
        g["initial_Te_K"] = initial_Te
        g["final_Te_K"] = final_Te
        g["elapsed_s"] = elapsed_s
        g["integration_dt_s"] = Float64(dt_calib)
        g["sigma_TM_calib_mean_T"] = sum(sigma_TM) / length(sigma_TM)
        g["sigma_TM_calib_min_T"] = minimum(sigma_TM)
        g["sigma_TM_calib_max_T"] = maximum(sigma_TM)
        g["final_m_TM_x"] = mx
        g["final_m_TM_y"] = my
        g["final_m_TM_z"] = mz
    end
    @info "wrote P2 noise-calibration diagnostics" out = public_path_label(out)
    MagnetoPhotonic.free_state!(st)
end

# P3* — calibrated emergent toggle (from +M / −M) and the pure-physical baselines.
function phase_P3(; model_sym, init, out_name, label, pump_debug_steps::Integer=0)
    res, = _switching_pump_relax(switching_model=model_sym, initial_magnetization=init,
        stochastic_noise=false, noise_seed=1, subcycle=PHYS_SUBCYCLE, pump_debug_steps=pump_debug_steps)
    rep = _switching_report(res; initial_magnetization=init)
    _print_report(label, rep; initial_magnetization=init)
    _save_diag_h5(outpath(out_name), label, rep;
                  switching_model=model_sym, initial_magnetization=init, noise_seed=1)
    MagnetoPhotonic.free_state!(res.state)
end

# P4 — M=0 stochastic ensemble: per-seed branch occupancy (must scatter near 0.5, latch ≈ 0).
function _read_completed_diag(path::AbstractString)
    isfile(path) || return nothing
    return try
        HDF5.h5open(path, "r") do f
            haskey(f, "validation") || return nothing
            g = f["validation"]
            required = ("branch_occupancy", "latch_decided_fraction",
                        "final_m_TM_x", "final_m_RE_x")
            all(k -> haskey(g, k), required) || return nothing
            return (branch_occupancy=Float64(read(g["branch_occupancy"])),
                    latch_decided=Float64(read(g["latch_decided_fraction"])),
                    has_trajectory=haskey(f, "trajectory"))
        end
    catch err
        @warn "existing diagnostic is unreadable; it will be recomputed" file=public_path_label(path) error_type=string(typeof(err))
        nothing
    end
end

function _save_P4_summary(seeds, occ, latchdec, paths)
    out = outpath("M0_ensemble_summary_package.h5")
    remove_existing_output(out)
    HDF5.h5open(out, "w") do f
        f["n_realizations_completed"] = Int64(length(seeds))
        f["noise_seeds"] = Int64.(seeds)
        f["source_files_joined"] = join(public_path_label.(paths), "\n")
        f["branch_occupancy"] = occ
        f["latch_decided_fraction"] = latchdec
        f["branch_occupancy_mean"] = sum(occ) / length(occ)
        f["branch_occupancy_population_std"] = sqrt(sum((occ .- sum(occ) / length(occ)) .^ 2) / length(occ))
        f["note"] = "Per-seed summaries; use PaperData/analysis/verify_M0_package_ensemble.jl for per-cell statistics."
    end
    @info "wrote P4 ensemble summary" out=public_path_label(out)
    return out
end

function phase_P4(n_seeds::Int; base_seed::Int=1001, skip_existing::Bool=true)
    n_seeds > 0 || error("n_seeds must be positive")
    occ = Float64[]
    latchdec = Float64[]
    seeds = Int[]
    paths = String[]
    for k in 0:(n_seeds - 1)
        seed = base_seed + k
        out = outpath("M0_stoch_seed$(seed)_package.h5")
        cached = skip_existing ? _read_completed_diag(out) : nothing
        if cached !== nothing
            println("P4 seed=$seed: completed diagnostic found; compute skipped" *
                    (cached.has_trajectory ? "" : " (trajectory missing; run migration helper once)"))
            push!(occ, cached.branch_occupancy)
            push!(latchdec, cached.latch_decided)
            push!(seeds, seed)
            push!(paths, out)
            continue
        end
        res, = _switching_pump_relax(switching_model=:physical_calibrated, initial_magnetization=:zero,
            stochastic_noise=true, noise_seed=seed, subcycle=PHYS_SUBCYCLE)
        rep = _switching_report(res; initial_magnetization=:zero)
        _print_report("P4 seed=$seed", rep; initial_magnetization=:zero)
        _save_diag_h5(out, "P4_seed$seed", rep;
                      switching_model=:physical_calibrated, initial_magnetization=:zero, noise_seed=seed)
        push!(occ, rep.diag.branch_occupancy)
        push!(latchdec, rep.latch_decided)
        push!(seeds, seed)
        push!(paths, out)
        MagnetoPhotonic.free_state!(res.state)
    end
    mo = sum(occ) / length(occ)
    sd = sqrt(sum((occ .- mo) .^ 2) / length(occ))
    println("\n===== P4 ENSEMBLE ($n_seeds seeds) =====")
    @printf("branch occupancy = %.4f ± %.4f     (engine 8-seed: 0.5016 ± 0.0163)\n", mo, sd)
    @printf("mean latch_decided_fraction = %.4f  (M=0 must be ≈ 0 — the branch is noise-selected, not latched)\n",
            sum(latchdec) / length(latchdec))
    _save_P4_summary(seeds, occ, latchdec, paths)
end

_scale_token(scale::Real) = replace(@sprintf("%.2f", Float64(scale)), "." => "p")

# P6 — full 3D calibrated pump+relax anchors for the hybrid fluence-response figure.
function phase_P6_fluence(scales; skip_existing::Bool=true)
    isempty(scales) && error("at least one pump_E_scale is required")
    outputs = String[]
    for scale0 in scales
        scale = Float64(scale0)
        scale > 0 || error("pump_E_scale must be positive, got $scale")
        out = outpath("fluence_s$(_scale_token(scale))_calib_package.h5")
        cached = skip_existing ? _read_completed_diag(out) : nothing
        if cached !== nothing
            println("P6 scale=$scale: completed diagnostic found; compute skipped")
            push!(outputs, out)
            continue
        end
        res, = _switching_pump_relax(switching_model=:physical_calibrated,
            initial_magnetization=:up, stochastic_noise=false, noise_seed=1,
            subcycle=PHYS_SUBCYCLE, pump_E_scale=scale)
        rep = _switching_report(res; initial_magnetization=:up)
        _print_report("P6 fluence scale=$scale", rep; initial_magnetization=:up)
        _save_diag_h5(out, "P6_fluence_s$(_scale_token(scale))", rep;
            switching_model=:physical_calibrated, initial_magnetization=:up,
            noise_seed=1, pump_E_scale=scale)
        MagnetoPhotonic.free_state!(res.state)
        push!(outputs, out)
    end
    return outputs
end

# P5 — M=0 full pump+relax, then the gold-standard 3-shot probe on the frozen M=0 state.
# The initial−switched Faraday/Kerr contrast is the M=0 multidomain suppression signature.
function phase_P5(; pump_debug_steps::Integer=0)
    res, = _switching_pump_relax(switching_model=:physical_calibrated, initial_magnetization=:zero,
        stochastic_noise=true, noise_seed=1001, subcycle=PHYS_SUBCYCLE, pump_debug_steps=pump_debug_steps)
    try
        rep = _switching_report(res; initial_magnetization=:zero)
        _print_report("P5 (M=0 pump+relax, seed 1001)", rep; initial_magnetization=:zero)

        # Write a package production HDF5 carrying the frozen M=0 magnetization so the probe can
        # reload it (the reference's run_probe_analysis_sim(h5_in) path).
        m0_prod = outpath("M0_production_seed1001_package.h5")
        pump_active, shot_active, _ = production_payloads(res)
        remove_existing_output(m0_prod)
        write_production_h5(m0_prod, res.state; pump=res.pump_data, relaxation=res.relax_data,
                            shot_1=res.relax_data, pump_active=pump_active, shot_active=shot_active,
                            metadata=production_metadata(output_h5=m0_prod))
        frozen_h5 = remove_existing_output(outpath("M0_frozen_magnetization_seed1001_package.h5"))
        save_magnetization(frozen_h5, res.state)
    finally
        state = res.state
        res = nothing
        MagnetoPhotonic.free_state!(state)
        state = nothing
        GC.gc(true)
        MagnetoPhotonic.reclaim_device_memory!(MagnetoPhotonic.CUDABackend())
        log_cuda_memory_after_cleanup("P5 pump")
    end

    # Gold-standard 3-shot probe (bare reference + equilibrium-initial + M0-switched). run_probe
    # reads MAG_SOURCE_H5 for the switched shot; a distinct GOLDSTD_OUT_H5 avoids clobbering the
    # forced probe file. NOTE: the probe itself is full production scale (not truncated by the
    # pump_debug arg) — it is the same multi-hour readout the `probe` tier runs.
    ENV["MAG_SOURCE_H5"] = get(ENV, "MAG_SOURCE_H5", m0_prod)
    ENV["GOLDSTD_OUT_H5"] = get(ENV, "GOLDSTD_OUT_H5",
                                  outpath("M0_GOLDSTD_TRA_seed1001_package.h5"))
    @info "P5: launching gold-standard probe on the M=0 frozen state" mag_source=public_path_label(ENV["MAG_SOURCE_H5"]) out=public_path_label(ENV["GOLDSTD_OUT_H5"])
    run_probe()
end

# ---------------------------------------------------------------- entry point

# Single callable entry point. Works identically from the REPL and from the script
# dispatch below, so a warm session can run every phase without restarting Julia:
#
#   julia> include(".../examples/replicate_validation.jl")   # loads everything ONCE
#   julia> run_validation_phase("P3up"; pump_debug_steps=2000)
#   julia> run_validation_phase("P1")
#   julia> run_validation_phase("P4"; n=8)
#
# `pump_debug_steps` truncates the pump on P3*/P5 (fast smoke); `n` is the seed count on P4.
function run_validation_phase(tag::AbstractString; n::Integer=2, base_seed::Integer=1001,
                              skip_existing::Bool=true, pump_debug_steps::Integer=0,
                              scales=(1.00, 1.15, 1.40, 1.55))
    println("\n==================================================")
    println("PACKAGE VALIDATION RUN — tag = '$tag'")
    println("==================================================")
    if tag == "P1"
        phase_P1(pump_debug_steps=pump_debug_steps)
    elseif tag == "P2"
        phase_P2(true)
    elseif tag == "P2off"
        phase_P2(false)
    elseif tag == "P3up"
        phase_P3(model_sym=:physical_calibrated, init=:up,
                 out_name="toggle_from_up_package.h5", label="P3up (calibrated, from +M)",
                 pump_debug_steps=pump_debug_steps)
    elseif tag == "P3down"
        phase_P3(model_sym=:physical_calibrated, init=:down,
                 out_name="toggle_from_down_package.h5", label="P3down (calibrated, from -M)",
                 pump_debug_steps=pump_debug_steps)
    elseif tag == "P3rawup"
        phase_P3(model_sym=:physical, init=:up,
                 out_name="toggle_raw_physical_from_up_package.h5", label="P3rawup (physical, from +M)",
                 pump_debug_steps=pump_debug_steps)
    elseif tag == "P3rawdown"
        phase_P3(model_sym=:physical, init=:down,
                 out_name="toggle_raw_physical_from_down_package.h5", label="P3rawdown (physical, from -M)",
                 pump_debug_steps=pump_debug_steps)
    elseif tag == "P4"
        phase_P4(n; base_seed=base_seed, skip_existing=skip_existing)
    elseif tag == "P5"
        phase_P5(pump_debug_steps=pump_debug_steps)
    elseif tag == "P6"
        phase_P6_fluence(scales; skip_existing=skip_existing)
    else
        println("""
        Unknown tag '$tag'. Valid tags:
          P1 | P2 | P2off | P3up | P3down | P3rawup | P3rawdown | P4 | P5 | P6
        REPL:    run_validation_phase("P3up"; pump_debug_steps=2000)
                 run_validation_phase("P4"; n=16, base_seed=1001, skip_existing=true)
                 run_validation_phase("P6"; scales=[1.00, 1.15, 1.40, 1.55])
        Script:  julia --project=<pkg> examples/replicate_validation.jl P3up 2000
        """)
    end
end

# Script entry: dispatch off ARGS ONLY when run directly (julia … replicate_validation.jl
# <tag> [n]). When this file is include-d in the REPL, this block is skipped, leaving
# run_validation_phase defined and ready to call.
if abspath(PROGRAM_FILE) == @__FILE__
    if TAG == "P4"
        _arg2 = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 0
        run_validation_phase(TAG; n=(_arg2 == 0 ? 2 : _arg2))
    elseif TAG == "P6"
        _scales = length(ARGS) >= 2 ? parse.(Float64, ARGS[2:end]) : [1.00, 1.15, 1.40, 1.55]
        run_validation_phase(TAG; scales=_scales)
    else
        _arg2 = length(ARGS) >= 2 ? parse(Int, ARGS[2]) : 0
        run_validation_phase(TAG; pump_debug_steps=_arg2)
    end
end
