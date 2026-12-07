# Grid refinement of the 532 nm magneto-optic readout on a short straight waveguide section
# with the 8 nm GdFeCo film (Khorsand optics, joint MO update, sub-cell film raster).
#
#   julia -t 12 --project=. examples/probe_refinement.jl [A] [B] [C]
#
#   A  production-like: 4 nm x cells at the film, 20 nm elsewhere, dy = dz = 20 nm
#   B  film refinement: 2 nm x cells at the film, otherwise A
#   C  bulk refinement: 4 nm x cells at the film, 10 nm elsewhere, dy = dz = 10 nm
#
# Each resolution runs the bare guide and uniform +M, 0 and -M films. Mode-weighted DFTs of Ey
# and Ez are taken 0.1 um before the film (reflected = total - bare) and 0.15 um and 0.8 um
# behind it. Output: PAPER_DATA_DIR/revision_2026_12/probe_refinement.csv

using MagnetoPhotonic
using Printf
const MP = MagnetoPhotonic

const LAB_DIR_PR = normpath(joinpath(@__DIR__, "..", ".."))
const OUT_PR = joinpath(get(ENV, "PAPER_DATA_DIR", joinpath(LAB_DIR_PR, "PaperData")), "revision_2026_12")
mkpath(OUT_PR)

const FILM_LO = 40.000e-6
const FILM_HI = 40.008e-6
const LAMBDA = 532e-9
const SIGMA = 24e-15
const X_SRC = FILM_LO - 0.6e-6
const X_PRE = FILM_LO - 0.1e-6
const X_POST = (FILM_HI + 0.15e-6, FILM_HI + 0.8e-6)
const RESOLUTIONS = Dict("A" => (dxf=4e-9, dmax=20e-9, dyz=20e-9, pml=(8, 6, 6)),
                         "B" => (dxf=2e-9, dmax=20e-9, dyz=20e-9, pml=(8, 6, 6)),
                         "C" => (dxf=4e-9, dmax=10e-9, dyz=10e-9, pml=(16, 12, 12)))

function section_grid(r; Lx=2.4e-6, ly=(-0.5e-6, 0.5e-6), lz=(-0.3e-6, 0.7e-6))
    xc = 0.5 * (FILM_LO + FILM_HI)
    ax = MP.graded_axis(Lx, r.dxf, 40e-9, xc, r.dmax, 1.15)
    return Grid3D(ax, MP.uniform_axis(ly[1], ly[2], r.dyz), MP.uniform_axis(lz[1], lz[2], r.dyz))
end

function cos_profile(grid; yc=0.0, zc=0.2e-6)
    Ny, Nz = length(grid.y.centers), length(grid.z.centers)
    w = zeros(Ny, Nz)
    for k in 1:Nz, j in 1:Ny
        dy = abs(grid.y.centers[j] - yc); dz = abs(grid.z.centers[k] - zc)
        w[j, k] = (dy <= 0.2e-6 ? cos(pi * dy / 0.5e-6) : cos(pi / 2.5) * exp(-(dy - 0.2e-6) / 100e-9)) *
                  (dz <= 0.2e-6 ? cos(pi * dz / 0.5e-6) : cos(pi / 2.5) * exp(-(dz - 0.2e-6) / 100e-9))
    end
    return w
end

function run_section(r; M::Int, bare::Bool=false)
    grid = section_grid(r)
    p = FDTDParams(LAMBDA)
    model = MagnetoOpticModel(; GDFECO_OPTICS_KHORSAND2012...)
    geo = not_gate_reference_geometry(grid, p; film_x_subpixel=true, film_disabled=bare)
    prof = cos_profile(grid)
    omega = 2pi * p.c0 / LAMBDA
    pulse = CarrierGaussianPulse(amplitude=1.0, t0=4SIGMA, sigma=SIGMA, omega=omega)
    src = ModeSource(prof; pulse=pulse, neff=sqrt(p.epsr_si3n4) * 0.75, axis=:x, position=X_SRC, component=:Ez)
    st = FDTDState(grid, geo; params=p, model=model, enable_magneto_optic=!bare, source=src,
                   n_pml=r.pml, compute_precision=:f64, T=Float64, mo_scheme=:joint,
                   dt=cfl_dt(grid, p; courant=0.95))
    configure_probe_mode!(st; lambda0=LAMBDA)
    if st.mag !== nothing
        mtm, mre = 0.990 * M, -0.968 * M
        st.mag.m_TM_x .= mtm; st.mag.m_RE_x .= mre
        st.mag.m_TM_y .= 0; st.mag.m_TM_z .= 0; st.mag.m_RE_y .= 0; st.mag.m_RE_z .= 0
    end
    planes = [argmin(abs.(grid.x.edges .- x)) for x in (X_PRE, X_POST...)]
    T_end = 8SIGMA + 3 * (X_POST[end] - X_SRC) * 2.1 / p.c0
    nsteps = ceil(Int, T_end / st.dt)
    acc = zeros(ComplexF64, length(planes), 2)
    Ny, Nz = size(prof)
    t0 = time()
    for n in 1:nsteps
        step!(st)
        ph = cis(omega * st.t) * st.dt
        for (q, ix) in enumerate(planes)
            sy = 0.0; sz = 0.0
            @inbounds for k in 1:Nz, j in 1:Ny
                sy += prof[j, k] * st.fields.Ey[ix, j, k]
                sz += prof[j, k] * st.fields.Ez[ix, j, k]
            end
            acc[q, 1] += sy * ph; acc[q, 2] += sz * ph
        end
        n % 4000 == 0 && @assert all(isfinite, acc) "non-finite field at step $n"
    end
    ncell = length(grid.x.centers) * Ny * Nz
    @info @sprintf("section run M=%+d bare=%s: %d cells, %d steps, %.0f s", M, bare, ncell, nsteps, time() - t0)
    return (acc=acc, steps=nsteps, cells=ncell, dt=st.dt)
end

function resolution_rows(name)
    r = RESOLUTIONS[name]
    bare = run_section(r; M=0, bare=true)
    res = Dict(M => run_section(r; M=M) for M in (1, 0, -1))
    rows = String[]
    ref_pre = bare.acc[1, :]
    for M in (1, 0, -1)
        a = res[M].acc
        refl = a[1, :] .- ref_pre
        R = (abs2(refl[1]) + abs2(refl[2])) / abs2(ref_pre[2])
        k = probe_jones_angles_deg(refl[1], refl[2])
        for (q, xp) in enumerate(X_POST)
            Tq = (abs2(a[q + 1, 1]) + abs2(a[q + 1, 2])) / abs2(bare.acc[q + 1, 2])
            f = probe_jones_angles_deg(a[q + 1, 1], a[q + 1, 2])
            push!(rows, @sprintf("%s,%.1f,%.1f,%.1f,%d,%d,%+d,%.3f,%.7f,%.7f,%.6f,%.6f,%.6f,%.6f",
                                 name, r.dxf * 1e9, r.dmax * 1e9, r.dyz * 1e9, res[M].cells, res[M].steps, M,
                                 (xp - FILM_HI) * 1e6, Tq, R, f.rotation_deg, f.ellipticity_deg,
                                 k.rotation_deg, k.ellipticity_deg))
            @info rows[end]
        end
    end
    return rows
end

function main(names)
    out = joinpath(OUT_PR, "probe_refinement.csv")
    header = "res,dx_film_nm,dx_max_nm,dyz_nm,cells,steps,M,plane_behind_film_um,T_mode,R_mode,faraday_rot_deg,faraday_ell_deg,kerr_rot_deg,kerr_ell_deg"
    existing = isfile(out) ? readlines(out)[2:end] : String[]
    rows = filter(l -> !(split(l, ",")[1] in names), existing)
    for n in names
        append!(rows, resolution_rows(n))
        open(out, "w") do io
            println(io, header)
            foreach(l -> println(io, l), rows)
        end
    end
    @info "probe refinement written" out
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(isempty(ARGS) ? ["A", "B", "C"] : String.(ARGS))
end
