# Thin-film benchmark: an 8 nm GdFeCo slab between Si3N4 half-spaces at normal incidence,
# FDTD against the transfer-matrix (TMM) solution.
#
#   julia -t 12 --project=. examples/slab_benchmark.jl [benchmark] [absorption]
#
# `benchmark` (the default) writes slab_benchmark.csv; `absorption` writes
# slab_absorption_check.csv (pole dissipation and positive E.J heating against TMM at 800 nm).
#
# For a laterally uniform film and normal incidence the 3-D Yee update has no y or z
# derivatives, so it reduces exactly to the 1-D update along x used here. The film update
# repeats the package kernels line by line: the diagonal pole patch (`ade_patch_kernel!`), then
# the Crank-Nicolson magneto-optic patch (`mo_gyration_kernel!`), with the same pole fits
# (`create_pole`, `build_probe_poles`, `build_probe_mo_poles`, `build_pump_poles`).
#
# Two film representations:
#   :device  the device mesher's rule: a node is film if x_film_start <= x <= x_film_end,
#            with fill 1 and background eps = 1 (8 nm on a 4 nm mesh gives 3 nodes, 12 nm);
#   :exact   sub-cell fill f = overlap of the node's dual cell with the film, background
#            (1 - f) eps_SiN + f.
# Output: PAPER_DATA_DIR/slab_benchmark/slab_benchmark.csv

using MagnetoPhotonic
using Printf

const MP = MagnetoPhotonic
const LAB_DIR = normpath(joinpath(@__DIR__, "..", ".."))
const PAPER_DATA_DIR = get(ENV, "PAPER_DATA_DIR", joinpath(LAB_DIR, "PaperData"))
const OUT = joinpath(PAPER_DATA_DIR, "slab_benchmark")
mkpath(OUT)

const D_FILM = 8e-9
const DXS = (4e-9, 2e-9, 1e-9, 0.5e-9)
const COURANT = 0.84          # c dt / dx; the device mesh has 0.84 on its 4 nm cells

# ---------------------------------------------------------------- optics sets
# v0.2.0 production pump poles (examples/replicate_production.jl, reference_pump_poles)
v020_pump_poles(dt, eps0) = [create_pole(0.0, 1e14, (1e16)^2, dt, eps0),
                             create_pole(1.5e15, 2e14, 2.5 * (1.5e15)^2, dt, eps0),
                             create_pole(3.0e15, 5e14, 1.2 * (3.0e15)^2, dt, eps0)]

# Khorsand et al., PRL 108, 127205 (2012), Table I, Gd26Fe65Co9 (20 nm): n(800) = 2.66 + 3.604i;
# n(532) interpolated linearly between 500 and 600 nm: 1.792 + 2.650i; dn(532) = 0.0291 + 0.0494i,
# so the Voigt magnitude dn/n = 0.0179 (the code's form eps_yz = -i q eps with q = 0.0179).
const KHORSAND = (n_pump=2.66, k_pump=3.604, n_probe=1.792, k_probe=2.650,
                  Q_voigt_TM=0.020 * 0.017899 / 0.013991, Q_voigt_RE=0.006 * 0.017899 / 0.013991)

# ---------------------------------------------------------------- TMM
function tmm3(n1, n2, n3, d, lambda)
    beta = 2pi / lambda * n2 * d
    r12 = (n1 - n2) / (n1 + n2); r23 = (n2 - n3) / (n2 + n3)
    t12 = 2n1 / (n1 + n2); t23 = 2n2 / (n2 + n3)
    e = exp(2im * beta)
    r = (r12 + r23 * e) / (1 + r12 * r23 * e)
    t = t12 * t23 * exp(im * beta) / (1 + r12 * r23 * e)
    return r, t
end

"""TMM Jones response for Ez input on a polar MO film with eps_yz = -i q eps (code convention)."""
function tmm_mo(nb, eps_film, q, d, lambda)
    # eigenvectors (1, +i) and (1, -i) in (y, z) with eigenvalues eps (1 + q) and eps (1 - q)
    rp, tp = tmm3(nb, sqrt(eps_film * (1 + q)), nb, d, lambda)
    rm, tm = tmm3(nb, sqrt(eps_film * (1 - q)), nb, d, lambda)
    # Ez input (0, 1) = (v+ - v-) / (2i) with v+- = (1, +-i)
    tr = ((tp - tm) / 2im, (tp + tm) / 2)
    rf = ((rp - rm) / 2im, (rp + rm) / 2)
    return tr, rf      # (Ey, Ez) amplitudes
end

# ---------------------------------------------------------------- 1-D FDTD
mutable struct Film1D
    nodes::Vector{Int}
    fill::Vector{Float64}
    inv_eps::Vector{Float64}     # 1/(eps0 eps_bg) at each film node
end

function film_nodes(x, xfs, xfe, dx, eps_si, rep::Symbol)
    nodes = Int[]; fills = Float64[]; ebg = Float64[]
    for (i, xi) in enumerate(x)
        if rep === :device
            if xfs - 1e-6 * dx <= xi <= xfe + 1e-6 * dx
                push!(nodes, i); push!(fills, 1.0); push!(ebg, 1.0)
            end
        else
            lo = max(xi - dx / 2, xfs); hi = min(xi + dx / 2, xfe)
            f = max(hi - lo, 0.0) / dx
            if f > 1e-12
                push!(nodes, i); push!(fills, f); push!(ebg, (1 - f) * eps_si + f * 1.0)
            end
        end
    end
    return nodes, fills, ebg
end

"""
Run one 1-D simulation. Returns DFT phasors (e^{-i w t} convention) of Ey and Ez at the
reflection and transmission planes.
"""
function run_1d(; lambda0, dx, diag_poles_fn, mo_poles_fn=nothing, q=0.0, rep=:device, film=true,
                source_sigma=24e-15, eps_si, mo_scheme=:v020)
    p = FDTDParams()
    c0, eps0, mu0 = p.c0, p.eps0, p.mu0
    dt = COURANT * dx / c0
    nb = sqrt(eps_si)
    L_side = 1.2e-6
    npml = round(Int, 600e-9 / dx)
    xfs = 0.0
    xfe = D_FILM
    x0 = -L_side - npml * dx
    N = round(Int, (2L_side + D_FILM + 2npml * dx) / dx) + 1
    x = [x0 + (i - 1) * dx for i in 1:N]
    # snap the film faces onto nodes, as the device mesher does
    shift = xfs - x[argmin(abs.(x .- xfs))]
    x .+= shift
    i_src = argmin(abs.(x .- (-0.9e-6)))
    i_R = argmin(abs.(x .- (-0.45e-6)))
    i_T = argmin(abs.(x .- (D_FILM + 0.45e-6)))

    ebg = fill(eps_si, N)
    nodes, fills, ebg_film = film ? film_nodes(x, xfs, xfe, dx, eps_si, rep) : (Int[], Float64[], Float64[])
    for (k, i) in enumerate(nodes); ebg[i] = ebg_film[k]; end
    inv_e = 1.0 ./ (eps0 .* ebg)

    # graded PML on both ends (matched electric and magnetic conductivity)
    eta = sqrt(mu0 / (eps0 * eps_si))
    m = 3
    sig_max = -(m + 1) * log(1e-9) / (2 * eta * npml * dx)
    sigE = zeros(N); sigH = zeros(N - 1)
    for i in 1:N
        d = max(npml + 1 - i, i - (N - npml), 0)
        sigE[i] = sig_max * (d / npml)^m
    end
    for i in 1:N-1
        d = max(npml + 0.5 - i, i + 0.5 - (N - npml), 0.0)
        sigH[i] = sig_max * (d / npml)^m * mu0 / (eps0 * eps_si)
    end
    ce = @. (1 - sigE * dt / (2eps0 * eps_si)) / (1 + sigE * dt / (2eps0 * eps_si))
    cb = @. (dt / (eps0 * eps_si)) / (1 + sigE * dt / (2eps0 * eps_si))
    ch = @. (1 - sigH * dt / (2mu0)) / (1 + sigH * dt / (2mu0))
    chb = @. (dt / mu0) / (1 + sigH * dt / (2mu0))
    in_pml = sigE .> 0

    Ey = zeros(N); Ez = zeros(N); Dy = zeros(N); Dz = zeros(N)
    Hy = zeros(N - 1); Hz = zeros(N - 1)

    dpoles = film ? diag_poles_fn(dt, eps0) : DLPole{Float64}[]
    np = length(dpoles)
    nf = length(nodes)
    Py = zeros(nf, np); Jy = zeros(nf, np); Pz = zeros(nf, np); Jz = zeros(nf, np)
    Eoy = zeros(nf); Eoz = zeros(nf)
    mpoles = (film && mo_poles_fn !== nothing && q != 0.0) ? mo_poles_fn(dt, eps0) : DLPole{Float64}[]
    nm = length(mpoles)
    MPy = zeros(nf, nm); MJy = zeros(nf, nm); MPz = zeros(nf, nm); MJz = zeros(nf, nm)
    MEoy = zeros(nf); MEoz = zeros(nf)
    inv_alpha = 2.0 / dt

    omega = 2pi * c0 / lambda0
    t0 = 4 * source_sigma
    T_end = t0 + 8 * source_sigma + 4 * (2L_side * nb / c0)
    nsteps = ceil(Int, T_end / dt)
    acc = zeros(ComplexF64, 4)   # Ey_R, Ez_R, Ey_T, Ez_T
    # Energy per unit area: pole dissipation (the :dissipation heating), the positive part of
    # E.J (the v0.2.0 :ade_work heating) and the Poynting flux through the transmission plane.
    kappa = [pole_dissipation_kappa(pl, dt) for pl in dpoles]
    w_diss = 0.0; w_pos = 0.0; w_flux_T = 0.0

    @inbounds for n in 1:nsteps
        # H update (t = (n - 1/2) dt)
        for i in 1:N-1
            Hy[i] = ch[i] * Hy[i] + chb[i] * (Ez[i+1] - Ez[i]) / dx
            Hz[i] = ch[i] * Hz[i] - chb[i] * (Ey[i+1] - Ey[i]) / dx
        end
        # E update
        for i in 2:N-1
            if in_pml[i]
                Ey[i] = ce[i] * Ey[i] - cb[i] * (Hz[i] - Hz[i-1]) / dx
                Ez[i] = ce[i] * Ez[i] + cb[i] * (Hy[i] - Hy[i-1]) / dx
            else
                Dy[i] -= dt * (Hz[i] - Hz[i-1]) / dx
                Dz[i] += dt * (Hy[i] - Hy[i-1]) / dx
                Ey[i] = Dy[i] * inv_e[i]
                Ez[i] = Dz[i] * inv_e[i]
            end
        end
        # diagonal ADE patch (ade_patch_kernel!), Ey list then Ez list
        for (Earr, P, J, Eo) in ((Ey, Py, Jy, Eoy), (Ez, Pz, Jz, Eoz))
            for k in 1:nf
                i = nodes[k]; f = fills[k]; ie = inv_e[i]
                Eprev = Eo[k]
                sum_psi = 0.0; sum_beta = 0.0
                for pp in 1:np
                    pl = dpoles[pp]; beta = pl.C3 * f
                    sum_psi += muladd(pl.C1, P[k, pp], muladd(pl.C2, J[k, pp], beta * Eprev))
                    sum_beta += beta
                end
                Efinal = (Earr[i] - sum_psi * ie) / (1 + sum_beta * ie)
                Earr[i] = Efinal
                Eo[k] = Efinal
                for pp in 1:np
                    pl = dpoles[pp]; beta = pl.C3 * f
                    Pold = P[k, pp]; Jold = J[k, pp]
                    Pnew = muladd(pl.C1, Pold, muladd(pl.C2, Jold, beta * Eprev)) + beta * Efinal
                    P[k, pp] = Pnew
                    J[k, pp] = (Pnew - Pold) * inv_alpha - Jold
                end
            end
        end
        # MO patch. :joint solves the diagonal and gyrotropic poles together (trapezoidal in
        # both), so the diagonal polarization is driven by the final field. :v020 repeats
        # mo_gyration_kernel!, whose diagonal state keeps the pre-MO field.
        if nm > 0 && mo_scheme === :joint
            for k in 1:nf
                i = nodes[k]; f = fills[k]; ie = inv_e[i]
                Bd = 0.0
                for pp in 1:np; Bd += dpoles[pp].C3 * f; end
                a = 1 + ie * Bd
                BM = 0.0; spy = 0.0; spz = 0.0
                Eyo = MEoy[k]; Ezo = MEoz[k]
                for pp in 1:nm
                    pl = mpoles[pp]; beta = pl.C3 * f * q
                    BM += beta
                    spy += muladd(pl.C1, MPy[k, pp], muladd(pl.C2, MJy[k, pp], beta * Ezo))
                    spz += muladd(pl.C1, MPz[k, pp], muladd(pl.C2, MJz[k, pp], beta * Eyo))
                end
                b = ie * BM
                Eyd = Ey[i]; Ezd = Ez[i]
                Ry = a * Eyd - ie * spy
                Rz = a * Ezd + ie * spz
                det = a * a + b * b
                Eyf = (a * Ry - b * Rz) / det
                Ezf = (a * Rz + b * Ry) / det
                for pp in 1:np
                    beta = dpoles[pp].C3 * f
                    dPy = beta * (Eyf - Eyd); dPz = beta * (Ezf - Ezd)
                    Py[k, pp] += dPy; Jy[k, pp] += dPy * inv_alpha
                    Pz[k, pp] += dPz; Jz[k, pp] += dPz * inv_alpha
                end
                Eoy[k] = Eyf; Eoz[k] = Ezf
                for pp in 1:nm
                    pl = mpoles[pp]; beta = pl.C3 * f * q
                    Po = MPy[k, pp]; Jo = MJy[k, pp]
                    Pn = muladd(pl.C1, Po, muladd(pl.C2, Jo, beta * Ezo)) + beta * Ezf
                    MPy[k, pp] = Pn; MJy[k, pp] = (Pn - Po) * inv_alpha - Jo
                    Po = MPz[k, pp]; Jo = MJz[k, pp]
                    Pn = muladd(pl.C1, Po, muladd(pl.C2, Jo, beta * Eyo)) + beta * Eyf
                    MPz[k, pp] = Pn; MJz[k, pp] = (Pn - Po) * inv_alpha - Jo
                end
                Ey[i] = Eyf; Ez[i] = Ezf; MEoy[k] = Eyf; MEoz[k] = Ezf
            end
        elseif nm > 0
            for k in 1:nf
                i = nodes[k]; f = fills[k]
                Eyd = Ey[i]; Ezd = Ez[i]; Eyo = MEoy[k]; Ezo = MEoz[k]
                spy = 0.0; spz = 0.0; sC3 = 0.0
                for pp in 1:nm
                    pl = mpoles[pp]; beta = pl.C3 * f * q
                    spy += muladd(pl.C1, MPy[k, pp], muladd(pl.C2, MJy[k, pp], beta * Ezo))
                    spz += muladd(pl.C1, MPz[k, pp], muladd(pl.C2, MJz[k, pp], beta * Eyo))
                    sC3 += pl.C3
                end
                icy = inv_e[i]; icz = inv_e[i]
                Bmo = f * q * sC3
                ay = 0.5 * icy * Bmo; az = 0.5 * icz * Bmo
                RHSy = Eyd - icy * spy - ay * Ezd
                RHSz = Ezd + icz * spz + az * Eyd
                Ezf = (RHSz + az * RHSy) / (1 + ay * az)
                Eyf = RHSy - ay * Ezf
                Ey[i] = Eyf; Ez[i] = Ezf; MEoy[k] = Eyf; MEoz[k] = Ezf
                Eym = 0.5 * (Eyd + Eyf); Ezm = 0.5 * (Ezd + Ezf)
                for pp in 1:nm
                    pl = mpoles[pp]; beta = pl.C3 * f * q
                    Po = MPy[k, pp]; Jo = MJy[k, pp]
                    Pn = muladd(pl.C1, Po, muladd(pl.C2, Jo, beta * Ezo)) + beta * Ezm
                    MPy[k, pp] = Pn; MJy[k, pp] = (Pn - Po) * inv_alpha - Jo
                    Po = MPz[k, pp]; Jo = MJz[k, pp]
                    Pn = muladd(pl.C1, Po, muladd(pl.C2, Jo, beta * Eyo)) + beta * Eym
                    MPz[k, pp] = Pn; MJz[k, pp] = (Pn - Po) * inv_alpha - Jo
                end
            end
        end
        # soft Ez source (the device probe launches the Ez mode)
        t = n * dt
        Ez[i_src] += sin(omega * t) * exp(-0.5 * ((t - t0) / source_sigma)^2)
        # DFT, physics convention: phasor of e^{-i w t}
        ph = cis(omega * t) * dt
        acc[1] += Ey[i_R] * ph; acc[2] += Ez[i_R] * ph
        acc[3] += Ey[i_T] * ph; acc[4] += Ez[i_T] * ph
        for k in 1:nf
            f = fills[k]; i = nodes[k]
            jy = 0.0; jz = 0.0
            for pp in 1:np
                w_diss += kappa[pp] * (Jy[k, pp]^2 + Jz[k, pp]^2) / f * dx * dt
                jy += Jy[k, pp]; jz += Jz[k, pp]
            end
            w_pos += max(Ey[i] * jy + Ez[i] * jz, 0.0) * dx * dt
        end
        # S_x = Ey Hz - Ez Hy, with H averaged onto the node
        hz = 0.5 * (Hz[i_T] + Hz[i_T - 1]); hy = 0.5 * (Hy[i_T] + Hy[i_T - 1])
        w_flux_T += (Ey[i_T] * hz - Ez[i_T] * hy) * dt
    end
    return (Ey_R=acc[1], Ez_R=acc[2], Ey_T=acc[3], Ez_T=acc[4], x_R=x[i_R], x_T=x[i_T],
            nfilm=nf, dt=dt, nb=nb, w_diss=w_diss, w_pos=w_pos, w_flux_T=w_flux_T)
end

"""
Absorbed fraction of an 8 nm slab at 800 nm from three energy integrals: pole dissipation
(:dissipation), the positive part of E.J (:ade_work) and 1 - R - T from the DFT, against TMM.
The pulse is the device pump (field sigma 40 fs, about 1 % bandwidth), so the energy ratios
equal the single-frequency absorptance to within the bandwidth average.
"""
function absorption_check()
    path = joinpath(OUT, "slab_absorption_check.csv")
    p = FDTDParams(800e-9)
    eps0 = FDTDParams().eps0
    gd_v020 = gdfeco_parameters()
    gd_new = gdfeco_parameters(; KHORSAND...)
    cases = [
        ("v0.2.0 production poles", (dt, e0) -> v020_pump_poles(dt, e0), :device),
        ("v0.2.0 production poles", (dt, e0) -> v020_pump_poles(dt, e0), :exact),
        ("stated v0.2.0 eps", (dt, e0) -> MP.build_pump_poles(dt, e0, gd_v020), :exact),
        ("Khorsand 2012", (dt, e0) -> MP.build_pump_poles(dt, e0, gd_new), :device),
        ("Khorsand 2012", (dt, e0) -> MP.build_pump_poles(dt, e0, gd_new), :exact),
    ]
    nb = sqrt(p.epsr_si3n4)
    rows = String["case,rep,dx_nm,A_tmm,A_1mRT,A_dissipation,A_positive_EJ"]
    for dx in (4e-9, 1e-9), (name, fn, rep) in cases
        common = (lambda0=800e-9, dx=dx, diag_poles_fn=fn, rep=rep, source_sigma=40e-15,
                  eps_si=p.epsr_si3n4)
        ref = run_1d(; common..., film=false)
        r = run_1d(; common..., film=true)
        T = abs2(r.Ez_T / ref.Ez_T) + abs2(r.Ey_T / ref.Ez_T)
        R = abs2((r.Ez_R - ref.Ez_R) / ref.Ez_T) + abs2((r.Ey_R - ref.Ey_R) / ref.Ez_T)
        # eps that this discrete pole set realises at 800 nm, for the TMM column
        dts = COURANT * dx / FDTDParams().c0
        chi = sum(chi_tustin(pl, 2pi * FDTDParams().c0 / 800e-9, dts, eps0) for pl in fn(dts, eps0))
        rt, tt = tmm3(nb, sqrt(1 + chi), nb, D_FILM, 800e-9)
        A_tmm = 1 - abs2(rt) - abs2(tt)
        push!(rows, @sprintf("%s,%s,%.1f,%.5f,%.5f,%.5f,%.5f", name, rep, dx * 1e9, A_tmm, 1 - R - T,
                             r.w_diss / ref.w_flux_T, r.w_pos / ref.w_flux_T))
        @info rows[end]
    end
    open(io -> foreach(l -> println(io, l), rows), path, "w")
    @info "absorption check written" path
end

angles(Ey, Ez) = probe_jones_angles_deg(Ey, Ez)

"""Susceptibility of one trapezoidal pole at angular frequency omega (e^{-i w t} convention)."""
function chi_tustin(pl, omega, dt, eps0)
    z = cis(-omega * dt)
    a = dt / 2
    return pl.C3 * (1 + z) / (eps0 * ((z - pl.C1) - pl.C2 * (z - 1) / (a * (z + 1))))
end

function main()
    rows = String[]
    header = "case,lambda_nm,rep,dx_nm,M,T,R,A,rot_T_deg,ell_T_deg,rot_R_deg,ell_R_deg,abs_t,arg_t_deg,abs_r,arg_r_deg,source"
    push!(rows, header)
    p_pump = FDTDParams(800e-9); p_probe = FDTDParams(532e-9)
    gd_v020 = gdfeco_parameters()
    gd_new = gdfeco_parameters(; KHORSAND...)
    eps0 = FDTDParams().eps0
    # (case, lambda, eps_si, diag pole builder, MO pole builder, q at +M, continuum eps, continuum q)
    qsat_v020 = 0.020 * 0.990 - 0.006 * 0.968
    qsat_new = KHORSAND.Q_voigt_TM * 0.990 - KHORSAND.Q_voigt_RE * 0.968
    cases = [
        ("pump v0.2.0 production poles", 800e-9, p_pump.epsr_si3n4, (dt, e0) -> v020_pump_poles(dt, e0), nothing, 0.0, nothing, 0.0),
        ("pump stated v0.2.0 eps", 800e-9, p_pump.epsr_si3n4, (dt, e0) -> MP.build_pump_poles(dt, e0, gd_v020), nothing, 0.0,
         complex(gd_v020.eps_real_pump, gd_v020.eps_imag_pump), 0.0),
        ("pump Khorsand 2012", 800e-9, p_pump.epsr_si3n4, (dt, e0) -> MP.build_pump_poles(dt, e0, gd_new), nothing, 0.0,
         complex(gd_new.eps_real_pump, gd_new.eps_imag_pump), 0.0),
        ("probe v0.2.0", 532e-9, p_probe.epsr_si3n4, (dt, e0) -> MP.build_probe_poles(dt, e0, gd_v020),
         (dt, e0) -> MP.build_probe_mo_poles(dt, e0, gd_v020), qsat_v020,
         complex(gd_v020.eps_real_probe, gd_v020.eps_imag_probe), qsat_v020),
        ("probe Khorsand 2012", 532e-9, p_probe.epsr_si3n4, (dt, e0) -> MP.build_probe_poles(dt, e0, gd_new),
         (dt, e0) -> MP.build_probe_mo_poles(dt, e0, gd_new), qsat_new,
         complex(gd_new.eps_real_probe, gd_new.eps_imag_probe), qsat_new),
    ]
    jobs = Tuple[]
    for (ci, c) in enumerate(cases), rep in (:device, :exact), dx in DXS
        Ms = c[6] == 0.0 ? (0,) : (1, 0, -1)
        schemes = c[6] == 0.0 ? (:v020,) : (:v020, :joint)
        for M in Ms, sc in schemes
            push!(jobs, (ci, rep, dx, M, sc))
        end
    end
    results = Vector{Any}(undef, length(jobs))
    refs = Dict{Tuple{Int,Float64},Any}()
    lk = ReentrantLock()
    # reference runs without film, one per case and dx
    refjobs = unique([(j[1], j[3]) for j in jobs])
    refres = Vector{Any}(undef, length(refjobs))
    Threads.@threads :dynamic for k in eachindex(refjobs)
        ci, dx = refjobs[k]
        c = cases[ci]
        refres[k] = run_1d(; lambda0=c[2], dx=dx, diag_poles_fn=c[4], film=false, eps_si=c[3])
    end
    for (k, rj) in enumerate(refjobs); refs[rj] = refres[k]; end
    Threads.@threads :dynamic for k in eachindex(jobs)
        ci, rep, dx, M, sc = jobs[k]
        c = cases[ci]
        results[k] = run_1d(; lambda0=c[2], dx=dx, diag_poles_fn=c[4], mo_poles_fn=c[5], q=M * c[6],
                            rep=rep, film=true, eps_si=c[3], mo_scheme=sc)
    end
    for (k, (ci, rep, dx, M, sc)) in enumerate(jobs)
        c = cases[ci]; r = results[k]; ref = refs[(ci, dx)]
        Einc_T = ref.Ez_T; Einc_R = ref.Ez_R
        tEy = r.Ey_T / Einc_T; tEz = r.Ez_T / Einc_T
        rEy = (r.Ey_R - ref.Ey_R) / Einc_R; rEz = (r.Ez_R - ref.Ez_R) / Einc_R
        T = abs2(tEy) + abs2(tEz); R = abs2(rEy) + abs2(rEz)
        aT = angles(tEy, tEz); aR = angles(rEy, rEz)
        push!(rows, @sprintf("%s,%.0f,%s,%.2f,%d,%.6f,%.6f,%.6f,%.5f,%.5f,%.5f,%.5f,%.6f,%.4f,%.6f,%.4f,fdtd %s",
                             c[1], c[2] * 1e9, rep, dx * 1e9, M, T, R, 1 - T - R, aT.rotation_deg, aT.ellipticity_deg,
                             aR.rotation_deg, aR.ellipticity_deg, abs(tEz), rad2deg(angle(tEz)), abs(rEz), rad2deg(angle(rEz)), sc))
    end
    # TMM rows for the continuum eps (true 8 nm and the device's 12 nm on the 4 nm mesh)
    for c in cases
        c[7] === nothing && continue
        nb = sqrt(c[3])
        for (lab, d) in (("tmm 8 nm", 8e-9), ("tmm 12 nm", 12e-9)), M in (c[8] == 0.0 ? (0,) : (1, 0, -1))
            tr, rf = tmm_mo(nb, c[7], M * c[8], d, c[2])
            # reflection phasor referred to the film front face; transmission to the back face
            T = abs2(tr[1]) + abs2(tr[2]); R = abs2(rf[1]) + abs2(rf[2])
            aT = angles(tr...); aR = angles(rf...)
            push!(rows, @sprintf("%s,%.0f,%s,%.2f,%d,%.6f,%.6f,%.6f,%.5f,%.5f,%.5f,%.5f,%.6f,%.4f,%.6f,%.4f,tmm",
                                 c[1], c[2] * 1e9, lab, 0.0, M, T, R, 1 - T - R, aT.rotation_deg, aT.ellipticity_deg,
                                 aR.rotation_deg, aR.ellipticity_deg, abs(tr[2]), rad2deg(angle(tr[2])),
                                 abs(rf[2]), rad2deg(angle(rf[2]))))
        end
    end
    path = joinpath(OUT, "slab_benchmark.csv")
    open(path, "w") do io
        foreach(l -> println(io, l), rows)
    end
    @info "slab benchmark written" path
end

if isempty(ARGS) || "benchmark" in ARGS
    main()
end
if "absorption" in ARGS
    absorption_check()
end
