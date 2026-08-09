# Dimension-agnostic convergence driver for the general EM layer. It runs the
# same pulsed source/probe experiment at decreasing cell size and compares
# successive probe traces after resampling onto a common time axis.

function _resample(t::Vector{Float64}, y::Vector{Float64}, tq::Vector{Float64})
    out = similar(tq)
    nt = length(t)
    @inbounds for (i, q) in enumerate(tq)
        if q <= t[1]
            out[i] = y[1]
        elseif q >= t[nt]
            out[i] = y[nt]
        else
            lo, hi = 1, nt
            while hi - lo > 1
                mid = (lo + hi) >> 1
                t[mid] <= q ? (lo = mid) : (hi = mid)
            end
            w = (q - t[lo]) / (t[hi] - t[lo])
            out[i] = (1.0 - w) * y[lo] + w * y[hi]
        end
    end
    return out
end

function _conv_cell(L::Float64, dimension::Integer)
    dimension == 1 && return (L,)
    dimension == 2 && return (L, L)
    dimension == 3 && return (L, L, L)
    throw(ArgumentError("dimension must be 1, 2, or 3"))
end

function _conv_source_probe(L::Float64, dimension::Integer, mode::Symbol, pulse)
    if dimension == 1
        return PointSource(pulse, :Ez, 0.30L), (:Ez, 0.70L)
    elseif dimension == 2
        comp = mode === :TE ? :Hz : :Ez
        return PlaneSource(pulse, comp; axis=:x, position=0.30L), (comp, (0.70L, 0.50L))
    else
        return PlaneSource(pulse, :Ez; axis=:x, position=0.30L), (:Ez, (0.70L, 0.50L, 0.50L))
    end
end

function _conv_geometry(L::Float64, dimension::Integer, p::FDTDParams, dt::Float64, dispersive::Bool)
    scene = Scene()
    dispersive || return scene
    # UNIFORM transparent Lorentz dielectric filling the whole domain, for a clean ADE grid-
    # convergence test. Resonance ω0 = 4.5e15 rad/s (≈716 THz, above the 800 nm / 375 THz pulse),
    # low damping, ε(375 THz) ≈ 2.25 + 1e-3 i (n ≈ 1.5). A UNIFORM medium (rather than a thin
    # slab) removes the interface Fabry–Perot resonance whose fringes shift with resolution and
    # spoil monotone convergence; a moderate index (n ≈ 1.5, in-medium λ ≈ 533 nm) stays well
    # resolved even on the coarse grids. The pulse thus accumulates a clean, resolvable dispersive
    # phase over its propagation, so the transmitted trace converges at the Yee/ADE second order.
    omega0, gamma, delta_eps = 4.5e15, 2.0e13, 0.91
    poles = [create_pole(omega0, gamma, delta_eps * omega0^2, Float64(dt), Float64(p.eps0))]
    mat = Material("dispersive medium"; epsr=1.0, poles=poles)
    # Box spanning well beyond [0, L] in every axis so every grid cell (incl. boundary) is filled.
    add_shape!(scene, Box(-L, 2L, -L, 2L, -L, 2L), mat)
    return scene
end

function convergence_study(; dimension::Integer=2, mode::Symbol=:TM, dispersive::Bool=false,
                           pml::Bool=false, dxs=(50e-9, 35e-9, 22e-9), L::Real=1.0e-6,
                           lambda0::Real=800e-9, tau::Real=18e-15, T_max::Real=90e-15,
                           courant::Real=0.4, n_pml::Integer=6, nsample::Integer=400)
    p = FDTDParams(lambda0)
    Lf = Float64(L)
    traces = NamedTuple[]
    energies = Float64[]
    for dx in dxs
        cell = _conv_cell(Lf, dimension)
        grid = _grid_from_cell(cell, dimension, dx)
        dt = cfl_dt(grid, p; courant=courant)
        pulse = GaussianPulse(; amplitude=1.0, tau=Float64(tau), t0=4.0 * Float64(tau),
                              omega=2pi * p.c0 / Float64(lambda0))
        src, probe = _conv_source_probe(Lf, dimension, mode, pulse)
        scene = _conv_geometry(Lf, dimension, p, dt, dispersive)
        boundary = pml ? PML(n_pml) : PEC()
        sim = Simulation(; cell=cell, dx=dx, geometry=scene, sources=[src], boundary=boundary,
                         dimension=dimension, mode=mode, courant=courant, params=p, subpixel=2, T=Float64)
        mon = PointMonitor(probe[1], probe[2])
        nsteps = max(1, round(Int, Float64(T_max) / sim.dt))
        run!(sim, nsteps; monitors=[mon])
        push!(traces, (dx=Float64(dx), t=copy(mon.t), trace=copy(mon.values)))
        push!(energies, field_energy(sim.fields, sim.grid, p))
    end

    tq = collect(range(0.0, Float64(T_max); length=nsample))
    resampled = [_resample(tr.t, tr.trace, tq) for tr in traces]
    cauchy = Float64[]
    for i in 1:(length(traces) - 1)
        d = resampled[i] .- resampled[i + 1]
        push!(cauchy, sqrt(sum(abs2, d) / length(d)))
    end
    orders = Float64[]
    for i in 1:(length(cauchy) - 1)
        push!(orders, log(cauchy[i] / cauchy[i + 1]) / log(Float64(dxs[i]) / Float64(dxs[i + 1])))
    end
    # Reference-based (Richardson-style) convergence: measure every resolution against the
    # FINEST one as a fixed reference. Unlike successive-difference Cauchy, this stays clean
    # under a DENSE, well-resolved ladder (each error is independent, not a difference of
    # neighbors), so a 6-8 point study yields a single clean error ∝ dx^p power law. The
    # finest itself (error 0) is excluded; the fit below uses every other point and models
    # the finite-reference correction explicitly as dx^p - dx_ref^p.
    ref = resampled[end]
    dxf = collect(Float64, dxs)
    dx_ref = dxf[end]
    reference_l2 = Float64[]
    for i in 1:(length(traces) - 1)
        d = resampled[i] .- ref
        push!(reference_l2, sqrt(sum(abs2, d) / length(d)))
    end
    reference_dxs = dxf[1:(end - 1)]
    # The reference-based error follows u_dx - u_ref = K (dx^p - dx_ref^p) under u_dx = u_true +
    # C dx^p. A NAIVE log-log slope of L2 vs dx is biased high because of the -dx_ref^p offset,
    # so we fit the correct two-parameter model (K, p) directly: for each trial p, K is linear,
    # and we minimise the SSE over p. This recovers the true scheme order (~2 for Yee) and uses
    # every point, since the model already accounts for the finest cell's own residual error.
    reference_order, reference_fit_K, reference_fit_R2 =
        _reference_power_fit(reference_dxs, reference_l2, dx_ref)

    # Time-resolved error, e_i(t) = u_i(t) - u_ref(t), for a numerical-STABILITY check (distinct
    # from the scalar convergence order above). Two views over t ∈ [0, T_max]:
    #   error_abs_vs_time[i]   = |e_i(t)|                         instantaneous error envelope
    #   error_running_l2[i](T) = sqrt( mean_{t<=T} e_i(t)^2 )     cumulative L2 up to time T
    # A STABLE scheme keeps |e| bounded (it tracks the pulse, then settles), so the running L2
    # plateaus/decays rather than climbing, and the late-time tail sets no new error maxima.
    # error_tail_over_body = max|e| in the last 10% of time / max|e| over the first 90%. A
    # stable Yee/ADE scheme is bounded, so this stays O(1) (here ~1.0-1.05, the small excess
    # being the PEC-reflected pulse's extra numerical dispersion, which SHRINKS as dx -> 0). A
    # CFL-violating unstable scheme instead grows exponentially => ratio orders of magnitude
    # above 1. Threshold 1.5 cleanly separates "bounded" from "exponential blow-up".
    ntq = length(tq)
    tail_lo = min(ntq, max(2, round(Int, 0.9 * ntq) + 1))
    error_abs_vs_time = Vector{Vector{Float64}}(undef, length(traces) - 1)
    error_running_l2 = Vector{Vector{Float64}}(undef, length(traces) - 1)
    error_tail_over_body = Float64[]
    for i in 1:(length(traces) - 1)
        e = resampled[i] .- ref
        ae = abs.(e)
        error_abs_vs_time[i] = ae
        error_running_l2[i] = sqrt.(cumsum(e .^ 2) ./ (1:ntq))
        body_max = maximum(@view ae[1:(tail_lo - 1)])
        tail_max = maximum(@view ae[tail_lo:end])
        push!(error_tail_over_body, body_max > 0 ? tail_max / body_max : NaN)
    end
    error_stable = all(r -> isfinite(r) && r <= 1.5, error_tail_over_body)

    spectrum = dispersive ? compute_spectrum(traces[end].t, traces[end].trace) : nothing
    return (dimension=Int(dimension), mode=mode, dispersive=dispersive, pml=pml,
            dxs=dxf, traces=traces, t_common=tq,
            cauchy_l2=cauchy, orders=orders,
            reference_l2=reference_l2, reference_dxs=reference_dxs,
            reference_order=reference_order, reference_fit_K=reference_fit_K,
            reference_fit_R2=reference_fit_R2,
            error_abs_vs_time=error_abs_vs_time, error_running_l2=error_running_l2,
            error_tail_over_body=error_tail_over_body, error_stable=error_stable,
            final_energy=energies, spectrum=spectrum)
end

# Fit L2 ≈ K (dx^p - dx_ref^p) by 1-D search over p (K is linear for fixed p). Returns
# (p, K, R^2). This is the physically-correct model for reference-based convergence error.
function _reference_power_fit(dxs::AbstractVector{<:Real}, l2::AbstractVector{<:Real}, dx_ref::Real)
    good = [i for i in eachindex(dxs) if isfinite(l2[i]) && l2[i] > 0]
    length(good) >= 3 || return (NaN, NaN, NaN)
    x = Float64.(dxs[good]); y = Float64.(l2[good]); xr = Float64(dx_ref)
    ybar = sum(y) / length(y)
    sstot = sum((y .- ybar) .^ 2)
    best = (NaN, NaN, -Inf); best_sse = Inf
    p = 1.0
    while p <= 4.0 + 1e-9
        g = x .^ p .- xr^p
        gg = sum(g .^ 2)
        if gg > 0
            K = sum(y .* g) / gg
            sse = sum((y .- K .* g) .^ 2)
            if sse < best_sse
                best_sse = sse
                r2 = sstot > 0 ? 1.0 - sse / sstot : NaN
                best = (p, K, r2)
            end
        end
        p += 0.01
    end
    return best
end

run_convergence_study(; kwargs...) = convergence_study(; dimension=2, mode=:TM, kwargs...)
run_convergence_study_3D(; kwargs...) = convergence_study(; dimension=3, mode=:TM, kwargs...)
run_convergence_study_3D_dispersive(; kwargs...) = convergence_study(; dimension=3, mode=:TM, dispersive=true, kwargs...)
