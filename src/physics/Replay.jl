# Offline replay of the cell-local 4TM + LLB from a recorded absorbed-power history.
#
# During the pump the magneto-optic coupling is off, so the optical field does not depend on
# the magnetization and the cells do not couple to each other. One field solution therefore
# fixes the absorbed power p(n, t) of every film cell, and any magnetic scenario (initial
# state, fluence scale s, which multiplies p by s^2, seeds, cooling time, latch settings) can be
# replayed here without another Maxwell run. Each cell repeats the update order of
# `multiphysics_kernel!`: `subcycles` LLB + 4TM substeps per recorded window, then a cool-down
# with one substep per `relax_dt`, as in `relax_step!`.
#
# Noise. v0.2.0 draws one Langevin sample per window and applies it on every substep with the
# substep standard deviation, which makes the window variance `subcycles` times too large.
# `noise_refresh=:substep` draws a new sample for every substep (correct variance);
# `noise_refresh=:window` reproduces v0.2.0.

struct ReplayResult
    m_TM_x::Vector{Float64}
    m_TM_y::Vector{Float64}
    m_TM_z::Vector{Float64}
    m_RE_x::Vector{Float64}
    m_RE_y::Vector{Float64}
    m_RE_z::Vector{Float64}
    m_TM_x0::Vector{Float64}
    m_RE_x0::Vector{Float64}
    Te::Vector{Float64}
    Tl::Vector{Float64}
    peak_Te::Vector{Float64}
    peak_Tl::Vector{Float64}
    latch::Vector{Float64}
    latch_time::Vector{Float64}
    trace_t::Vector{Float64}
    trace::Array{Float64,3}   # (cell, quantity, sample): m_TM_x, m_RE_x, Te, Tl, |m_TM|, |m_RE|,
                              # and the FeCo and Gd spin temperatures Ts_TM, Ts_RE
end

const REPLAY_TRACE_QUANTITIES = ("m_TM_x", "m_RE_x", "Te", "Tl", "abs_m_TM", "abs_m_RE", "Ts_TM", "Ts_RE")

_replay_cell_rng(seed::Integer, n::Integer) =
    Random.Xoshiro(UInt64(seed) * 0x9E3779B97F4A7C15 + UInt64(n) * 0xBF58476D1CE4E5B9)

"""
    initial_magnetization_vectors(gd, N; mode=:up, init_seed=1, scale=1e-3, seed_tilt=1e-4)

The six initial component vectors used by `MagnetizationState`. `mode=:zero` draws each
component as `clamp(scale*randn, -scale, scale)` from `MersenneTwister(init_seed)`, in the same
order as the device code (TM x, y, z, then RE x, y, z).
"""
function initial_magnetization_vectors(gd::FerrimagnetParameters, N::Integer; mode::Symbol=:up,
                                       init_seed::Integer=1, scale::Real=1e-3, seed_tilt::Real=1e-4)
    if mode === :zero
        rng = Random.MersenneTwister(init_seed)
        comp() = [finite_clamp(Float64(scale) * randn(rng), -Float64(scale), Float64(scale)) for _ in 1:N]
        return (comp(), comp(), comp(), comp(), comp(), comp())
    end
    tm_lut, re_lut, T_min, inv_dT, lut_N = build_m_eq_lut(gd)
    mtm0 = lookup_m_eq_lut(tm_lut, gd.T0, T_min, inv_dT, lut_N)
    mre0 = lookup_m_eq_lut(re_lut, gd.T0, T_min, inv_dT, lut_N)
    if mode === :up
        mtm0, mre0 = abs(mtm0), -abs(mre0)
    elseif mode === :down
        mtm0, mre0 = -abs(mtm0), abs(mre0)
    elseif mode !== :equilibrium
        throw(ArgumentError("mode must be :up, :down, :equilibrium or :zero"))
    end
    st = Float64(seed_tilt)
    return (fill(mtm0, N), zeros(N), fill(st, N), fill(mre0, N), zeros(N), fill(st, N))
end

@inline function _replay_substep(m, te, tl, tsT, tsR, p, gd, lut, dt, bi, smv, snv, noise, Vc, latch)
    tm_lut, re_lut, T_min, inv_dT, lut_N = lut
    (mtx, mty, mtz, mrx, mry, mrz, dm_TM_x, dm_RE_x, Hani_TM_x, Hani_RE_x) =
        llb_step(m[1], m[2], m[3], m[4], m[5], m[6], te, tsT, tsR, gd,
                 tm_lut, re_lut, T_min, inv_dT, lut_N, dt, bi, smv, snv, noise, Vc, latch, 1)
    Q_TM = gd.Ms_TM * Hani_TM_x * (dm_TM_x / dt)
    Q_RE = gd.Ms_RE * Hani_RE_x * (dm_RE_x / dt)
    te, tl, tsT, tsR = update_4tm(te, tl, tsT, tsR, p, Q_TM, Q_RE, gd, dt)
    return (mtx, mty, mtz, mrx, mry, mrz), te, tl, tsT, tsR
end

@inline function _replay_refill!(noise, rng)
    @inbounds for k in 1:6
        noise[1, k] = randn(rng)
    end
    return noise
end

@inline function _replay_record!(trace, n, k, m, te, tl, tsT, tsR)
    @inbounds begin
        trace[n, 1, k] = m[1]; trace[n, 2, k] = m[4]
        trace[n, 3, k] = te; trace[n, 4, k] = tl
        trace[n, 5, k] = sqrt(m[1]^2 + m[2]^2 + m[3]^2)
        trace[n, 6, k] = sqrt(m[4]^2 + m[5]^2 + m[6]^2)
        trace[n, 7, k] = tsT; trace[n, 8, k] = tsR
    end
    return nothing
end

function _replay_one_cell!(n, out, latch_time, trace, m0, gd, lut, getp::F, W, dt_window, subcycles,
                           sub_dt, bi, smv, snv, noisy, per_window, Vall, langevin_seed,
                           equilibrate_steps, equilibrate_dt, relax_steps, relax_dt,
                           trace_every_window, trace_every_relax, nsw, nsr) where {F}
    m = (m0[1][n], m0[2][n], m0[3][n], m0[4][n], m0[5][n], m0[6][n])
    T0 = Float64(gd.T0)
    te = T0; tl = T0; tsT = T0; tsR = T0
    noise = zeros(1, 6)
    Vc = [Vall[n]]
    latch = [0.0]
    rng = _replay_cell_rng(langevin_seed, n)
    pk_te = T0; pk_tl = T0
    t = 0.0
    isample = 0
    lt = NaN
    # Equilibration dry run (no heating), as the device driver does for non-zero starts.
    for _ in 1:equilibrate_steps
        noisy && _replay_refill!(noise, rng)
        m, te, tl, tsT, tsR = _replay_substep(m, te, tl, tsT, tsR, 0.0, gd, lut, equilibrate_dt,
                                              bi, smv, snv, noise, Vc, latch)
    end
    for w in 1:W
        p = getp(n, w)
        noisy && per_window && _replay_refill!(noise, rng)
        for _ in 1:subcycles
            noisy && !per_window && _replay_refill!(noise, rng)
            m, te, tl, tsT, tsR = _replay_substep(m, te, tl, tsT, tsR, p, gd, lut, sub_dt,
                                                  bi, smv, snv, noise, Vc, latch)
        end
        t += dt_window
        te > pk_te && (pk_te = te)
        tl > pk_tl && (pk_tl = tl)
        (latch[1] != 0.0 && isnan(lt)) && (lt = t)
        if trace_every_window > 0 && w % trace_every_window == 0 && isample < nsw
            isample += 1
            _replay_record!(trace, n, isample, m, te, tl, tsT, tsR)
        end
    end
    for k in 1:relax_steps
        noisy && _replay_refill!(noise, rng)
        m, te, tl, tsT, tsR = _replay_substep(m, te, tl, tsT, tsR, 0.0, gd, lut, relax_dt,
                                              bi, smv, snv, noise, Vc, latch)
        t += relax_dt
        te > pk_te && (pk_te = te)
        tl > pk_tl && (pk_tl = tl)
        (latch[1] != 0.0 && isnan(lt)) && (lt = t)
        if trace_every_relax > 0 && k % trace_every_relax == 0 && isample < nsw + nsr
            isample += 1
            _replay_record!(trace, n, isample, m, te, tl, tsT, tsR)
        end
    end
    @inbounds begin
        out[1][n] = m[1]; out[2][n] = m[2]; out[3][n] = m[3]
        out[4][n] = m[4]; out[5][n] = m[5]; out[6][n] = m[6]
        out[7][n] = m0[1][n]; out[8][n] = m0[4][n]
        out[9][n] = te; out[10][n] = tl; out[11][n] = pk_te; out[12][n] = pk_tl; out[13][n] = latch[1]
        latch_time[n] = lt
    end
    return nothing
end

"""
    replay_cells(gd, pabs, dt_window; kwargs...) -> ReplayResult

Advance every cell of `pabs` (cells x windows, W m^-3, window averages) through the pump and a
cool-down. `pabs` may also be a function `p(n, w)`; then give `ncells` and `nwindows`.

Keywords: `subcycles` (8, the v0.2.0 calibrated runs), `switching_model`, `initial_magnetization`
(`:up`, `:down`, `:equilibrium`, `:zero`) or `initial_state` (six vectors), `stochastic_noise`,
`init_seed`, `langevin_seed`, `noise_refresh` (`:substep` or `:window`), `V_cell`,
`equilibrate_steps`/`equilibrate_dt` (dry run before the pump, as in the device driver),
`relax_steps`/`relax_dt`, `trace_every_window`, `trace_every_relax`.
"""
function replay_cells(gd::FerrimagnetParameters, pabs, dt_window::Real;
                      ncells::Integer=pabs isa AbstractMatrix ? size(pabs, 1) : 1,
                      nwindows::Integer=pabs isa AbstractMatrix ? size(pabs, 2) : 0,
                      subcycles::Integer=8, brillouin_iters::Integer=2,
                      switching_model::Symbol=:physical_calibrated,
                      initial_magnetization::Symbol=:up, initial_state=nothing,
                      stochastic_noise::Bool=false, init_seed::Integer=1, langevin_seed::Integer=1,
                      noise_refresh::Symbol=:substep, V_cell=nothing,
                      zero_thermal_seed_scale::Real=1e-3, seed_tilt::Real=1e-4,
                      equilibrate_steps::Integer=0, equilibrate_dt::Real=0.5e-15,
                      relax_steps::Integer=0, relax_dt::Real=1e-15,
                      trace_every_window::Integer=0, trace_every_relax::Integer=0,
                      threaded::Bool=true)
    noise_refresh in (:substep, :window) || throw(ArgumentError("noise_refresh must be :substep or :window"))
    N = Int(ncells)
    W = Int(nwindows)
    getp = pabs isa AbstractMatrix ? ((n, w) -> Float64(pabs[n, w])) : pabs
    smv = Val(switching_model_id(switching_model))
    snv = Val(stochastic_noise ? STOCHASTIC_NOISE_ON : STOCHASTIC_NOISE_OFF)
    lut = build_m_eq_lut(gd)
    m0 = initial_state === nothing ?
         initial_magnetization_vectors(gd, N; mode=initial_magnetization, init_seed=init_seed,
                                       scale=zero_thermal_seed_scale, seed_tilt=seed_tilt) :
         Tuple(Float64.(v) for v in initial_state)
    Vall = V_cell === nothing ? fill(1.6e-24, N) : Float64.(V_cell)
    stochastic_noise && length(Vall) < N && throw(ArgumentError("V_cell needs one volume per cell"))

    sub_dt = Float64(dt_window) / subcycles
    nsw = trace_every_window > 0 ? fld(W, trace_every_window) : 0
    nsr = trace_every_relax > 0 ? fld(relax_steps, trace_every_relax) : 0
    trace_t = Float64[]
    for k in 1:nsw; push!(trace_t, k * trace_every_window * Float64(dt_window)); end
    t_pump = W * Float64(dt_window)
    for k in 1:nsr; push!(trace_t, t_pump + k * trace_every_relax * Float64(relax_dt)); end
    nq = length(REPLAY_TRACE_QUANTITIES)
    trace = zeros(N, nq, nsw + nsr)

    out = [zeros(N) for _ in 1:13]
    latch_time = fill(NaN, N)
    args = (out, latch_time, trace, m0, gd, lut, getp, W, Float64(dt_window), Int(subcycles), sub_dt,
            Int(brillouin_iters), smv, snv, stochastic_noise, noise_refresh === :window, Vall,
            Int(langevin_seed), Int(equilibrate_steps), Float64(equilibrate_dt), Int(relax_steps),
            Float64(relax_dt), Int(trace_every_window), Int(trace_every_relax), nsw, nsr)
    if threaded && Threads.nthreads() > 1 && N > 1
        Threads.@threads :dynamic for n in 1:N
            _replay_one_cell!(n, args...)
        end
    else
        for n in 1:N
            _replay_one_cell!(n, args...)
        end
    end
    return ReplayResult(out[1], out[2], out[3], out[4], out[5], out[6], out[7], out[8],
                        out[9], out[10], out[11], out[12], out[13], latch_time, trace_t, trace)
end

"""
    gaussian_pabs(U, fwhm; t0=2fwhm, dt_window) -> (p(n, w), nwindows)

Absorbed power of a Gaussian pulse that deposits energy density `U` (J m^-3) with intensity
FWHM `fwhm`, centred at `t0`, sampled at window midpoints over `t0 + 4 fwhm`.
"""
function gaussian_pabs(U::Real, fwhm::Real; t0::Real=2 * fwhm + 200e-15, dt_window::Real)
    sigma = Float64(fwhm) / (2 * sqrt(2 * log(2)))
    W = ceil(Int, (Float64(t0) + 4 * Float64(fwhm) + 200e-15) / Float64(dt_window))
    amp = Float64(U) / (sigma * sqrt(2pi))
    dtw = Float64(dt_window)
    p(n, w) = amp * exp(-0.5 * (((w - 0.5) * dtw - Float64(t0)) / sigma)^2)
    return p, W
end
