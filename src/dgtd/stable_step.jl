# Estimate of the stable time step of a 3D NodalDGTD workspace, measured on its Maxwell operator.
#
# A step Δt is stable when Δt λ lies in the stability region of the Runge–Kutta method for
# every eigenvalue λ of the semi-discrete operator. A rule of the form Δt = C × (smallest
# inscribed radius) cannot know where those eigenvalues are: on the meshes tested, the
# stable C ranged from 0.32 (a box of straight tetrahedra) to 0.73 (curved spheres) at N = 4.
# So `discretize` measures them: an Arnoldi iteration on the Maxwell operator, in the inner
# product of the discrete energy, finds the eigenvalues of largest magnitude, and the step is
# the largest one that keeps them all inside the stability region.

"""
    lsrk_amplification(z, method = LSRK14) -> |P(z)|

Growth per step of a low-storage Runge–Kutta `method` (`LSRK5` or
`LSRK14`) on u′ = λu, with z = Δt λ.
"""
function lsrk_amplification(z::Complex, method = LSRK14)
    q, r = one(z), zero(z)
    for i in eachindex(method.A)
        r = method.A[i] * r + z * q
        q += method.B[i] * r
    end
    return abs(q)
end

"""
    lsrk_reach(d, method = LSRK14) -> s

How far the stability region of the Runge–Kutta `method` reaches from 0 along the unit
complex direction `d` (Re d ≤ 0): the largest s found with |P(s d)| ≤ 1, marching out
from 0 (the first exit counts).
"""
function lsrk_reach(d::Complex, method = LSRK14)
    s, ds = 0.0, 0.01
    while ds > 1e-7
        if lsrk_amplification((s + ds) * d, method) ≤ 1 + 1e-12
            s += ds
        else
            ds /= 2
        end
    end
    return s
end

"y = R x for an upper-triangular matrix R."
function upper_mul!(y, R, x)
    n = length(x)
    @inbounds for i in 1:n
        s = 0.0
        for j in i:n
            s = muladd(R[i, j], x[j], s)
        end
        y[i] = s
    end
    return y
end

"x ← R⁻¹ x for an upper-triangular matrix R."
function upper_solve!(x, R)
    n = length(x)
    @inbounds for i in n:-1:1
        s = x[i]
        for j in i+1:n
            s -= R[i, j] * x[j]
        end
        x[i] = s / R[i, i]
    end
    return x
end

"Maxwell rates `ws.res = L ws.q` of a workspace, without the local terms. In 2D it must have none."
function maxwell_rates!(ws::DGWorkspace{DGMesh})
    fill_halo!(ws)
    apply_term!(first(ws.states), ws, RKStage(), StageInfo(ws.n, ws.t, 1.0, 0.0, 0.0))
    KernelAbstractions.synchronize(ws.backend)
    return nothing
end

function maxwell_rates!(ws::DGWorkspace{DGMesh3D})
    i = findfirst(st -> st isa LinearMaxwellDG3DState, ws.states)
    i === nothing && throw(ArgumentError("a 3D NodalDGTD model needs LinearMaxwell"))
    s = ws.states[i]
    T = eltype(ws.q)
    fill_halo!(ws)
    fill!(ws.res, zero(T))
    if s.layout isa ElementKernels
        maxwell_3d_elements!(s, ws, (), zero(T), zero(T), one(T), 0.0)
    else
        maxwell_3d_blocks!(s, ws, zero(T), zero(T), one(T), Val(false))
    end
    KernelAbstractions.synchronize(ws.backend)
    return nothing
end

"""
    film_frequency(m) -> ω

The highest angular frequency (internal units) at which the films of a DG mesh exchange
energy with the elements next to them, 0 without films. The mean E of a film element has the
inertia d ε∞ and drives, through the lift of the faces with the largest eigenvalue λ, the
jump of H; the mean H has the inertia d and drives the jump of E. The jumps carry the inertia
of the slopes in the film too (terms/sheet_film.jl):

    ω_E² = Λ_H / (d ε∞ (1 + d/12 Λ_H)),  Λ_H = λ (s⁻ + s⁺),
    ω_H² = Λ_E / (d (1 + d/12 ε∞ Λ_E)),  Λ_E = λ (s⁻/ε⁻ + s⁺/ε⁺),    s = sJ/J.
"""
function film_frequency(m::AbstractDGMesh)
    f = m.film
    f === nothing && return 0.0
    λ = maximum(f.ref.λ)
    return maximum(1:length(f)) do e
        d, ε = f.thickness[e], f.media[f.medium[e]].eps_inf
        s = [m.fscale[f.face[i, e], f.element[i, e]] for i in 1:2]
        Λ_H, Λ_E = λ * sum(s), λ * sum(s[i] / m.media[m.medium[f.element[i, e]]].eps_inf for i in 1:2)
        sqrt(max(Λ_H / (d * ε * (1 + d / 12 * Λ_H)), Λ_E / (d * (1 + d / 12 * ε * Λ_E))))
    end
end

"""
    maxwell_step_limit(m::DGMesh) -> Δt (internal units)

Estimate of the stable time step of the Maxwell operator of a 2D mesh with the five-stage
method: the rule for the elements, and 3/ω with the [`film_frequency`](@ref) ω of its films.
Against the eigenvalues of the whole operator the smaller of the two was below the stable
step in 96 cases (degrees 2 and 4, elements of 50 to 400 nm, films of 2 to 20 nm, ε∞ of 1 to
10 inside and 1 to 4 outside), by 1 % in the tightest.
"""
maxwell_step_limit(m::DGMesh) = m.film === nothing ? m.dt_limit : min(m.dt_limit, 3 / film_frequency(m))

"""
    stable_time_step(ws::DGWorkspace{DGMesh3D}; krylov = 40) -> Δt (internal units)

Estimate of the stable time step of the Maxwell operator of `ws`, rounded down to three
significant digits. `krylov` Arnoldi steps run in the energy inner product (ε∞|E|² + |H|²
weighted by each element's mass matrix), where all eigenvalues have Re λ ≤ 0; the Ritz
values of largest magnitude stand in for the extreme eigenvalues, and the step is the
largest that keeps them inside the stability region of `rk_method(ws)`. The Krylov basis
is held on the host in Float32: `6 Np K (krylov + 1)` numbers, about 2.3 GB for 66,000
tetrahedra at N = 4. The fields of films ([`SheetFilmGSTC`](@ref)) take part. Poles and
absorbing layers are handled separately by `dg_step_limits`.

The fields and the Runge–Kutta register of `ws` are zero afterwards.
"""
function stable_time_step(ws::DGWorkspace{DGMesh3D}; krylov::Int = 40)
    m, ranks = ws.mesh, ranks_of(ws)
    Np, K = nnodes(m), nelements(m)
    film = film_state(ws)
    nq = Np * 6 * K
    n = nq + (film === nothing ? 0 : nfilm_fields(film))
    # Energy coordinates x = w R u per element and component: R the Cholesky factor of the
    # element mass matrix (√J times the reference one when straight), w = √ε∞ for E, 1 for H.
    # The straight elements share one factor, applied to all columns in one BLAS call; the
    # curved ones use plain loops (thousands of tiny BLAS calls inside threads are slow).
    Rref = UpperTriangular(Matrix(cholesky(Symmetric(m.ref.mass)).U))
    Rc = Vector{Matrix{Float64}}(undef, length(m.curved))
    Threads.@threads for c in eachindex(m.curved)
        Rc[c] = Matrix(cholesky(Symmetric(mass_matrix(m, m.curved[c]))).U)
    end
    # Scale of each (component, element) column: w √J when straight, w when curved.
    scale = [(comp ≤ 3 ? sqrt(m.media[m.medium[k]].eps_inf) : 1.0) * (m.curved_id[k] == 0 ? sqrt(m.J[k]) : 1.0)
             for comp in 1:6, k in 1:K]
    qh = zeros(eltype(ws.q), size(ws.q))
    rh = zeros(eltype(ws.res), size(ws.res))
    B = zeros(Np, 6K)                    # one column per (component, element)
    Bc = zeros(Np, 6length(m.curved))    # the curved columns, transformed separately
    function to_fields!(x)
        B .= reshape(x, Np, 6K)
        Threads.@threads for c in eachindex(m.curved)
            k = m.curved[c]
            for comp in 1:6
                b = view(Bc, :, comp + 6(c - 1))
                b .= view(B, :, comp + 6(k - 1))
                upper_solve!(b, Rc[c])
            end
        end
        ldiv!(Rref, B)
        Threads.@threads for k in 1:K
            c = m.curved_id[k]
            for comp in 1:6
                j = comp + 6(k - 1)
                col = c == 0 ? view(B, :, j) : view(Bc, :, comp + 6(c - 1))
                @views qh[1:Np, comp, k] .= col ./ scale[j]
            end
        end
        copyto!(ws.q, qh)
    end
    function from_rates!(y)
        copyto!(rh, ws.res)
        Threads.@threads for k in 1:K
            for comp in 1:6
                @views B[:, comp + 6(k - 1)] .= rh[1:Np, comp, k]
            end
        end
        Threads.@threads for c in eachindex(m.curved)
            k = m.curved[c]
            for comp in 1:6
                upper_mul!(view(Bc, :, comp + 6(c - 1)), Rc[c], view(B, :, comp + 6(k - 1)))
            end
        end
        lmul!(Rref, B)
        Threads.@threads for k in 1:K
            c = m.curved_id[k]
            for comp in 1:6
                j = comp + 6(k - 1)
                col = c == 0 ? view(B, :, j) : view(Bc, :, comp + 6(c - 1))
                @views y[(j - 1) * Np + 1:j * Np] .= col .* scale[j]
            end
        end
    end

    V = Matrix{Float32}(undef, n, krylov + 1)
    H = zeros(krylov + 1, krylov)
    y = zeros(Float32, n)
    for i in 1:n    # a fixed pseudo-random start, the same on every backend and with any number of ranks
        place = i > nq ? i : i + 6Np * (whole_element(m, (i - 1) ÷ 6Np + 1) - 1 - (i - 1) ÷ 6Np)
        y[i] = Float32(mod(sin(12.9898 * place) * 43758.5453, 1.0) - 0.5)
    end
    V[:, 1] .= y ./ norm_on(ranks, y)
    steps = krylov
    for j in 1:krylov
        to_fields!(view(V, 1:nq, j))
        film === nothing || film_from_energy!(film, view(V, nq+1:n, j))
        maxwell_rates!(ws)
        film === nothing || film_rates!(film, ws)
        from_rates!(y)
        film === nothing || film_to_energy!(view(y, nq+1:n), film)
        Vj = view(V, :, 1:j)
        for _ in 1:2    # classical Gram–Schmidt, twice
            h = all_sum(ranks, Vj' * y)
            H[1:j, j] .+= h
            mul!(y, Vj, h, -1.0f0, 1.0f0)
        end
        H[j + 1, j] = norm_on(ranks, y)
        if H[j + 1, j] == 0
            steps = j
            break
        end
        V[:, j + 1] .= y ./ Float32(H[j + 1, j])
    end
    θ = eigvals(H[1:steps, 1:steps])
    ρ = maximum(abs, θ)
    method = rk_method(ws)
    limit = from_first(ranks) do                                                    # the same on all ranks to the last digit
        minimum(lsrk_reach(complex(min(real(t), 0.0), imag(t)) / abs(t), method) / abs(t) for t in θ if abs(t) > 0.3ρ)
    end

    fill!(ws.q, 0)
    fill!(ws.res, 0)
    ws.q_next === nothing || fill!(ws.q_next, 0)
    film === nothing || foreach(a -> fill!(a, 0), film.fields)
    return floor(limit; sigdigits = 3)
end

"The norm of a vector of which each rank has a part."
norm_on(::Nothing, y) = norm(y)
norm_on(ranks::Ranks, y) = sqrt(all_sum(ranks, Float64(norm(y))^2))

"Highest significant angular frequency ω₀ + 4/σ of a source with a pulse (internal units); 0 for other terms."
pulse_top_frequency(t, units) = 0.0
pulse_top_frequency(t::Union{PlaneWavePulse,ModeSource,PointDipole,IncidentWave}, units) =
    2π / internal(units, t.wavelength, Length()) + 4 * 2 * sqrt(log(2)) / internal(units, t.duration, Time())
pulse_top_frequency(t::HuygensSurfaceSource, units) = pulse_top_frequency(t.wave, units)

"""
    material_rate(m, units, magnetization = nothing)

Fastest local electric-field and pole mode in inverse internal time. The matrix
is the zero-curl restriction of Ampère's law and `pole_rates`, in coordinates
(E, P₁, J̃₁, …). All poles of one medium feed back into the same E. Under a magnetization of the
size `magnetization` the circular components normal to it add ±iω_c |m| to the rates of J̃.
"""
function material_rate(m::Medium, units, magnetization = nothing)
    isempty(m.poles) && return 0.0
    T₀ = unit_scale(units, Time())
    A = zeros(1 + 2length(m.poles), 1 + 2length(m.poles))
    turn = zeros(size(A, 1))
    for (i, law) in enumerate(m.poles)
        (; S, S₁, ω₀², γ) = pole_parameters(law)
        p, j = 2i, 2i + 1
        A[p, 1] = S₁ * T₀
        A[p, j] = 1
        A[j, 1] = (S - γ * S₁) * T₀^2
        A[j, p] = -ω₀² * T₀^2
        A[j, j] = -γ * T₀
        A[1, 1] -= A[p, 1] / m.eps_inf
        A[1, j] = -1 / m.eps_inf
        magnetization === nothing || (turn[j] = gyration(law) * magnetization * T₀)
    end
    all(isfinite, A) && all(isfinite, turn) || throw(ArgumentError("nonfinite pole coefficients in $m"))
    rate = maximum(abs, eigvals(A))
    return all(iszero, turn) ? rate : max(rate, maximum(abs, eigvals(A + im * Diagonal(turn))))
end

# The material modes are nearly undamped oscillations, so they sit near the imaginary axis:
# reserve part of the method's imaginary-axis reach (3.3 for LSRK5, 6.1 for LSRK14, used
# rounded down) for the fastest one even on fine meshes. On coarse meshes, where the
# material rate rather than the curl sets the step, take at least 16 steps per period of
# the fastest material mode (0.4 rad per step) to keep its phase error small.
# The long LSRK14 step can also be too coarse for the signal on a mesh that is coarse for
# the wavelength: with a pulsed source, take at most 0.3 rad per step at its highest
# significant frequency ω₀ + 4/σ (where its spectrum has fallen to e⁻⁸).
# Include the CFS shift in the layer rate. Keep (σ_max + α) Δt below 0.75 courant. Stepping
# random fields through a thin SphericalPML blows up from 0.74 on, with LSRK5 and LSRK14 alike.
# This is a step estimate. Coupled, nonnormal operators still need convergence tests.
function dg_step_limits(model, mesh, units, maxwell, courant, method)
    M = largest_magnetization(model, mesh, units)
    rate = maximum(m -> material_rate(m, units, M), mesh_media(mesh))
    limit, reason = maxwell, "Maxwell"
    if rate > 0
        limit = inv(inv(maxwell) + rate / floor(lsrk_reach(complex(0.0, 1.0), method)))
        reason = "curl and material rates"
        if 0.4 / rate < limit
            limit, reason = 0.4 / rate, "pole resolution"
        end
    end
    ω = method === LSRK14 ? maximum((pulse_top_frequency(t, units) for t in all_terms(model)); init = 0.0) : 0.0
    if ω > 0 && 0.3 / ω < limit
        limit, reason = 0.3 / ω, "source resolution"
    end
    σ = pml_sigma_peak(model, mesh, units)
    if σ > 0 && 0.75 / σ < limit
        limit, reason = 0.75 / σ, "PML damping"
    end
    dt = courant * limit
    isfinite(dt) && dt > 0 || throw(ArgumentError("invalid DG time step $dt"))
    return (; dt, reason)
end
