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

"Maxwell rates `ws.res = L ws.q` of a 3D workspace, without the local terms."
function maxwell_rates!(ws::DGWorkspace{DGMesh3D})
    i = findfirst(st -> st isa LinearMaxwellDG3DState, ws.states)
    i === nothing && throw(ArgumentError("a 3D NodalDGTD model needs LinearMaxwell"))
    s = ws.states[i]
    T = eltype(ws.q)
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
    stable_time_step(ws::DGWorkspace{DGMesh3D}; krylov = 40) -> Δt (internal units)

Estimate of the stable time step of the Maxwell operator of `ws`, rounded down to three
significant digits. `krylov` Arnoldi steps run in the energy inner product (ε∞|E|² + |H|²
weighted by each element's mass matrix), where all eigenvalues have Re λ ≤ 0; the Ritz
values of largest magnitude stand in for the extreme eigenvalues, and the step is the
largest that keeps them inside the stability region of `rk_method(ws)`. The Krylov basis
is held on the host in Float32: `6 Np K (krylov + 1)` numbers, about 2.3 GB for 66,000
tetrahedra at N = 4. Poles and absorbing layers are handled separately by `dg_step_limits`.

The fields and the Runge–Kutta register of `ws` are zero afterwards.
"""
function stable_time_step(ws::DGWorkspace{DGMesh3D}; krylov::Int = 40)
    m = ws.mesh
    Np, K = nnodes(m), nelements(m)
    n = Np * 6 * K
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
    rh = similar(qh)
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
    for i in 1:n    # a fixed pseudo-random start, the same on every backend
        y[i] = Float32(mod(sin(12.9898 * i) * 43758.5453, 1.0) - 0.5)
    end
    V[:, 1] .= y ./ norm(y)
    steps = krylov
    for j in 1:krylov
        to_fields!(view(V, :, j))
        maxwell_rates!(ws)
        from_rates!(y)
        Vj = view(V, :, 1:j)
        for _ in 1:2    # classical Gram–Schmidt, twice
            h = Vj' * y
            H[1:j, j] .+= h
            mul!(y, Vj, h, -1.0f0, 1.0f0)
        end
        H[j + 1, j] = norm(y)
        if H[j + 1, j] == 0
            steps = j
            break
        end
        V[:, j + 1] .= y ./ Float32(H[j + 1, j])
    end
    θ = eigvals(H[1:steps, 1:steps])
    ρ = maximum(abs, θ)
    method = rk_method(ws)
    limit = minimum(lsrk_reach(complex(min(real(t), 0.0), imag(t)) / abs(t), method) / abs(t) for t in θ if abs(t) > 0.3ρ)

    fill!(ws.q, 0)
    fill!(ws.res, 0)
    ws.q_next === nothing || fill!(ws.q_next, 0)
    return floor(limit; sigdigits = 3)
end

"Highest significant angular frequency ω₀ + 4/σ of a source with a pulse (internal units); 0 for other terms."
pulse_top_frequency(t, units) = 0.0
pulse_top_frequency(t::Union{PlaneWavePulse,PointDipole}, units) =
    2π / internal(units, t.wavelength, Length()) + 4 * 2 * sqrt(log(2)) / internal(units, t.duration, Time())

"""
    material_rate(m, units)

Fastest local electric-field and pole mode in inverse internal time. The matrix
is the zero-curl restriction of Ampère's law and `pole_rates`, in coordinates
(E, P₁, J̃₁, …). All poles of one medium feed back into the same E.
"""
function material_rate(m::Medium, units)
    isempty(m.poles) && return 0.0
    T₀ = unit_scale(units, Time())
    A = zeros(1 + 2length(m.poles), 1 + 2length(m.poles))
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
    end
    all(isfinite, A) || throw(ArgumentError("nonfinite pole coefficients in $m"))
    return maximum(abs, eigvals(A))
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
    rate = maximum(m -> material_rate(m, units), mesh.media)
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
    σ = pml_sigma_peak(model, units)
    if σ > 0 && 0.75 / σ < limit
        limit, reason = 0.75 / σ, "PML damping"
    end
    dt = courant * limit
    isfinite(dt) && dt > 0 || throw(ArgumentError("invalid DG time step $dt"))
    return (; dt, reason)
end
