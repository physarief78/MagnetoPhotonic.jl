# Constant complex frequency shift for DG layers. Element and node kernels share
# the pointwise equations. An unshifted layer keeps its original state and kernels.
struct CartesianShift{T,Overlap}
    α::T
end

struct RadialShift{T}
    α::T
end

function internal_shift(p, units, T)
    α = T(internal(units, p.alpha, Rate()))
    isfinite(α) && α > 0 || throw(ArgumentError("PML alpha is outside the range of $T in solver units"))
    return α
end

function cartesian_shift(p, units, T, overlap)
    iszero(p.alpha) && return nothing
    return CartesianShift{T,overlap}(internal_shift(p, units, T))
end

# A single-axis stretch has just one normal direction. In its local zero-curl
# subsystem, U' = σ (U - (σ + α) P), P' = U - (σ + α) P. A zero memory produces
# gain 1 + σ/α. The equilibrium P cancels this drive for a pre-existing field.
# Tangential memories must stay cold so outgoing waves still enter the layer.
function initialize_dg_pml!(ws, q, mode)
    if mode === :zero
        for s in ws.states
            if s isa Union{CPMLDGState,CPMLDG3DState} && s.shift isa CartesianShift{<:Any,false}
                fill!(s.aux, zero(eltype(q)))
            end
        end
        return
    end
    mode === :normal || throw(ArgumentError("pml_initialization must be :zero or :normal"))
    layers = filter(s -> s isa Union{CPMLDGState,CPMLDG3DState,SphericalPMLDGState}, ws.states)
    if length(layers) != 1 || !(only(layers).shift isa CartesianShift{<:Any,false})
        throw(ArgumentError("pml_initialization = :normal requires a single-axis DG CPML with alpha > 0"))
    end
    s = only(layers)
    # q is still the host staging array. Transfer the initial memories only once,
    # without indexing any device arrays on the host.
    σ = Array(s.σ)
    aux = zeros(eltype(q), size(s.aux))
    for (e, k) in enumerate(Array(s.elements)), i in 1:nnodes(ws.mesh)
        if s isa CPMLDGState
            for c in 1:2
                rate = σ[i, c, e]
                rate > 0 && (aux[i, c, e] = q[i, c, k] / (rate + s.shift.α))
            end
        else
            for c in 1:3
                rate = σ[i, e, c]
                rate > 0 || continue
                aux[i, e, c] = q[i, c, k] / (rate + s.shift.α)
                aux[i, e, c + 3] = q[i, c + 3, k] / (rate + s.shift.α)
            end
        end
    end
    all(isfinite, aux) || throw(ArgumentError("nonfinite initial CPML memory in field precision"))
    copyto!(s.aux, aux)
    return
end

struct CFSLocal{F,I,V,A}
    shift::F
    slot::I
    prof::V
    aux::A
    r::A
end
Adapt.@adapt_structure CFSLocal

cfs_local(s::Union{CPMLDGState,CPMLDG3DState}) = CFSLocal(s.shift, s.slot, s.σ, s.aux, s.r)
cfs_local(s::SphericalPMLDGState) = CFSLocal(s.shift, s.slot, s.prof, s.aux, s.r)

# For a component along c with transverse axes a and b, S_j = 1 + σ_j/(s + α).
# The correction to the curl is s (1 - S_a S_b / S_c) U. Its two poles give
# P = U/(s + α + σc) and Q = P/(s + α). Only overlaps need the Q feedback.
@inline function cfs_rates(σa, σb, σc, α, U, P, Q)
    A = σa + σb - σc
    B = σa * σb
    # Reuse the same rounded derivatives in the field and memory equations.
    # This keeps d(U + A P + B Q) = 0 for the local correction near equilibrium.
    dP = U - (σc + α) * P
    dQ = P - α * Q
    return -A * dP - B * dQ, dP, dQ
end

# Advance one low-storage RK register. The two layouts differ in the order of
# component and element, but both have the node as the contiguous index.
@inline function cfs_advance!(v, i, j, k, a, b, dt, rate)
    @inbounds begin
        r = iszero(a) ? dt * rate : muladd(a, v.r[i, j, k], dt * rate)
        v.r[i, j, k] = r
        v.aux[i, j, k] = muladd(b, r, v.aux[i, j, k])
    end
    return nothing
end

# In the 2D (Ex, Ey, Hz) system only Hz can have two damped transverse axes.
@inline function cfs_node_2d!(v::CFSLocal{CartesianShift{T,Overlap}}, q, i, k, e, a, b, dt) where {T,Overlap}
    @inbounds begin
        x, y = v.prof[i, 1, e], v.prof[i, 2, e]
        α, z = v.shift.α, zero(T)
        Q = Overlap ? v.aux[i, 4, e] : z
        dx, px, _ = cfs_rates(y, z, x, α, q[i, 1, k], v.aux[i, 1, e], z)
        dy, py, _ = cfs_rates(x, z, y, α, q[i, 2, k], v.aux[i, 2, e], z)
        dh, ph, qh = cfs_rates(x, y, z, α, q[i, 3, k], v.aux[i, 3, e], Q)
        cfs_advance!(v, i, 1, e, a, b, dt, px)
        cfs_advance!(v, i, 2, e, a, b, dt, py)
        cfs_advance!(v, i, 3, e, a, b, dt, ph)
        Overlap && cfs_advance!(v, i, 4, e, a, b, dt, qh)
        return dx, dy, dh
    end
end

@inline function cfs_component!(v::CFSLocal{CartesianShift{T,Overlap}}, i, e, c, x, y, z, U, a, b, dt) where {T,Overlap}
    @inbounds begin
        Q = Overlap ? v.aux[i, e, c + 6] : zero(T)
        dU, dP, dQ = cfs_rates(x, y, z, v.shift.α, U, v.aux[i, e, c], Q)
        cfs_advance!(v, i, e, c, a, b, dt, dP)
        Overlap && cfs_advance!(v, i, e, c + 6, a, b, dt, dQ)
        return dU
    end
end

@inline function cfs_node_3d!(v::CFSLocal{<:CartesianShift}, q, i, k, e, a, b, dt)
    @inbounds begin
        x, y, z = v.prof[i, e, 1], v.prof[i, e, 2], v.prof[i, e, 3]
        return (cfs_component!(v, i, e, 1, y, z, x, q[i, 1, k], a, b, dt),
                cfs_component!(v, i, e, 2, z, x, y, q[i, 2, k], a, b, dt),
                cfs_component!(v, i, e, 3, x, y, z, q[i, 3, k], a, b, dt),
                cfs_component!(v, i, e, 4, y, z, x, q[i, 4, k], a, b, dt),
                cfs_component!(v, i, e, 5, z, x, y, q[i, 5, k], a, b, dt),
                cfs_component!(v, i, e, 6, x, y, z, q[i, 6, k], a, b, dt))
    end
end

# With a common shift, both spherical stretches use β = s + α, including
# σbar = integral(σ dr)/r. For Λ = diag(S_t²/S_r, S_r, S_r) in the radial frame,
# R = β (I - Λ) U is the original spherical correction evaluated at β.
# Recover s (I - Λ) U = R - α Y by integrating Y' = R - α Y in Cartesian axes.
@inline function radial_cfs_rates(rx, ry, rz, σ, σbar, α, ux, uy, uz, P, Yx, Yy, Yz)
    x, y, z, p = spherical_pml_rates(rx, ry, rz, σ, σbar, ux, uy, uz, P)
    return x - α * Yx, y - α * Yy, z - α * Yz, p - α * P
end

@inline function radial_field!(v, q, i, k, e, c, j, a, b, dt)
    @inbounds begin
        f, u = v.prof, v.aux
        dx, dy, dz, dp = radial_cfs_rates(f[i,e,1], f[i,e,2], f[i,e,3], f[i,e,4], f[i,e,5], v.shift.α,
                                         q[i,c,k], q[i,c+1,k], q[i,c+2,k],
                                         u[i,e,j], u[i,e,j+1], u[i,e,j+2], u[i,e,j+3])
        cfs_advance!(v, i, e, j,     a, b, dt, dp)
        cfs_advance!(v, i, e, j + 1, a, b, dt, dx)
        cfs_advance!(v, i, e, j + 2, a, b, dt, dy)
        cfs_advance!(v, i, e, j + 3, a, b, dt, dz)
        return dx, dy, dz
    end
end

@inline function cfs_node_3d!(v::CFSLocal{<:RadialShift}, q, i, k, e, a, b, dt)
    E = radial_field!(v, q, i, k, e, 1, 1, a, b, dt)
    H = radial_field!(v, q, i, k, e, 4, 5, a, b, dt)
    return E..., H...
end

@inline function local_rates!(v::CFSLocal, fx, fy, fH, q, k, ie, a, b, dt, t, ::Val{NP}) where {NP}
    e = Int(@inbounds v.slot[k])
    e == 0 && return nothing
    @inbounds @simd ivdep for i in 1:NP
        dx, dy, dh = cfs_node_2d!(v, q, i, k, e, a, b, dt)
        fx[i] += dx
        fy[i] += dy
        fH[i] += dh
    end
    return nothing
end

@inline function local_rates_3d!(v::CFSLocal, f1, f2, f3, f4, f5, f6, q, k, ie, a, b, dt, t, ::Val{NP}) where {NP}
    e = Int(@inbounds v.slot[k])
    e == 0 && return nothing
    @inbounds @simd ivdep for i in 1:NP
        d1, d2, d3, d4, d5, d6 = cfs_node_3d!(v, q, i, k, e, a, b, dt)
        f1[i] += d1; f2[i] += d2; f3[i] += d3
        f4[i] += d4; f5[i] += d5; f6[i] += d6
    end
    return nothing
end

@kernel function dg_cfs!(res, v, @Const(q), @Const(elements), a, b, dt)
    i, e = @index(Global, NTuple)
    @inbounds begin
        k = Int(elements[e])
        dx, dy, dh = cfs_node_2d!(v, q, i, k, e, a, b, dt)
        res[i, 1, k] += dt * dx
        res[i, 2, k] += dt * dy
        res[i, 3, k] += dt * dh
    end
end

@kernel unsafe_indices = true function dg3d_cfs!(res, ops, @Const(q), a, a_res, b, dt, Ntot, ::Val{NP}) where {NP}
    (; v, elements) = ops
    idx = @index(Global, Linear)
    @inbounds if idx ≤ Ntot
        e = (idx - 1) ÷ NP + 1
        i = idx - (e - 1) * NP
        k = Int(elements[e])
        rates = cfs_node_3d!(v, q, i, k, e, a, b, dt)
        for c in 1:6
            res[i, c, k] = iszero(a_res) ? dt * rates[c] : muladd(a_res, res[i, c, k], dt * rates[c])
        end
    end
end

function apply_cfs!(s::CPMLDGState, ws, info)
    T = eltype(ws.q)
    s.update!(ws.res, cfs_local(s), ws.q, s.elements, T(info.a), T(info.b), T(info.dt);
              ndrange = (size(ws.q, 1), length(s.elements)))
    return nothing
end

function apply_cfs!(s::Union{CPMLDG3DState,SphericalPMLDGState}, ws, info)
    T = eltype(ws.q)
    a = T(info.a)
    a_res = s.starts_stage[] ? a : one(T)
    Ntot = size(ws.q, 1) * length(s.elements)
    GC.@preserve s ws begin
        s.update!(ws.res, s.dev_ops.data, ws.q, a, a_res, T(info.b), T(info.dt), Ntot, s.vnp;
                  ndrange = 256 * cld(Ntot, 256))
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# With ADER_LTS (dgtd/element_series.jl): the variables of a node in the order of `aux`.

struct CFSMemory{D,Overlap,I,V,A,T}
    slot::I
    σ::V
    aux::A
    α::T
end
CFSMemory{D,Overlap}(slot::I, σ::V, aux::A, α::T) where {D,Overlap,I,V,A,T} = CFSMemory{D,Overlap,I,V,A,T}(slot, σ, aux, α)
Adapt.adapt_structure(to, v::CFSMemory{D,Overlap}) where {D,Overlap} =
    CFSMemory{D,Overlap}(Adapt.adapt(to, v.slot), Adapt.adapt(to, v.σ), Adapt.adapt(to, v.aux), v.α)

shifted_memory(s, ::Val{D}, shift::CartesianShift{T,Overlap}) where {D,T,Overlap} = CFSMemory{D,Overlap}(s.slot, s.σ, s.aux, shift.α)

@inline memory_slot(v::CFSMemory, k) = Int(@inbounds v.slot[k])
@inline nvariables(::CFSMemory{2,Overlap}) where {Overlap} = Val(Overlap ? 4 : 3)
@inline nvariables(::CFSMemory{3,Overlap}) where {Overlap} = Val(Overlap ? 12 : 6)
@inline node_constants(v::CFSMemory{2}, i, d) = @inbounds ((v.σ[i, 1, d], v.σ[i, 2, d]), v.α)
@inline node_constants(v::CFSMemory{3}, i, d) = @inbounds ((v.σ[i, d, 1], v.σ[i, d, 2], v.σ[i, d, 3]), v.α)
@inline node_memory(v::CFSMemory{2}, i, d) = ntuple(j -> @inbounds(v.aux[i, j, d]), nvariables(v))
@inline node_memory(v::CFSMemory{3}, i, d) = ntuple(j -> @inbounds(v.aux[i, d, j]), nvariables(v))
@inline function save_memory!(v::CFSMemory{D}, i, d, m) where {D}
    ntuple(j -> (@inbounds v.aux[i, D == 2 ? j : d, D == 2 ? d : j] = m[j]; nothing), nvariables(v))
    return nothing
end

@inline function node_rates(::CFSMemory{2,Overlap}, ((x, y), α), (Ex, Ey, Hz), m) where {Overlap}
    z = zero(α)
    dx, px, _ = @inbounds cfs_rates(y, z, x, α, Ex, m[1], z)
    dy, py, _ = @inbounds cfs_rates(x, z, y, α, Ey, m[2], z)
    dh, ph, qh = @inbounds cfs_rates(x, y, z, α, Hz, m[3], Overlap ? m[4] : z)
    return (dx, dy, dh), Overlap ? (px, py, ph, qh) : (px, py, ph)
end
@inline function node_rates(::CFSMemory{3,Overlap}, (σ, α), u, m) where {Overlap}
    rates = ntuple(Val(6)) do c
        a = mod1(c, 3)
        @inbounds cfs_rates(σ[mod1(a + 1, 3)], σ[mod1(a + 2, 3)], σ[a], α, u[c], m[c], Overlap ? m[c + 6] : zero(α))
    end
    part(j) = ntuple(c -> @inbounds(rates[c][j]), Val(6))
    return part(1), Overlap ? (part(2)..., part(3)...) : part(2)
end

struct RadialCFSMemory{I,V,A,T}
    slot::I
    prof::V
    aux::A
    α::T
end
Adapt.@adapt_structure RadialCFSMemory
shifted_memory(s, ::Val{3}, shift::RadialShift) = RadialCFSMemory(s.slot, s.prof, s.aux, shift.α)

@inline memory_slot(v::RadialCFSMemory, k) = Int(@inbounds v.slot[k])
@inline nvariables(::RadialCFSMemory) = Val(8)
@inline node_constants(v::RadialCFSMemory, i, d) = (ntuple(j -> @inbounds(v.prof[i, d, j]), Val(5)), v.α)
@inline node_memory(v::RadialCFSMemory, i, d) = ntuple(j -> @inbounds(v.aux[i, d, j]), Val(8))
@inline function save_memory!(v::RadialCFSMemory, i, d, m)
    ntuple(j -> (@inbounds v.aux[i, d, j] = m[j]; nothing), Val(8))
    return nothing
end
@inline function node_rates(::RadialCFSMemory, (f, α), u, m)
    dx, dy, dz, dp = @inbounds radial_cfs_rates(f..., α, u[1], u[2], u[3], m[1], m[2], m[3], m[4])
    ex, ey, ez, ep = @inbounds radial_cfs_rates(f..., α, u[4], u[5], u[6], m[5], m[6], m[7], m[8])
    return (dx, dy, dz, ex, ey, ez), (dp, dx, dy, dz, ep, ex, ey, ez)
end
