@doc raw"""
    SphericalPML(; center, inner_radius, outer_radius, reflection = 1e-6, order = 3, alpha = 0.0)

A spherical radial absorbing layer for 3D [`NodalDGTD`](@ref) scattering problems, spanning
`inner_radius` ≤ r ≤ `outer_radius` (m) around `center` (m). With radial stretching
``s_r(r) = 1 + σ(r)/(-iω)`` and azimuthal stretching ``s_θ(r) = 1 + \bar{σ}(r)/(-iω)``
where ``\bar{σ}(r) = r^{-1} \int_{r_0}^{r} σ(r')\,dr'`` and
``σ(r) = -(m + 1) \ln R / (2 n W) \, ((r - r_0)/W)^m``, where n is the index that the layer takes
from the media in it as in a [`CPML`](@ref), each vector field U ∈ {E, H} obeys

```math
∂_t \mathbf U = (\text{Maxwell curl}) - σ \mathbf U - \hat{\mathbf r}\big(2 d\, U_r + d^2 P_U\big),
\qquad ∂_t P_U = U_r - σ P_U,
```

with ``d = \bar{σ} - σ`` and ``U_r = \hat{\mathbf r} \cdot \mathbf U``. At the default shift of zero only two scalar
auxiliary variables ``(P_E, P_H)`` are stored per node. A positive `alpha` (rad/s) shifts both stretches by the
same constant in the Laplace domain. Each field then uses one scalar radial memory and
a three-component memory for the shifted correction.

A generated mesh has smaller elements in a thin layer, so a thick layer is less expensive. With two gold spheres inside, a layer
of 0.2 µm required 102,000 tetrahedra for the whole scene, compared with only 20,000 for a layer of 0.6 µm.
"""
struct SphericalPML <: AbstractTerm
    center::NTuple{3,Float64}
    inner_radius::Float64
    outer_radius::Float64
    reflection::Float64
    order::Float64
    alpha::Float64
end

SphericalPML(c, r0, r1, reflection, order) = SphericalPML(c, r0, r1, reflection, order, 0.0)

function SphericalPML(; center, inner_radius, outer_radius, reflection = 1e-6, order = 3, alpha = 0.0)
    length(center) == 3 || throw(ArgumentError("SphericalPML is 3D: give center = (x, y, z)"))
    c = (to_si(center[1], Length()), to_si(center[2], Length()), to_si(center[3], Length()))
    r0, r1 = to_si(inner_radius, Length()), to_si(outer_radius, Length())
    0 < r0 < r1 || throw(ArgumentError("SphericalPML needs 0 < inner_radius < outer_radius"))
    isfinite(order) && order ≥ 0 || throw(ArgumentError("PML order must be finite and nonnegative"))
    0 < reflection < 1 || throw(ArgumentError("SphericalPML reflection must lie between 0 and 1"))
    return SphericalPML(c, r0, r1, Float64(reflection), Float64(order), pml_shift(alpha))
end

acts_on(::SphericalPML) = ()

validate_term(::SphericalPML, model, grid::YeeGrid) =
    throw(ArgumentError("SphericalPML is available with 3D NodalDGTD only; use CPML with YeeFDTD"))

validate_term(::SphericalPML, model, m::DGMesh) =
    throw(ArgumentError("SphericalPML is 3D only; use CPML on 2D triangles"))

function validate_term(p::SphericalPML, model, m::DGMesh3D)
    count(t -> t isa SphericalPML, all_terms(model)) == 1 ||
        throw(ArgumentError("give at most one SphericalPML per model"))
    return nothing
end

"σ (internal units) at the outer face of a layer in vacuum."
wall_sigma(p::SphericalPML, u) = -(p.order + 1) * log(p.reflection) / (2 * internal(u, p.outer_radius - p.inner_radius, Length()))

"The index of the layer on a mesh: see [`CPML`](@ref)."
function layer_index(p::SphericalPML, m::DGMesh3D, u)
    inside(k) = any(n -> spherical_pml_profile(p, m.x[n, k], m.y[n, k], m.z[n, k], 1.0, u)[4] > 0, 1:nnodes(m))
    return layer_index(m.media[unique(m.medium[k] for k in 1:nelements(m) if inside(k))])
end

"Evaluate unit radial vector, σ, and running mean σ̄ at internal coordinates (x, y, z) of a layer with the index n."
function spherical_pml_profile(p::SphericalPML, x, y, z, n, u::OpticalUnits)
    cx, cy, cz = (internal(u, v, Length()) for v in p.center)
    r0, r1 = internal(u, p.inner_radius, Length()), internal(u, p.outer_radius, Length())
    W = r1 - r0
    dx, dy, dz = x - cx, y - cy, z - cz
    r = sqrt(dx * dx + dy * dy + dz * dz)
    r > r0 + 1e-9 * W || return (0.0, 0.0, 0.0, 0.0, 0.0)
    ρ = clamp((r - r0) / W, 0.0, 1.0)
    m = p.order
    σmax = -(m + 1) * log(p.reflection) / (2W) / n
    σ = σmax * ρ^m
    σbar = σmax * ρ^(m + 1) * W / ((m + 1) * r)
    return (dx / r, dy / r, dz / r, σ, σbar)
end

struct SphericalPMLDGState{L,S,I,V,K,F,O}
    layout::L
    vnp::S
    elements::I         # host Int32 list kept in elements_host; device Int32 list here
    elements_host::Vector{Int32}
    slot::I             # position of each element among PML elements, or 0
    prof::V             # npad × Kp × 5: rx, ry, rz, σ, σbar
    aux::V              # npad × Kp × (2 or 8)
    r::V                # Runge–Kutta register for aux
    starts_stage::Base.RefValue{Bool}
    shift::F
    dev_ops::O          # KernelOps: pre-adapted device views
    update!::K
end

dg_active_elements(s::SphericalPMLDGState, K::Int) = s.elements_host
supports_starts_stage(::SphericalPMLDGState) = true
set_starts_stage!(s::SphericalPMLDGState, flag::Bool) = (s.starts_stage[] = flag; nothing)

function instantiate_term(p::SphericalPML, part::DGMesh3D, ctx)
    T, backend, u, m = field_type(ctx.precision), ctx.backend, ctx.units, whole(part)
    Np, index = nnodes(m), layer_index(p, m, u)
    elements = Int32[]
    prof_list = Float64[]
    for k in 1:nelements(m)
        any_in = false
        for n in 1:Np
            _, _, _, σ, _ = spherical_pml_profile(p, m.x[n, k], m.y[n, k], m.z[n, k], index, u)
            if σ > 0
                any_in = true
                break
            end
        end
        any_in || continue
        is_dispersive(m.media[m.medium[k]]) && throw(ArgumentError(
            "tetrahedron $k holds the $(m.media[m.medium[k]]) inside SphericalPML; keep dispersive media out of the layer"))
        push!(elements, Int32(k))
        for n in 1:Np
            append!(prof_list, spherical_pml_profile(p, m.x[n, k], m.y[n, k], m.z[n, k], index, u))
        end
    end
    raw = reshape(prof_list, 5, Np, :)[:, :, own_places(part, elements)]
    elements = Int32.(own_elements(part, elements))
    Kp = length(elements)
    prof = zeros(m.npad, Kp, 5)
    if Kp > 0
        for c in 1:5, e in 1:Kp, n in 1:Np
            prof[n, e, c] = raw[c, n, e]
        end
    end
    slot = zeros(Int32, nelements(part))
    for (e, k) in enumerate(elements)
        slot[k] = Int32(e)
    end
    shift = iszero(p.alpha) ? nothing : RadialShift(internal_shift(p, u, T))
    naux = isnothing(shift) ? 2 : 8
    kernel = isnothing(shift) ? dg3d_spherical_pml!(backend, 256) : dg3d_cfs!(backend, 256)
    layout = dg_layout(backend)
    el_dev = to_device(backend, elements)
    slot_dev = to_device(backend, slot)
    prof_dev = to_device(backend, T.(prof))
    aux_dev = device_zeros(backend, T, m.npad, Kp, naux)
    r_dev = device_zeros(backend, T, m.npad, ctx.local_steps ? 0 : Kp, naux)
    dev_ops = KernelOps(layout isa NodeKernels ?
        (isnothing(shift) ?
            device_view(backend, (; aux = aux_dev, r = r_dev, elements = el_dev, prof = prof_dev)) :
            device_view(backend, (; v = CFSLocal(shift, slot_dev, prof_dev, aux_dev, r_dev), elements = el_dev))) :
        nothing)
    return SphericalPMLDGState(layout, Val(m.npad), el_dev, elements,
                               slot_dev, prof_dev, aux_dev, r_dev, Ref(false), shift, dev_ops, kernel)
end

@inline function spherical_pml_rates(rx, ry, rz, σ, σbar, u1, u2, u3, P)
    d = σbar - σ
    ur = rx * u1 + ry * u2 + rz * u3
    v = 2 * d * ur + d * d * P
    return (-(σ * u1 + rx * v), -(σ * u2 + ry * v), -(σ * u3 + rz * v), ur - σ * P)
end

struct SphericalPMLLocal{I,V}
    slot::I
    prof::V
    aux::V
    r::V
end
Adapt.@adapt_structure SphericalPMLLocal

dg_local(s::SphericalPMLDGState{ElementKernels}) =
    isnothing(s.shift) ? SphericalPMLLocal(s.slot, s.prof, s.aux, s.r) : cfs_local(s)

@inline function local_rates_3d!(v::SphericalPMLLocal, f1, f2, f3, f4, f5, f6, q, k, ie, a, b, dt, t, ::Val{NP}) where {NP}
    @inbounds begin
        e = Int(v.slot[k])
        e == 0 && return nothing
        prof, aux, reg = v.prof, v.aux, v.r
        @simd ivdep for i in 1:NP
            rx, ry, rz, σ, σbar = prof[i, e, 1], prof[i, e, 2], prof[i, e, 3], prof[i, e, 4], prof[i, e, 5]
            d1, d2, d3, dPe = spherical_pml_rates(rx, ry, rz, σ, σbar, q[i, 1, k], q[i, 2, k], q[i, 3, k], aux[i, e, 1])
            d4, d5, d6, dPh = spherical_pml_rates(rx, ry, rz, σ, σbar, q[i, 4, k], q[i, 5, k], q[i, 6, k], aux[i, e, 2])
            f1[i] += d1; f2[i] += d2; f3[i] += d3
            f4[i] += d4; f5[i] += d5; f6[i] += d6
            re = muladd(a, reg[i, e, 1], dt * dPe)
            rh = muladd(a, reg[i, e, 2], dt * dPh)
            reg[i, e, 1], reg[i, e, 2] = re, rh
            aux[i, e, 1] = muladd(b, re, aux[i, e, 1])
            aux[i, e, 2] = muladd(b, rh, aux[i, e, 2])
        end
    end
    return nothing
end

@kernel unsafe_indices = true function dg3d_spherical_pml!(res, ops, @Const(q),
                                                           a, a_res, b, dt, Ntot, ::Val{NP}) where {NP}
    (; aux, r, elements, prof) = ops
    reg = r
    idx = @index(Global, Linear)
    @inbounds if idx ≤ Ntot
        e = (idx - 1) ÷ NP + 1
        i = idx - (e - 1) * NP
        k = Int(elements[e])
        rx, ry, rz, σ, σbar = prof[i, e, 1], prof[i, e, 2], prof[i, e, 3], prof[i, e, 4], prof[i, e, 5]
        Pe, Ph = aux[i, e, 1], aux[i, e, 2]
        d1, d2, d3, dPe = spherical_pml_rates(rx, ry, rz, σ, σbar, q[i, 1, k], q[i, 2, k], q[i, 3, k], Pe)
        d4, d5, d6, dPh = spherical_pml_rates(rx, ry, rz, σ, σbar, q[i, 4, k], q[i, 5, k], q[i, 6, k], Ph)
        z = zero(a)
        if a_res == z
            res[i, 1, k] = dt * d1; res[i, 2, k] = dt * d2; res[i, 3, k] = dt * d3
            res[i, 4, k] = dt * d4; res[i, 5, k] = dt * d5; res[i, 6, k] = dt * d6
        else
            res[i, 1, k] = muladd(a_res, res[i, 1, k], dt * d1)
            res[i, 2, k] = muladd(a_res, res[i, 2, k], dt * d2)
            res[i, 3, k] = muladd(a_res, res[i, 3, k], dt * d3)
            res[i, 4, k] = muladd(a_res, res[i, 4, k], dt * d4)
            res[i, 5, k] = muladd(a_res, res[i, 5, k], dt * d5)
            res[i, 6, k] = muladd(a_res, res[i, 6, k], dt * d6)
        end
        re = a == z ? dt * dPe : muladd(a, reg[i, e, 1], dt * dPe)
        rh = a == z ? dt * dPh : muladd(a, reg[i, e, 2], dt * dPh)
        reg[i, e, 1], reg[i, e, 2] = re, rh
        aux[i, e, 1] = muladd(b, re, Pe)
        aux[i, e, 2] = muladd(b, rh, Ph)
    end
end

function apply_term!(s::SphericalPMLDGState{NodeKernels}, ws, ::RKStage, info)
    isempty(s.elements) && return nothing
    isnothing(s.shift) || return apply_cfs!(s, ws, info)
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

# With ADER_LTS (dgtd/element_series.jl).

struct SphericalPMLMemory{I,V}
    slot::I
    prof::V
    aux::V
end
Adapt.@adapt_structure SphericalPMLMemory

series_memory(s::SphericalPMLDGState) = isnothing(s.shift) ? SphericalPMLMemory(s.slot, s.prof, s.aux) : shifted_memory(s, Val(3), s.shift)

@inline memory_slot(v::SphericalPMLMemory, k) = Int(@inbounds v.slot[k])
@inline nvariables(::SphericalPMLMemory) = Val(2)
@inline node_constants(v::SphericalPMLMemory, i, d) = ntuple(j -> @inbounds(v.prof[i, d, j]), Val(5))
@inline node_memory(v::SphericalPMLMemory, i, d) = @inbounds (v.aux[i, d, 1], v.aux[i, d, 2])
@inline function save_memory!(v::SphericalPMLMemory, i, d, m)
    @inbounds v.aux[i, d, 1], v.aux[i, d, 2] = m
    return nothing
end
@inline function node_rates(::SphericalPMLMemory, (rx, ry, rz, σ, σbar), (E1, E2, E3, H1, H2, H3), (P, Q))
    d1, d2, d3, ∂P = spherical_pml_rates(rx, ry, rz, σ, σbar, E1, E2, E3, P)
    d4, d5, d6, ∂Q = spherical_pml_rates(rx, ry, rz, σ, σbar, H1, H2, H3, Q)
    return (d1, d2, d3, d4, d5, d6), (∂P, ∂Q)
end

"Whether the 3D point (x, y, z) (m) lies inside a SphericalPML of `model`."
function inside_spherical_pml(model, x, y, z)
    for t in all_terms(model)
        t isa SphericalPML || continue
        dx, dy, dz = x - t.center[1], y - t.center[2], z - t.center[3]
        sqrt(dx * dx + dy * dy + dz * dz) > t.inner_radius + 1e-9 * (t.outer_radius - t.inner_radius) && return true
    end
    return false
end
