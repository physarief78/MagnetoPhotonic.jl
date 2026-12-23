@doc raw"""
    VoigtGyrotropy(; magnetization)

The magneto-optic response of a magnetized medium: the magnetization m turns the current of
every [`Drude`](@ref) and [`Lorentz`](@ref) pole that has an `omega_c` about itself,

```math
∂_t P = J, \qquad ∂_t J = S E - ω_0^2 P - γ J + ω_c\, m × J .
```

m × J does no work, so the poles keep the energy and the loss they have without it
([`DispersivePoles`](@ref)), and no choice of `omega_c` lets a medium give energy to the
field. In the plane normal to a unit vector m = ẑ, the circular components
``E_± = E_x ± i E_y`` of fields varying as ``e^{-iωt}`` see
``χ_± = S / (ω_0^2 - ω^2 - iγω ∓ ω ω_c)``; [`permittivity`](@ref)`(medium, ω, m)` is the whole
tensor.

`magnetization` = (mˣ, mʸ, mᶻ) is the same everywhere and constant in time, in units of the
one that `omega_c` belongs to. This term runs with [`NodalDGTD`](@ref), in 2D with m along z.
"""
struct VoigtGyrotropy <: AbstractTerm
    magnetization::NTuple{3,Float64}
    function VoigtGyrotropy(; magnetization)
        length(magnetization) == 3 && all(isfinite, magnetization) ||
            throw(ArgumentError("magnetization needs three finite components (mˣ, mʸ, mᶻ); got $magnetization"))
        return new(Tuple(Float64.(magnetization)))
    end
end

acts_on(::VoigtGyrotropy) = ()

validate_term(::VoigtGyrotropy, model, ::YeeGrid) =
    throw(ArgumentError("VoigtGyrotropy runs with NodalDGTD only"))

function validate_term(t::VoigtGyrotropy, model, m::AbstractDGMesh{D}) where {D}
    D == 3 || iszero(t.magnetization[1]) && iszero(t.magnetization[2]) || throw(ArgumentError(
        "a 2D NodalDGTD mesh holds Eˣ and Eʸ only: the magnetization of VoigtGyrotropy must point along z; got $(t.magnetization)"))
    count(x -> x isa VoigtGyrotropy, all_terms(model)) == 1 || throw(ArgumentError("a model takes one VoigtGyrotropy"))
    any(is_gyrotropic, mesh_media(m)) || throw(ArgumentError(
        "no medium of the scene has a pole with omega_c for VoigtGyrotropy to act on; give one to Drude or Lorentz"))
    return nothing
end

is_gyrotropic(m::Medium) = any(p -> !iszero(gyration(p)), m.poles)

# The poles read m themselves; this term changes no field.
struct VoigtGyrotropyState end
instantiate_term(::VoigtGyrotropy, grid, ctx) = VoigtGyrotropyState()
changes_inside(::VoigtGyrotropyState, box) = false
runs_at(::VoigtGyrotropyState, phase) = false

"The magnetization of the [`VoigtGyrotropy`](@ref) among the terms, or nothing."
function magnetization(terms)
    i = findfirst(t -> t isa VoigtGyrotropy, terms)
    return i === nothing ? nothing : terms[i].magnetization
end

"ω_c m of each pole in internal units, poles × media on the host, or nothing without a [`VoigtGyrotropy`](@ref) among the terms."
function gyration_table(media, T, units, terms)
    m = magnetization(terms)
    m === nothing && return nothing
    table = fill((zero(T), zero(T), zero(T)), max(1, maximum(md -> length(md.poles), media; init = 0)), length(media))
    for (id, md) in enumerate(media), (p, law) in enumerate(md.poles)
        table[p, id] = map(x -> T(gyration(law) * unit_scale(units, Time()) * x), m)
    end
    return table
end

"""
    turning(gyration, p, md, J) -> ω_c m × J

How the magnetization turns the current J of pole p of the medium md; `nothing` without one
(`gyration = nothing`). `turned(∂J, G, c)` adds its component c to ∂ₜJ.
"""
@inline turning(gyration, p, md, J) = cross3(@inbounds(gyration[p, md]), J)
@inline turning(::Nothing, p, md, J) = nothing
@inline turned(∂J, G::Tuple, c) = ∂J + @inbounds G[c]
@inline turned(∂J, ::Nothing, c...) = ∂J

"The same for the nodes i = 1…N of an element at once, whose currents are J(i): an N × 3 matrix."
@inline function turning(gyration, p, md, J::F, ::Val{N}) where {F<:Function,N}
    ω = @inbounds gyration[p, md]
    G = WorkMatrix{N,3,eltype(ω)}(undef)
    @inbounds @simd ivdep for i in 1:N
        G[i, 1], G[i, 2], G[i, 3] = cross3(ω, J(i))
    end
    return G
end
@inline turning(::Nothing, p, md, J::F, ::Val{N}) where {F<:Function,N} = nothing
@inline turned(∂J, G::WorkMatrix, i, c) = ∂J + @inbounds G[i, c]
