# Energies of a magnetization, and the field that each exerts on it. An energy gives its density F for
# the unit vector m = M/M_s, and the field follows by automatic differentiation,
#
#     B = −(1/M_s) ∂F/∂m,
#
# so a new energy needs one formula and no derivative by hand.

"""
    MagneticEnergy

An energy of the magnetization of a [`DynamicLLG`](@ref): [`Zeeman`](@ref), [`UniaxialAnisotropy`](@ref),
[`Exchange`](@ref), or a user-defined one. A new energy is a struct of numbers with one method

    energy_density(e, m, M_s)                  # J/m³

for the unit vector m = (mˣ, mʸ, mᶻ) and the saturation magnetization ``M_s`` (A/m). An energy that couples
neighbouring cells instead defines

    couples_cells(::MyEnergy) = true
    energy_density(e, m, m′, r, M_s)           # J/m³

where m′ is the magnetization at the distance r = (x, y, z) (m) from m. The effective field is obtained by
automatic differentiation of this formula. A cubic anisotropy, for example, is defined as follows:

```julia
struct CubicAnisotropy <: MagnetoPhotonic.MagneticEnergy
    K::Float64
end
MagnetoPhotonic.energy_density(e::CubicAnisotropy, m, M_s) =
    e.K * (m[1]^2 * m[2]^2 + m[2]^2 * m[3]^2 + m[3]^2 * m[1]^2)
```
"""
abstract type MagneticEnergy end

"""
    couples_cells(energy) -> Bool

Whether the energy couples the magnetizations of neighbouring cells. False by default.
"""
couples_cells(::MagneticEnergy) = false

"""
    energy_density(energy, m, M_s)
    energy_density(energy, m, m′, r, M_s)

The density (J/m³) of a [`MagneticEnergy`](@ref) at the magnetization m, or between m and m′ at the distance r.
"""
function energy_density end

"""
    Zeeman(B)

The energy ``F = -M_s\\, m · B`` in a constant external field `B = (Bˣ, Bʸ, Bᶻ)` (T), which the fields of the simulation
do not include.
"""
struct Zeeman <: MagneticEnergy
    field::NTuple{3,Float64}
    Zeeman(B) = new(three_numbers(B, FluxDensity(), "the field of Zeeman"))
end
@inline energy_density(e::Zeeman, m, M_s) = -M_s * dot3(m, e.field)

"""
    UniaxialAnisotropy(K; axis)

The energy ``F = K [1 - (m · u)^2]`` with `K` in J/m³. The `axis` u is `:x`, `:y`, `:z` or a vector. For K > 0 it is the easy
axis, for K < 0 the hard one.
"""
struct UniaxialAnisotropy <: MagneticEnergy
    K::Float64
    axis::NTuple{3,Float64}
    # Re-normalizing an already normalized axis can change the last bit on restart.
    function UniaxialAnisotropy(::Val{:normalized}, K::Float64, axis::NTuple{3,Float64})
        isfinite(K) && isapprox(norm(axis), 1.0; rtol = 8eps(Float64)) ||
            throw(ArgumentError("invalid normalized anisotropy axis or energy"))
        new(K, axis)
    end
    UniaxialAnisotropy(K; axis) = new(finite(to_si(K, EnergyDensity()), "K of UniaxialAnisotropy"), direction(axis, "the axis of UniaxialAnisotropy"))
end
@inline energy_density(e::UniaxialAnisotropy, m, M_s) = e.K * (1 - dot3(m, e.axis)^2)

"""
    Exchange(A)

The energy ``F = A\\, |∇m|^2`` with the exchange stiffness `A` in J/m. Neighbouring cells take it from their difference; at the
surface of the magnet the slope of m is zero.
"""
struct Exchange <: MagneticEnergy
    A::Float64
    Exchange(A) = new(finite(to_si(A, EnergyPerLength()), "A of Exchange"))
end
couples_cells(::Exchange) = true
@inline energy_density(e::Exchange, m, m′, r, M_s) = (δ = m .- m′; e.A * dot3(δ, δ) / dot3(r, r))

function finite(x, name)
    isfinite(x) || throw(ArgumentError("$name must be finite; got $x"))
    return x
end
function three_numbers(v, dimension, name)
    v isa Union{Tuple,AbstractVector} && length(v) == 3 || throw(ArgumentError("$name needs three components (x, y, z); got $v"))
    return ntuple(i -> finite(to_si(v[i], dimension), name), 3)
end

"The unit vector along `:x`, `:y`, `:z` or a vector."
function direction(axis, name)
    axis isa Symbol && return ntuple(a -> a == axis_index(axis) ? 1.0 : 0.0, 3)
    axis isa Union{Tuple,AbstractVector} && length(axis) == 3 && all(x -> x isa Real && isfinite(x), axis) && !all(iszero, axis) ||
        throw(ArgumentError("$name needs :x, :y, :z or three numbers that are not all zero; got $axis"))
    return Tuple(Float64.(axis)) ./ norm(axis)
end

# Sums over the energies of a magnet, for the numbers m or for the dual numbers of the derivative.
@inline local_energy(::Tuple{}, m, M_s) = zero(m[1])
@inline function local_energy(energies::Tuple, m, M_s)
    e = first(energies)
    here = couples_cells(e) ? zero(m[1]) : energy_density(e, m, M_s)
    return here + local_energy(Base.tail(energies), m, M_s)
end
@inline joint_energy(::Tuple{}, m, m′, r, M_s) = zero(m[1])
@inline function joint_energy(energies::Tuple, m, m′, r, M_s)
    e = first(energies)
    here = couples_cells(e) ? energy_density(e, m, m′, r, M_s) : zero(m[1])
    return here + joint_energy(Base.tail(energies), m, m′, r, M_s)
end

"Tag for the inner dual numbers that turn a MagneticEnergy into an effective field."
struct EnergyTag end

# Keep EnergyTag outside any outer ForwardDiff.Tag when differentiating energy fields.
ForwardDiff.:≺(::Type{<:ForwardDiff.Tag}, ::Type{EnergyTag}) = true
ForwardDiff.:≺(::Type{EnergyTag}, ::Type{<:ForwardDiff.Tag}) = false

"The gradient of f at the three numbers m, by forward differentiation."
@inline function gradient(f::F, m::NTuple{3,T}) where {F,T}
    y = f((Dual{EnergyTag}(m[1], one(T), zero(T), zero(T)),
           Dual{EnergyTag}(m[2], zero(T), one(T), zero(T)),
           Dual{EnergyTag}(m[3], zero(T), zero(T), one(T))))
    return slopes(y, T)
end
@inline slopes(y::Dual{EnergyTag}, ::Type{T}) where {T} = (partials(y, 1), partials(y, 2), partials(y, 3))
@inline slopes(y, ::Type{T}) where {T} = (zero(T), zero(T), zero(T))              # no energy depends on m

"Analytic effective fields for built-in energies, falling back to ForwardDiff for custom MagneticEnergy types."
@inline _zero_field(::Type{T}) where {T} = (z = zero(T); (z, z, z))
@inline local_energy_field(e::Zeeman, m::NTuple{3,T}, M_s) where {T} =
    (z = zero(T); (z + e.field[1], z + e.field[2], z + e.field[3]))
@inline local_energy_field(e::UniaxialAnisotropy, m::NTuple{3,T}, M_s) where {T} =
    (2 * e.K / M_s * dot3(m, e.axis)) .* e.axis
@inline local_energy_field(e::MagneticEnergy, m::NTuple{3,T}, M_s) where {T} =
    couples_cells(e) ? _zero_field(T) : gradient(x -> energy_density(e, x, M_s), m) ./ -M_s

@inline joint_energy_field(e::Exchange, m::NTuple{3,T}, m′, r, M_s) where {T} =
    (2 * e.A / (M_s * dot3(r, r))) .* (m′ .- m)
@inline joint_energy_field(e::MagneticEnergy, m::NTuple{3,T}, m′, r, M_s) where {T} =
    couples_cells(e) ? gradient(x -> energy_density(e, x, m′, r, M_s), m) ./ -M_s : _zero_field(T)

"The field (T) of the energies of a cell by itself on its magnetization m."
@inline local_field(::Tuple{}, m::NTuple{3,T}, M_s) where {T} = _zero_field(T)
@inline local_field(energies::Tuple, m, M_s) =
    local_energy_field(first(energies), m, M_s) .+ local_field(Base.tail(energies), m, M_s)

"The field (T) of the energies that join m with m′ at the distance r (m)."
@inline joint_field(::Tuple{}, m::NTuple{3,T}, m′, r, M_s) where {T} = _zero_field(T)
@inline joint_field(energies::Tuple, m, m′, r, M_s) =
    joint_energy_field(first(energies), m, m′, r, M_s) .+ joint_field(Base.tail(energies), m, m′, r, M_s)
