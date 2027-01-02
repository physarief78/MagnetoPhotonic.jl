# The unit firewall. Users give SI values (or Unitful quantities); `to_si` turns every
# input into an SI Float64, `internal` converts to solver units in `instantiate_term`,
# and `si` converts results back in the monitors. Nothing else converts units.

"""
    Dimension

The physical dimension of a value, which determines its unit in [`internal`](@ref), [`si`](@ref) and [`to_si`](@ref), as
in `si(units, x, Length())`.
"""
abstract type Dimension end

"Length, m."
struct Length <: Dimension end
"Time, s."
struct Time <: Dimension end
"Angular frequency or damping rate, rad/s."
struct Rate <: Dimension end
"Wavenumber, rad/m."
struct Wavenumber <: Dimension end
"Electric field, V/m."
struct ElectricField <: Dimension end
"Magnetic field H, A/m."
struct MagneticField <: Dimension end
"Magnetic flux density B, T."
struct FluxDensity <: Dimension end
"Energy per volume, J/m³."
struct EnergyDensity <: Dimension end
"Power per volume, W/m³."
struct PowerDensity <: Dimension end
"Energy per area, J/m²: the energy of a 1D simulation."
struct EnergyPerArea <: Dimension end
"Energy per length, J/m: the energy of a 2D simulation."
struct EnergyPerLength <: Dimension end
"Energy, J."
struct Energy <: Dimension end
"Heat capacity per volume, J m⁻³ K⁻¹."
struct HeatCapacity <: Dimension end
"Electric dipole moment, C m."
struct DipoleMoment <: Dimension end

"""
    OpticalUnits(; L₀ = 1e-6, E₀ = 1.0)

The units used inside the solver: length `L₀` (m) and electric field `E₀` (V/m), with c₀ =
ε₀ = μ₀ = 1. All other units follow from them:

| Quantity                 | Unit            | Value for L₀ = 1 µm, E₀ = 1 V/m |
|:------------------------ |:--------------- |:------------------------------- |
| time                     | L₀ / c₀         | 3.33564 fs                      |
| angular frequency, rate  | c₀ / L₀         | 2.99792 × 10¹⁴ rad/s            |
| wavenumber               | 1 / L₀          | 10⁶ rad/m                       |
| magnetic field           | E₀ / Z₀         | 2.65442 × 10⁻³ A/m              |
| magnetic flux density    | E₀ / c₀         | 3.33564 × 10⁻⁹ T                |
| energy density           | ε₀ E₀²          | 8.85419 × 10⁻¹² J/m³            |
| power density            | ε₀ E₀² c₀ / L₀  | 2654.42 W/m³                    |
| energy per area (1D)     | ε₀ E₀² L₀       | 8.85419 × 10⁻¹⁸ J/m²            |
| energy per length (2D)   | ε₀ E₀² L₀²      | 8.85419 × 10⁻²⁴ J/m             |
| energy (3D)              | ε₀ E₀² L₀³      | 8.85419 × 10⁻³⁰ J               |
| heat capacity            | ε₀ E₀² per K    | 8.85419 × 10⁻¹² J m⁻³ K⁻¹       |
| dipole moment            | ε₀ E₀ L₀³       | 8.85419 × 10⁻³⁰ C m             |

With E₀ = 1 V/m an internal field equals the SI field in V/m.
"""
struct OpticalUnits
    L₀::Float64
    E₀::Float64
end
OpticalUnits(; L₀ = 1e-6, E₀ = 1.0) = OpticalUnits(to_si(L₀, Length()), to_si(E₀, ElectricField()))

"""
    unit_scale(units, dimension)

The SI value of one internal unit of `dimension`.
"""
unit_scale(u::OpticalUnits, ::Length) = u.L₀
unit_scale(u::OpticalUnits, ::Time) = u.L₀ / c₀
unit_scale(u::OpticalUnits, ::Rate) = c₀ / u.L₀
unit_scale(u::OpticalUnits, ::Wavenumber) = 1 / u.L₀
unit_scale(u::OpticalUnits, ::ElectricField) = u.E₀
unit_scale(u::OpticalUnits, ::MagneticField) = u.E₀ / Z₀
unit_scale(u::OpticalUnits, ::FluxDensity) = u.E₀ / c₀
unit_scale(u::OpticalUnits, ::EnergyDensity) = ε₀ * u.E₀^2
unit_scale(u::OpticalUnits, ::PowerDensity) = ε₀ * u.E₀^2 * c₀ / u.L₀
unit_scale(u::OpticalUnits, ::EnergyPerArea) = ε₀ * u.E₀^2 * u.L₀
unit_scale(u::OpticalUnits, ::EnergyPerLength) = ε₀ * u.E₀^2 * u.L₀^2
unit_scale(u::OpticalUnits, ::Energy) = ε₀ * u.E₀^2 * u.L₀^3
unit_scale(u::OpticalUnits, ::HeatCapacity) = ε₀ * u.E₀^2
unit_scale(u::OpticalUnits, ::DipoleMoment) = ε₀ * u.E₀ * u.L₀^3

"The dimension of an energy in an N-dimensional simulation: per area in 1D, per length in 2D."
energy_dimension(N) = N == 1 ? EnergyPerArea() : N == 2 ? EnergyPerLength() : Energy()

"""
    internal(units, x, dimension)

Convert the SI value `x` to internal units.
"""
internal(u::OpticalUnits, x, d::Dimension) = x / unit_scale(u, d)

"""
    si(units, x, dimension)

Convert the internal value `x` to SI units.
"""
si(u::OpticalUnits, x, d::Dimension) = x * unit_scale(u, d)

"The coordinates (m) of a point given as numbers or lengths, one per axis; a bare number in 1D."
point_si(r) = Float64[to_si(x, Length()) for x in (r isa Tuple || r isa AbstractVector ? r : (r,))]

"""
    to_si(x, dimension)

Convert a user input to an SI `Float64`, or a complex amplitude to a `ComplexF64`. A plain number
is assumed to be in SI units. With Unitful loaded, a quantity is converted and its dimension is
checked.
"""
to_si(x::Real, ::Dimension) = Float64(x)
to_si(x::Complex, ::Dimension) = ComplexF64(x)
