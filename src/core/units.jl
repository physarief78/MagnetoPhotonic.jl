# The unit firewall. Users give SI values (or Unitful quantities); `to_si` turns every
# input into an SI Float64, `internal` converts to solver units in `instantiate_term`,
# and `si` converts results back in the monitors. Nothing else converts units.

"Physical dimension of a value, used to pick its unit."
abstract type Dimension end

struct Length <: Dimension end
struct Time <: Dimension end
struct Rate <: Dimension end            # angular frequencies and damping rates, rad/s
struct ElectricField <: Dimension end
struct MagneticField <: Dimension end
struct EnergyDensity <: Dimension end
struct PowerDensity <: Dimension end
struct EnergyPerArea <: Dimension end   # energy of a 1D simulation, per unit cross-section
struct HeatCapacity <: Dimension end    # volumetric, J m⁻³ K⁻¹

"""
    OpticalUnits(; L₀ = 1e-6, E₀ = 1.0)

The units inside the solver: length `L₀` (m) and electric field `E₀` (V/m), with
c₀ = ε₀ = μ₀ = 1. Every other unit follows:

| Quantity                 | Unit            | Value for L₀ = 1 µm, E₀ = 1 V/m |
|:------------------------ |:--------------- |:------------------------------- |
| time                     | L₀ / c₀         | 3.33564 fs                      |
| angular frequency, rate  | c₀ / L₀         | 2.99792 × 10¹⁴ rad/s            |
| magnetic field           | E₀ / Z₀         | 2.65442 × 10⁻³ A/m              |
| energy density           | ε₀ E₀²          | 8.85419 × 10⁻¹² J/m³            |
| power density            | ε₀ E₀² c₀ / L₀  | 2654.42 W/m³                    |
| energy per area (1D)     | ε₀ E₀² L₀       | 8.85419 × 10⁻¹⁸ J/m²            |
| heat capacity            | ε₀ E₀² per K    | 8.85419 × 10⁻¹² J m⁻³ K⁻¹       |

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
unit_scale(u::OpticalUnits, ::ElectricField) = u.E₀
unit_scale(u::OpticalUnits, ::MagneticField) = u.E₀ / Z₀
unit_scale(u::OpticalUnits, ::EnergyDensity) = ε₀ * u.E₀^2
unit_scale(u::OpticalUnits, ::PowerDensity) = ε₀ * u.E₀^2 * c₀ / u.L₀
unit_scale(u::OpticalUnits, ::EnergyPerArea) = ε₀ * u.E₀^2 * u.L₀
unit_scale(u::OpticalUnits, ::HeatCapacity) = ε₀ * u.E₀^2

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

"""
    to_si(x, dimension)

Turn a user input into an SI `Float64`. A plain number is taken to be SI already. With
Unitful loaded, a quantity is converted and its dimension checked.
"""
to_si(x::Real, ::Dimension) = Float64(x)
