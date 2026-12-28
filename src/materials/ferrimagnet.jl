# A ferrimagnet with two sublattices: its parameters and its equilibrium. The dynamics are in
# terms/four_temperature_llb.jl.

const k_B = 1.380649e-23            # J/K
const μ_B = 9.2740100783e-24        # A m²
const γ_e = 1.76085963023e11        # gyromagnetic ratio of the electron, rad/(s T)

@doc raw"""
    Ferrimagnet(; …)

The magnetic and thermal parameters of a ferrimagnet for [`FourTemperatureLLB`](@ref). It has two
sublattices with antiparallel magnetizations: the transition metal (TM, here FeCo) and the rare
earth (RE, here Gd). A pair of values belongs to (TM, RE). The defaults describe GdFeCo.

| Keyword | Symbol | Default | |
|:--------|:-------|:--------|:--|
| `curie_temperature` | ``T_C`` | 540 K | |
| `ambient_temperature` | ``T_0`` | 300 K | of the substrate, and of the magnet at the start |
| `electron_heat` | ``γ_e`` | 300 J m⁻³ K⁻² | the electrons hold ``γ_e T_e^2/2`` |
| `lattice_heat` | ``C_l`` | 2.3e6 J m⁻³ K⁻¹ | |
| `spin_heat` | ``C_{s,i}`` | (5e4, 2e4) J m⁻³ K⁻¹ | |
| `electron_lattice` | ``G_{el}`` | 6e17 W m⁻³ K⁻¹ | |
| `demagnetization_time` | ``τ_i`` | (100, 430) fs | also sets the electron–spin coupling ``G_{es,i} = C_{s,i}/τ_i`` |
| `recovery_time` | ``τ_{r,i}`` | (2.8, 3.2) ps | the fastest growth of ``\|m_i\|`` |
| `cooling_time` | ``τ_\mathrm{sub}`` | 50 ps | of the lattice into the substrate |
| `saturation` | ``M_{s,i}`` | (1.10e6, 0.55e6) A/m | |
| `moment` | ``μ_i`` | (1.92, 7.63) μ_B | of one atom |
| `spin` | ``S_i`` | (1, 7/2) | |
| `damping` | ``α_i`` | (0.05, 0.05) | |
| `exchange` | ``J_\mathrm{TM}, J_\mathrm{RE}, J_\mathrm{TM,RE}`` | (3.46, 1.389, −4.77) × 10⁻²¹ J | per neighbour, of 12 |
| `anisotropy` | ``K_i`` | (1.9e4, 1.9e4) J/m³ | along the easy axis |
| `optical_weight` | ``w_i`` | (1, 0.3) | the shares of the sublattices in the magneto-optic response |
| `switching` | | `true` | the calibrated switching rule |

The heat constants are those of J. Gorchon et al., Phys. Rev. B 94, 184406 (2016), the times and
moments those of I. Radu et al., Nature 472, 205 (2011). The recovery times and the switching
rule are calibrated to the switching sequence of GdFeCo and do not follow from a microscopic
theory: `switching = false` leaves the rule out.
"""
Base.@kwdef struct Ferrimagnet
    curie_temperature::Float64 = 540.0
    ambient_temperature::Float64 = 300.0
    electron_heat::Float64 = 300.0
    lattice_heat::Float64 = 2.3e6
    spin_heat::NTuple{2,Float64} = (5e4, 2e4)
    electron_lattice::Float64 = 6e17
    demagnetization_time::NTuple{2,Float64} = (100e-15, 430e-15)
    recovery_time::NTuple{2,Float64} = (2.8e-12, 3.2e-12)
    cooling_time::Float64 = 50e-12
    saturation::NTuple{2,Float64} = (1.10e6, 0.55e6)
    moment::NTuple{2,Float64} = (1.92, 7.63)
    spin::NTuple{2,Float64} = (1.0, 3.5)
    damping::NTuple{2,Float64} = (0.05, 0.05)
    exchange::NTuple{3,Float64} = (3.46e-21, 1.389e-21, -4.77e-21)
    anisotropy::NTuple{2,Float64} = (1.9e4, 1.9e4)
    optical_weight::NTuple{2,Float64} = (1.0, 0.3)
    switching::Bool = true
end

function check_ferrimagnet(g::Ferrimagnet)
    positive = (:curie_temperature, :ambient_temperature, :electron_heat, :lattice_heat, :spin_heat, :electron_lattice,
                :demagnetization_time, :recovery_time, :cooling_time, :saturation, :moment, :spin, :damping)
    for name in positive
        all(x -> x > 0, getfield(g, name)) || throw(ArgumentError("the $name of a Ferrimagnet must be positive; got $(getfield(g, name))"))
    end
    g.exchange[3] < 0 || throw(ArgumentError("the exchange between the sublattices of a Ferrimagnet must be negative; got $(g.exchange[3])"))
    g.ambient_temperature < g.curie_temperature || throw(ArgumentError("a Ferrimagnet needs an ambient_temperature below its curie_temperature"))
    return nothing
end

"The Brillouin function B_S(x) = a coth(ax) − b coth(bx), with a = (2S + 1)/2S and b = 1/2S."
@inline function brillouin(S, x)
    a, b = (2S + 1) / 2S, 1 / 2S
    abs(x) < 1e-4 && return (a^2 - b^2) / 3 * x - (a^4 - b^4) / 45 * x^3
    return a / tanh(a * x) - b / tanh(b * x)
end

"""
    mean_field(g, m, J, T) -> (m_TM, m_RE)

One iteration of the mean-field equilibrium: the magnetization of each sublattice at its
temperature T in the exchange field of its 12 neighbours, for the exchange J between the
sublattices.
"""
@inline function mean_field(g, m::NTuple{2}, J, T::NTuple{2})
    TM = brillouin(g.spin[1], (12 * g.exchange[1] * m[1] + 12 * J * m[2]) / (k_B * max(T[1], 1.0)))
    RE = brillouin(g.spin[2], (12 * g.exchange[2] * m[2] + 12 * J * m[1]) / (k_B * max(T[2], 1.0)))
    return TM, RE
end

"The exchange between the sublattices, which gets weaker above 300 K."
@inline softened_exchange(g, T, least = 0.0) = g.exchange[3] * max(least, 300 / max(T, 300.0))

"The temperatures (K) of an [`equilibrium_table`](@ref)."
const EQUILIBRIUM_TEMPERATURES = 1:1800

"""
    equilibrium_table(g) -> Vector{NTuple{2,Float64}}

The equilibrium magnetizations (m_TM, m_RE) at 1, 2, …, 1800 K, zero above the Curie temperature.
"""
function equilibrium_table(g::Ferrimagnet)
    return map(EQUILIBRIUM_TEMPERATURES) do T
        T < g.curie_temperature || return (0.0, 0.0)
        m = (1 - T / g.curie_temperature)^0.365 .* (1.0, -1.0)
        for _ in 1:16
            m = mean_field(g, m, softened_exchange(g, T), (T, T))
        end
        m
    end
end

"The whole part of a number that is not negative."
@inline whole_part(x::Real) = unsafe_trunc(Int, x)
@inline whole_part(x::Dual) = whole_part(ForwardDiff.value(x))

"The equilibrium magnetization of sublattice i at the temperature T, interpolated in the table."
@inline function equilibrium(table, i, T)
    n = length(EQUILIBRIUM_TEMPERATURES)
    x = clamp(T - 1, 0.0, n - 1.0)
    k = whole_part(x) + 1
    f = x - (k - 1)
    return @inbounds (1 - f) * table[k][i] + f * table[min(k + 1, n)][i]
end

# Limits of the dynamics, for (TM, RE).
const FULL_ORDER = (0.990, 0.968)           # |m| grows no further than this,
const FADING_RANGE = (0.55, 0.50)           # and its growth fades over this range below;
const LARGEST_ORDER = (0.992, 0.972)        # nothing takes it past this.

"The (m_TM, m_RE) that the magnet settles at in the dark, with m_TM > 0."
ambient_equilibrium(g::Ferrimagnet, table = equilibrium_table(g)) =
    ntuple(i -> clamp(equilibrium(table, i, g.ambient_temperature), -FULL_ORDER[i], FULL_ORDER[i]), 2)
