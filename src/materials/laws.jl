@doc raw"""
    PoleLaw

The response of a medium beyond ε∞, written as auxiliary equations for a polarization P
and its current J = ∂P/∂t:

```math
∂_t P = J, \qquad ∂_t J = S\,ε_0 E - ω_0^2 P - γ J ,
```

whose susceptibility, for fields varying as ``e^{-iωt}``, is
``χ(ω) = S / (ω_0^2 - ω^2 - iγω)``. The magnetization m of a [`VoigtGyrotropy`](@ref) turns
the current of a [`Drude`](@ref) or [`Lorentz`](@ref) pole at the rate `omega_c`: it adds
``ω_c\, m × J`` to ``∂_t J``.
"""
abstract type PoleLaw end

"""
    Drude(; omega_p, gamma, omega_c = 0)

Free electrons: χ(ω) = −ωₚ² / (ω² + iγω), that is S = ωₚ² and ω₀ = 0.
`omega_p`, `gamma` and `omega_c` are angular frequencies in rad/s; `omega_c` acts under a
[`VoigtGyrotropy`](@ref) only.
"""
struct Drude <: PoleLaw
    omega_p::Float64
    gamma::Float64
    omega_c::Float64
end
Drude(omega_p, gamma) = Drude(; omega_p, gamma)
Drude(; omega_p, gamma, omega_c = 0.0) = Drude(to_si(omega_p, Rate()), to_si(gamma, Rate()), to_si(omega_c, Rate()))

"""
    Lorentz(; delta_eps, omega_0, gamma, omega_c = 0)

Bound electrons: χ(ω) = Δε ω₀² / (ω₀² − ω² − iγω), that is S = Δε ω₀².
`omega_0`, `gamma` and `omega_c` are angular frequencies in rad/s; `omega_c` acts under a
[`VoigtGyrotropy`](@ref) only.
"""
struct Lorentz <: PoleLaw
    delta_eps::Float64
    omega_0::Float64
    gamma::Float64
    omega_c::Float64
end
Lorentz(delta_eps, omega_0, gamma) = Lorentz(; delta_eps, omega_0, gamma)
Lorentz(; delta_eps, omega_0, gamma, omega_c = 0.0) =
    Lorentz(Float64(delta_eps), to_si(omega_0, Rate()), to_si(gamma, Rate()), to_si(omega_c, Rate()))

@doc raw"""
    CriticalPoint(; amplitude, phase, omega, gamma)

An interband critical point (Etchegoin et al. 2006; Vial and Laroche 2008):

```math
χ(ω) = A Ω \left[\frac{e^{iφ}}{Ω - ω - iΓ} + \frac{e^{-iφ}}{Ω + ω + iΓ}\right],
```

with A = `amplitude`, φ = `phase` (rad), and Ω = `omega`, Γ = `gamma` in rad/s. It is
equivalent to a Lorentz pole with ω₀² = Ω² + Γ² and γ = 2Γ whose drive also depends on ∂ₜE:
∂ₜ²P + γ ∂ₜP + ω₀² P = S E + S₁ ∂ₜE, with S = 2AΩ(Ω cos φ − Γ sin φ) and S₁ = −2AΩ sin φ.
"""
struct CriticalPoint <: PoleLaw
    amplitude::Float64
    phase::Float64
    omega::Float64
    gamma::Float64
end
CriticalPoint(; amplitude, phase, omega, gamma) =
    CriticalPoint(Float64(amplitude), Float64(phase), to_si(omega, Rate()), to_si(gamma, Rate()))

"""
    pole_parameters(law) -> (; S, S₁, ω₀², γ)

The coefficients of the pole equation ∂ₜ²P + γ ∂ₜP + ω₀² P = S E + S₁ ∂ₜE, in SI units
(rad²/s², rad/s, rad²/s², rad/s). S₁ is zero except for a [`CriticalPoint`](@ref).
"""
pole_parameters(p::Drude) = (S = p.omega_p^2, S₁ = 0.0, ω₀² = 0.0, γ = p.gamma)
pole_parameters(p::Lorentz) = (S = p.delta_eps * p.omega_0^2, S₁ = 0.0, ω₀² = p.omega_0^2, γ = p.gamma)
function pole_parameters(p::CriticalPoint)
    A, φ, Ω, Γ = p.amplitude, p.phase, p.omega, p.gamma
    return (S = 2A * Ω * (Ω * cos(φ) - Γ * sin(φ)), S₁ = -2A * Ω * sin(φ), ω₀² = Ω^2 + Γ^2, γ = 2Γ)
end

"""
    gyration(law) -> ω_c

How fast a unit magnetization turns the current of a pole (rad/s): its `omega_c`, and 0 for a
[`CriticalPoint`](@ref).
"""
gyration(p::Union{Drude,Lorentz}) = p.omega_c
gyration(::PoleLaw) = 0.0

"""
    susceptibility(law, ω)

χ(ω) of one pole at the angular frequency ω (rad/s), for fields varying as e^(−iωt).
"""
function susceptibility(p::PoleLaw, ω)
    (; S, S₁, ω₀², γ) = pole_parameters(p)
    return (S - im * ω * S₁) / (ω₀² - ω^2 - im * γ * ω)
end
