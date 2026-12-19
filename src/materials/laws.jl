@doc raw"""
    PoleLaw

The response of a medium beyond ε∞, written as auxiliary equations for a polarization P
and its current J = ∂P/∂t:

```math
∂_t P = J, \qquad ∂_t J = S\,ε_0 E - ω_0^2 P - γ J ,
```

whose susceptibility, for fields varying as ``e^{-iωt}``, is
``χ(ω) = S / (ω_0^2 - ω^2 - iγω)``.
"""
abstract type PoleLaw end

"""
    Drude(; omega_p, gamma)

Free electrons: χ(ω) = −ωₚ² / (ω² + iγω), that is S = ωₚ² and ω₀ = 0.
`omega_p` and `gamma` are angular frequencies in rad/s.
"""
struct Drude <: PoleLaw
    omega_p::Float64
    gamma::Float64
end
Drude(; omega_p, gamma) = Drude(to_si(omega_p, Rate()), to_si(gamma, Rate()))

"""
    Lorentz(; delta_eps, omega_0, gamma)

Bound electrons: χ(ω) = Δε ω₀² / (ω₀² − ω² − iγω), that is S = Δε ω₀².
`omega_0` and `gamma` are angular frequencies in rad/s.
"""
struct Lorentz <: PoleLaw
    delta_eps::Float64
    omega_0::Float64
    gamma::Float64
end
Lorentz(; delta_eps, omega_0, gamma) =
    Lorentz(Float64(delta_eps), to_si(omega_0, Rate()), to_si(gamma, Rate()))

"""
    pole_parameters(law) -> (; S, ω₀², γ)

The coefficients of the pole equations, in SI units (rad²/s², rad²/s², rad/s).
"""
pole_parameters(p::Drude) = (S = p.omega_p^2, ω₀² = 0.0, γ = p.gamma)
pole_parameters(p::Lorentz) = (S = p.delta_eps * p.omega_0^2, ω₀² = p.omega_0^2, γ = p.gamma)

"""
    susceptibility(law, ω)

χ(ω) of one pole at the angular frequency ω (rad/s), for fields varying as e^(−iωt).
"""
function susceptibility(p::PoleLaw, ω)
    (; S, ω₀², γ) = pole_parameters(p)
    return S / (ω₀² - ω^2 - im * γ * ω)
end
