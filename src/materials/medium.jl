"""
    Medium(name; eps_inf = 1.0, poles = ())

A material: its instantaneous permittivity ε∞ and its pole laws (see [`Drude`](@ref),
[`Lorentz`](@ref)).

The name identifies the medium, and two media with the same name have to be identical. All
internal tables are ordered by name, so the results do not depend on the order in which
shapes are added to a scene. Poles with zero drive are omitted, since they contribute
neither current nor stored energy.
"""
struct Medium
    name::String
    eps_inf::Float64
    poles::Vector{PoleLaw}
    function Medium(name, eps_inf, poles)
        # An undriven pole has no response. Remove it before building either solver's
        # state or dividing its energy by the drive strength.
        new(name, eps_inf, PoleLaw[p for p in poles if driven_pole(p)])
    end
end
driven_pole(::PoleLaw) = true
function driven_pole(p::Union{Drude,Lorentz,CriticalPoint})
    (; S, S₁) = pole_parameters(p)
    return !iszero(S) || !iszero(S₁)
end
Medium(name::AbstractString; eps_inf = 1.0, poles = ()) =
    Medium(String(name), Float64(eps_inf), poles)

Base.:(==)(a::Medium, b::Medium) = a.name == b.name && a.eps_inf == b.eps_inf && a.poles == b.poles
Base.hash(m::Medium, h::UInt) = hash(m.poles, hash(m.eps_inf, hash(m.name, h)))
Base.show(io::IO, m::Medium) = print(io, "Medium(\"", m.name, "\")")

"Vacuum: ε∞ = 1 and no poles."
const vacuum = Medium("vacuum")

is_dispersive(m::Medium) = !isempty(m.poles)
is_vacuum(m::Medium) = m.eps_inf == 1 && !is_dispersive(m)

"""
    permittivity(medium, ω)

Relative permittivity ε(ω) = ε∞ + Σ χ(ω) at the angular frequency ω (rad/s), for fields
varying as e^(−iωt), so that loss gives Im ε > 0.
"""
function permittivity(m::Medium, ω::Real)
    ε = complex(m.eps_inf)
    for p in m.poles
        ε += susceptibility(p, ω)
    end
    return ε
end

"""
    permittivity(medium, ω, m) -> 3×3 matrix

The permittivity tensor under the magnetization m = (mˣ, mʸ, mᶻ) of a
[`VoigtGyrotropy`](@ref), for fields varying as e^(−iωt): a pole with the `omega_c` ``ω_c`` has
the susceptibility S [ω₀² − ω² − iγω + iω ``ω_c`` m×]⁻¹.
"""
function permittivity(md::Medium, ω::Real, m)
    turn = [0 -m[3] m[2]; m[3] 0 -m[1]; -m[2] m[1] 0]          # m× as a matrix
    ε = Matrix{ComplexF64}(md.eps_inf * I, 3, 3)
    for p in md.poles
        (; S, S₁, ω₀², γ) = pole_parameters(p)
        ε += (S - im * ω * S₁) * inv((ω₀² - ω^2 - im * γ * ω) * I + im * ω * gyration(p) * turn)
    end
    return ε
end
