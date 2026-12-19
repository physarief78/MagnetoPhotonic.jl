"""
    Medium(name; eps_inf = 1.0, poles = ())

A material: its instantaneous permittivity ε∞ and its pole laws (see [`Drude`](@ref),
[`Lorentz`](@ref)).

The name identifies the medium. Two media with the same name must be identical, and media
are ordered by name in every internal table, so results do not depend on the order in
which shapes are added to a scene.
"""
struct Medium
    name::String
    eps_inf::Float64
    poles::Vector{PoleLaw}
end
Medium(name::AbstractString; eps_inf = 1.0, poles = ()) =
    Medium(String(name), Float64(eps_inf), PoleLaw[p for p in poles])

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
