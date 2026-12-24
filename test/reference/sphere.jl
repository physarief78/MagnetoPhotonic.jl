# Exact scattering of a plane wave by a sphere, for fields varying as e^(−iωt) (Bohren and Huffman,
# Absorption and Scattering of Light by Small Particles, 1983, chapter 4).

import LinearAlgebra

"The coefficients aₙ and bₙ of the scattered field of a sphere with the relative index m and x = ka."
function mie_coefficients(m, x)
    M = ceil(Int, x + 4cbrt(x) + 4)
    # The logarithmic derivatives D_n(mx) of the Riccati–Bessel functions ψ by downward recurrence, ψ and ξ by upward.
    y, D = m * x, zeros(ComplexF64, M + 16)
    for n in M+15:-1:1
        D[n] = (n + 1) / y - 1 / (D[n+1] + (n + 1) / y)
    end
    ψ, χ = [cos(x), sin(x)], [-sin(x), cos(x)]                  # orders −1 and 0
    a, b = ComplexF64[], ComplexF64[]
    for n in 1:M
        push!(ψ, (2n - 1) / x * ψ[end] - ψ[end-1])
        push!(χ, (2n - 1) / x * χ[end] - χ[end-1])
        ξ, ξ⁻ = ψ[end] - im * χ[end], ψ[end-1] - im * χ[end-1]
        u, v = D[n] / m + n / x, m * D[n] + n / x
        push!(a, (u * ψ[end] - ψ[end-1]) / (u * ξ - ξ⁻))
        push!(b, (v * ψ[end] - ψ[end-1]) / (v * ξ - ξ⁻))
    end
    return a, b
end

"""
    sphere_amplitude(ε, radius, λ, direction, polarization, d) -> NTuple{3,ComplexF64}

The far field **f**, E_sca = E₀ **f** e^(ikr)/r, that a sphere of the permittivity `ε` and the given
`radius` (m) at the origin sends towards the unit vector `d`, in vacuum at the wavelength `λ` (m).
"""
function sphere_amplitude(ε, radius, λ, direction, polarization, d)
    k, k̂, p = 2π / λ, collect(Float64, direction), collect(ComplexF64, polarization)
    a, b = mie_coefficients(sqrt(complex(ε)), k * radius)
    μ = clamp(LinearAlgebra.dot(k̂, d), -1.0, 1.0)
    πₙ, πₙ₋₁, S₁, S₂ = 1.0, 0.0, 0.0im, 0.0im
    for n in eachindex(a)
        τₙ = n * μ * πₙ - (n + 1) * πₙ₋₁
        w = (2n + 1) / (n * (n + 1))
        S₁ += w * (a[n] * πₙ + b[n] * τₙ)
        S₂ += w * (a[n] * τₙ + b[n] * πₙ)
        πₙ, πₙ₋₁ = ((2n + 1) * μ * πₙ - (n + 1) * πₙ₋₁) / n, πₙ
    end
    across = collect(d) .- μ .* k̂                               # the direction in the plane of scattering, across k̂
    length_across = LinearAlgebra.norm(across)
    e = length_across > 1e-9 ? across ./ length_across : LinearAlgebra.normalize(real(p))
    s = LinearAlgebra.cross(k̂, e)                                # across this plane
    θ̂ = μ .* e .- sqrt(1 - μ^2) .* k̂
    return Tuple((im / k) .* (S₂ * sum(p .* e) .* θ̂ .+ S₁ * sum(p .* s) .* s))
end

"The scattering and the absorption cross section (m²) of the sphere."
function sphere_cross_sections(ε, radius, λ)
    k = 2π / λ
    a, b = mie_coefficients(sqrt(complex(ε)), k * radius)
    total(f) = 2π / k^2 * sum((2n + 1) * f(a[n], b[n]) for n in eachindex(a))
    scattering = total((a, b) -> abs2(a) + abs2(b))
    return (; scattering, absorption = total((a, b) -> real(a + b)) - scattering)
end
