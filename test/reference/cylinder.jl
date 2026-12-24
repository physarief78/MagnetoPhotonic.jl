# Exact scattering of a plane wave by an infinite circular cylinder, with H along its axis
# and fields varying as e^(−iωt) (Bohren and Huffman, Absorption and Scattering of Light by
# Small Particles, 1983, section 8.4). `besselj_int` is in dg_meshes.jl.

"Bessel functions Y₀ … Y_M at x > 0: Neumann's series for Y₀, the Wronskian for Y₁, then recurrence."
function bessely_list(M, x)
    J₀, J₁ = besselj_int(0, x), besselj_int(1, x)
    series = sum((-1)^k * besselj_int(2k, x) / k for k in 1:25)
    Y = [2 / π * (log(x / 2) + MathConstants.eulergamma) * J₀ - 4 / π * series]
    push!(Y, (J₁ * Y[1] - 2 / (π * x)) / J₀)
    for n in 1:M-1
        push!(Y, 2n / x * Y[n+1] - Y[n])
    end
    return Y
end

"""
    cylinder_widths(ε, radius, λ) -> (; scattering, absorption)

Exact scattering and absorption widths (cross sections per unit length, m) of a cylinder of
permittivity `ε` and the given `radius` (m) in vacuum, at the wavelength `λ` (m).
"""
function cylinder_widths(ε, radius, λ)
    k, s = 2π / λ, cylinder_coefficients(ε, radius, λ)
    total(f) = f(s[1]) + 2sum(f, s[2:end])                        # s₋ₙ = sₙ
    scattering, extinction = 4 / k * total(abs2), -4 / k * total(real)
    return (; scattering, absorption = extinction - scattering)
end

"The coefficients s₀, s₁, … of the scattered wave: H = Σₙ iⁿ (Jₙ + sₙ Hₙ) e^(inφ) around the cylinder."
function cylinder_coefficients(ε, radius, λ)
    k = 2π / λ
    x, m = k * radius, sqrt(complex(ε))
    M = ceil(Int, x) + 12
    H = [besselj_int(n, x) + im * y for (n, y) in zip(0:M+1, bessely_list(M + 1, x))]
    dH(n) = n == 0 ? -H[2] : H[n] - n / x * H[n+1]                # H′ₙ = Hₙ₋₁ − n Hₙ/x
    return map(0:M) do n
        r = dbesselj_int(n, m * x) / (m * besselj_int(n, m * x))
        -(dbesselj_int(n, x) - r * besselj_int(n, x)) / (dH(n) - r * H[n+1])
    end
end

"Energy per unit area and angular frequency of a `PlaneWavePulse` of 1 V/m at the wavelength λ: |Ẽ|²/Z₀."
function pulse_spectrum(p::PlaneWavePulse, λ)
    σ, ω, ω₀ = p.duration / (2 * sqrt(log(2))), 2π * c0 / λ, 2π * c0 / p.wavelength
    Ẽ = σ * sqrt(2π) / 2 * (exp(-(σ * (ω - ω₀))^2 / 2) + exp(-(σ * (ω + ω₀))^2 / 2))
    return Ẽ^2 / 376.730313412
end
