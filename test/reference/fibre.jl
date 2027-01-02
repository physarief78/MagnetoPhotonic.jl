# The HE₁₁ mode of a round core of permittivity ε₁ and radius a in a cladding ε₂.

"Kₘ(x), x > 0, and its derivative, from ∫₀^∞ e^{−x cosh t} cosh(mt) dt (trapezoidal rule, exact to rounding errors)."
function besselk_and_slope(m, x; h = 0.02)
    K(ν) = h * (exp(-x) / 2 + sum(exp(-x * cosh(t)) * cosh(ν * t) for t in h:h:acosh(1 + 750 / x)))
    return K(m), -(K(abs(m - 1)) + K(m + 1)) / 2
end

"The effective index of HE₁₁ at the vacuum wavenumber k, by bisection between its cutoff and the zero of J₁."
function fibre_index(ε₁, ε₂, a, k)
    function mismatch(n)
        u, w = k * a * sqrt(ε₁ - n^2), k * a * sqrt(n^2 - ε₂)
        J, J′, (K, K′) = besselj_int(1, u), dbesselj_int(1, u), besselk_and_slope(1, w)
        p, q = J′ / (u * J), K′ / (w * K)
        return (p + q) * (ε₁ * p + ε₂ * q) - n^2 * (1 / u^2 + 1 / w^2)^2
    end
    lo, hi = sqrt(ε₂) + 1e-6, sqrt(ε₁) - 1e-6
    u₁ = 3.8317059702075125                                     # J₁(u₁) = 0: HE₁₁ has u < u₁
    lo = max(lo, sqrt(max(ε₂, ε₁ - (u₁ / (k * a))^2)) + 1e-6)
    n = range(lo, hi, 2000)
    f = mismatch.(n)
    i = findlast(i -> f[i] * f[i+1] < 0, 1:length(n)-1)         # the largest index
    lo, hi = n[i], n[i+1]
    for _ in 1:60
        mid = (lo + hi) / 2
        mismatch(mid) * mismatch(lo) > 0 ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end
