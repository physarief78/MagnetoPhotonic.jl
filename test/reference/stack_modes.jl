# Exact Bloch modes of a periodic stack of two layers (A. Yariv and P. Yeh, Optical Waves in Crystals,
# 1984, chapter 6), for fields varying as e^(−iωt).

"""
    stack_mode(ε₁, d₁, ε₂, d₂, K, k; band, polarization) -> (; ω, field)

The mode number `band` of the stack ε₁ (0 < x < d₁), ε₂ (up to Λ = d₁ + d₂), with the period Λ along x, the
Bloch wavevector `K` along x and the wavevector `k = (k_y, k_z)` along the layers (rad/m). H lies along the
layers for the `polarization` :p, and E for :s. `field(x, y, z)` returns the complex E (V/m) and H (A/m) at t = 0,
and ω is the angular frequency.
"""
function stack_mode(ε₁, d₁, ε₂, d₂, K, k; band = 1, polarization = :p)
    β, Λ, c, Z₀ = hypot(k...), d₁ + d₂, 299792458.0, 376.730313412
    u = β == 0 ? (1.0, 0.0) : k ./ β                             # along k, across x
    weight(ε) = polarization === :p ? ε : 1.0
    # ψ is H (for :p) or E (for :s) across k, and φ = ψ′/weight; both are continuous.
    function through(ε, x, w)
        κ = sqrt(complex(ε * w^2 - β^2))
        q = κ / weight(ε)
        return [cos(κ * x) sin(κ * x)/q; -q*sin(κ * x) cos(κ * x)]
    end
    cell(w) = through(ε₂, d₂, w) * through(ε₁, d₁, w)
    mismatch(w) = real(cell(w)[1, 1] + cell(w)[2, 2]) / 2 - cos(K * Λ)
    # The bands are the roots of the mismatch, in order.
    step, w, found = 1e-3 / Λ, 1e-3 / Λ, 0
    while true
        if mismatch(w) * mismatch(w + step) < 0 && (found += 1) == band
            lo, hi = w, w + step
            for _ in 1:80
                mid = (lo + hi) / 2
                mismatch(lo) * mismatch(mid) ≤ 0 ? (hi = mid) : (lo = mid)
            end
            w = (lo + hi) / 2
            break
        end
        w += step
    end
    M = cell(w)
    v = [M[1, 2], cis(K * Λ) - M[1, 1]]                          # M v = e^{iKΛ} v
    v ./= abs(v[1]) + abs(v[2]) / w
    function field(x, y, z = 0.0)
        cells = floor(x / Λ)
        x -= cells * Λ
        ε = x < d₁ ? ε₁ : ε₂
        ψ, φ = (x < d₁ ? through(ε₁, x, w) : through(ε₂, x - d₁, w) * through(ε₁, d₁, w)) * v .* cis(K * cells * Λ + k[1] * y + k[2] * z)
        slope = φ * weight(ε)
        # With û along k and v̂ = x̂ × û: curl(ψ v̂) = iβψ x̂ − ψ′ û.
        across, curl = (0.0, -u[2], u[1]) .* ψ, (im * β * ψ, -slope * u[1], -slope * u[2])
        polarization === :p && return curl .* (im / (w * ε)), across ./ Z₀     # −iωεE = curl H
        return across, curl .* (-im / w / Z₀)                                  # iωH = curl E
    end
    return (; ω = c * w, field)
end
