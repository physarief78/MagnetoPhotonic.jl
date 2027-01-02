# The fundamental mode of a slab guide between two conducting walls, with E in the plane
# (Eˣ, Eʸ, Hᶻ) and Hᶻ even across the core, and a pulse of it. Lengths in µm, c₀ = 1.

"A core of permittivity `core` and thickness `width` around y = `center`, in `clad`, with walls at `center` ± `wall`."
Base.@kwdef struct SlabGuide
    core::Float64
    clad::Float64
    width::Float64
    center::Float64
    wall::Float64
end

"The propagation constant β of the mode at the vacuum wavenumber k: κ tan(κa)/ε₁ = γ tanh(γ(wall − a))/ε₂."
function propagation(g::SlabGuide, k)
    a = g.width / 2
    function mismatch(β)
        κ, γ = sqrt(g.core * k^2 - β^2), sqrt(β^2 - g.clad * k^2)
        return κ * sin(κ * a) / g.core - γ * tanh(γ * (g.wall - a)) / g.clad * cos(κ * a)
    end
    # The fundamental mode has κa < π/2.
    lo, hi = k * sqrt(max(g.clad, g.core - (π / (2a * k))^2)) * (1 + 1e-14), k * sqrt(g.core) * (1 - 1e-14)
    for _ in 1:100
        mid = (lo + hi) / 2
        mismatch(mid) > 0 ? (lo = mid) : (hi = mid)
    end
    return (lo + hi) / 2
end

"Hᶻ of the mode and its derivative at the distance y from the middle of the core, where Hᶻ = 1."
function mode_profile(g::SlabGuide, k, β, y)
    a, κ, γ = g.width / 2, sqrt(g.core * k^2 - β^2), sqrt(β^2 - g.clad * k^2)
    abs(y) ≤ a && return cos(κ * y), -κ * sin(κ * y)
    A = cos(κ * a) / cosh(γ * (g.wall - a))
    return A * cosh(γ * (g.wall - abs(y))), -sign(y) * A * γ * sinh(γ * (g.wall - abs(y)))
end

"""
    guided_pulse(g; start, k0, σ) -> f(x, y) = (Eˣ, Eʸ, Z₀Hᶻ)

The fields at t = 0 of a pulse of the mode that runs to +x, centred on x = `start`: a sum of
modes whose weights are a Gaussian of standard deviation σ around k0. It is exact.
"""
function guided_pulse(g::SlabGuide; start, k0, σ, n = 160)
    ks = range(k0 - 6σ, k0 + 6σ, length = n)
    ks = ks[ks .> 0]
    βs = [propagation(g, k) for k in ks]
    weights = [exp(-((k - k0) / σ)^2 / 2) for k in ks]
    weights ./= sum(weights)
    return function (x, y)
        ε = abs(y - g.center) ≤ g.width / 2 ? g.core : g.clad
        Ex = Ey = Hz = 0.0
        for (k, β, w) in zip(ks, βs, weights)
            h, dh = mode_profile(g, k, β, y - g.center)
            s, c = sincos(β * (x - start))
            Hz += w * h * c
            Ey += w * β / (k * ε) * h * c
            Ex -= w / (k * ε) * dh * s
        end
        return Ex, Ey, Hz
    end
end
