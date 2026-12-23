using LinearAlgebra: det, I

"""
    LayeredGuide(layers)

A guide along x made of layers stacked along z (or y in 2D), between two conducting walls. Each
layer is (ε, d): its permittivity, a 3×3 matrix over the axes (x, y, z), and its thickness. All
lengths share one unit, and c₀ = 1. Nothing varies along y.
"""
struct LayeredGuide
    layers::Vector{Tuple{Matrix{ComplexF64},Float64}}
end

"∂_z (Eˣ, Eʸ, Hˣ, Hʸ) = A (Eˣ, Eʸ, Hˣ, Hʸ) for fields ∝ e^{i(βx − ωt)} in a layer."
function guide_matrix(ε, β, ω)
    A = zeros(ComplexF64, 4, 4)
    for (j, (Ex, Ey, Hx, Hy)) in enumerate(eachcol(Matrix{ComplexF64}(I, 4, 4)))
        Ez = (-β / ω * Hy - ε[3, 1] * Ex - ε[3, 2] * Ey) / ε[3, 3]
        Hz = β / ω * Ey
        Dx, Dy = (ε[i, 1] * Ex + ε[i, 2] * Ey + ε[i, 3] * Ez for i in 1:2)
        A[:, j] = [im * ω * Hy + im * β * Ez, -im * ω * Hx, im * β * Hz - im * ω * Dy, im * ω * Dx]
    end
    return A
end

"Vanishes for the β of a mode: the fields (Eˣ, Eʸ) at the far wall of a wave with Eˣ = Eʸ = 0 at the first."
function wall_condition(g::LayeredGuide, β, ω)
    M = Matrix{ComplexF64}(I, 4, 4)
    for (ε, d) in g.layers
        M = exp(guide_matrix(ε, β, ω) * d) * M
    end
    return det(M[1:2, 3:4])
end

"The β of the mode closest to a `guess`, to rounding errors, by Muller's method."
function propagation(g::LayeredGuide, ω, guess)
    f(β) = wall_condition(g, β, ω)
    a, b, c = guess * (1 + 1e-6), guess * (1 - 1e-6), complex(guess)
    fa, fb, fc = f(a), f(b), f(c)
    for _ in 1:60
        h₁, h₂ = b - a, c - b
        d₁, d₂ = (fb - fa) / h₁, (fc - fb) / h₂
        q = (d₂ - d₁) / (h₂ + h₁)
        w = q * h₂ + d₂
        r = sqrt(w^2 - 4fc * q)
        δ = -2fc / (abs(w - r) < abs(w + r) ? w + r : w - r)
        a, b, c = b, c, c + δ
        fa, fb, fc = fb, fc, f(c)
        abs(δ) < 2e-15 * abs(c) && break
    end
    return c
end
