using LinearAlgebra: I

"""
    layer_waves(ε, d, λ, k = 0) -> (r, t)

Exact reflection and transmission of a layer in vacuum of thickness `d` (m) whose permittivity
is the 3×3 matrix `ε`, for plane waves of the vacuum wavelength `λ` (m) that vary as
e^{i(k x₂ − ωt)} along the layer and travel towards +x₁, the normal of the layer (4×4 transfer
matrix). `r` and `t` are 2×2 matrices: they take the (E₂, E₃) of the incident wave at the
front of the layer to that of the reflected wave there and of the transmitted wave behind.
"""
function layer_waves(ε, d, λ, k = 0.0)
    ω = 2π / λ                                       # in rad/m: c₀ = 1
    A = zeros(ComplexF64, 4, 4)                      # ∂₁Ψ = A Ψ for Ψ = (E₂, E₃, H₂, H₃)
    for (j, (E₂, E₃, H₂, H₃)) in enumerate(eachcol(Matrix(1.0I, 4, 4)))
        E₁ = (-k / ω * H₃ - ε[1, 2] * E₂ - ε[1, 3] * E₃) / ε[1, 1]
        D₂, D₃ = (ε[i, 1] * E₁ + ε[i, 2] * E₂ + ε[i, 3] * E₃ for i in 2:3)
        A[:, j] = [im * ω * H₃ + im * k * E₁, -im * ω * H₂, im * k^2 / ω * E₃ - im * ω * D₃, im * ω * D₂]
    end
    k₁ = sqrt(complex(ω^2 - k^2))
    Y = [0 -k₁/ω; ω/k₁ 0]                            # (H₂, H₃) = ±Y (E₂, E₃) for waves towards ±x₁
    M, one2 = exp(A * d), Matrix(1.0I, 2, 2)
    x = [-M * [one2; -Y] [one2; Y]] \ (M * [one2; Y])
    return x[1:2, :], x[3:4, :]
end
