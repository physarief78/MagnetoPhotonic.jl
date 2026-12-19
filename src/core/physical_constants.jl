# SI constants, CODATA 2022. v0.3.0 used μ₀ = 4π × 10⁻⁷, which differs by 5.5 × 10⁻¹⁰.

const c₀ = 299_792_458.0        # speed of light, m/s (exact)
const μ₀ = 1.25663706127e-6     # vacuum permeability, N/A²
const ε₀ = 1 / (μ₀ * c₀^2)      # vacuum permittivity, F/m
const Z₀ = μ₀ * c₀              # vacuum impedance, Ω
