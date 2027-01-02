# SI constants, CODATA 2022. v0.3.0 used μ₀ = 4π × 10⁻⁷, which differs by 5.5 × 10⁻¹⁰.

"The speed of light in vacuum, 299 792 458 m/s."
const c₀ = 299_792_458.0
"The permeability of vacuum, N/A² (CODATA 2022)."
const μ₀ = 1.25663706127e-6
"The permittivity of vacuum, F/m."
const ε₀ = 1 / (μ₀ * c₀^2)
"The impedance of vacuum, Ω."
const Z₀ = μ₀ * c₀
