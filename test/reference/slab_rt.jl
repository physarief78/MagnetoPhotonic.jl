"""
    slab_rt(ε, d, λ) -> (R, T)

Exact reflectance and transmittance of a slab of permittivity `ε` and thickness `d` (m) in
vacuum at normal incidence, for the vacuum wavelength `λ` (m) and fields varying as
e^(−iωt) (Airy summation of the multiple reflections).
"""
function slab_rt(ε, d, λ)
    n = sqrt(complex(ε))                       # Im n ≥ 0 for a lossy medium
    r12, r23 = (1 - n) / (1 + n), (n - 1) / (n + 1)
    t12, t23 = 2 / (1 + n), 2n / (n + 1)
    δ = n * 2π / λ * d
    den = 1 + r12 * r23 * exp(2im * δ)
    r = (r12 + r23 * exp(2im * δ)) / den
    t = t12 * t23 * exp(im * δ) / den
    return abs2(r), abs2(t)
end
