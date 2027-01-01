# Reflectance, transmittance and absorptance of a 20 nm gold film at normal incidence, obtained
# from a 1D Yee simulation and compared with the exact (Airy) result.
#     julia --project=examples examples/drude_slab_1d.jl

using MagnetoPhotonic
using Printf

# Gold below its interband edge, ε(ω) = ε∞ − ωp² / (ω² + iγω)  (Vial and Laroche 2008).
gold = Medium("Au"; eps_inf = 1.1431, poles = (Drude(omega_p = 1.3202e16, gamma = 1.0805e14),))
film = Slab(gold; from = 2.0e-6, to = 2.02e-6)
wavelengths = (650:50:950) .* 1e-9

# A 4 µm line: the pulse enters at 1 µm, and the fluxes are recorded on both sides of the film.
function spectra(scene)
    model = MaxwellModel(scene;
        terms = (LinearMaxwell(), DispersivePoles()),
        sources = (PlaneWavePulse(wavelength = 800e-9, duration = 5e-15, position = 1e-6),),
        boundaries = (MurBoundary(),),
        monitors = (reflected = FluxSpectrum(; position = 0.8e-6, wavelengths, field_domain = :scattered),
                    transmitted = FluxSpectrum(; position = 3.2e-6, wavelengths)))
    ws = discretize(model, YeeFDTD(dx = 1e-9, courant = 1.0))
    return solve!(ws; tstop = 100e-15)
end

incident = spectra(Scene1D(length = 4e-6)).transmitted.flux
measured = spectra(Scene1D(length = 4e-6) do scene
    add!(scene, film)
end)
R = -measured.reflected.flux ./ incident
T = measured.transmitted.flux ./ incident

# The exact film: one interface in, one out, and every reflection in between.
function airy(ε, d, λ)
    n = sqrt(complex(ε))
    r₁, t₁, t₂ = (1 - n) / (1 + n), 2 / (1 + n), 2n / (1 + n)
    one_pass = exp(im * n * 2π / λ * d)
    round_trip = one_pass^2
    r = (r₁ - r₁ * round_trip) / (1 - r₁^2 * round_trip)
    t = t₁ * t₂ * one_pass / (1 - r₁^2 * round_trip)
    return abs2(r), abs2(t)
end

println("\n  λ (nm)    R        R exact   T        T exact   A = 1 − R − T")
for (k, λ) in enumerate(wavelengths)
    ω = 2π * 299_792_458.0 / λ
    R_exact, T_exact = airy(permittivity(gold, ω), film.to - film.from, λ)
    @printf("  %4.0f     %.5f  %.5f   %.5f  %.5f   %.5f\n", λ * 1e9, R[k], R_exact, T[k], T_exact, 1 - R[k] - T[k])
end
