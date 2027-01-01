# The scattering width of a dielectric rod, obtained from both solvers with a single model.
#     julia --project=examples examples/rod_both_solvers.jl
using MagnetoPhotonic, Gmsh, Printf

const c0, Z0 = 299792458.0, 376.730313412
L, radius = 1.8e-6, 200e-9
square(b) = ((L / 2 - b, L / 2 - b), (L / 2 + b, L / 2 + b))      # a box around the rod
wavelengths = [600e-9, 650e-9, 700e-9, 750e-9, 800e-9]

scene = Scene(size = (L, L)) do s
    add!(s, Sphere(Medium("glass"; eps_inf = 4.0); center = (L / 2, L / 2), radius))
end
# The incident pulse fills a box; outside it there is only the scattered field.
pulse = PlaneWavePulse(wavelength = 700e-9, duration = 5e-15, position = L / 2, box = square(0.35e-6))
model = MaxwellModel(scene; terms = (LinearMaxwell(),), sources = (pulse,), boundaries = (CPML(thickness = 0.4e-6),),
    monitors = (scattered = FluxSpectrum(box = square(0.42e-6); wavelengths, field_domain = :scattered),))

yee = discretize(model, YeeFDTD(dx = 10e-9, subpixel = AnisotropicSubpixel()))
dg = discretize(model, NodalDGTD(mesh = GmshMesher(h_max = 200e-9, curvature_grading = 12), degree = 4))
fluxes = [solve!(ws; tstop = 200e-15).scattered.flux for ws in (yee, dg)]

"Energy of the pulse per unit area and angular frequency, |Ẽ|²/Z₀."
function incident_energy(p, λ)
    σ, ω, ω₀ = p.duration / (2sqrt(log(2))), 2π * c0 / λ, 2π * c0 / p.wavelength
    return (p.amplitude * σ * sqrt(2π) / 2 * exp(-(σ * (ω - ω₀))^2 / 2))^2 / Z0
end

println("\nwavelength   scattering width (nm)")
println("      (nm)      Yee       DG    difference")
for (i, λ) in enumerate(wavelengths)
    a, b = (F[i] / incident_energy(pulse, λ) * 1e9 for F in fluxes)
    @printf("%10.0f %8.2f %8.2f %10.2f %%\n", λ * 1e9, a, b, 100(a / b - 1))
end
