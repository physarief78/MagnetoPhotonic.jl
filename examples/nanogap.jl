# Scattering, absorption and the field in the gap of two gold rods separated by 5 nm. The elements in the gap are a hundred times
# smaller than the wavelength. With `ADER_LTS`, only these elements take short steps, and the first line of the output shows the time
# saved.
#     julia --project=examples examples/nanogap.jl
using MagnetoPhotonic, Gmsh, Printf

const c0, Z0 = 299792458.0, 376.730313412
L, radius, gap = 1.4e-6, 50e-9, 5e-9
wavelengths = [500e-9, 550e-9, 600e-9, 650e-9, 700e-9, 800e-9]
square(b) = ((L / 2 - b, L / 2 - b), (L / 2 + b, L / 2 + b))      # a box around the rods

# Gold with a Drude pole and two critical points (Vial and Laroche, Appl. Phys. B 93, 139 (2008))
gold = Medium("Au"; eps_inf = 1.1431,
    poles = (Drude(omega_p = 1.3202e16, gamma = 1.0805e14),
             CriticalPoint(amplitude = 0.26698, phase = -1.2371, omega = 3.8711e15, gamma = 4.4642e14),
             CriticalPoint(amplitude = 3.0834, phase = -1.0968, omega = 4.1684e15, gamma = 2.3555e15)))
scene = Scene(size = (L, L)) do s
    for side in (-1, 1)
        add!(s, Sphere(gold; center = (L / 2, L / 2 + side * (radius + gap / 2)), radius))
    end
end
# The incident pulse, polarized along the line through both rods, fills a box; outside it there is only the scattered field.
pulse = PlaneWavePulse(wavelength = 650e-9, duration = 4e-15, position = L / 2, polarization = :y, box = square(0.17e-6))
model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()), sources = (pulse,), boundaries = (CPML(thickness = 0.4e-6),),
    monitors = (scattered = FluxSpectrum(box = square(0.23e-6); wavelengths, field_domain = :scattered),
                absorbed = FluxSpectrum(box = square(0.12e-6); wavelengths),
                middle = FieldTrace(position = (L / 2, L / 2), component = :Ey)))
mesh = generate_mesh(model, GmshMesher(h_max = 80e-9, curvature_grading = 48); degree = 3)
run_with(stepper; verbose = false) = discretize(model, NodalDGTD(; mesh, degree = 3, stepper); verbose)

"The seconds that a femtosecond takes."
function cost(ws)
    solve!(ws; tstop = 0.1e-15)                                   # compiles
    return @elapsed solve!(ws; tstop = 1.1e-15)
end
one_step, local_steps = cost(run_with(RungeKutta())), cost(run_with(ADER_LTS()))
@printf("\none femtosecond takes %.2f s with one step for all elements and %.2f s with local steps\n\n", one_step, local_steps)

(; scattered, absorbed, middle) = solve!(run_with(ADER_LTS(); verbose = true); tstop = 80e-15)

"The amplitude |Ẽ| of the pulse at the angular frequency of λ."
function incident(λ)
    σ, ω, ω₀ = pulse.duration / (2sqrt(log(2))), 2π * c0 / λ, 2π * c0 / pulse.wavelength
    return pulse.amplitude * σ * sqrt(2π) / 2 * exp(-(σ * (ω - ω₀))^2 / 2)
end
println("\nλ (nm)   scattered (nm)   absorbed (nm)   field in the middle of the gap, over that of the pulse")
for (i, λ) in enumerate(wavelengths)
    width(flux) = flux[i] / (incident(λ)^2 / Z0) * 1e9
    Ẽ = sum(middle.values .* cis.(2π * c0 / λ .* middle.t)) * (middle.t[3] - middle.t[2])
    @printf("%5.0f %14.1f %15.1f %14.1f\n", λ * 1e9, width(scattered.flux), -width(absorbed.flux), abs(Ẽ) / incident(λ))
end
# The exact solution for two cylinders (Mie series coupled by the addition theorem) gives the same digits.
