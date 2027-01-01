# Light incident on a row of square gold rods, computed on a mesh that follows the fields. The field is unbounded at the edges of the rods, so results
# obtained with elements of a single size converge slowly. A `RefinementPolicy` introduces small elements only where and for as long as the fields
# require them.
#     julia --project=examples examples/adaptive_mesh.jl
using MagnetoPhotonic, Gmsh, Printf

const c0, Z0 = 299792458.0, 376.730313412
period = 0.4e-6
wavelengths = [550e-9, 650e-9, 800e-9]

# Gold with a Drude pole and two critical points (Vial and Laroche, Appl. Phys. B 93, 139 (2008))
gold = Medium("Au"; eps_inf = 1.1431,
    poles = (Drude(omega_p = 1.3202e16, gamma = 1.0805e14),
             CriticalPoint(amplitude = 0.26698, phase = -1.2371, omega = 3.8711e15, gamma = 4.4642e14),
             CriticalPoint(amplitude = 3.0834, phase = -1.0968, omega = 4.1684e15, gamma = 2.3555e15)))
scene = Scene(size = (2.4e-6, period)) do s
    add!(s, Box(gold; from = (1.1e-6, 0.1e-6), to = (1.3e-6, 0.3e-6)))
end
pulse = PlaneWavePulse(wavelength = 650e-9, duration = 4e-15, position = 0.8e-6, polarization = :y)
model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()), sources = (pulse,), boundaries = (CPML(thickness = 0.5e-6), Periodic(:y)),
    monitors = (reflected = FluxSpectrum(position = 0.65e-6; wavelengths, field_domain = :scattered), transmitted = FluxSpectrum(position = 1.7e-6; wavelengths)))

"The amplitude |Ẽ| of the pulse at the angular frequency of λ."
function incident(λ)
    σ, ω, ω₀ = pulse.duration / (2sqrt(log(2))), 2π * c0 / λ, 2π * c0 / pulse.wavelength
    return pulse.amplitude * σ * sqrt(2π) / 2 * exp(-(σ * (ω - ω₀))^2 / 2)
end

"The parts of the light that the rods reflect and let through, the time of the run and the largest number of elements in it; `h` (m) is the size of the first ones."
function run(h; refinement = nothing)
    mesh = generate_mesh(model, GmshMesher(h_max = h); degree = 3)
    ws = discretize(model, NodalDGTD(; mesh, degree = 3, stepper = ADER_LTS(), refinement); verbose = false)
    time = @elapsed ((; reflected, transmitted) = solve!(ws; tstop = 60e-15))
    part(flux) = abs.(flux) ./ (incident.(wavelengths) .^ 2 ./ Z0 .* period)
    elements = refinement === nothing ? length(mesh.triangles) : maximum(change -> change.elements, ws.refinement.history)
    return [part(reflected.flux); part(transmitted.flux)], time, elements
end
function show_run(name, (parts, time, elements))
    @printf("%-30s %8d %7.1f s   ", name, elements, time)
    println(join([@sprintf("%.4f", x) for x in parts], "   "))
end
run(80e-9; refinement = RefinementPolicy(tolerance = 3e-2))       # compiles

println("\n                                   most             reflected                  transmitted")
println("mesh                           elements      time   ", "550 nm   650 nm   800 nm   "^2)
for h in (80, 40, 20)
    show_run("elements of $h nm", run(h * 1e-9))
end
for (tolerance, halvings) in ((3e-2, 3), (1e-2, 4), (3e-3, 6))
    show_run("tolerance $tolerance, $halvings halvings", run(80e-9; refinement = RefinementPolicy(; tolerance, halvings)))
end
