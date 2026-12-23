# Light that runs one way through a waveguide with a magnetized film on it is slowed down and
# absorbed a little differently from light that runs the other way: S₂₁ ≠ S₁₂. A film of GdFeCo,
# 8 nm thick and 2 µm long, lies on a Si₃N₄ guide in SiO₂ and is magnetized across the guide.
#     julia --project=test/gmsh examples/one_way_guide.jl
using MagnetoPhotonic, Gmsh, Printf

silica, nitride = Medium("SiO2"; eps_inf = 2.085), Medium("Si3N4"; eps_inf = 4.0)
# A fit to the index of Gd26Fe65Co9 at 800 and 532 nm; the magnetization turns the currents of the
# poles with an omega_c.
gdfeco = Medium("GdFeCo"; eps_inf = 4.545, poles = (
    Drude(omega_p = 1.006e16, gamma = 1e15, omega_c = -5.1e13),
    Lorentz(delta_eps = 8.458, omega_0 = 2.5e15, gamma = 2e15, omega_c = -5.3e13),
    Lorentz(delta_eps = 3.228, omega_0 = 5e15, gamma = 4e15)))
top, thickness, from, to = 2e-6, 8e-9, 3e-6, 5e-6                 # upper face of the core; the film
scene = Scene(size = (8e-6, 3.5e-6 + thickness), background = silica) do s
    add!(s, Slab(nitride; from = top - 0.5e-6, to = top, axis = :y))
    add!(s, Box(gdfeco; from = (from, top), to = (to, top + thickness)))
end
ports = (left = ModePort(position = 2e-6), right = ModePort(position = 6e-6, direction = -1))
wavelengths = [1.5e-6, 1.55e-6, 1.6e-6]
solver = NodalDGTD(mesh = GmshMesher(h_max = 0.4e-6), degree = 4, film = SheetFilmGSTC())

"A pulse of the fundamental mode that enters at one of the ports."
function simulation(port)
    model = MaxwellModel(scene;
        terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = (0.0, 0.0, 1.0))),
        sources = (ModeSource(port; wavelength = 1.55e-6, duration = 20e-15),),
        boundaries = (CPML(thickness = 1e-6, axes = (:x,)),),
        monitors = (; S = SParameterMonitor(ports; wavelengths)))
    return discretize(model, solver)
end

there, back = (solve!(simulation(port); tstop = 300e-15).S for port in ports)
println("\nλ (nm)   |S₂₁|²     |S₁₂|²     |S₁₁|²     phase of S₂₁/S₁₂")
for (i, λ) in enumerate(wavelengths)
    S₂₁, S₁₂, S₁₁ = there.S.right[i], back.S.left[i], there.S.left[i]
    @printf("%4.0f     %.5f    %.5f    %.5f    %+.4f°\n", λ * 1e9, abs2(S₂₁), abs2(S₁₂), abs2(S₁₁), rad2deg(angle(S₂₁ / S₁₂)))
end
