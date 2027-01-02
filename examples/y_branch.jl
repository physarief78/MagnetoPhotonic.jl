# Light from two Si₃N₄ guides that join in a Y-branch, in both solvers. The branch transmits at most half of the power of a
# single arm, and the remainder leaves the guide at the junction. With light in both arms, the output depends on their relative
# phase. In phase, nearly all of the light is transmitted. In antiphase, the light would require a mode that the output guide
# does not support, and nothing is transmitted.
#     julia --project=examples examples/y_branch.jl
using MagnetoPhotonic, Gmsh, Printf

silica, nitride = Medium("SiO2"; eps_inf = 2.085), Medium("Si3N4"; eps_inf = 4.0)
width, middle, offset, gap = 0.25e-6, 2.9e-6, 1.0e-6, 80e-9            # the arms start at the heights middle ± offset
scene = Scene(size = (17e-6, 2middle), background = silica) do s
    for side in (-1, 1)
        bend = cosine_bend((2e-6, middle + side * offset), (10e-6, middle + side * width / 2))
        add!(s, Strip(nitride; path = [(0, middle + side * offset); bend], width))
    end
    add!(s, Strip(nitride; path = [(10e-6, middle), (13e-6, middle), (17e-6, middle)], width = [2width, width, width]))
    # Nitride fills the tip between the arms where it is narrower than `gap`, as on a real chip.
    tip = 10e-6 - 8e-6 * acos(1 - gap / (offset - width / 2)) / π
    add!(s, Box(nitride; from = (tip, middle - width / 2), to = (10e-6, middle + width / 2)))
end

"The amplitude that arrives in the output, and the power that returns into both arms, for light in the lower arm."
function transmission(solver, wavelengths; mode)
    ports = (lower = ModePort(position = 1.5e-6, window = (0, middle), modes = mode),
             upper = ModePort(position = 1.5e-6, window = (middle, 2middle), modes = mode),
             out = ModePort(position = 15.5e-6, direction = -1, modes = mode))
    model = MaxwellModel(scene; terms = (LinearMaxwell(),),
        sources = (ModeSource(ports.lower; mode, wavelength = 800e-9, duration = 8e-15),),
        boundaries = (CPML(thickness = 0.8e-6),),
        monitors = (; S = SParameterMonitor(ports; wavelengths)))
    S = solve!(discretize(model, solver); tstop = 200e-15).S.S
    return S.out[:, end], abs2.(S.lower[:, end]) .+ abs2.(S.upper[:, end])
end

wavelengths = [780e-9, 800e-9, 820e-9]
# In 2D a Yee grid holds the modes of both polarizations, and the one with E in the plane comes second.
yee, _ = transmission(YeeFDTD(dx = 20e-9, subpixel = AnisotropicSubpixel()), wavelengths; mode = 2)
dg, back = transmission(NodalDGTD(mesh = GmshMesher(h_max = 0.35e-6), degree = 5), wavelengths; mode = 1)

println("\nλ (nm)   one arm (Yee)   one arm (DG)   both, in phase (DG)   back into the arms (DG)")
for (i, λ) in enumerate(wavelengths)
    # The arms mirror each other, so light in the upper one arrives with the same amplitude. Two waves of half the power each:
    in_phase = abs2(dg[i] + dg[i]) / 2
    @printf("%4.0f     %.4f          %.4f         %.4f                %.1e\n", λ * 1e9, abs2(yee[i]), abs2(dg[i]), in_phase, back[i])
end
