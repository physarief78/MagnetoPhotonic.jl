# Light incident at 25° on a grating of GdFeCo bars. The script computes the power in each diffraction order
# with both solvers, and the change of the reflection when the magnetization of the bars is reversed (the
# transverse Kerr effect).
#     julia --project=examples examples/oblique_grating.jl
using MagnetoPhotonic, Gmsh, Printf

gdfeco = Medium("GdFeCo"; eps_inf = 4.545, poles = (              # a fit to the index of Gd26Fe65Co9
    Drude(omega_p = 1.006e16, gamma = 1e15, omega_c = -5.1e13),
    Lorentz(delta_eps = 8.458, omega_0 = 2.5e15, gamma = 2e15, omega_c = -5.3e13),
    Lorentz(delta_eps = 3.228, omega_0 = 5e15, gamma = 4e15)))
still = Medium("GdFeCo at rest"; eps_inf = gdfeco.eps_inf, poles = map(gdfeco.poles) do p     # the same without magnetization
    p isa Drude ? Drude(; p.omega_p, p.gamma) : Lorentz(; p.delta_eps, p.omega_0, p.gamma)
end)
period, angle, wavelengths = 0.7e-6, 25, [560e-9, 600e-9, 650e-9]
wave = PlaneWave(wavelength = 600e-9, duration = 8e-15, direction = (cosd(angle), sind(angle)), polarization = :y)

"The power reflected and transmitted in each order, relative to the incident power."
function orders(solver, medium; magnetization = nothing)
    scene = Scene(size = (2.0e-6, period)) do s
        add!(s, Box(medium; from = (0.96e-6, 0.16e-6), to = (1.04e-6, 0.54e-6)))
    end
    plane(position; kw...) = NearToFarMonitor(; position, wavelengths, orders = [0, -1], kw...)
    model = MaxwellModel(scene;
        terms = (LinearMaxwell(), DispersivePoles(), (magnetization === nothing ? () : (VoigtGyrotropy(; magnetization),))...),
        sources = (HuygensSurfaceSource(wave; position = 0.65e-6),),
        boundaries = (CPML(thickness = 0.4e-6), BlochPeriodic(wave, :y)),
        monitors = (back = plane(0.5e-6; field_domain = :scattered), ahead = plane(1.4e-6)))
    r = solve!(discretize(model, solver; verbose = false); tstop = 130e-15)
    incident = incident_spectrum(wave, wavelengths) .* period     # per unit length across the direction of the light
    across = @. sqrt(1 - (sind(angle) * wavelengths / wave.wavelength)^2)
    return r.back.backward.flux ./ (incident .* across)', r.ahead.forward.flux ./ (incident .* across)'
end

yee = YeeFDTD(dx = 5e-9)
dg = NodalDGTD(mesh = GmshMesher(h_max = 80e-9), degree = 4)
(R_yee, T_yee), (R, T) = orders(yee, still), orders(dg, still)
println("\nλ (nm)   order     R (Yee)   R (DG)    T (Yee)   T (DG)")
for (i, λ) in enumerate(wavelengths), (j, m) in enumerate((0, -1))
    @printf("%5.0f     %2d       %.4f    %.4f    %.4f    %.4f\n", λ * 1e9, m, R_yee[j, i], R[j, i], T_yee[j, i], T[j, i])
end
# Order −1 leaves almost along the path of the incident light, where reciprocity allows no effect.
(R₊, _), (R₋, _) = orders(dg, gdfeco; magnetization = (0, 0, 1)), orders(dg, gdfeco; magnetization = (0, 0, -1))
println("\nλ (nm)   order     2 (R₊ − R₋) / (R₊ + R₋)")
for (i, λ) in enumerate(wavelengths), (j, m) in enumerate((0, -1))
    @printf("%5.0f     %2d       %+.3f %%\n", λ * 1e9, m, 200 * (R₊[j, i] - R₋[j, i]) / (R₊[j, i] + R₋[j, i]))
end
