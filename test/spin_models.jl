# Runs in which light drives a DynamicLLG ferromagnet, for Stop 6.3 tests, quality checks and CPU/CUDA parity.

"Custom local magnetic energy (cubic anisotropy) for testing automatic energy differentiation."
struct SpinCubic <: MP.MagneticEnergy
    K::Float64
end
MP.energy_density(e::SpinCubic, m, M_s) = e.K * (m[1]^2 * m[2]^2 + m[2]^2 * m[3]^2 + m[3]^2 * m[1]^2)

"Custom asymmetric pairwise magnetic energy (interfacial DMI) for testing transpose coupling."
struct SpinDMI <: MP.MagneticEnergy
    D::Float64
end
MP.couples_cells(::SpinDMI) = true
function MP.energy_density(e::SpinDMI, m, m′, r, M_s)
    len = sqrt(r[1]^2 + r[2]^2 + r[3]^2)
    dx, dy = -r[2] / len, r[1] / len
    c = (m[2] * m′[3] - m[3] * m′[2], m[3] * m′[1] - m[1] * m′[3], m[1] * m′[2] - m[2] * m′[1])
    return (e.D / len) * (dx * c[1] + dy * c[2])
end

"Dielectric ferromagnet (YIG-like) with no dispersive poles."
yig() = Medium("YIG"; eps_inf = 4.5)

"Objective combining MagnetSnapshot (m and energy) and MagnetTrace (m and lost)."
function spin_objective(r)
    m = r.final.m
    n = size(m, 2)
    return sum(m[1, :]) / n - 0.6 * sum(m[2, :]) / n + 1e18 * r.final.energy + r.trace.mx[end] - 0.5 * r.trace.my[end] + 1e-4 * r.trace.lost[end]
end

spin_monitors(after = 0.0; every = 8) = (; trace = MagnetTrace(; every), final = MagnetSnapshot(; after, step = 1e-15))

"""
    spin_run(kind; …) -> (; model, θ, settings, tstop, objective)

A DynamicLLG ferromagnet on a Yee grid:
- `:film`     : 1D dielectric YIG beside `gold_cp()` under `PlaneWavePulse` (no Voigt, empty magnet_entries)
- `:circular` : 1D or 3D metallic `turning()` under circular `HuygensSurfaceSource`, Voigt, IFE, Exchange, optional noise & dark evolution
- `:sphere`   : 3D dielectric YIG sphere beside `gold_cp()` with `AnisotropicSubpixel()`, IFE, Exchange, dark evolution
- `:particle` : 2D metallic `turning()` disc in a `PlaneWavePulse(; box)` with Voigt & Exchange
- `:dipole`   : 2D dielectric YIG disc beside a `PointDipole`
- `:guide`    : 2D silicon guide with metallic `turning()` patch under `ModeSource`, Voigt & Exchange
"""
function spin_run(kind; D = kind === :sphere ? 3 : kind in (:film, :circular) ? 1 : 2, temperature = 0.0, after = 0.0, behind = gold_cp())
    monitors, objective = spin_monitors(after), spin_objective
    if kind === :film
        diel = yig()
        scene = Scene(size = (0.4e-6,)) do s
            add!(s, Box(diel; from = (0.16e-6,), to = (0.24e-6,)))
            add!(s, Box(behind; from = (0.26e-6,), to = (0.30e-6,)))
        end
        model = θ -> MaxwellModel(scene;
            terms = (LinearMaxwell(), DispersivePoles(),
                     DynamicLLG(diel; saturation = θ.Ms, damping = θ.alpha, demagnetization = (0.0, 0.0, 0.6), temperature,
                                energies = (Zeeman((0.0, 0.4, 2.0)), UniaxialAnisotropy(1.5e5; axis = (0.2, 0.3, 1.0)), Exchange(θ.Aex)),
                                cell = 20e-9, initial = x -> (sin(0.4 + 2e6 * x), 0.1, cos(0.4 + 2e6 * x)), seed = 5)),
            sources = (PlaneWavePulse(; θ.wavelength, θ.duration, θ.delay, θ.amplitude, position = 0.08e-6, axis = :x, polarization = :y),),
            boundaries = (CPML(thickness = 40e-9, alpha_max = 1e13),), monitors)
        θ = (amplitude = 2e9, duration = 4e-15, delay = 14e-15, wavelength = 800e-9, Ms = 8e5, alpha = 0.08, Aex = 1.3e-11)
        return (; model, θ, settings = YeeFDTD(dx = 10e-9, courant = 0.9), tstop = 26e-15, objective)
    elseif kind === :circular
        mag = turning()
        dx, sz = (10e-9, 20e-9, 20e-9)[1:D], (0.44e-6, 40e-9, 40e-9)[1:D]
        scene = Scene(s -> add!(s, Box(mag; from = (0.22e-6, 0.0, 0.0)[1:D], to = (0.28e-6, 40e-9, 40e-9)[1:D])); size = sz)
        wave(θ) = PlaneWave(; wavelength = 800e-9, θ.duration, θ.delay, θ.amplitude, direction = :x, polarization = (0, 1, im))
        bnds = (CPML(thickness = 60e-9, axes = (:x,), alpha_max = 1e13), (D == 1 ? () : (Periodic((:y, :z)[1:D-1]...),))...)
        model = θ -> MaxwellModel(scene;
            terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(),
                     InverseFaradayTorque(mag; strength = θ.strength, wavelength = 800e-9),
                     DynamicLLG(mag; saturation = θ.Ms, damping = θ.alpha, temperature,
                                energies = (Zeeman((0.0, 0.4, 1.5)), Exchange(θ.Aex)), cell = 20e-9,
                                initial = (x...) -> (sin(0.35 + 2e6 * x[1]), 0.15, cos(0.35 + 2e6 * x[1])), seed = 7)),
            sources = (HuygensSurfaceSource(wave(θ); position = 0.10e-6),), boundaries = bnds, monitors)
        θ = (amplitude = 2e9, duration = 4e-15, delay = 16e-15, strength = 5e-15, Ms = 8e5, alpha = 0.08, Aex = 1.3e-11)
        return (; model, θ, settings = YeeFDTD(; dx, courant = 0.9), tstop = 30e-15, objective)
    elseif kind === :sphere
        diel = yig()
        scene = Scene(size = (0.3e-6, 0.3e-6, 0.4e-6)) do s
            add!(s, Sphere(diel; center = (0.15e-6, 0.15e-6, 0.18e-6), radius = 40e-9))
            add!(s, Box(behind; from = (0.05e-6, 0.05e-6, 0.25e-6), to = (0.25e-6, 0.25e-6, 0.29e-6)))
        end
        model = θ -> MaxwellModel(scene;
            terms = (LinearMaxwell(), DispersivePoles(),
                     InverseFaradayTorque(diel; strength = θ.strength, wavelength = 800e-9),
                     DynamicLLG(diel; saturation = θ.Ms, damping = θ.alpha, demagnetization = (1/3, 1/3, 1/3), temperature,
                                energies = (Zeeman((0.0, 0.4, 1.0)), Exchange(θ.Aex)), cell = 40e-9,
                                initial = (x, y, z) -> (sin(0.4 + 3e6 * x), 0.1, cos(0.4 + 3e6 * x)))),
            sources = (HuygensSurfaceSource(PlaneWave(; wavelength = 800e-9, duration = 4e-15, delay = 14e-15, θ.amplitude,
                                                      direction = :z, polarization = (1, im, 0)); position = 0.08e-6, axis = :z),),
            boundaries = (CPML(thickness = 60e-9, axes = (:z,), alpha_max = 1e13), Periodic(:x, :y)), monitors)
        θ = (amplitude = 2e9, strength = 5e-15, Ms = 8e5, alpha = 0.08, Aex = 1.3e-11)
        return (; model, θ, settings = YeeFDTD(dx = 20e-9, courant = 0.9, subpixel = AnisotropicSubpixel()), tstop = 24e-15, objective)
    elseif kind === :particle
        mag = turning()
        scene = Scene(s -> add!(s, Sphere(mag; center = (0.24e-6, 0.25e-6), radius = 30e-9)); size = (0.48e-6, 0.48e-6))
        model = θ -> MaxwellModel(scene;
            terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(),
                     DynamicLLG(mag; saturation = θ.Ms, damping = 0.08, energies = (Zeeman((0.0, 0.5, 1.0)), Exchange(1.3e-11)),
                                cell = 20e-9, initial = (x, y) -> (sin(0.3 + 2e6 * x), 0.15, cos(0.3 + 2e6 * x)))),
            sources = (PlaneWavePulse(; wavelength = 800e-9, θ.duration, θ.amplitude, delay = 14e-15, position = 0.12e-6, polarization = :y,
                                      box = ((0.12e-6, 0.12e-6), (0.36e-6, 0.36e-6))),),
            boundaries = (CPML(thickness = 80e-9, alpha_max = 1e13),), monitors)
        return (; model, θ = (amplitude = 5e9, duration = 4e-15, Ms = 8e5), settings = YeeFDTD(dx = 10e-9, courant = 0.9), tstop = 28e-15, objective)
    elseif kind === :dipole
        diel = yig()
        scene = Scene(s -> add!(s, Sphere(diel; center = (0.24e-6, 0.25e-6), radius = 30e-9)); size = (0.48e-6, 0.48e-6))
        model = θ -> MaxwellModel(scene;
            terms = (LinearMaxwell(),
                     DynamicLLG(diel; saturation = θ.Ms, damping = 0.08, energies = (Zeeman((0.0, 0.5, 1.0)), Exchange(1.3e-11)),
                                cell = 20e-9, initial = (x, y) -> (sin(0.3 + 2e6 * x), 0.15, cos(0.3 + 2e6 * x)))),
            sources = (PointDipole(; position = (0.17e-6, 0.21e-6), polarization = :x, θ.wavelength, duration = 4e-15, delay = 14e-15, θ.moment),),
            boundaries = (CPML(thickness = 80e-9, alpha_max = 1e13),), monitors)
        return (; model, θ = (moment = 2e-15, wavelength = 800e-9, Ms = 8e5), settings = YeeFDTD(dx = 10e-9, courant = 0.9), tstop = 28e-15, objective)
    elseif kind === :guide
        diel = yig()
        port = ModePort(position = 0.5e-6)
        scene = Scene(size = (1.5e-6, 2.2e-6)) do s
            add!(s, Box(silicon(); from = (-1e-6, 0.98e-6), to = (3e-6, 1.22e-6)))
            add!(s, Box(diel; from = (0.8e-6, 1.22e-6), to = (0.9e-6, 1.26e-6)))
        end
        model = θ -> MaxwellModel(scene;
            terms = (LinearMaxwell(),
                     DynamicLLG(diel; saturation = θ.Ms, damping = 0.08, energies = (Zeeman((0.0, 0.5, 1.0)), Exchange(1.3e-11)),
                                cell = 40e-9, initial = (x, y) -> (sin(0.3 + 2e6 * x), 0.1, cos(0.3 + 2e6 * x)))),
            sources = (ModeSource(port; wavelength = 1.55e-6, θ.duration, θ.power, θ.delay),),
            boundaries = (CPML(thickness = 0.24e-6, alpha_max = 1e13),), monitors = spin_monitors(after; every = 10))
        return (; model, θ = (power = 5e13, duration = 9e-15, delay = 36e-15, Ms = 8e5), settings = YeeFDTD(dx = 20e-9, courant = 0.9), tstop = 62e-15, objective)
    end
    throw(ArgumentError("no spin run :$kind"))
end

"""
    spin_mesh_run(kind; …) -> (; model, θ, settings, tstop, objective)

DynamicLLG runs on 3D NodalDGTD meshes:
- `:circular` : 3D box mesh, metallic `turning()`, circular `HuygensSurfaceSource`, CPML, Periodic, Voigt, IFE, Exchange, dark snapshot
- `:sphere`   : 3D curved `ball_mesh_3d` dielectric YIG sphere, `SphericalPML`, `PlaneWavePulse(; sphere)`, Exchange
- `:dipole`   : 3D box mesh, dielectric YIG beside a `PointDipole`, CPML, IFE, Exchange
"""
function spin_mesh_run(kind; temperature = 0.0, after = 0.0, degree = 2, settings...)
    monitors, objective = spin_monitors(after), spin_objective
    of(model, θ, tstop, mesh) = (; model, θ, tstop, objective, settings = NodalDGTD(; mesh, degree, settings...))
    if kind === :circular
        mag = turning()
        scene = Scene(s -> add!(s, Box(mag; from = (0.4e-6, 0.0, 0.0), to = (0.44e-6, 40e-9, 80e-9))); size = (0.72e-6, 80e-9, 80e-9))
        light(θ) = PlaneWave(; wavelength = 800e-9, θ.duration, θ.delay, θ.amplitude, direction = :x, polarization = (0, 1, im))
        model = θ -> MaxwellModel(scene;
            terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(),
                     InverseFaradayTorque(mag; strength = θ.strength, wavelength = 800e-9),
                     DynamicLLG(mag; saturation = θ.Ms, damping = θ.alpha, temperature,
                                energies = (Zeeman((0.0, 0.5, 1.0)), Exchange(θ.Aex)), cell = 40e-9,
                                initial = (x, y, z) -> (sin(0.3 + 2e6 * y), 0.2, cos(0.3 + 2e6 * y)), seed = 9)),
            sources = (HuygensSurfaceSource(light(θ); position = 0.24e-6),),
            boundaries = (CPML(thickness = 160e-9, reflection = 1e-2, axes = (:x,)), Periodic(:y, :z)), monitors)
        θ = (amplitude = 2e9, duration = 5e-15, delay = 18e-15, strength = 1e-14, Ms = 8e5, alpha = 0.08, Aex = 1.3e-11)
        return of(model, θ, 36e-15, box_mesh_3d(size = scene.size, n = (18, 2, 2)))
    elseif kind === :sphere
        diel = yig()
        c = (0.6e-6, 0.6e-6, 0.6e-6)
        scene = Scene(s -> add!(s, Sphere(diel; center = c, radius = 0.12e-6)); size = (1.2e-6, 1.2e-6, 1.2e-6))
        model = θ -> MaxwellModel(scene;
            terms = (LinearMaxwell(),
                     DynamicLLG(diel; saturation = θ.Ms, damping = θ.alpha, demagnetization = (1/3, 1/3, 1/3), temperature,
                                energies = (Zeeman((0.0, 0.3, 1.0)), Exchange(θ.Aex)), cell = 0.12e-6,
                                initial = (x, y, z) -> (sin(0.3 + 2e6 * x), 0.1, cos(0.3 + 2e6 * x)))),
            sources = (PlaneWavePulse(; wavelength = 800e-9, θ.duration, θ.amplitude, delay = 16e-15,
                                      position = c[3], axis = :z, polarization = :x, sphere = (c, 0.32e-6)),),
            boundaries = (SphericalPML(center = c, inner_radius = 0.45e-6, outer_radius = 0.56e-6),), monitors)
        θ = (amplitude = 2e9, duration = 4e-15, Ms = 8e5, alpha = 0.08, Aex = 1.3e-11)
        return of(model, θ, 26e-15, ball_mesh_3d(center = c, radii = (0.12e-6, 0.22e-6, 0.32e-6, 0.45e-6, 0.56e-6), subdiv = 1))
    elseif kind === :dipole
        diel = yig()
        scene = Scene(s -> add!(s, Box(diel; from = (0.3e-6, 0.2e-6, 0.2e-6), to = (0.4e-6, 0.3e-6, 0.3e-6))); size = (0.6e-6, 0.5e-6, 0.5e-6))
        model = θ -> MaxwellModel(scene;
            terms = (LinearMaxwell(), InverseFaradayTorque(diel; strength = θ.strength, wavelength = 800e-9),
                     DynamicLLG(diel; saturation = θ.Ms, damping = 0.08, energies = (Zeeman((0.0, 0.4, 1.0)), Exchange(1.3e-11)),
                                cell = 50e-9, initial = (x, y, z) -> (sin(0.3 + 2e6 * x), 0.15, cos(0.3 + 2e6 * x)))),
            sources = (PointDipole(; position = (0.22e-6, 0.25e-6, 0.25e-6), polarization = :y, wavelength = 800e-9, duration = 4e-15, delay = 16e-15, θ.moment),
                       PointDipole(; position = (0.22e-6, 0.25e-6, 0.25e-6), polarization = :z, wavelength = 800e-9, duration = 4e-15, delay = 16.67e-15, moment = 0.8 * θ.moment)),
            boundaries = (CPML(thickness = 100e-9, reflection = 1e-2),), monitors)
        return of(model, (moment = 5e-22, strength = 5e-15, Ms = 8e5), 26e-15, box_mesh_3d(size = scene.size, n = (6, 5, 5)))
    end
    throw(ArgumentError("no spin run :$kind on a 3D mesh"))
end

"The way back of a `spin_run` or `spin_mesh_run` at its end, and its total number of steps."
function spin_way_back(run; backend = BACKEND)
    options = (; backend, precision = Float64Precision(), units = OpticalUnits(), verbose = false)
    there = MP.magnet_run(run.model(run.θ), run.settings, run.tstop, options, WHOLE_RUN)
    seen = MP.objective_view(there)
    slopes = only(last(MP.objective_slopes(run.objective, (seen,))))
    sides = [(; s.p, s.width, models = map(only, s.models)) for s in MP.parameter_sides(MP.design_models(run.model, run.θ), collect(values(run.θ)), nothing)]
    return MP.WayBack(there, seen, slopes, sides, zeros(length(run.θ)), run.settings, options; reverse = true), there.nsteps
end
