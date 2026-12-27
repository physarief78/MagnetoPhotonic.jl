# Models with design regions. The tests of the gradients, of the allocations and of the graphics card share them.

"An array of reproducible numbers between −1/2 and 1/2."
scattered(sizes::Int...) = [mod(43758.5453 * sin(12.9898 * k), 1) - 0.5 for k in LinearIndices(sizes)]

glass() = Medium("glass"; eps_inf = 2.1)
silicon() = Medium("silicon"; eps_inf = 12.0)

"""
    one_way_guide(density, port; m = 1) -> MaxwellModel

A nitride guide under a magnet in glass, driven at the port `:left` or `:right` in the mode with E in the plane, which the magnetization m along z
acts on. A region of nitride in glass takes the place of 1.2 µm of the guide.
"""
function one_way_guide(density, port::Symbol; m = 1.0, wavelengths = [1.5e-6, 1.55e-6, 1.6e-6])
    ports = (left = ModePort(position = 1.1e-6, modes = 2), right = ModePort(position = 3.9e-6, direction = -1, modes = 2))
    magnet = Medium("magnet"; eps_inf = 5.0, poles = (Lorentz(delta_eps = 2.0, omega_0 = 4e15, gamma = 4e14, omega_c = 1.5e15),))
    scene = Scene(size = (5e-6, 4.6e-6), background = silica()) do s
        for (from, to) in ((-1e-6, 1.9e-6), (3.1e-6, 6e-6))
            add!(s, Box(sin3n4(); from = (from, 2.05e-6), to = (to, 2.55e-6)))
        end
        add!(s, Box(magnet; from = (1.6e-6, 2.55e-6), to = (3.4e-6, 2.75e-6)))
        add!(s, DesignRegion(sin3n4(); from = (1.9e-6, 1.65e-6), to = (3.1e-6, 2.55e-6), density))
    end
    return MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = (0.0, 0.0, m))),
                        sources = (ModeSource(ports[port]; wavelength = 1.55e-6, duration = 20e-15, mode = 2),), boundaries = (CPML(thickness = 0.5e-6),),
                        monitors = (; S = SParameterMonitor(ports; wavelengths)))
end

"How much more light a one-way guide lets through from the left than from the right, and its phase."
isolation(left, right) = abs2(left.S.S.right[2, 2]) - abs2(right.S.S.left[2, 2]) + 0.3 * angle(left.S.S.right[1, 2] / right.S.S.left[1, 2]) +
                         0.2 * abs2(left.S.S.left[3, 2])

"""
    lit_metal(density) -> MaxwellModel

A pattern of gold in a glass disc beside a magnet, under a pulse from a total-field box in 2D: with the light scattered in all and in some
directions, the light absorbed, and the field at a point.
"""
function lit_metal(density; wavelengths = [650e-9, 750e-9])
    scene = Scene(size = (1.6e-6, 1.6e-6)) do s
        add!(s, Sphere(glass(); center = (0.8e-6, 0.8e-6), radius = 0.21e-6))
        add!(s, Sphere(strong_gyrotropy(); center = (0.8e-6, 1.09e-6), radius = 0.06e-6))
        add!(s, DesignRegion(gold_drude(); from = (0.7e-6, 0.72e-6), to = (0.9e-6, 0.86e-6), density, radius = 45e-9, steepness = 3))
    end
    wave = PlaneWave(wavelength = 700e-9, duration = 5e-15, direction = (cosd(30), sind(30), 0.0), polarization = (-sind(30), cosd(30), 0.8))
    box(d) = ((0.8e-6 - d, 0.8e-6 - d), (0.8e-6 + d, 0.8e-6 + d))
    return MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = (x, y) -> (0.5, 0.3, 0.6 + 1e6 * (x - 0.8e-6)))),
                        sources = (HuygensSurfaceSource(wave; box = box(0.45e-6)),), boundaries = (CPML(thickness = 0.24e-6),),
                        monitors = (absorbed = FluxSpectrum(; box = box(0.38e-6), wavelengths), probe = FieldTrace(position = (0.8e-6, 0.6e-6), component = :Ez),
                                    point = FieldSpectrum(; position = (0.8133e-6, 0.913e-6), wavelengths = [700e-9]),
                                    far = NearToFarMonitor(; box = box(0.5e-6), wavelengths, field_domain = :scattered, directions = [(1, 0), (0, 1), (-1, 1)])))
end

"The light that a model like `lit_metal` absorbs, its field at the point and the light it scatters, of the order of 1 each."
function heat_and_light(r)
    scale = 1e-28
    return -sum(r.absorbed.flux) / scale - 0.3 * log(abs2(r.point.E[1, 1]) / abs2(r.point.E[2, 1])) + r.far.intensity[2, 1] / r.far.flux[2] +
           real(r.far.E[3, 1, 1] / r.far.E[1, 2, 2])
end

"""
    tilted_grating(D, density; angle = 20) -> MaxwellModel

A periodic silicon pattern on a magnetic film in glass, under a wave at an `angle` (degrees) in the plane of x and the last axis, with the diffraction orders on both sides.
"""
function tilted_grating(D, density; angle = 20, wavelengths = [700e-9, 800e-9])
    size, up = D == 2 ? (0.9e-6, 1.6e-6) : (0.6e-6, 0.4e-6, 1.4e-6), (0.0, 0.0, 1.0)[3-D+1:3]
    n = sqrt(2.1)
    direction(sine) = D == 2 ? (sine, -sqrt(1 - sine^2), 0.0) : (sine, 0.0, -sqrt(1 - sine^2))
    d = direction(sind(angle) / n)
    wave = PlaneWave(wavelength = 750e-9, duration = 6e-15, direction = d, polarization = D == 2 ? (-d[2], d[1], 0.7) : (-d[3], 0.7, d[1]))
    top = size[D] - 0.4e-6
    scene = Scene(; size, background = glass()) do s
        add!(s, Slab(strong_gyrotropy(); from = 0.6e-6, to = 0.64e-6, axis = (:x, :y, :z)[D]))
        add!(s, DesignRegion(Medium("nitride"; eps_inf = 4.0); from = (0.1e-6, 0.1e-6, 0.0)[4-D:3] .+ 0.64e-6 .* up,
                             to = (size[1:D-1] .- 0.1e-6..., 0.0) .+ 0.84e-6 .* up, density))
    end
    across = (; axis = (:x, :y, :z)[D], wavelengths)
    sides = angle == 0 ? (Periodic((:x, :y)[1:D-1]...),) : (BlochPeriodic(wave, :x; index = n), (D == 3 ? (Periodic(:y),) : ())...)
    return MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = (0.4, 0.3, 0.8))),
                        sources = (HuygensSurfaceSource(wave; position = top - 0.1e-6, axis = across.axis),), boundaries = (CPML(thickness = 0.3e-6), sides...),
                        monitors = (through = NearToFarMonitor(; position = 0.4e-6, across...),
                                    back = NearToFarMonitor(; position = top, field_domain = :scattered, across...)))
end

"""
    design_workspace(D, run, backend; precision) -> workspace

The first or the second `run` of a design gradient in D dimensions: a tilted grating with every monitor that it takes, and the light sent back from all of them.
"""
function design_workspace(D, run, backend = BACKEND; precision = Float64Precision())
    density = 0.5 .+ 0.8 .* scattered(ntuple(_ -> 3, D - 1)..., 2)
    grating, wavelengths = tilted_grating(D, density), [700e-9, 800e-9]
    middle = grating.scene.size ./ 2
    model = MaxwellModel(grating.scene; grating.terms, grating.sources, grating.boundaries,
                         monitors = (; grating.monitors..., point = FieldSpectrum(; position = middle, wavelengths),
                                       plane = FluxSpectrum(; position = 0.45e-6, axis = (:x, :y, :z)[D], wavelengths)))
    settings, options = YeeFDTD(dx = D == 2 ? 25e-9 : 50e-9), (; backend, precision, units = OpticalUnits(), verbose = false)
    run == 1 && return first(MP.watched_workspace(model, settings, options))
    seen = MP.first_run(model, settings, 25e-15, options)
    found = MP.run_spectra(seen)
    return MP.return_workspace(seen, MP.with_numbers(found, ones(MP.count_numbers(found))), settings, 1e-6, options; reverse = true).ws
end
