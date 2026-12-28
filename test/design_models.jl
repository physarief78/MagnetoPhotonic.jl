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
    run == 1 && return first(MP.watched_workspace(model, settings, options, MP.RegionSpectra))
    seen = MP.first_run(model, settings, 25e-15, options)
    found = MP.run_spectra(seen)
    return MP.return_workspace(seen, MP.with_numbers(found, ones(MP.count_numbers(found))), 1e-6, options; reverse = true).ws
end

# Models of which the shapes are the parameters, with meshes that fit them at the design θ.

"""
    lit_triangle(corners; direction = (1, 0, 0), m = 0.9) -> MaxwellModel

A magnet with the given `corners` (2 × 3 numbers, m) under a pulse in 2D: the light that it absorbs and scatters, and the field at a point beside it and at one inside.
"""
function lit_triangle(corners; direction = (1, 0, 0), m = 0.9, wavelengths = [650e-9, 750e-9])
    scene = Scene(size = (1.6e-6, 1.4e-6)) do s
        add!(s, Polygon(strong_gyrotropy(); points = [(corners[1, i], corners[2, i]) for i in axes(corners, 2)]))
    end
    wave = PlaneWave(; wavelength = 700e-9, duration = 5e-15, direction, polarization = (0, 1, 0))
    box(d) = ((0.3e-6 + d, 0.2e-6 + d), (1.3e-6 - d, 1.1e-6 - d))
    return MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = (0.0, 0.0, m))),
                        sources = (HuygensSurfaceSource(wave; box = box(0.1e-6)),), boundaries = (CPML(thickness = 0.2e-6),),
                        monitors = (absorbed = FluxSpectrum(; box = box(0.2e-6), wavelengths),
                                    far = NearToFarMonitor(; box = box(0.0), wavelengths, field_domain = :scattered, directions = [(1, 0), (0, 1), (-1, 1)]),
                                    beside = FieldSpectrum(; position = (1.03e-6, 0.86e-6), wavelengths), inside = FieldSpectrum(; position = (0.67e-6, 0.58e-6), wavelengths)))
end
triangle_corners() = 1e-6 .* [0.6 0.9 0.6; 0.5 0.5 0.8]
triangle_mesh() = rectangle_mesh(size = (1.6e-6, 1.4e-6), n = (16, 14))

"Numbers of the order of 1 from all monitors of a `lit_triangle`."
light_around(r) = log(-sum(r.absorbed.flux)) + r.far.intensity[2, 1] / r.far.intensity[1, 2] + real(r.far.E[2, 1, 1] / r.far.E[1, 2, 1]) +
                  abs2(r.beside.E[2, 1] / r.beside.E[1, 2]) + angle(r.inside.E[2, 1] / r.inside.E[1, 1])

"""
    lit_disks(θ) -> MaxwellModel

A gold disk of the radius `θ.radius` with its centre at `θ.at` in a glass disk of the radius `θ.shell`, in 2D (m).
"""
function lit_disks(θ; wavelengths = [650e-9, 750e-9])
    c = (0.8e-6, 0.8e-6)
    scene = Scene(size = 2 .* c) do s
        add!(s, Sphere(vacuum; center = c, radius = 0.8e-6))
        add!(s, Sphere(glass(); center = c, radius = θ.shell))
        add!(s, Sphere(gold_drude(); center = c .+ θ.at, radius = θ.radius))
    end
    wave = PlaneWave(wavelength = 700e-9, duration = 5e-15, direction = (0.6, 0.8, 0.0), polarization = (0.8, -0.6, 0.0))
    return MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()), sources = (HuygensSurfaceSource(wave; sphere = (c, 0.5e-6)),),
                        monitors = (far = NearToFarMonitor(; sphere = (c, 0.6e-6), wavelengths, field_domain = :scattered, directions = [(1, 0), (0, 1)]),
                                    inside = FieldSpectrum(; position = c .+ (0.02e-6, 0.24e-6), wavelengths)))
end
disk_sizes() = (radius = 0.2e-6, at = (0.0, 0.0), shell = 0.3e-6)
disks_mesh() = disk_mesh(center = (0.8e-6, 0.8e-6), radius = 0.8e-6, rings = 8)
light_of_disks(r) = log(r.far.intensity[1, 1]) + r.far.intensity[2, 2] / r.far.intensity[1, 2] + abs2(r.inside.E[1, 1] / r.inside.E[2, 2])

"""
    slotted_guide(θ, port) -> MaxwellModel

A silicon guide with a slot of the width `θ.width` at `θ.at` (m), half of it filled with a magnet, driven at one of the ports `:left` and `:right`, in 2D.
"""
function slotted_guide(θ, port::Symbol)
    ports = (left = ModePort(position = 1e-6), right = ModePort(position = 3e-6, direction = -1))
    ends = (θ.at - θ.width / 2, θ.at + θ.width / 2)
    scene = Scene(size = (4e-6, 2e-6)) do s
        add!(s, Slab(silicon(); axis = :y, from = 0.8e-6, to = 1.2e-6))
        add!(s, Box(glass(); from = (ends[1], 0.8e-6), to = (ends[2], 1.0e-6)))
        add!(s, Box(strong_gyrotropy(); from = (ends[1], 1.0e-6), to = (ends[2], 1.2e-6)))
    end
    return MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = (0.0, 0.0, 1.0))),
                        sources = (ModeSource(ports[port]; wavelength = 1.55e-6, duration = 20e-15),), boundaries = (CPML(thickness = 0.4e-6),),
                        monitors = (; S = SParameterMonitor(ports; wavelengths = [1.5e-6, 1.6e-6])))
end
slot_sizes() = (at = 2e-6, width = 0.4e-6)
slotted_mesh() = rectangle_mesh(size = (4e-6, 2e-6), n = (20, 10))

"How differently light passes a guide in both directions, its phase, and the light sent back."
one_way(left, right) = log(abs2(left.S.S.right[1]) / abs2(right.S.S.left[1])) + angle(left.S.S.right[2]) + abs2(right.S.S.right[2])

"""
    tilted_rods(θ; angle = 25) -> MaxwellModel

Magnetized rods of the width `θ.width` and the height `θ.height` at `θ.at` (m) in each cell on a glass plate, under a wave at an `angle` (degrees), in 2D.
"""
function tilted_rods(θ; angle = 25, period = 0.5e-6, wavelengths = [650e-9, 750e-9])
    wave = PlaneWave(wavelength = 700e-9, duration = 6e-15, direction = (sind(angle), -cosd(angle), 0), polarization = (cosd(angle), sind(angle), 0))
    scene = Scene(size = (period, 1.6e-6)) do s
        add!(s, Slab(glass(); axis = :y, from = 0.0, to = 0.6e-6))
        add!(s, Box(strong_gyrotropy(); from = (θ.at - θ.width / 2, 0.6e-6), to = (θ.at + θ.width / 2, 0.6e-6 + θ.height)))
    end
    across = (; axis = :y, wavelengths)
    return MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = (0.0, 0.0, 0.7))),
                        sources = (HuygensSurfaceSource(wave; position = 1.2e-6, axis = :y),), boundaries = (CPML(thickness = 0.2e-6, axes = (:y,)), BlochPeriodic(wave, :x)),
                        monitors = (back = NearToFarMonitor(; position = 1.3e-6, field_domain = :scattered, across...), through = FluxSpectrum(; position = 0.4e-6, across...),
                                    beside = FieldSpectrum(; position = (0.07e-6, 0.64e-6), wavelengths)))
end
rods_mesh() = rectangle_mesh(size = (0.5e-6, 1.6e-6), n = (5, 16))
light_of_rods(r) = log(abs(r.through.flux[1])) + sum(abs2, r.back.forward.E[:, 1, 2]) / sum(abs2, r.back.forward.E[:, 1, 1]) + abs2(r.beside.E[1, 1] / r.beside.E[2, 2])

"A dipole in 3D, for the models with shapes as parameters."
shape_dipole(position) = PointDipole(; position, polarization = :x, wavelength = 700e-9, duration = 5e-15, moment = 1e-29)

"""
    prism_on_plate(θ) -> MaxwellModel

A magnetized prism with three corners at `θ.x`, `θ.y` and its top at `θ.top` (m) on a glass plate in 3D, with a dipole beside it.
"""
function prism_on_plate(θ)
    scene = Scene(size = (1.2e-6, 1.2e-6, 1.1e-6)) do s
        add!(s, Slab(glass(); axis = :z, from = 0.0, to = 0.4e-6))
        add!(s, Polygon(strong_gyrotropy(); points = [(θ.x[i], θ.y[i]) for i in 1:3], axis = :z, from = 0.4e-6, to = θ.top))
    end
    return MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = (0.3, -0.4, 0.7))),
                        sources = (shape_dipole((0.93e-6, 0.96e-6, 0.93e-6)),),
                        monitors = (; beside = FieldSpectrum(position = (0.29e-6, 0.97e-6, 0.97e-6), wavelengths = [650e-9, 750e-9])))
end
prism_sizes() = (x = 1e-6 .* [0.4, 0.8, 0.8], y = 1e-6 .* [0.4, 0.4, 0.8], top = 0.55e-6)
prism_mesh() = drawn_mesh(rectangle_mesh(size = (1.2e-6, 1.2e-6), n = (6, 6)), 1e-6 .* [0.0, 0.2, 0.4, 0.55, 0.8, 1.1])

"""
    lit_ball(θ; alpha = 0) -> MaxwellModel

A magnetized ball of the radius `θ.radius`, shifted by `θ.shift` along z (m), beside a dipole in a spherical absorbing layer, with the light that it sends out.
"""
function lit_ball(θ; alpha = 0.0, wavelengths = [650e-9, 750e-9])
    c = (0.9e-6, 0.9e-6, 0.9e-6)
    scene = Scene(size = 2 .* c) do s
        add!(s, Sphere(vacuum; center = c, radius = 0.8e-6))
        add!(s, Sphere(strong_gyrotropy(); center = c .+ (0.0, 0.0, θ.shift), radius = θ.radius))
    end
    return MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = (0.3, -0.4, 0.8))),
                        sources = (shape_dipole(c .+ (0.05e-6, 0.02e-6, 0.45e-6)),),
                        boundaries = (SphericalPML(; center = c, inner_radius = 0.55e-6, outer_radius = 0.8e-6, reflection = 1e-2, alpha),),
                        monitors = (; far = NearToFarMonitor(; sphere = (c, 0.55e-6), wavelengths, directions = [(0.6, 0.0, 0.8), (0.0, -1.0, 0.0)])))
end
ball_sizes() = (radius = 0.2e-6, shift = 0.0)
lit_ball_mesh() = ball_mesh_3d(center = (0.9e-6, 0.9e-6, 0.9e-6), radii = (0.2e-6, 0.36e-6, 0.55e-6, 0.8e-6), subdiv = 1)
light_of_ball(r) = log(sum(r.far.flux)) + r.far.intensity[1, 1] / r.far.intensity[2, 2] + real(r.far.E[2, 1, 2] / r.far.E[1, 2, 2])

"""
    returning_light(model, mesh; degree = 2, backend) -> workspace

The second run of a gradient by shapes for a `model` of the shape tests, with the light sent back from all its monitors.
"""
function returning_light(model, mesh; degree = 2, backend = BACKEND)
    options, settings = (; backend, precision = Float64Precision(), units = OpticalUnits(), verbose = false), NodalDGTD(; mesh, degree)
    run = MP.moving_run(model, settings, [1, 2], 1:6, 5e-15, options)
    found = MP.run_spectra(run)
    return MP.return_workspace(run, MP.with_numbers(found, ones(MP.count_numbers(found))), 1e-6, options; reverse = true).ws
end
