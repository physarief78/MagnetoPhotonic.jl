# DG models with a point dipole, flux spectra and an energy ledger, in periodic cells and on
# curved meshes. The allocation, energy and CPU-GPU checks share them. `thin` = true gives a mesh some
# thin elements, so that a `stepper` = ADER_LTS() takes steps of several lengths, and `refinement` a mesh that changes.

"Local steps on several levels, however few elements a mesh has."
const LOCAL_STEPS = (; stepper = ADER_LTS(overhead = 0), thin = true)

"Drift of the total of an energy ledger, relative to the largest energy in it."
drift(e) = maximum(abs, e.total .- e.total[1]) / max(maximum(abs, e.stored), maximum(abs, e.dissipated), maximum(abs, e.outflow))

uniform_mesh(size::NTuple{2}, n) = rectangle_mesh(; size, n)
uniform_mesh(size::NTuple{3}, n) = box_mesh_3d(; size, n)

"A dipole at r. In 3D its moment (A s m) is small, so that its energy does not hide that of a pulse of 1 V/m."
dg_dipole(r, polarization) = PointDipole(position = r; polarization, wavelength = 700e-9, duration = 4e-15,
                                         moment = length(r) == 2 ? 1e-24 : 1e-31)

"A periodic row of gold rods, cut by the end of the cell, under a plane wave along x and a dipole next to a rod."
function dg_cell(backend = BACKEND; every = 1000, degree = 3, precision = Float64Precision(), stepper = RungeKutta(), thin = false, refinement = nothing)
    p = 0.4e-6
    scene = Scene(size = (3.0e-6, p)) do s
        add!(s, Box(gold_cp(); from = (1.4e-6, -0.1e-6), to = (1.6e-6, 0.1e-6)))
    end
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()),
        sources = (PlaneWavePulse(wavelength = 700e-9, duration = 4e-15, position = 0.9e-6), dg_dipole((1.73e-6, 0.22e-6), :y)),
        boundaries = (CPML(thickness = 0.5e-6), Periodic(:y)),
        monitors = (r = FluxSpectrum(position = 0.7e-6, wavelengths = [650e-9, 800e-9], field_domain = :scattered),
                    t = FluxSpectrum(position = 2.3e-6, wavelengths = [650e-9, 800e-9]),
                    ledger = EnergyLedger(; every, box = ((0.6e-6, 0.0), (2.4e-6, p)))))
    mesh = moved(plane_to(1, 1.5e-6, thin ? 1.585e-6 : 1.5e-6), rectangle_mesh(size = scene.size, n = (30, 4)))
    ws = discretize(model, NodalDGTD(; mesh, degree, stepper, refinement); backend, precision, verbose = false)
    return ws, 45e-15
end

"The same in 3D: gold cubes on a square lattice, a plane wave along z."
function dg_cell_3d(backend = BACKEND; every = 1000, degree = 2, precision = Float64Precision(), stepper = RungeKutta(), thin = false, refinement = nothing)
    p = 0.4e-6
    scene = Scene(size = (p, p, 2.4e-6)) do s
        add!(s, Box(gold_cp(); from = (-0.1e-6, 0.0, 1.2e-6), to = (0.1e-6, 0.2e-6, 1.4e-6)))
    end
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()),
        sources = (PlaneWavePulse(wavelength = 700e-9, duration = 4e-15, position = 0.8e-6, axis = :z, polarization = :x),
                   dg_dipole((0.23e-6, 0.27e-6, 1.52e-6), :z)),
        boundaries = (CPML(thickness = 0.4e-6), Periodic(:x, :y)),
        monitors = (r = FluxSpectrum(position = 0.6e-6, wavelengths = [650e-9, 800e-9], axis = :z, field_domain = :scattered),
                    t = FluxSpectrum(position = 1.8e-6, wavelengths = [650e-9, 800e-9], axis = :z),
                    ledger = EnergyLedger(; every, box = ((0.0, 0.0, 0.5e-6), (p, p, 1.9e-6)))))
    mesh = moved(plane_to(3, 1.3e-6, thin ? 1.385e-6 : 1.3e-6), box_mesh_3d(size = scene.size, n = (4, 4, 24)))
    ws = discretize(model, NodalDGTD(; mesh, degree, stepper, refinement); backend, precision, verbose = false)
    return ws, 45e-15
end

"""
GdFeCo with the refractive indices of Gd26Fe65Co9 at 800 and 532 nm, 2.66 + 3.604i and
1.792 + 2.650i. At 532 nm those of the two circular waves differ by the measured
0.0291 + 0.0494i (Khorsand et al., Phys. Rev. Lett. 108, 127205 (2012)).
"""
gdfeco() = Medium("GdFeCo"; eps_inf = 4.545,
    poles = (Drude(omega_p = 1.006e16, gamma = 1e15, omega_c = -5.1e13),
             Lorentz(delta_eps = 8.458, omega_0 = 2.5e15, gamma = 2e15, omega_c = -5.3e13),
             Lorentz(delta_eps = 3.228, omega_0 = 5e15, gamma = 4e15)))

"A lossy medium whose poles turn as fast as light does."
strong_gyrotropy() = Medium("strong"; eps_inf = 4.0,
    poles = (Drude(omega_p = 1.2e16, gamma = 2e15, omega_c = 3e15),
             Lorentz(delta_eps = 3.0, omega_0 = 4e15, gamma = 1e15, omega_c = -1.5e15)))

const AXES = (:x, :y, :z)
"The axes of a scene from the axes (normal, first tangent, second tangent) of a film. In 2D the first tangent lies in the plane."
scene_axes(D, axis) = t -> D == 2 ? (axis == 1 ? (t[1], t[2]) : (t[2], t[1])) : Tuple(t[mod1(a - axis + 1, 3)] for a in 1:3)
"The axes of the scene along the normal and the tangents of the film."
film_frame(D, axis) = D == 2 ? (axis, 3 - axis, 3) : Tuple(mod1.(axis .+ (0:2), 3))
"The names of the axes along the film."
tangents(D, axis) = Tuple(AXES[a] for a in film_frame(D, axis)[2:D])

"""
    dg_film(D, backend; film, axis, medium, …)

A dipole next to a magnetized patch of an 8 nm film, normal to `axis`. The layer of the film
runs through a CPML along its first tangent and repeats along the second one in 3D. A flux
plane and the box of a ledger cross it.
"""
function dg_film(D, backend = BACKEND; film = SheetFilmGSTC(), axis = 1, medium = strong_gyrotropy(), every = 1000,
                 degree = 4, precision = Float64Precision(), courant = 0.9)
    d, at, order, (n, t₁, t₂) = 8e-9, 1.0e-6, scene_axes(D, axis), AXES[collect(film_frame(D, axis))]
    size, cells = (2.0e-6, 1.2e-6, 0.4e-6), (10, 6, 2)
    scene = Scene(size = order(size .+ (d, 0.0, 0.0))) do s
        add!(s, Box(medium; from = order((at, 0.4e-6, 0.0)), to = order((at + d, 0.6e-6, 0.2e-6))))
    end
    plane(position, axis) = FluxSpectrum(; position, axis, wavelengths = [650e-9, 800e-9])
    model = MaxwellModel(scene;
        terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = D == 2 ? (0, 0, 1) : (0.6, -0.5, 0.62))),
        sources = (dg_dipole(order((at + d + 0.13e-6, 0.55e-6, 0.17e-6)), t₁),),
        boundaries = (CPML(thickness = 0.4e-6), (D == 3 ? (Periodic(t₂),) : ())...),
        monitors = (r = plane(0.6e-6, n), t = plane(1.4e-6 + d, n), along = plane(0.6e-6, t₁),
                    ledger = EnergyLedger(; every, box = (order((0.4e-6, 0.4e-6, 0.0)), order((1.6e-6 + d, 0.8e-6, 0.4e-6))))))
    mesh = cut_mesh(uniform_mesh(order(size), order(cells)), axis, at, d)
    ws = discretize(model, NodalDGTD(; mesh, degree, film, courant); backend, precision, verbose = false)
    return ws, 45e-15
end

"A curved gold rod in a conducting circular cavity with a dipole inside, a flux circle and a ledger of the whole cavity."
function dg_cavity(backend = BACKEND; every = 1000, degree = 3, precision = Float64Precision(), stepper = RungeKutta(), thin = false, refinement = nothing)
    R, c = 0.6e-6, (0.7e-6, 0.7e-6)
    scene = Scene(size = (1.4e-6, 1.4e-6)) do s
        add!(s, Sphere(vacuum; center = c, radius = R))
        add!(s, Sphere(gold_cp(); center = c, radius = R / 3))
    end
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()), sources = (dg_dipole((c[1] + 0.31e-6, c[2]), :x),),
        monitors = (f = FluxSpectrum(sphere = (c, 0.75R), wavelengths = [650e-9, 800e-9]), ledger = EnergyLedger(; every)))
    mesh = moved(circle_to(c, R / 2, thin ? 0.4R : R / 2), disk_mesh(center = c, radius = R, rings = 6))
    ws = discretize(model, NodalDGTD(; mesh, degree, stepper, refinement); backend, precision, verbose = false)
    return ws, 30e-15
end

"A curved gold sphere under a pulse from a total-field sphere in a SphericalPML, with a dipole, a flux sphere and a ledger."
function dg_ball(backend = BACKEND; every = 1000, degree = 2, precision = Float64Precision(), stepper = RungeKutta(), thin = false, refinement = nothing)
    c = (1.1e-6, 1.1e-6, 1.1e-6)
    scene = Scene(size = (2.2e-6, 2.2e-6, 2.2e-6)) do s
        add!(s, Sphere(gold_cp(); center = c, radius = 0.25e-6))
    end
    mesh = ball_mesh_3d(center = c, radii = ((thin ? (0.21e-6,) : ())..., 0.25e-6, 0.40e-6, 0.55e-6, 0.80e-6, 1.00e-6), subdiv = 1)
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()),
        sources = (PlaneWavePulse(wavelength = 0.7e-6, duration = 4e-15, position = c[3], axis = :z, polarization = :x, sphere = (c, 0.55e-6)),
                   dg_dipole(c .+ (0.31e-6, 0.05e-6, 0.03e-6), :x)),
        boundaries = (SphericalPML(center = c, inner_radius = 0.80e-6, outer_radius = 1.00e-6),),
        monitors = (f = FluxSpectrum(sphere = (c, 0.40e-6), wavelengths = [650e-9, 800e-9]),
                    ledger = EnergyLedger(; every, sphere = (c, 0.70e-6))))
    ws = discretize(model, NodalDGTD(; mesh, degree, stepper, refinement); backend, precision, verbose = false)
    return ws, 30e-15
end

sin3n4() = Medium("Si3N4"; eps_inf = 4.0)
silica() = Medium("SiO2"; eps_inf = 2.085)
"A transparent magnet whose resonance lies far away: strong, so that its effect shows in a short guide."
transparent_magnet() = Medium("magnet"; eps_inf = 3.6, poles = (Lorentz(delta_eps = 1.2, omega_0 = 5e15, gamma = 0.0, omega_c = 6e14),))

"""
    strip_model(D; layers, …) -> MaxwellModel

A guide along x made of `layers` = [(medium, thickness, cells), …] (m) stacked along y between
two conducting walls, uniform along z (periodic in 3D). In the absorbing layers a constant permittivity
takes the place of a dispersive medium, and that of vacuum the place of a metal.
"""
function strip_model(D; layers, L = 5e-6, dz = 0.4e-6, pml = 1e-6, m = (0.0, 0.0, 1.0), sources = (), monitors = (;))
    λ₀ = 1.55e-6
    edges = cumsum([0.0; [d for (_, d, _) in layers]])
    scene = Scene(size = (L, edges[end], dz)[1:D]) do s
        for (i, (medium, d, _)) in enumerate(layers)
            box(medium, from, to) = add!(s, Box(medium; from = (from, edges[i], 0.0)[1:D], to = (to, edges[i] + d, dz)[1:D]))
            ε = real(permittivity(medium, 2π * c0 / λ₀)[1])
            isempty(medium.poles) ? box(medium, 0.0, L) : box(medium, pml, L - pml)
            isempty(medium.poles) || ε < 1 || foreach(x -> box(Medium("matched to $(medium.name)"; eps_inf = ε), x...), ((0.0, pml), (L - pml, L)))
        end
    end
    magnet = any(l -> MP.is_gyrotropic(l[1]), layers) ? (VoigtGyrotropy(magnetization = m),) : ()
    return MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), magnet...), sources, monitors,
                        boundaries = (CPML(thickness = pml, axes = (:x,)), (D == 3 ? (Periodic(:z),) : ())...))
end

"The guide of a `strip_model` on a DG mesh with the given cells in each layer. A layer without cells is a film: the mesh leaves it empty for `film`."
function strip_guide(D; layers, L = 5e-6, dx = 0.5e-6, dz = 0.4e-6, film = nothing, degree = 6, backend = BACKEND, precision = Float64Precision(),
                     stepper = RungeKutta(), kwargs...)
    heights, cut = Float64[0.0], nothing
    for (_, d, cells) in layers
        cells == 0 ? (cut = (heights[end], d)) : append!(heights, heights[end] .+ d .* (1:cells) ./ cells)
    end
    n = (round(Int, L / dx), length(heights) - 1, 1)[1:D]
    base = uniform_mesh((L, float(n[2]), dz)[1:D], n)
    at(y) = heights[round(Int, y) + 1]
    mesh = typeof(base)([Base.setindex(p, at(p[2]), 2) for p in base.points], collect(MP.simplices(base)))
    cut === nothing || (mesh = cut_mesh(mesh, 2, cut...))
    return discretize(strip_model(D; layers, L, dz, kwargs...), NodalDGTD(; mesh, degree, film, stepper); backend, precision, verbose = false)
end

"The same guide on a Yee grid with cells of the width `dx`, two of them along z."
yee_guide(D; layers, dx, subpixel = VolumeAverage(), backend = BACKEND, precision = Float64Precision(), kwargs...) =
    discretize(strip_model(D; layers, dz = 2dx, kwargs...), YeeFDTD(; dx, courant = 0.6, subpixel); backend, precision, verbose = false)

"A guide with ports `span` (m) apart, driven by a pulse at the first one, or at the second one if `reverse`. `build` puts it on a mesh or a grid."
function driven_guide(D, layers; build = strip_guide, span = 2e-6, reverse = false, modes = 1, mode = 1, index = nothing,
                      wavelengths = range(1.5e-6, 1.6e-6, 3), duration = 20e-15, more = (;), kwargs...)
    ports = (a = ModePort(; position = 1.5e-6, modes, index), b = ModePort(; position = 1.5e-6 + span, direction = -1, modes, index))
    source = ModeSource(reverse ? ports.b : ports.a; wavelength = 1.55e-6, duration, mode)
    return build(D; layers, L = 3e-6 + span, sources = (source,), monitors = (; S = SParameterMonitor(ports; wavelengths), more...), kwargs...)
end

"""
    lit_guide(D, solver, backend; …) -> (workspace, tstop)

A pulse of a guided mode in a guide with a magnetized film on its core, which crosses the ports, with
fluxes on both sides of the source. On a DG mesh (`:dg`) the film has 8 nm and a ledger counts the
energy; on a grid (`:yee`) it has the 50 nm of a cell. In 3D the guide repeats along z. `thin` = true meshes the film.
"""
function lit_guide(D, solver, backend = BACKEND; every = 1000, precision = Float64Precision(), stepper = RungeKutta(), thin = false)
    layers = [(silica(), 1e-6, 2), (sin3n4(), 0.5e-6, 1), (transparent_magnet(), solver === :yee ? 50e-9 : 8e-9, thin ? 1 : 0), (silica(), 1e-6, 2)]
    flux(position; kwargs...) = FluxSpectrum(; position, wavelengths = [1.5e-6, 1.6e-6], kwargs...)
    more = (ahead = flux(2.5e-6), behind = flux(1e-6; field_domain = :scattered))
    common = (; m = D == 2 ? (0.0, 0.0, 1.0) : (0.6, 0.48, 0.64), backend, precision)
    solver === :yee && return driven_guide(D, layers; build = yee_guide, dx = 50e-9, modes = 2, mode = 2, more, common...), 110e-15
    ledger = EnergyLedger(; every, box = ((1e-6, 0.0, 0.0)[1:D], (4e-6, 2.508e-6, 0.4e-6)[1:D]))
    return driven_guide(D, layers; film = thin ? nothing : SheetFilmGSTC(), modes = D - 1, degree = 3, more = (; more..., ledger), stepper, common...), 110e-15
end

"Puts numbers without any order between -1 and 1 at the nodes of a workspace."
function set_noise!(ws)
    q = zeros(size(ws.q))
    for k in 1:MP.nelements(ws.mesh), c in axes(q, 2), i in 1:MP.nnodes(ws.mesh)
        q[i, c, k] = 2mod(sin(12.9898i + 78.233c + 37.719k) * 43758.5453, 1) - 1
    end
    copyto!(ws.q, eltype(ws.q).(q))
    MP.fill_halo!(ws)
    return ws
end
