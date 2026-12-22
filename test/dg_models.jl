# DG models with a point dipole, flux spectra and an energy ledger, in periodic cells and on
# curved meshes. The allocation, energy and CPU-GPU checks share them.

"A dipole at r. In 3D its moment (A s m) is small, so that its energy does not hide that of a pulse of 1 V/m."
dg_dipole(r, polarization) = PointDipole(position = r; polarization, wavelength = 700e-9, duration = 4e-15,
                                         moment = length(r) == 2 ? 1e-24 : 1e-31)

"A periodic row of gold rods, cut by the end of the cell, under a plane wave along x and a dipole next to a rod."
function dg_cell(backend = BACKEND; every = 1000, degree = 3, precision = Float64Precision())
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
    ws = discretize(model, NodalDGTD(; mesh = rectangle_mesh(size = scene.size, n = (30, 4)), degree); backend, precision, verbose = false)
    return ws, 45e-15
end

"The same in 3D: gold cubes on a square lattice, a plane wave along z."
function dg_cell_3d(backend = BACKEND; every = 1000, degree = 2, precision = Float64Precision())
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
    ws = discretize(model, NodalDGTD(; mesh = box_mesh_3d(size = scene.size, n = (4, 4, 24)), degree); backend, precision, verbose = false)
    return ws, 45e-15
end

"A curved gold rod in a conducting circular cavity with a dipole inside, a flux circle and a ledger of the whole cavity."
function dg_cavity(backend = BACKEND; every = 1000, degree = 3, precision = Float64Precision())
    R, c = 0.6e-6, (0.7e-6, 0.7e-6)
    scene = Scene(size = (1.4e-6, 1.4e-6)) do s
        add!(s, Sphere(vacuum; center = c, radius = R))
        add!(s, Sphere(gold_cp(); center = c, radius = R / 3))
    end
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()), sources = (dg_dipole((c[1] + 0.31e-6, c[2]), :x),),
        monitors = (f = FluxSpectrum(sphere = (c, 0.75R), wavelengths = [650e-9, 800e-9]), ledger = EnergyLedger(; every)))
    ws = discretize(model, NodalDGTD(; mesh = disk_mesh(center = c, radius = R, rings = 6), degree); backend, precision, verbose = false)
    return ws, 30e-15
end

"A curved gold sphere under a pulse from a total-field sphere in a SphericalPML, with a dipole, a flux sphere and a ledger."
function dg_ball(backend = BACKEND; every = 1000, degree = 2, precision = Float64Precision())
    c = (1.1e-6, 1.1e-6, 1.1e-6)
    scene = Scene(size = (2.2e-6, 2.2e-6, 2.2e-6)) do s
        add!(s, Sphere(gold_cp(); center = c, radius = 0.25e-6))
    end
    mesh = ball_mesh_3d(center = c, radii = (0.25e-6, 0.40e-6, 0.55e-6, 0.80e-6, 1.00e-6), subdiv = 1)
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()),
        sources = (PlaneWavePulse(wavelength = 0.7e-6, duration = 4e-15, position = c[3], axis = :z, polarization = :x, sphere = (c, 0.55e-6)),
                   dg_dipole(c .+ (0.31e-6, 0.05e-6, 0.03e-6), :x)),
        boundaries = (SphericalPML(center = c, inner_radius = 0.80e-6, outer_radius = 1.00e-6),),
        monitors = (f = FluxSpectrum(sphere = (c, 0.40e-6), wavelengths = [650e-9, 800e-9]),
                    ledger = EnergyLedger(; every, sphere = (c, 0.70e-6))))
    ws = discretize(model, NodalDGTD(; mesh, degree); backend, precision, verbose = false)
    return ws, 30e-15
end
