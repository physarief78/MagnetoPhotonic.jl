# Models lit at an angle and by a beam, with HuygensSurfaceSource, BlochPeriodic and
# NearToFarMonitor, for both solvers. The energy, allocation and CPU-GPU checks share them.

"""
    lit_cell(D, solver, backend; shift, dipole, stepper, thin, …) -> (workspace, tstop)

A lossy bar in a Bloch-periodic cell under a plane wave at 30° to x, with a `dipole` behind the bar. `solver` is
:yee or :dg; with :dg the bar is magnetized and `refinement` lets the mesh change. The `shift` (m) moves everything in the cell along the periodic axes.
"""
function lit_cell(D, solver, backend = BACKEND; shift = 0.0, dipole = true, every = 1000, degree = 5 - D, dx = 20e-9, precision = Float64Precision(),
                  stepper = RungeKutta(), thin = false, refinement = nothing)
    a = D == 2 ? 0.4e-6 : 0.2e-6
    size = (2.0e-6, ntuple(_ -> a, D - 1)...)
    corner(x, y, z) = (x, y + shift, z + shift)[1:D]
    point(x, y, z) = (x, mod(y + shift, a), mod(z + shift, a))[1:D]
    scene = Scene(; size) do s
        add!(s, Box(solver === :dg ? strong_gyrotropy() : silver_like(); from = corner(1.0e-6, 0.1e-6, 0.0), to = corner(1.2e-6, 0.1e-6 + a / 2, 0.1e-6)))
    end
    across = D == 2 ? (1.0,) : (0.8, -0.6)
    wave = PlaneWave(wavelength = 650e-9, duration = 6e-15, direction = (cosd(30), (sind(30) .* across)...), polarization = D == 2 ? :y : (0, 1, im))
    planes = (; wavelengths = [600e-9, 700e-9])
    model = MaxwellModel(scene;
        terms = (LinearMaxwell(), DispersivePoles(), (solver === :dg ? (VoigtGyrotropy(magnetization = D == 2 ? (0, 0, 1) : (0.6, -0.5, 0.62)),) : ())...),
        sources = (HuygensSurfaceSource(wave; position = 0.6e-6), (dipole ? (dg_dipole(point(1.36e-6, 0.15e-6, 0.04e-6), :y),) : ())...),
        boundaries = (CPML(thickness = 0.4e-6, reflection = 1e-4), BlochPeriodic(wave, AXES[2:D]...)),
        monitors = (r = NearToFarMonitor(; position = 0.5e-6, orders = [ntuple(_ -> 0, D - 1)], field_domain = :scattered, planes...),
                    t = FluxSpectrum(; position = 1.6e-6, planes...), probe = FieldTrace(position = point(1.4e-6, 0.17e-6, 0.06e-6), component = :Ey),
                    ledger = EnergyLedger(; every, box = ((0.42e-6, 0.0, 0.0)[1:D], (1.58e-6, a, a)[1:D]))))
    mesh() = moved(plane_to(1, 1.1e-6, thin ? 1.185e-6 : 1.1e-6), uniform_mesh(size, round.(Int, size ./ 0.1e-6)))
    settings = solver === :yee ? YeeFDTD(; dx) : NodalDGTD(; mesh = mesh(), degree, stepper, refinement)
    return discretize(model, settings; backend, precision, verbose = false), 60e-15
end

"""
    lit_particle(D, solver, backend; …) -> (workspace, tstop)

A metal particle in the focus of a beam at an angle, with the scattered light far away, what the particle absorbs and
a ledger. In 3D the solver :dg takes a curved sphere inside spherical surfaces and layers.
"""
function lit_particle(D, solver, backend = BACKEND; every = 1000, degree = D == 2 ? 4 : 2, dx = D == 2 ? 20e-9 : 40e-9, precision = Float64Precision(),
                      stepper = RungeKutta(), thin = false, refinement = nothing)
    ball, L = D == 3 && solver === :dg, D == 2 ? 2.0e-6 : 1.6e-6
    c = ntuple(_ -> ball ? 1.1e-6 : L / 2, D)
    region(b, r) = ball ? (; sphere = (c, r)) : (; box = (c .- b, c .+ b))
    scene = Scene(size = 2 .* c) do s
        add!(s, ball ? Sphere(gold_cp(); center = c, radius = 0.25e-6) : Box(gold_cp(); from = c .- 0.1e-6, to = c .+ (D == 2 ? 0.1e-6 : 0.08e-6)))
    end
    beam = GaussianBeam(wavelength = 700e-9, duration = 4e-15, direction = (1, 0.4, -0.7)[1:D], polarization = D == 2 ? :y : (im, 1, 0),
                        waist = 0.4e-6, focus = c .+ 0.03e-6)
    directions = D == 2 ? [(cosd(φ), sind(φ)) for φ in 0:30:330] : [(sind(θ) * cosd(φ), sind(θ) * sind(φ), cosd(θ)) for θ in 0:45:180, φ in 0:60:300]
    near = (; wavelengths = [650e-9, 750e-9])
    boxes = D == 2 ? (0.4e-6, 0.5e-6, 0.3e-6) : (0.32e-6, 0.4e-6, 0.2e-6)
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()), sources = (HuygensSurfaceSource(beam; region(boxes[1], 0.55e-6)...),),
        boundaries = (ball ? SphericalPML(center = c, inner_radius = 0.80e-6, outer_radius = 1.00e-6) : CPML(thickness = D == 2 ? 0.4e-6 : 0.3e-6),),
        monitors = (far = NearToFarMonitor(; region(boxes[2], 0.70e-6)..., directions, field_domain = :scattered, near...),
                    absorbed = FluxSpectrum(; region(boxes[3], 0.40e-6)..., near...),
                    ledger = EnergyLedger(; every, region(boxes[2], 0.70e-6)...)))
    mesh() = ball ? ball_mesh_3d(center = c, radii = ((thin ? (0.21e-6,) : ())..., 0.25e-6, 0.40e-6, 0.55e-6, 0.80e-6, 1.00e-6), subdiv = 1) :
                    moved(plane_to(1, 1.0e-6, thin ? 1.085e-6 : 1.0e-6), uniform_mesh(scene.size, (20, 20)))
    settings = solver === :yee ? YeeFDTD(; dx) : NodalDGTD(; mesh = mesh(), degree, stepper, refinement)
    return discretize(model, settings; backend, precision, verbose = false), 40e-15
end
