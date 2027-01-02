# Shared hybrid FDTD–DGTD models and structured curved meshes for test/hybrid.jl,
# test/quality.jl, and test/gpu/parity.jl (no Gmsh dependency).

"""
    square_disk_mesh(; size, center, radius, n_ang = 32, n_in = 3, n_out = 5) -> TriangleMesh

A conforming 2D triangle mesh of the square `[0, L] × [0, L]` containing a circular inclusion
of `radius` at `center = (L/2, L/2)`. Ring `n_in` lies exactly on the circle so `NodalDGTD`
elevates it to curved edges; outer rings interpolate smoothly to the straight square walls.
"""
function square_disk_mesh(; size, center, radius, n_ang::Int = 32, n_in::Int = 3, n_out::Int = 5)
    Lx, Ly = Float64(size[1]), Float64(size[2])
    cx, cy = Float64(center[1]), Float64(center[2])
    R = Float64(radius)
    n_ang % 4 == 0 || throw(ArgumentError("n_ang must be a multiple of 4"))
    points = NTuple{2,Float64}[(cx, cy)]
    ring_idx = Matrix{Int}(undef, n_in + n_out, n_ang)
    # Place rays starting at π/4 so corners of the square are exact mesh vertices.
    for j in 1:n_ang
        θ = π / 4 + 2π * (j - 1) / n_ang
        ct, st = cos(θ), sin(θ)
        tx = ct > 1e-12 ? (Lx - cx) / ct : ct < -1e-12 ? -cx / ct : Inf
        ty = st > 1e-12 ? (Ly - cy) / st : st < -1e-12 ? -cy / st : Inf
        r_box = min(tx, ty)
        for m in 1:n_in
            r = R * (m / n_in)
            push!(points, (cx + r * ct, cy + r * st))
            ring_idx[m, j] = length(points)
        end
        for m in 1:n_out
            t = m / n_out
            r = R + t * (r_box - R)
            px = m == n_out ? clamp(cx + r * ct, 0.0, Lx) : cx + r * ct
            py = m == n_out ? clamp(cy + r * st, 0.0, Ly) : cy + r * st
            # Snap outer boundary vertices exactly onto the square faces.
            if m == n_out
                abs(px) < 1e-12 * Lx && (px = 0.0)
                abs(px - Lx) < 1e-12 * Lx && (px = Lx)
                abs(py) < 1e-12 * Ly && (py = 0.0)
                abs(py - Ly) < 1e-12 * Ly && (py = Ly)
            end
            push!(points, (px, py))
            ring_idx[n_in + m, j] = length(points)
        end
    end
    tris = NTuple{3,Int}[]
    for j in 1:n_ang
        jn = mod1(j + 1, n_ang)
        push!(tris, (1, ring_idx[1, j], ring_idx[1, jn]))
        for m in 1:(n_in + n_out - 1)
            a, b = ring_idx[m, j], ring_idx[m, jn]
            c, d = ring_idx[m + 1, j], ring_idx[m + 1, jn]
            push!(tris, (a, b, d))
            push!(tris, (a, d, c))
        end
    end
    return TriangleMesh(points, tris)
end

"2D hybrid closed box with a dispersive gold square, total-field box, CPML, fluxes and traces."
function hybrid_2d_gold(backend = BACKEND; precision = Float64Precision(), degree = 3)
    Lx, Ly = 2.0e-6, 1.6e-6
    scene = Scene(size = (Lx, Ly)) do s
        add!(s, Box(gold_cp(); from = (0.94e-6, 0.74e-6), to = (1.06e-6, 0.86e-6)))
    end
    wave = PlaneWave(wavelength = 750e-9, duration = 6e-15, delay = 22e-15, direction = :x, polarization = :y)
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()),
        sources = (HuygensSurfaceSource(wave; box = ((0.44e-6, 0.34e-6), (1.56e-6, 1.26e-6))),),
        boundaries = (CPML(thickness = 0.24e-6),),
        monitors = (sca = FluxSpectrum(box = ((0.36e-6, 0.30e-6), (1.64e-6, 1.30e-6)), wavelengths = [700e-9, 800e-9], field_domain = :scattered),
                    p_out = FieldTrace(position = (0.56e-6, 0.8e-6), component = :Ey),
                    p_in = FieldTrace(position = (1.12e-6, 0.8e-6), component = :Ey)))
    dg_mesh = rectangle_mesh(size = (0.6e-6, 0.6e-6), n = (10, 10))
    ws = discretize(model, HybridFDTD_DGTD(yee = YeeFDTD(dx = 20e-9, courant = 0.95),
                                           dg = NodalDGTD(mesh = dg_mesh, degree = degree),
                                           box = ((0.70e-6, 0.50e-6), (1.30e-6, 1.10e-6)));
                    backend, precision, verbose = false)
    return ws, 35e-15
end

"2D hybrid x-slab with BlochPeriodic oblique plane wave."
function hybrid_2d_bloch(backend = BACKEND; precision = Float64Precision(), degree = 3)
    Lx, Ly = 2.0e-6, 0.6e-6
    θ = 20.0
    wave = PlaneWave(wavelength = 800e-9, duration = 10e-15, delay = 40e-15,
                     direction = (cosd(θ), sind(θ), 0.0), polarization = (-sind(θ), cosd(θ), 0.0))
    model = MaxwellModel(Scene(size = (Lx, Ly)); terms = (LinearMaxwell(),),
        sources = (HuygensSurfaceSource(wave; position = 0.44e-6, axis = :x),),
        boundaries = (CPML(thickness = 0.24e-6, axes = (:x,)), BlochPeriodic(wave, :y)),
        monitors = (p = FieldTrace(position = (0.58e-6, 0.3e-6), component = :Ey),))
    dg_mesh = rectangle_mesh(size = (0.6e-6, Ly), n = (10, 10))
    ws = discretize(model, HybridFDTD_DGTD(yee = YeeFDTD(dx = 20e-9, courant = 0.95),
                                           dg = NodalDGTD(mesh = dg_mesh, degree = degree),
                                           box = ((0.70e-6, 0.0), (1.30e-6, Ly)));
                    backend, precision, verbose = false)
    return ws, 42e-15
end

"2D hybrid magneto-photonic 8 nm GdFeCo SheetFilmGSTC patch heated by a strong pulse."
function hybrid_2d_film(backend = BACKEND; precision = Float64Precision(), every = 1000, degree = 3)
    d = 8e-9
    Lx, Ly = 2.0e-6, 0.4e-6
    x_box0, x_box1 = 0.76e-6, 1.24e-6
    L_box = x_box1 - x_box0
    x_film_loc = (L_box - d) / 2
    x_film = x_box0 + x_film_loc
    scene = Scene(size = (Lx, Ly)) do s
        add!(s, Box(gdfeco(); from = (x_film, 0.0), to = (x_film + d, Ly / 2)))
    end
    model = MaxwellModel(scene;
        terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(),
                 FourTemperatureLLB(gdfeco(); easy_axis = :z, cell = 25e-9, every = 4),
                 InverseFaradayTorque(gdfeco(); strength = 1e-15, wavelength = 800e-9)),
        sources = (PlaneWavePulse(wavelength = 800e-9, duration = 6e-15, position = 0.40e-6, axis = :x, polarization = :y, amplitude = 5e9),),
        boundaries = (CPML(thickness = 0.24e-6, axes = (:x,)), Periodic(:y)),
        monitors = (ledger = EnergyLedger(every = every, box = ((x_box0 + 0.12e-6, 0.0), (x_box1 - 0.12e-6, Ly))),
                    mtrace = MagnetTrace(every = every),
                    msnap = MagnetSnapshot(after = 0.0),
                    r = FluxSpectrum(position = 0.34e-6, wavelengths = [800e-9], axis = :x, field_domain = :scattered),
                    t = FluxSpectrum(position = 1.66e-6, wavelengths = [800e-9], axis = :x)))
    base_mesh = cut_mesh(rectangle_mesh(size = (L_box - d, Ly), n = (8, 4)), 1, x_film_loc, d)
    # Note: cut_mesh extends length along axis 1 by d, matching L_box exactly.
    ws = discretize(model, HybridFDTD_DGTD(yee = YeeFDTD(dx = 20e-9, courant = 0.95),
                                           dg = NodalDGTD(mesh = base_mesh, degree = degree, film = SheetFilmGSTC()),
                                           box = ((x_box0, 0.0), (x_box1, Ly)));
                    backend, precision, verbose = false)
    return ws, 42e-15
end

"3D hybrid closed box with a dispersive gold cube, total-field box, CPML and traces."
function hybrid_3d_gold(backend = BACKEND; precision = Float64Precision(), degree = 2)
    Lx, Ly, Lz = 1.5e-6, 1.2e-6, 1.2e-6
    scene = Scene(size = (Lx, Ly, Lz)) do s
        add!(s, Box(gold_cp(); from = (0.65e-6, 0.50e-6, 0.50e-6), to = (0.85e-6, 0.70e-6, 0.70e-6)))
    end
    wave = PlaneWave(wavelength = 750e-9, duration = 6e-15, delay = 22e-15, direction = :x, polarization = :y)
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()),
        sources = (HuygensSurfaceSource(wave; box = ((0.35e-6, 0.25e-6, 0.25e-6), (1.15e-6, 0.95e-6, 0.95e-6))),),
        boundaries = (CPML(thickness = 0.20e-6),),
        monitors = (p_out = FieldTrace(position = (0.45e-6, 0.6e-6, 0.6e-6), component = :Ey),
                    p_in = FieldTrace(position = (0.88e-6, 0.6e-6, 0.6e-6), component = :Ey)))
    dg_mesh = box_mesh_3d(size = (0.4e-6, 0.4e-6, 0.4e-6), n = (4, 4, 4))
    ws = discretize(model, HybridFDTD_DGTD(yee = YeeFDTD(dx = 25e-9, courant = 0.95),
                                           dg = NodalDGTD(mesh = dg_mesh, degree = degree),
                                           box = ((0.55e-6, 0.40e-6, 0.40e-6), (0.95e-6, 0.80e-6, 0.80e-6)));
                    backend, precision, verbose = false)
    return ws, 30e-15
end

"3D hybrid DynamicLLG ferromagnet illuminated by a circularly polarized pulse from outer Yee."
function hybrid_3d_llg(backend = BACKEND; precision = Float64Precision(), every = 1000, degree = 2)
    Lx, Ly, Lz = 1.4e-6, 0.16e-6, 0.16e-6
    film = Box(gdfeco(); from = (0.66e-6, 0.0, 0.0), to = (0.70e-6, 0.16e-6, 0.08e-6))
    llg = DynamicLLG(gdfeco(); saturation = 8e5, damping = 0.1, cell = 40e-9,
                     initial = (0.3, 0.1, 1.0), demagnetization = (1, 0, 0),
                     energies = (Zeeman((0.1, 0.2, 1.0)), UniaxialAnisotropy(5e5; axis = :x), Exchange(1.3e-11)))
    wave = PlaneWave(wavelength = 800e-9, duration = 5e-15, delay = 18e-15, direction = :x, polarization = (0, 1, im), amplitude = 3e9)
    model = MaxwellModel(Scene(s -> add!(s, film); size = (Lx, Ly, Lz));
        terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(), llg,
                 InverseFaradayTorque(gdfeco(); strength = 2e-13, wavelength = 800e-9)),
        sources = (HuygensSurfaceSource(wave; position = 0.34e-6, axis = :x),),
        boundaries = (CPML(thickness = 0.20e-6, axes = (:x,)), Periodic(:y, :z)),
        monitors = (ledger = EnergyLedger(every = every, box = ((0.60e-6, 0.0, 0.0), (0.80e-6, Ly, Lz))),
                    trace = MagnetTrace(every = every)))
    dg_mesh = box_mesh_3d(size = (0.40e-6, Ly, Lz), n = (10, 2, 2))
    ws = discretize(model, HybridFDTD_DGTD(yee = YeeFDTD(dx = 20e-9, courant = 0.95),
                                           dg = NodalDGTD(mesh = dg_mesh, degree = degree),
                                           box = ((0.50e-6, 0.0, 0.0), (0.90e-6, Ly, Lz)));
                    backend, precision, verbose = false)
    return ws, 24e-15
end
