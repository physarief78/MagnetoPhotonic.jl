# Checks 3.3-B to 3.3-E: waves from a HuygensSurfaceSource, in any direction and in both solvers.

"E of a `PlaneWave` with a given delay and origin at the point r and the times t, in a medium of index n."
function plane_wave_E(w, r, t, n = 1.0)
    σ, ω₀ = w.duration / (2 * sqrt(log(2))), 2π * c0 / w.wavelength
    return map(t) do t
        τ = t - w.delay - n * sum(w.direction[a] * (r[a] - w.origin[a]) for a in eachindex(r)) / c0
        w.amplitude * exp(-(τ / σ)^2 / 2) .* real.(w.polarization .* cis(-ω₀ * τ))
    end
end

"""
    empty_region(wave, settings; D, L, region, background, periodic, …) -> (; leak, trace, ledger)

A wave that enters a `region` of a uniform medium. `leak` is the largest field ever seen outside it, and `trace` the
largest error of E at a point inside, for a wave of 1 V/m.
"""
function empty_region(wave, settings; D, L = 1.6e-6, layers = CPML(thickness = 0.3e-6), background = vacuum, periodic = (), region, ledger,
                      tstop = 45e-15, precision = Float64Precision())
    source, r = HuygensSurfaceSource(wave; region...), ntuple(a -> (0.5 + 0.03a) * L, D)
    c = argmax(abs.(wave.polarization))
    model = MaxwellModel(Scene(; size = ntuple(_ -> L, D), background); terms = (LinearMaxwell(),), sources = (source,),
        boundaries = isempty(periodic) ? (layers,) : (layers, Periodic(periodic...)),
        monitors = (inside = FieldTrace(position = r, component = Symbol(:E, AXES[c])), ledger = EnergyLedger(; every = 20, ledger...)))
    ws = discretize(model, settings; backend = BACKEND, precision, verbose = false)
    if ws isa MP.YeeWorkspace
        b = MP.total_field_box(source, ws.grid)
        past(a, i, half) = b.spans[a] || ((b.walls[a][1] || b.lo[a] ≤ i) && (b.walls[a][2] || i ≤ b.hi[a] - half))
        outside(half) = MP.to_device(BACKEND, [!all(a -> past(a, I[a], half(I[4], a)), 1:3) for I in CartesianIndices(size(ws.E))])
        E_out, H_out = outside((c, a) -> c == a), outside((c, a) -> c != a)
        largest = () -> max(maximum(abs, ws.E .* E_out), maximum(abs, ws.H .* H_out))
    else
        out = findall(.!MP.total_field_elements(source, ws.mesh, ws.units))
        largest = () -> maximum(abs, view(Array(ws.q), :, :, out))
    end
    leak = 0.0
    while MP.si(ws.units, ws.t, MP.Time()) < tstop
        step!(ws)
        ws.n % 20 == 0 && (leak = max(leak, largest()))
    end
    res = MP.results(ws)
    trace = Inf
    if wave isa PlaneWave && wave.delay !== nothing
        exact = getindex.(plane_wave_E(wave, res.inside.position, res.inside.t, sqrt(background.eps_inf)), c)
        trace = maximum(abs, res.inside.values .- exact)
    end
    return (; leak, trace, drift = drift(res.ledger))
end

"The box around the centre of a scene of the size L."
centred(D, b, L = 1.6e-6) = (; box = (ntuple(_ -> L / 2 - b, D), ntuple(_ -> L / 2 + b, D)))

"A pulse of 600 nm that passes the centre of the scene at 24 fs."
lit(direction, polarization; L = 1.6e-6, kw...) = PlaneWave(; wavelength = 600e-9, duration = 4e-15, direction, polarization, delay = 24e-15,
                                                            origin = ntuple(_ -> L / 2, length(direction)), kw...)
at_angle(φ) = (cosd(φ), sind(φ))

@testset "3.3-B a wave in any direction in an empty region" begin
    # On a Yee grid the source brings in a wave of the grid itself, so an empty region leaks only rounding errors, in every
    # direction, polarization and medium, on graded grids and for beams.
    glass = Medium("glass"; eps_inf = 2.25)
    graded = [0.0; cumsum([fill(20e-9, 25); fill(10e-9, 60); fill(20e-9, 25)])]
    @testset "Yee: $name" for (name, D, wave, options, dx) in (
            ("1D, backwards", 1, lit((-1,), :z), (;), 20e-9),
            ("2D, 30°, E in the plane", 2, lit(at_angle(30), :y), (;), 20e-9),
            ("2D, 200°, circular", 2, lit(at_angle(200), (-sind(200), cosd(200), im)), (;), 20e-9),
            ("2D, 45° in glass", 2, lit(at_angle(45), :z), (; background = glass), 20e-9),
            ("2D, graded", 2, lit(at_angle(30), :y), (;), (graded, graded)),
            ("3D, circular", 3, lit((1, 0.5, -0.7), (im, 1, 0)), (;), 40e-9))
        r = empty_region(wave, YeeFDTD(; dx); D, region = centred(D, 0.28e-6), ledger = centred(D, 0.44e-6), options...)
        @test r.leak < 1e-12
        @test r.drift < 1e-12
        # In the region there is the analytic pulse, up to the dispersion of the grid, which starts at the source.
        @test r.trace < (dx == 40e-9 ? 0.05 : name == "2D, 45° in glass" ? 0.03 : 0.015)
    end
    beam(D) = GaussianBeam(wavelength = 600e-9, duration = 4e-15, direction = (1, 0.4, 0.2)[1:D], polarization = :y, waist = 0.4e-6, focus = ntuple(_ -> 0.8e-6, D))
    @test empty_region(beam(2), YeeFDTD(dx = 20e-9); D = 2, region = centred(2, 0.28e-6), ledger = centred(2, 0.44e-6)).leak < 1e-10
    mixed = empty_region(lit(at_angle(30), :y), YeeFDTD(dx = 20e-9); D = 2, region = centred(2, 0.28e-6), ledger = centred(2, 0.44e-6), precision = MixedPrecision())
    @test mixed.leak < 3e-6 && mixed.drift < 1e-6
    # A plane across a cell takes a wave along its axis with Periodic boundaries.
    plane = empty_region(lit((0, -1), :x), YeeFDTD(dx = 20e-9); D = 2, periodic = (:x,), region = (; position = 1.1e-6, axis = :y), ledger = (; box = ((0.0, 0.36e-6), (1.6e-6, 1.24e-6))))
    @test plane.drift < 1e-12 && plane.trace < 0.015

    # On a DG mesh the leak falls with the elements like every other error.
    triangles(n) = NodalDGTD(mesh = rectangle_mesh(size = (2e-6, 2e-6), n = (n, n)), degree = 4)
    wave, medium = lit(at_angle(30), :y; L = 2e-6), (; D = 2, L = 2e-6, layers = CPML(thickness = 0.4e-6))
    coarse, fine = (empty_region(wave, triangles(n); medium..., region = centred(2, 0.4e-6, 2e-6), ledger = centred(2, 0.59e-6, 2e-6)) for n in (10, 20))
    @test fine.leak < 2e-4 && fine.trace < 2e-5 && fine.drift < 1e-6
    @test coarse.trace / fine.trace > 20
    disc = empty_region(wave, triangles(20); medium..., region = (; sphere = ((1e-6, 1e-6), 0.45e-6)), ledger = centred(2, 0.59e-6, 2e-6), background = glass)
    @test disc.trace < 1e-4 && disc.leak < 6e-3
end

@testset "3.3-C the same pulse as from PlaneWavePulse along an axis" begin
    for (D, region, settings) in ((2, centred(2, 0.4e-6, 2e-6), NodalDGTD(mesh = rectangle_mesh(size = (2e-6, 2e-6), n = (20, 20)), degree = 4)),
                                  (3, (; sphere = ((1e-6, 1e-6, 1e-6), 0.45e-6)), NodalDGTD(mesh = box_mesh_3d(size = (2e-6, 2e-6, 2e-6), n = (10, 10, 10)), degree = 2)))
        pulse = (; wavelength = 700e-9, duration = 4e-15, delay = 24e-15, polarization = :y)
        old = PlaneWavePulse(; pulse..., position = 0.6e-6, region...)
        new = HuygensSurfaceSource(PlaneWave(; pulse..., direction = :x, origin = (0.6e-6, 0.0, 0.0)[1:D]); region...)
        @test incident_spectrum(old, [600e-9, 700e-9]) ≈ incident_spectrum(new.wave, [600e-9, 700e-9]) rtol = 1e-14
        a, b = map((old, new)) do source
            model = MaxwellModel(Scene(size = ntuple(_ -> 2e-6, D)); terms = (LinearMaxwell(),), sources = (source,), boundaries = (CPML(thickness = 0.4e-6, reflection = 1e-4),))
            ws = discretize(model, settings; backend = BACKEND, verbose = false)
            solve!(ws; tstop = 26e-15)
            Array(ws.q)
        end
        @test maximum(abs, a) > 0.3
        @test maximum(abs, a .- b) < 1e-12 * maximum(abs, a)
    end
end

@testset "3.3-D energy with every source at an angle" begin
    # A lossy bar in a Bloch-periodic cell with a dipole, and a metal particle in the focus of a beam.
    for D in (2, 3)
        cell, tstop = lit_cell(D, :yee; every = 20)
        @test ledger_drift(solve!(cell; tstop).ledger) < 1e-12
        particle, tstop = lit_particle(D, :yee; every = 20)
        r = solve!(particle; tstop)
        @test ledger_drift(r.ledger) < 1e-12
        @test all(r.far.flux .> 0) && all(r.absorbed.flux .< 0)
    end
    for (build, D, limit) in ((lit_cell, 2, 3e-5), (lit_cell, 3, 1e-5), (lit_particle, 2, 1e-6))
        ws, tstop = build(D, :dg; every = 20)
        @test drift(solve!(ws; tstop).ledger) < limit
    end
end

@testset "3.3-E what a HuygensSurfaceSource refuses" begin
    L, square = 1.6e-6, (b; c = 0.8e-6) -> ((c - b, c - b), (c + b, c + b))
    pulse = PlaneWave(wavelength = 600e-9, duration = 4e-15, direction = at_angle(30), polarization = :z)
    layers = (CPML(thickness = 0.3e-6),)
    function build(source; shapes = (), boundaries = layers, monitors = (;), settings = YeeFDTD(dx = 20e-9), D = 2)
        scene = Scene(size = ntuple(_ -> L, D))
        foreach(s -> add!(scene, s), shapes)
        discretize(MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()), sources = (source,), boundaries, monitors), settings; backend = BACKEND, verbose = false)
    end
    enter(; wave = pulse, kw...) = HuygensSurfaceSource(wave; kw...)
    triangles = NodalDGTD(mesh = rectangle_mesh(size = (L, L), n = (16, 16)), degree = 2)
    glass = Medium("glass"; eps_inf = 2.25)
    @test build(enter(box = square(0.3e-6))) isa MP.YeeWorkspace
    @test_throws "one region" HuygensSurfaceSource(pulse)
    @test_throws "one region" HuygensSurfaceSource(pulse; position = 0.4e-6, box = square(0.3e-6))
    @test_throws "polarized along its own direction" PlaneWave(wavelength = 600e-9, duration = 4e-15, direction = :x, polarization = :x)
    @test_throws "cannot be zero" PlaneWave(wavelength = 600e-9, duration = 4e-15, direction = (0, 0), polarization = :x)
    @test_throws "waist" GaussianBeam(wavelength = 600e-9, duration = 4e-15, direction = :x, polarization = :y, waist = 0, focus = (0, 0))
    @test_throws "reaches into the CPML" build(enter(box = square(0.55e-6)))
    @test_throws "must lie in one uniform medium" build(enter(box = square(0.3e-6)); shapes = (Sphere(glass; center = (0.5e-6, 0.8e-6), radius = 0.1e-6),))
    @test_throws "which has poles" build(enter(box = square(0.3e-6)); shapes = (Sphere(gold_drude(); center = (0.5e-6, 0.8e-6), radius = 0.1e-6),))
    @test_throws "does not take the sphere" build(enter(sphere = ((0.8e-6, 0.8e-6), 0.3e-6)))
    @test_throws "needs periodic boundaries along :y" build(enter(position = 0.5e-6))
    @test_throws "enters along the periodic axis :x" build(enter(position = 0.5e-6); boundaries = (Periodic(:x, :y),))
    @test_throws "BlochPeriodic" build(enter(position = 0.5e-6); boundaries = (layers..., Periodic(:y)))
    @test_throws "points out of the 2D scene" build(enter(box = square(0.3e-6), wave = PlaneWave(wavelength = 600e-9, duration = 4e-15, direction = (1, 0, 1), polarization = :y)))
    @test_throws "Eˣ, Eʸ and Hᶻ" build(enter(box = square(0.3e-6)); settings = triangles)
    # A pulse that spreads more on its way than the source can follow gets a warning.
    short, scene = PlaneWave(wavelength = 400e-9, duration = 1.8e-15, direction = :x, polarization = :y, delay = 10e-15), Scene(size = (32e-6,))
    @test_logs (:warn, r"cuts its pulse off") match_mode = :any discretize(MaxwellModel(scene; terms = (LinearMaxwell(),), boundaries = layers,
        sources = (enter(box = ((1e-6,), (31e-6,)), wave = short),)), YeeFDTD(dx = 40e-9, courant = 0.5); backend = BACKEND, verbose = false)
    # A flux surface says which field it sees, and lies wholly in it.
    flux(b, domain = :total) = (f = FluxSpectrum(box = square(b), wavelengths = [600e-9], field_domain = domain),)
    @test build(enter(box = square(0.3e-6)); monitors = flux(0.4e-6, :scattered)) isa MP.YeeWorkspace
    @test_throws "sees the scattered field" build(enter(box = square(0.3e-6)); monitors = flux(0.4e-6))
    @test_throws "touches the boundary" build(enter(box = square(0.3e-6)); monitors = (f = FluxSpectrum(position = 0.8e-6, wavelengths = [600e-9]),))
end
