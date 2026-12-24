# Checks 3.3-F to 3.3-I: BlochPeriodic boundaries, with exact Bloch modes and oblique waves on layers.

"""
    carry_mode(D, settings; K, k, band, polarization, periods, b) -> error

Starts a cell of a stack of vacuum (120 nm) and ε = 6.25 (80 nm) in an exact Bloch mode, with phases along all axes, and returns
the largest error of E or H after `periods`, relative to the largest value of the field.
"""
function carry_mode(D, settings; K = 5e6, k = (4e6, -7e6), band = 1, polarization = :p, periods = 5.3, b = 100e-9, precision = Float64Precision())
    d₁, d₂, ε₂ = 120e-9, 80e-9, 6.25
    k = D == 2 ? (k[1], 0.0) : k
    (; ω, field) = stack_mode(1.0, d₁, ε₂, d₂, K, k; band, polarization)
    scene = Scene(size = (d₁ + d₂, b, b)[1:D]) do s
        add!(s, Slab(Medium("dense"; eps_inf = ε₂); from = d₁, to = d₁ + d₂))
    end
    model = MaxwellModel(scene; terms = (LinearMaxwell(),), boundaries = (BlochPeriodic(; NamedTuple{AXES[1:D]}((K, k...)[1:D])...),))
    ws = discretize(model, settings; backend = BACKEND, precision, verbose = false)
    u = ws.units
    worst, top = zeros(2), zeros(2)                              # of E and H
    function compare(i, value, exact)
        worst[i], top[i] = max(worst[i], abs(value - exact)), max(top[i], abs(exact))
    end
    if ws isa MP.YeeWorkspace
        half = MP.si(u, ws.grid.dt, MP.Time()) / 2                # H starts half a step before E
        set_initial_field!(ws, (r...) -> field(r...)[1]; H = (r...) -> field(r...)[2] .* cis(ω * half))
        solve!(ws; tstop = periods * 2π / ω)
        f = fields(ws)
        for (i, F, t) in ((1, f.E, f.t), (2, f.H, f.t - half)), c in 1:3
            x = ntuple(a -> (i == 1) == (a == c) ? collect(f.half_nodes[a]) : collect(f.nodes[a])[1:end-1], D)
            for I in CartesianIndices(length.(x))
                compare(i, F[c][I], field(ntuple(a -> x[a][I[a]], D)...)[i][c] * cis(-ω * t))
            end
        end
    else
        # Every element takes the values of its own side of an interface.
        m, elements = ws.mesh, 1:MP.nelements(ws.mesh) ÷ 2
        x = [MP.si.(Ref(u), X, Ref(MP.Length())) for X in MP.coordinates(m)]
        inside(n, e) = (x[1][n, e] + 1e-15 * sign(sum(x[1][:, e]) / size(x[1], 1) - x[1][n, e]), (x[a][n, e] for a in 2:D)...)
        q = zeros(eltype(ws.q), size(ws.q))
        components = D == 2 ? ((1, 1), (1, 2), (2, 3)) : ((1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3))
        scale = (MP.ElectricField(), MP.MagneticField())
        for e in elements, n in axes(x[1], 1), (c, (i, a)) in enumerate(components)
            MP.set_node!(q, m, n, c, e, MP.internal(u, field(inside(n, e)...)[i][a], scale[i]))
        end
        copyto!(ws.q, q)
        MP.fill_halo!(ws)
        foreach(s -> MP.refresh_term!(s, ws), ws.states)
        solve!(ws; tstop = periods * 2π / ω)
        f = fields(ws)
        for e in elements, n in axes(x[1], 1), (i, a) in components
            F = getfield((f.E, f.H)[i], AXES[a])
            compare(i, F[n, e], field(inside(n, e)...)[i][a] * cis(-ω * f.t))
        end
    end
    return maximum(worst ./ top)
end

@testset "3.3-F exact Bloch modes of a layered crystal" begin
    # The phase after five periods is that of the band, so these errors also bound those of its frequency.
    grid(dx) = YeeFDTD(; dx, subpixel = AnisotropicSubpixel())
    for polarization in (:p, :s)
        coarse, fine = (carry_mode(2, grid(dx); polarization) for dx in (4e-9, 2e-9))
        @test fine < 3e-4
        @test coarse / fine > 3.5
    end
    @test carry_mode(3, grid(5e-9)) < 1e-2
    triangles(n) = NodalDGTD(mesh = rectangle_mesh(size = (200e-9, 100e-9), n = (5n, 2n)), degree = 4)
    coarse, fine = (carry_mode(2, triangles(n); band = 3) for n in (1, 2))
    @test fine < 5e-4
    @test coarse / fine > 20
    @test carry_mode(2, triangles(2); precision = MixedPrecision()) < 3e-5
    tetrahedra(degree) = NodalDGTD(; mesh = box_mesh_3d(size = (200e-9, 100e-9, 100e-9), n = (5, 2, 2)), degree)
    for polarization in (:p, :s)
        coarse, fine = (carry_mode(3, tetrahedra(degree); polarization, band = 2) for degree in (3, 4))
        @test fine < 7e-3
        @test coarse / fine > 5
    end
end

"""
    oblique_layers(D, settings, layers; width, angle) -> errors

Layers (medium, thickness, magnetization or nothing) under a wave in the xy plane with both polarizations, or that in the
plane for a 2D mesh. For each the largest error of the complex E₂ and E₃ of the zeroth orders on both sides, relative
to the incident wave.
"""
function oblique_layers(D, settings, layers; width, angle = 40, wavelengths = [560e-9, 600e-9, 650e-9])
    front, duration = 1.0e-6, 8e-15
    both = D == 3 || settings isa YeeFDTD
    wave = PlaneWave(; wavelength = 600e-9, duration, direction = at_angle(angle), polarization = (-sind(angle), cosd(angle), both ? 1 : 0))
    order(position; kw...) = NearToFarMonitor(; position, wavelengths, orders = [ntuple(_ -> 0, D - 1)], kw...)
    function run(medium, d, m)
        scene = Scene(size = (2.0e-6, width, width)[1:D])
        add!(scene, Slab(medium; from = front, to = front + d))
        model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), (m === nothing ? () : (VoigtGyrotropy(magnetization = m),))...),
            sources = (HuygensSurfaceSource(wave; position = 0.6e-6),), boundaries = (CPML(thickness = 0.4e-6, reflection = 1e-6), BlochPeriodic(wave, AXES[2:D]...)),
            monitors = (back = order(0.5e-6; field_domain = :scattered), ahead = order(1.5e-6)))
        return solve!(discretize(model, settings; backend = BACKEND, verbose = false); tstop = 8duration + 40e-15)
    end
    empty = run(vacuum, 100e-9, nothing).ahead.forward.E[2:3, 1, :]          # all amplitudes are those at x = 0
    k = 2π / wave.wavelength * sind(angle)
    return map(layers) do (medium, d, m)
        r = run(medium, d, m)
        maximum(enumerate(wavelengths)) do (w, λ)
            ε = m === nothing ? permittivity(medium, 2π * c0 / λ) * I(3) : permittivity(medium, 2π * c0 / λ, m)
            κ, (ρ, τ) = sqrt((2π / λ)^2 - k^2), layer_waves(ε, d, λ, k)
            back, ahead = r.back.backward.E[2:3, 1, w] .* cis(-2κ * front), r.ahead.forward.E[2:3, 1, w] .* cis(κ * d)
            maximum(abs, [back .- ρ * empty[:, w]; ahead .- τ * empty[:, w]]) / maximum(abs, empty[:, w])
        end
    end
end

@testset "3.3-G amplitudes and phases of layers under oblique light" begin
    glass, metal = Medium("glass"; eps_inf = 2.25), Medium("metal"; eps_inf = 2.0, poles = (Drude(omega_p = 6e15, gamma = 2e14),))
    layers = ((glass, 200e-9, nothing), (metal, 100e-9, nothing))
    coarse, fine = (oblique_layers(2, YeeFDTD(; dx), layers; width = 4dx) for dx in (10e-9, 5e-9))
    @test maximum(fine) < 1e-3
    @test all(coarse ./ fine .> 3.5)
    # Magnetized: in 2D the magnetizations ±z reflect differently, and in 3D the two polarizations mix.
    triangles = NodalDGTD(mesh = rectangle_mesh(size = (2.0e-6, 0.1e-6), n = (20, 1)), degree = 4)
    @test maximum(oblique_layers(2, triangles, (layers[2], (strong_gyrotropy(), 100e-9, (0, 0, -1))); width = 0.1e-6)) < 1e-4
    tetrahedra = NodalDGTD(mesh = box_mesh_3d(size = (2.0e-6, 0.1e-6, 0.1e-6), n = (20, 1, 1)), degree = 3)
    @test only(oblique_layers(3, tetrahedra, ((strong_gyrotropy(), 100e-9, (0.6, -0.5, 0.62)),); width = 0.1e-6)) < 2e-3
end

"The relative differences of the spectra of two runs of `lit_cell`."
function spectra_differ(a, b)
    top = maximum(abs, a.t.flux)
    return max(maximum(abs, a.r.backward.flux .- b.r.backward.flux), maximum(abs, a.t.flux .- b.t.flux)) / top
end

@testset "3.3-H phases at the ends of a cell" begin
    # Where the cell is cut makes no difference, also to structures and dipoles across its ends.
    for (D, solver, half, limit) in ((2, :yee, 0.2e-6, 1e-12), (3, :yee, 0.1e-6, 1e-12), (2, :dg, 0.2e-6, 1e-10), (3, :dg, 0.1e-6, 1e-10))
        a, b = map((0.0, half)) do shift
            ws, tstop = lit_cell(D, solver; shift, dipole = false)
            solve!(ws; tstop)
        end
        @test spectra_differ(a, b) < limit
        @test maximum(abs, a.t.flux) > 0
    end
    # k = 0 is Periodic, with complex fields in place of real ones.
    a, lossy = 0.4e-6, Medium("lossy"; eps_inf = 4.0, poles = (Drude(omega_p = 1.2e16, gamma = 2e15),))
    for settings in (YeeFDTD(dx = 20e-9), NodalDGTD(mesh = rectangle_mesh(size = (2e-6, a), n = (20, 4)), degree = 3))
        runs = map((Periodic(:y), BlochPeriodic(y = 0.0))) do ends
            scene = Scene(size = (2e-6, a)) do s
                add!(s, Box(lossy; from = (1.0e-6, 0.1e-6), to = (1.2e-6, 0.3e-6)))
            end
            wave = PlaneWave(wavelength = 650e-9, duration = 6e-15, direction = :x, polarization = :y)
            model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()), sources = (HuygensSurfaceSource(wave; position = 0.6e-6),),
                boundaries = (CPML(thickness = 0.4e-6), ends), monitors = (t = FluxSpectrum(position = 1.5e-6, wavelengths = [600e-9, 700e-9]),
                                                                          p = FieldTrace(position = (1.4e-6, 0.1e-6), component = :Ey)))
            solve!(discretize(model, settings; backend = BACKEND, verbose = false); tstop = 75e-15)
        end
        @test eltype(runs[1].p.values) == Float64 && eltype(runs[2].p.values) == ComplexF64
        @test maximum(abs, runs[1].p.values .- real.(runs[2].p.values)) < 1e-13 * maximum(abs, runs[1].p.values)
        @test runs[1].t.flux ≈ runs[2].t.flux rtol = 1e-9
    end
    # A row of dipoles with the phases of k radiates into the plane waves k_m = k + 2πm/L, unequally to the two sides.
    L, k, λs = 300e-9, 3e6, [500e-9, 600e-9, 750e-9]
    source = PointDipole(position = (1.0e-6, 130e-9), polarization = :x, wavelength = 600e-9, duration = 4e-15, moment = 1e-24)
    model = MaxwellModel(Scene(size = (2.0e-6, L)); terms = (LinearMaxwell(),), sources = (source,), boundaries = (CPML(thickness = 0.4e-6), BlochPeriodic(y = k)),
        monitors = (back = FluxSpectrum(position = 0.6e-6, wavelengths = λs), ahead = FluxSpectrum(position = 1.4e-6, wavelengths = λs)))
    exact = map(λs, dipole_spectrum(source, λs)) do λ, whole
        ω, k₀ = 2π * c0 / λ, 2π / λ
        p² = whole * 8 / (MP.μ₀ * ω^3)
        sum(m -> (kₘ = k + 2π * m / L; abs(kₘ) < k₀ ? ω * p² / (4 * MP.ε₀ * L) * kₘ^2 / sqrt(k₀^2 - kₘ^2) : 0.0), -2:2)
    end
    for (settings, limit) in ((YeeFDTD(dx = 10e-9), 3e-3), (NodalDGTD(mesh = rectangle_mesh(size = (2.0e-6, L), n = (40, 6)), degree = 4), 5e-6))
        r = solve!(discretize(model, settings; backend = BACKEND, verbose = false); tstop = 90e-15)
        @test r.ahead.flux ≈ exact rtol = limit
        @test -r.back.flux ≈ exact rtol = limit
    end
end

@testset "3.3-I what BlochPeriodic refuses" begin
    L = 0.8e-6
    function build(boundaries...; sources = (), monitors = (;), terms = (LinearMaxwell(),), settings = YeeFDTD(dx = 20e-9))
        discretize(MaxwellModel(Scene(size = (2L, L)); terms, sources, boundaries, monitors), settings; backend = BACKEND, verbose = false)
    end
    layers, triangles = CPML(thickness = 0.3e-6), NodalDGTD(mesh = rectangle_mesh(size = (2L, L), n = (16, 8)), degree = 2)
    wave(angle; duration = 8e-15) = PlaneWave(; wavelength = 600e-9, duration, direction = at_angle(angle), polarization = :y)
    enter(w) = (HuygensSurfaceSource(w; position = 0.4e-6),)
    @test eltype(build(BlochPeriodic(y = 1e6)).E) == ComplexF64
    @test eltype(build(BlochPeriodic(y = 0.0); settings = triangles).q) == Float64
    @test_throws "at least one axis" BlochPeriodic()
    @test_throws "name the periodic axes" BlochPeriodic(wave(30))
    @test_throws "must be finite" BlochPeriodic(y = Inf)
    @test_throws "2D scene does not have" build(BlochPeriodic(z = 1e6))
    @test_throws "both Periodic and BlochPeriodic" build(BlochPeriodic(y = 1e6), Periodic(:y))
    @test_throws "one BlochPeriodic" build(BlochPeriodic(y = 1e6), BlochPeriodic(x = 1e6))
    for settings in (YeeFDTD(dx = 20e-9), triangles)
        @test_throws "drives real fields only" build(layers, BlochPeriodic(y = 1e6); settings, sources = (PlaneWavePulse(wavelength = 600e-9, duration = 4e-15, position = 0.4e-6),))
        # The wave has the phases of the cell, and its whole spectrum lies above the light line.
        @test build(layers, BlochPeriodic(wave(30), :y); settings, sources = enter(wave(30))) isa Union{MP.YeeWorkspace,MP.DGWorkspace}
        @test_throws "BlochPeriodic" build(layers, BlochPeriodic(wave(20), :y); settings, sources = enter(wave(30)))
        @test_throws "would travel along the surface" build(layers, BlochPeriodic(wave(60), :y); settings, sources = enter(wave(60)))
    end
    port = ModePort(position = 0.5e-6)
    @test_throws "guided modes are real" build(layers, BlochPeriodic(y = 1e6); settings = triangles, sources = (ModeSource(port; wavelength = 600e-9, duration = 8e-15),))
    film = cut_mesh(rectangle_mesh(size = (2L, L), n = (16, 8)), 1, 1.0e-6, 8e-9)
    scene = Scene(size = (2L + 8e-9, L)) do s
        add!(s, Slab(gdfeco(); from = 1.0e-6, to = 1.0e-6 + 8e-9))
    end
    @test_throws "SheetFilmGSTC does not take BlochPeriodic" discretize(MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = (0, 0, 1))),
                                                                                         boundaries = (layers, BlochPeriodic(y = 1e6))),
        NodalDGTD(mesh = film, degree = 2, film = SheetFilmGSTC()); backend = BACKEND, verbose = false)
end
