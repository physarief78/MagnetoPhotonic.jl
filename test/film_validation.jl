# Stop 3.1. A successful solve must use the requested materials and aperture.
@testset "3.1 film validation" begin
    L, at, d = 1e-6, 500e-9, 8e-9
    base = rectangle_mesh(size = (L, L), n = (4, 4))
    cut = cut_mesh(base, 1, at, d)
    coat, glass = Medium("coating"; eps_inf = 9), Medium("glass"; eps_inf = 2.25)
    slab(md) = Slab(md; from = at, to = at + d)
    patch(md, y, z) = Box(md; from = (at, y), to = (at + d, z))
    scene(shapes...) = Scene(s -> foreach(x -> add!(s, x), shapes); size = (L + d, L))
    function build(s, mesh = cut; film = SheetFilmGSTC(), kwargs...)
        m = MaxwellModel(s; terms = (LinearMaxwell(), DispersivePoles()), kwargs...)
        return discretize(m, NodalDGTD(; mesh, degree = 2, film); backend = BACKEND, verbose = false)
    end

    @testset "Every visible region counts" begin
        hidden = patch(coat, 55e-9, 79e-9)
        cover = Slab(glass; from = 0.0, to = at + 0.5e-9)
        for film in (SheetFilmGSTC(), VolumetricFilm())
            @test_throws "follow the edges" build(scene(hidden); film)
            @test_throws "one medium" build(scene(slab(coat), cover); film)
        end
        # Later shapes may legitimately obscure all of the first one.
        @test build(scene(hidden, slab(glass))).mesh.film.media == [glass]
        @test build(scene(cover, slab(coat))).mesh.film.media == [coat]
        @test_throws "named" build(scene(patch(coat, 0., L/2), patch(Medium("coating"), L/2, L)))
        # Periodic image of a coating crossing the seam.
        f = build(scene(patch(coat, -L/4, L/4)); boundaries = (Periodic(:y),)).mesh.film
        @test sum(2f.area[i] * f.thickness[i] for i in 1:length(f) if f.media[f.medium[i]] == coat) ≈ L/2 * d * 1e12

        # A rectangle inside the face's bounding box may lie outside the triangle.
        vertices = ((at, 0., 0.), (at, L, 0.), (at, 0., L))
        layer = MP.FilmLayer(1, at, at + d)
        function triangle(y)
            s = Scene(size = (L + d, L, L))
            add!(s, Box(coat; from = (at, y, y), to = (at + d, y + 24e-9, y + 24e-9)))
            return MP.film_medium(s, vertices, layer)
        end
        @test triangle(0.6L) == MP.vacuum
        @test triangle(0.5L) == MP.vacuum
        @test_throws "one medium" triangle(0.49L)
    end

    @testset "CPML contact and partial penetration" begin
        s = Scene(size = (2L + d, L))
        add!(s, slab(silver_like()))
        mesh = cut_mesh(rectangle_mesh(size = (2L, L), n = (24, 12)), 1, at, d)
        run_at(offset) = build(s, mesh; boundaries = (CPML(thickness = at + offset, axes = (:x,)),))
        @test MP.film_state(run_at(0.)).film.layer === nothing
        for offset in (0.5e-9, 3e-9, 5e-9)
            @test_throws "end the film before the layer" run_at(offset)
        end
    end

    @testset "Active components and zero drive" begin
        zero_field(x, y) = (0., 0., 0.)
        ws = build(scene(slab(coat)))
        bad(x) = at < x < at + d ? 1. : 0.
        @test_throws "Eᶻ must be zero" set_initial_field!(ws, (x, y) -> (0., 0., bad(x)))
        @test_throws "Hˣ and Hʸ must be zero" set_initial_field!(ws, zero_field; H = (x, y) -> (bad(x), 0., 0.))
        @test Drude(1e15, 1e14) == Drude(omega_p = 1e15, gamma = 1e14)
        @test Lorentz(2., 1e15, 1e14) == Lorentz(delta_eps = 2., omega_0 = 1e15, gamma = 1e14)
        md = Medium("glass"; eps_inf = 2.25, poles = (Drude(0., 1e14), Lorentz(0., 1e15, 1e14)))
        @test md == glass
        # Same medium in both the volume and the film.
        function energy(medium)
            s = Scene(size = (L + d, L), background = medium)
            add!(s, slab(medium))
            w = build(s; monitors = (; ledger = EnergyLedger(every = 1)))
            set_initial_field!(w, (x, y) -> (0., sinpi(x / (L + d)), 0.))
            for _ in 1:4
                step!(w)
            end
            return results(w).ledger
        end
        r, ref = energy(md), energy(glass)
        @test all(isfinite, r.stored) && r.stored ≈ ref.stored
        @test all(isfinite, r.dissipated) && r.dissipated ≈ ref.dissipated
    end
end

@testset "3.1 common flux aperture" begin
    L = 1e-6
    plane(x; kwargs...) = FluxSpectrum(; position = x, wavelengths = [600e-9], kwargs...)
    function build_flux(solver, monitors; boundaries = (), size = (L, L))
        model = MaxwellModel(Scene(; size); terms = (LinearMaxwell(),), boundaries, monitors)
        return discretize(model, solver; backend = BACKEND, verbose = false)
    end
    dg = NodalDGTD(mesh = rectangle_mesh(size = (L, L), n = (16, 16)), degree = 2)
    yee = YeeFDTD(dx = L / 16)
    widths(s::MP.FluxSpectrumState) = (sum(only(s.planes).weight_bc), sum(only(s.planes).weight_cb))
    function widths(s::MP.FluxSpectrumDGState)
        f = only(s.surfaces)
        w = sum(f.sJ) * sum(f.mass)
        return (w, w)
    end
    for x in (Inf, -Inf, NaN)
        @test_throws "finite" plane(x)
    end
    @test_throws "only" FluxSpectrum(box = ((0., 0.), (L, L)), wavelengths = [600e-9], include_layers = true)
    for solver in (yee, dg)
        for x in (-0.5L, 0., L, 1.5L)
            @test_throws ArgumentError build_flux(solver, (; f = plane(x)))
        end
        b = (CPML(thickness = L/4, axes = (:y,)),)
        w = build_flux(solver, (physical = plane(L/2), full = plane(L/2; include_layers = true)); boundaries = b)
        @test all(isapprox(0.5), widths(w.monitors.physical))
        @test all(isapprox(1.), widths(w.monitors.full))
        w = build_flux(solver, (a = plane(0.), b = plane(L), c = plane(1.5L), d = plane(L/2)); boundaries = (Periodic(:x),))
        indices(m) = solver === dg ? Array(only(m.surfaces).faces.element) : only(m.planes).node
        @test indices(w.monitors.a) == indices(w.monitors.b)
        @test indices(w.monitors.c) == indices(w.monitors.d)
    end

    # The nonuniform cell straddling each CPML interface must be clipped
    # separately on each staggered lattice.
    x = collect(range(0., L; length = 17))
    y = L .* [0., 0.08, 0.19, 0.29, 0.44, 0.6, 0.68, 0.81, 0.94, 1.]
    for lines in ((x, y), (x, y, x))
        walls = length(lines) == 2 ? (:y,) : (:y, :z)
        w = build_flux(YeeFDTD(dx = lines), (; f = plane(L/2)); size = map(last, lines),
                       boundaries = (CPML(thickness = 0.22L, axes = walls),))
        @test all(isapprox(0.56^length(walls)), widths(w.monitors.f))
    end
end
