# Stop 3.1: meshes that leave the layer of a thin film empty. The solver joins the two sides
# with film elements (`SheetFilmGSTC`) or fills the layer with flat ones (`VolumetricFilm`).

@testset "Stop 3.1 films on automatic meshes" begin
    metal = Medium("metal"; eps_inf = 10.0, poles = (Drude(omega_p = 1.98e16, gamma = 5.37e15),))
    core, d, sheet = Medium("core"; eps_inf = 4.0), 8e-9, SheetFilmGSTC()
    film_model(scene; kwargs...) = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()), kwargs...)
    mesh_of(m; film = sheet, h = 0.15e-6, kwargs...) = generate_mesh(m, GmshMesher(; h_max = h, kwargs...); degree = 3, film)
    function assemble_film(m, mesh; film = sheet)
        periodic = MP.periodic_axes(m, Val(MP.dimension(m.scene)))
        solver = MP.resolve_films(NodalDGTD(; mesh, degree = 3, film), m.scene, periodic)
        return MP.dg_mesh(m.scene, solver, OpticalUnits(); periodic)
    end
    "The faces with the coordinate along `axis` left out, in units of 1e-13 m."
    shadow(mesh, name, axis) = Set(Set(round.(Int, Base.setindex(mesh.points[v], 0.0, axis) .* 1e13) for v in face) for face in mesh.tags.facets[name])
    middles(mesh, axis) = [sum(mesh.points[v][axis] for v in cell) / length(cell) for cell in MP.simplices(mesh)]

    @testset "The same faces on both sides" begin
        for D in (2, 3), axis in 1:D, periodic in (false, true)
            at = 0.45e-6
            s = Scene(size = ntuple(a -> a == axis ? 1e-6 : 0.4e-6, D)) do s
                add!(s, Slab(metal; from = at, to = at + d, axis = (:x, :y, :z)[axis]))
            end
            along = Tuple((:x, :y, :z)[a] for a in 1:D if a != axis)
            m = film_model(s; boundaries = periodic ? (Periodic(along...),) : ())
            mesh = mesh_of(m)
            below, above = shadow(mesh, "film/1/below", axis), shadow(mesh, "film/1/above", axis)
            @test below == above && !isempty(below)
            @test all(x -> x < at || x > at + d, middles(mesh, axis))
            @test length(assemble_film(m, mesh).film) == length(below)
        end
    end

    guide = Scene(size = (3e-6, 2e-6), background = glass) do s
        add!(s, Slab(core; from = 0.6e-6, to = 1.4e-6, axis = :y))
        add!(s, Box(metal; from = (1.5e-6, 0.6e-6), to = (1.5e-6 + d, 1.4e-6)))
    end
    layer = CPML(thickness = 0.4e-6)

    @testset "What touches or crosses the layer of a film" begin
        # A film between a substrate and a block, next to a rod, with a trace on its surface.
        s = Scene(size = (3e-6, 2e-6)) do s
            add!(s, Slab(glass; from = 0.0, to = 1e-6, axis = :y))
            add!(s, Box(metal; from = (0.5e-6, 1e-6), to = (2.5e-6, 1e-6 + d)))
            add!(s, Box(core; from = (1.0e-6, 1e-6 + d), to = (1.7e-6, 1.4e-6)))
            add!(s, Sphere(core; center = (2.0e-6, 0.5e-6), radius = 0.2e-6))
        end
        m = film_model(s; monitors = (; p = FieldTrace(position = (1.2e-6, 1e-6), component = :Ex)))
        mesh = mesh_of(m)
        @test shadow(mesh, "film/1/below", 2) == shadow(mesh, "film/1/above", 2)
        g = assemble_film(m, mesh)
        @test Set(medium.name for medium in g.film.media) == Set(["metal", "vacuum"])
        # Fluxes and absorbing layers cross it. Each layer of a resolved film takes two triangles per face.
        m = film_model(guide; boundaries = (layer,), monitors = (; f = FluxSpectrum(position = 2.2e-6, wavelengths = [650e-9]),
                                                                 b = FluxSpectrum(box = ((1.0e-6, 0.4e-6), (2.0e-6, 1.6e-6)), wavelengths = [650e-9])))
        mesh = mesh_of(m)
        faces = length(mesh.tags.facets["film/1/below"])
        @test length(assemble_film(m, mesh).film) == faces
        for layers in (1, 2)
            film = VolumetricFilm(; layers)
            g = assemble_film(m, mesh_of(m; film); film)
            @test g.film === nothing && MP.nelements(g) == length(mesh.triangles) + 2layers * faces
        end
        # A 3D ridge guide with a film across its core.
        ridge = Scene(size = (2e-6, 1.6e-6, 1.6e-6)) do s
            add!(s, Slab(glass; from = 0.0, to = 0.6e-6, axis = :z))
            add!(s, Box(core; from = (-1e-6, 0.5e-6, 0.6e-6), to = (3e-6, 1.1e-6, 0.9e-6)))
            add!(s, Box(metal; from = (1.0e-6, 0.5e-6, 0.6e-6), to = (1.0e-6 + d, 1.1e-6, 0.9e-6)))
        end
        m = film_model(ridge; boundaries = (CPML(thickness = 0.3e-6),), monitors = (; f = FluxSpectrum(position = 1.4e-6, wavelengths = [650e-9])))
        mesh = mesh_of(m; h = 0.25e-6)
        @test shadow(mesh, "film/1/below", 1) == shadow(mesh, "film/1/above", 1)
        @test Set(medium.name for medium in assemble_film(m, mesh).film.media) == Set(["metal", "glass", "vacuum"])
    end

    @testset "What the mesher refuses" begin
        s = Scene(size = (3e-6, 2e-6)) do s
            add!(s, Box(metal; from = (0.5e-6, 1e-6), to = (2.5e-6, 1e-6 + d)))
            add!(s, Sphere(core; center = (2.0e-6, 1.1e-6), radius = 0.2e-6))
        end
        @test_throws ArgumentError mesh_of(film_model(s))
        @test_throws ArgumentError mesh_of(film_model(guide; monitors = (; p = FieldTrace(position = (1.5e-6 + d / 2, 1e-6), component = :Ex))))
        covered = film_model(guide; boundaries = (CPML(thickness = 0.9e-6, axes = (:y,)),))
        @test_throws "end the film before the layer" discretize(covered, NodalDGTD(; mesh = GmshMesher(h_max = 0.15e-6), degree = 3, film = sheet); verbose = false)
    end

    @testset "Transmission and reflection of a film" begin
        wavelengths, a = [532e-9, 650e-9, 800e-9], 0.3e-6
        function fluxes(film_medium)
            s = Scene(size = (2.4e-6 + d, a)) do s
                film_medium === nothing || add!(s, Slab(film_medium; from = 1.2e-6, to = 1.2e-6 + d))
            end
            m = film_model(s; sources = (PlaneWavePulse(wavelength = 640e-9, duration = 4e-15, position = 0.8e-6),),
                boundaries = (Periodic(:y), CPML(thickness = 0.5e-6)),
                monitors = (; r = FluxSpectrum(; position = 0.65e-6, wavelengths, field_domain = :scattered), t = FluxSpectrum(; position = 1.6e-6, wavelengths)))
            film = film_medium === nothing ? nothing : sheet
            ws = discretize(m, NodalDGTD(; mesh = GmshMesher(h_max = 0.12e-6), degree = 4, film); verbose = false)
            r = solve!(ws; tstop = 60e-15)
            return r.r.flux, r.t.flux
        end
        (r, t), (_, incident) = fluxes(metal), fluxes(nothing)
        for (i, λ) in enumerate(wavelengths)
            R, T = slab_rt(permittivity(metal, 2π * c0 / λ), d, λ)
            @test -r[i] / incident[i] ≈ R atol = 1e-4
            @test t[i] / incident[i] ≈ T atol = 1e-4
        end
    end

    @testset "A film across a guide, as a sheet and resolved" begin
        wavelengths = [650e-9, 800e-9]
        function through(film)
            m = film_model(guide; boundaries = (layer,), sources = (PointDipole(position = (0.95e-6, 1.03e-6), polarization = :y, wavelength = 700e-9, duration = 4e-15, moment = 1e-24),),
                           monitors = (; f = FluxSpectrum(; position = 2.2e-6, wavelengths)))
            ws = discretize(m, NodalDGTD(; mesh = GmshMesher(h_max = 0.1e-6), degree = 3, film); verbose = false)
            return solve!(ws; tstop = 60e-15).f.flux
        end
        @test through(sheet) ≈ through(VolumetricFilm()) rtol = 2e-4
    end
end

@testset "Stop 3.1 saved meshes, gaps and material coverage" begin
    d, at, L = 8e-9, 500e-9, 1e-6
    sheet = SheetFilmGSTC()
    opts = GmshMesher(h_max = 180e-9)
    solver(mesh, film) = NodalDGTD(; mesh, film, degree = 2)
    function response(m, mesh, film)
        w = discretize(m, solver(mesh, film); verbose = false)
        set_initial_field!(w, (r...) -> (0., exp(-((r[1] - 0.35L) / 0.12L)^2), 0.))
        for _ in 1:12
            step!(w)
        end
        return MP.field_energy(w)
    end
    mktempdir() do dir
        for D in (2, 3), film in (nothing, sheet), periodic in (false, true)
            s = Scene(size = ntuple(i -> i == 1 ? L + d : L/2, D))
            film === nothing || add!(s, Slab(glass; from = at, to = at + d))
            m = model(s; boundaries = periodic ? (Periodic(:y),) : ())
            save = joinpath(dir, "mesh.msh")
            mesh = generate_mesh(m, opts; degree = 2, film, save)
            loaded = read_msh(save)
            @test loaded.tags.facet_ids == mesh.tags.facet_ids
            @test loaded.tags.regions == mesh.tags.regions
            @test all(p -> all(-1e-16 .≤ p .≤ s.size .+ 1e-16), loaded.points)
            energy = response(m, mesh, film)
            @test energy > 0
            @test response(m, loaded, film) ≈ energy rtol = 1e-9
            if film !== nothing
                @test_throws "tagged film gaps" discretize(m, solver(mesh, nothing); verbose = false)
                @test_throws "tagged film gaps" discretize(m, solver(loaded, nothing); verbose = false)
                @test response(m, loaded, VolumetricFilm()) ≈ response(m, mesh, VolumetricFilm()) rtol = 1e-9
            end
        end
    end

    s = Scene(size = (L, L))
    add!(s, Slab(glass; from = 0.3L, to = 0.3L + d))
    add!(s, Slab(glass; from = 0.7L, to = 0.7L + 2d))
    m = model(s)
    mesh = generate_mesh(m, opts; degree = 2, film = sheet)
    for film in (SheetFilmGSTC(max_thickness = 10e-9), VolumetricFilm(max_thickness = 10e-9))
        @test_throws "tagged film gaps" discretize(m, solver(mesh, film); verbose = false)
    end
    @test response(m, mesh, sheet) > 0
    pop!(mesh.tags.facets["film/1/above"])
    @test_throws "tagged faces" discretize(m, solver(mesh, sheet); verbose = false)

    s = Scene(size = (L + d, L))
    add!(s, Box(glass; from = (at, 55e-9), to = (at + d, 79e-9)))
    g = discretize(model(s), solver(opts, sheet); verbose = false).mesh.film
    @test sum(2g.area[i] * g.thickness[i] for i in 1:length(g) if g.media[g.medium[i]] == glass) ≈ 192e-6
    s = Scene(size = (L + d, L))
    add!(s, Slab(glass; from = at, to = at + d))
    add!(s, Slab(Medium("substrate"; eps_inf = 4.); from = 0., to = at + 0.5e-9))
    @test_throws "one medium" discretize(model(s), solver(opts, sheet); verbose = false)

    # A round hole through a film: resolved elements follow its side, a sheet cannot.
    d, L, r = 8e-9, 0.4e-6, 0.1e-6
    film = Medium("film"; eps_inf = 9.0)
    function uniform_field_energy(film_medium, shapes...; setting = VolumetricFilm())
        s = Scene(size = (L, L, L + d))
        foreach(x -> add!(s, x), (Slab(film_medium; from = L/2, to = L/2 + d, axis = :z), shapes...))
        w = discretize(model(s; boundaries = (Periodic(:x, :y),)), solver(GmshMesher(h_max = 0.15e-6, curvature_grading = 24), setting); verbose = false)
        set_initial_field!(w, (x, y, z) -> (0., 0., 1.))
        return MP.field_energy(w)
    end
    hole = Cylinder(MP.vacuum; center = (L/2, L/2, L/2), radius = r, height = 2L)
    volume = (uniform_field_energy(film, hole) / uniform_field_energy(MP.vacuum) - 1) / 8 * L^2 * (L + d)
    @test volume ≈ (L^2 - π * r^2) * d rtol = 2e-3
    @test_throws "VolumetricFilm can take" uniform_field_energy(film, hole; setting = sheet)

    # A flux plane at the end of a periodic axis, with a size that rounding changes.
    for position in (0.166e-6, 0.332e-6, 0.0)
        s = Scene(size = (1.234e-6, 0.166e-6))
        m = model(s; boundaries = (Periodic(:y),), monitors = (; f = FluxSpectrum(; axis = :y, position, wavelengths = [600e-9])))
        @test response(m, generate_mesh(m, opts; degree = 2), nothing) > 0
    end

    @test_throws "nonperiodic" generate_mesh(model(Scene(size = (L, L));
        monitors = (; f = FluxSpectrum(position = 1.5L, wavelengths = [600e-9]))), opts)
end
