# Stop 4.1: polygons, and guides along a path, on automatic meshes.

@testset "Stop 4.1 polygons on automatic meshes" begin
    silica, nitride = Medium("SiO2"; eps_inf = 2.085), Medium("Si3N4"; eps_inf = 4.0)
    metal = Medium("metal"; eps_inf = 10.0, poles = (Drude(omega_p = 1.98e16, gamma = 5.37e15),))
    points_of(mesh, cell) = map(v -> mesh.points[v], cell)
    volume(p::NTuple{3}) = abs(MP.signed_area(p...))
    volume(p::NTuple{4}) = abs(MP.signed_volume6(p...)) / 6
    middle(p) = ntuple(a -> sum(q -> q[a], p) / length(p), length(p[1]))
    "The volume (m³, or m² in 2D) of a medium on a mesh."
    meshed(s, mesh, medium) = sum(volume(p) for p in (points_of(mesh, cell) for cell in MP.simplices(mesh)) if MP.medium_at(s, middle(p)) == medium)
    shortest(mesh) = minimum(hypot((p[i] .- p[j])...) for p in (points_of(mesh, cell) for cell in MP.simplices(mesh)) for i in eachindex(p) for j in 1:i-1)
    area(p) = MP.enclosed_area(p.points)

    @testset "The mesh follows the guides" begin
        # A Y-branch. A box fills the gap between its arms where it is narrower than 50 nm.
        arm(y, join) = Strip(nitride; path = [(0, y); cosine_bend((2e-6, y), (10e-6, join); segments = 30)], width = 0.4e-6)
        s = Scene(size = (16e-6, 3e-6), background = silica) do s
            add!(s, arm(0.75e-6, 1.3e-6))
            add!(s, arm(2.25e-6, 1.7e-6))
            add!(s, Box(nitride; from = (8.9e-6, 1.4e-6), to = (10e-6, 1.6e-6)))
            add!(s, Strip(nitride; path = [(10e-6, 1.5e-6), (12e-6, 1.5e-6), (16e-6, 1.5e-6)], width = [0.8e-6, 0.4e-6, 0.4e-6]))
        end
        mesh = generate_mesh(model(s), GmshMesher(h_max = 0.3e-6))
        exact = sum(v for (p, v) in MP.prism_parts(s.shapes, 3, (0.0, 0.0), s.size) if MP.medium_at(s, p) == nitride)
        @test meshed(s, mesh, nitride) ≈ exact rtol = 1e-10
        @test shortest(mesh) > 45e-9
        # An S-bend on a substrate.
        s = Scene(size = (6e-6, 1.6e-6, 1.2e-6)) do s
            add!(s, Slab(silica; from = 0, to = 0.4e-6, axis = :z))
            add!(s, Strip(nitride; path = [(0, 0.5e-6); cosine_bend((1.5e-6, 0.5e-6), (4.5e-6, 1.1e-6); segments = 12); (6e-6, 1.1e-6)], width = 0.4e-6, from = 0.4e-6, to = 0.8e-6))
        end
        mesh = generate_mesh(model(s), GmshMesher(h_max = 0.4e-6))
        @test meshed(s, mesh, nitride) ≈ area(s.shapes[2]) * 0.4e-6 rtol = 1e-10
        @test shortest(mesh) > 0.1e-6
        # Prisms across a periodic end, whose two sides get the same faces.
        for axis in (:x, :y)
            s = Scene(size = (1e-6, 1e-6, 1e-6), background = silica)
            add!(s, Polygon(nitride; points = [(0.7e-6, 0.3e-6), (1.2e-6, 0.4e-6), (1.1e-6, 0.8e-6), (0.8e-6, 0.7e-6)], axis, from = 0.2e-6, to = 0.6e-6))
            m = model(s; boundaries = (Periodic(:x, :y, :z),))
            mesh = generate_mesh(m, GmshMesher(h_max = 0.3e-6))
            @test meshed(MP.with_images(s, (true, true, true)), mesh, nitride) ≈ area(s.shapes[1]) * 0.4e-6 rtol = 1e-10
            @test MP.nelements(discretize(m, NodalDGTD(; mesh, degree = 2); verbose = false).mesh) == length(mesh.tetrahedra)
        end
    end

    # Thin films whose edges are not along the axes: on a guide with slanted walls, and a film with an outline of its own.
    @testset "Films and polygons" begin
        d, film = 8e-9, SheetFilmGSTC()
        film_model(s) = MaxwellModel(s; terms = (LinearMaxwell(), DispersivePoles()))
        "The area (m²) of the film elements of a medium, after the solver has accepted the mesh."
        function film_area(s, mesh, medium)
            ws = discretize(film_model(s), NodalDGTD(; mesh, degree = 2, film); verbose = false)
            layer = only(MP.film_layers(s, film))
            faces = [map(v -> mesh.points[v], Tuple(face)) for face in mesh.tags.facets["film/1/below"]]
            @test length(ws.mesh.film) == length(faces)
            size(p) = (u = p[2] .- p[1]; w = p[3] .- p[1]; hypot(u[2] * w[3] - u[3] * w[2], u[3] * w[1] - u[1] * w[3], u[1] * w[2] - u[2] * w[1]) / 2)
            return sum(size, filter(p -> MP.film_medium(s, p, layer) == medium, faces))
        end
        mesh_of(s; h = 0.3e-6, film = film) = generate_mesh(film_model(s), GmshMesher(h_max = h); degree = 2, film)
        # A guide of trapezoidal cross-section along x, with a film across it.
        trapezoid = [(0.4e-6, 0.4e-6), (1.2e-6, 0.4e-6), (1.0e-6, 0.8e-6), (0.6e-6, 0.8e-6)]
        s = Scene(size = (1.6e-6, 1.6e-6, 1.2e-6)) do s
            add!(s, Slab(silica; from = 0, to = 0.4e-6, axis = :z))
            add!(s, Polygon(nitride; points = trapezoid, axis = :x))
            add!(s, Polygon(metal; points = trapezoid, axis = :x, from = 0.8e-6, to = 0.8e-6 + d))
        end
        @test film_area(s, mesh_of(s), metal) ≈ 0.24e-12 rtol = 1e-9
        @test MP.nelements(discretize(film_model(s), NodalDGTD(mesh = mesh_of(s; film = VolumetricFilm()), degree = 2, film = VolumetricFilm()); verbose = false).mesh) ==
              length(mesh_of(s).tetrahedra) + 3 * length(mesh_of(s).tags.facets["film/1/below"])
        # A film with five corners on a substrate, under a cover on part of it.
        patch = [(0.3e-6, 0.3e-6), (1.2e-6, 0.4e-6), (1.3e-6, 0.9e-6), (0.8e-6, 1.3e-6), (0.4e-6, 1.0e-6)]
        s = Scene(size = (1.6e-6, 1.6e-6, 1.2e-6)) do s
            add!(s, Slab(silica; from = 0, to = 0.5e-6, axis = :z))
            add!(s, Polygon(metal; points = patch, from = 0.5e-6, to = 0.5e-6 + d))
            add!(s, Polygon(nitride; points = [(0.5e-6, 0.5e-6), (1.0e-6, 0.6e-6), (0.7e-6, 1.0e-6)], from = 0.5e-6 + d, to = 0.8e-6))
        end
        @test film_area(s, mesh_of(s), metal) ≈ area(s.shapes[2]) rtol = 1e-9
        # A film across the straight end of a bent guide, drawn over the guide or between two pieces of it.
        path = [(0, 0.5e-6); cosine_bend((0.3e-6, 0.5e-6), (1.5e-6, 0.9e-6); segments = 6); (2.4e-6, 0.9e-6)]
        guide(path) = Strip(nitride; path, width = 0.4e-6, from = 0.4e-6, to = 0.8e-6)
        across = Box(metal; from = (1.9e-6, 0.7e-6, 0.4e-6), to = (1.9e-6 + d, 1.1e-6, 0.8e-6))
        for pieces in ((guide(path),), (guide([path[1:end-1]; (1.9e-6, 0.9e-6)]), guide([(1.9e-6 + d, 0.9e-6), (2.4e-6, 0.9e-6)])))
            s = Scene(size = (2.4e-6, 1.4e-6, 1.2e-6), background = silica)
            foreach(x -> add!(s, x), (pieces..., across))
            @test film_area(s, mesh_of(s), metal) ≈ 0.16e-12 rtol = 1e-9
        end
        # Walls that cross the layer at an angle leave different faces on its two sides.
        s = Scene(size = (2.4e-6, 1.4e-6, 1.2e-6), background = silica)
        foreach(x -> add!(s, x), (guide(path), Box(metal; from = (0.9e-6, 0.4e-6, 0.4e-6), to = (0.9e-6 + d, 1.0e-6, 0.8e-6))))
        @test_throws "the Polygon of Si3N4 cuts the two sides of a film layer differently" mesh_of(s)
    end

    # A pulse through an S-bend that loses up to a third of its power. The logarithms of the Yee results at 40 and 20 nm,
    # that is their amplitude and phase, are extrapolated at second order.
    @testset "An S-bend in both solvers" begin
        λs = [0.9e-6, 1.0e-6]
        bend = Strip(nitride; path = [(0, 2.8e-6); cosine_bend((2.4e-6, 2.8e-6), (5.6e-6, 3.6e-6); segments = 24); (8e-6, 3.6e-6)], width = 0.3e-6)
        s = add!(Scene(size = (8e-6, 6.4e-6), background = silica), bend)
        # The mode with E in the plane is the only one of the mesh and the second one of the grid.
        function through(settings, mode)
            ports = (a = ModePort(position = 1.4e-6, modes = mode), b = ModePort(position = 6.6e-6, direction = -1, modes = mode))
            m = model(s; sources = (ModeSource(ports.a; mode, wavelength = 1e-6, duration = 8e-15),), boundaries = (CPML(thickness = 0.8e-6),),
                      monitors = (; S = SParameterMonitor(ports; wavelengths = λs)))
            return solve!(discretize(m, settings; verbose = false); tstop = 140e-15).S.S.b[:, mode]
        end
        coarse, fine = (through(YeeFDTD(; dx, subpixel = AnisotropicSubpixel()), 2) for dx in (40e-9, 20e-9))
        dg = through(NodalDGTD(mesh = GmshMesher(h_max = 0.4e-6), degree = 5), 1)
        @test maximum(abs, (4 .* log.(fine ./ dg) .- log.(coarse ./ dg)) ./ 3) < 4e-3
        @test maximum(abs, log.(abs.(fine ./ dg))) < 5e-3
        @test all(0.8 .< abs.(dg) .< 0.92)
    end
end
