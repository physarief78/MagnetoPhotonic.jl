# Check 3.3-A: absorbing layers in a medium.

@testset "3.3-A absorbing layers in glass" begin
    n, L = 1.5, 1.2e-6
    glass, gold = Medium("glass"; eps_inf = n^2), gold_drude()
    triangles = rectangle_mesh(size = (L, L), n = (9, 9))
    boxes = box_mesh_3d(size = (L, L, L), n = (9, 9, 9))
    ball = ball_mesh_3d(center = (L/2, L/2, L/2), radii = [0.15L, 0.3L, 0.4L, 0.5L])
    layers = (CPML(thickness = L / 3),)
    shell = (SphericalPML(center = (L/2, L/2, L/2), inner_radius = 0.3L, outer_radius = 0.5L),)

    # A box of glass with the index n behaves as one of vacuum in which time runs n times slower:
    # from the same initial E, and H = 0, its fields after the same number of steps are E and n H.
    # With layers that holds only if their absorption is divided by n. The time steps scale
    # likewise, so the fields agree to rounding errors.
    @testset "the same box in vacuum and in glass" begin
        function glass_error(D, boundaries, settings; steps = 40)
            runs = map((vacuum, glass)) do medium
                model = MaxwellModel(Scene(size = ntuple(_ -> L, D), background = medium); terms = (LinearMaxwell(),), boundaries)
                ws = discretize(model, settings(sqrt(medium.eps_inf)); backend = BACKEND, verbose = false)
                bump(r) = prod(x -> exp(-((x - 0.45L) / 0.2L)^2), r)
                set_initial_field!(ws, (r...) -> (D == 1 ? 0.0 : bump(r), 0.5bump(r), 0.0))
                for _ in 1:steps
                    step!(ws)
                end
                f = fields(ws)
                (; f.t, E = reduce(vcat, vec.(collect(f.E))), H = reduce(vcat, vec.(collect(f.H))))
            end
            a, b = runs
            @test b.t ≈ n * a.t rtol = 1e-9
            return max(peak(b.E .- a.E) / peak(a.E), peak(b.H .- n .* a.H) / peak(b.H))
        end
        yee(index) = YeeFDTD(dx = L / 40, courant = 0.9index)
        @test glass_error(1, layers, yee; steps = 100) < 1e-12
        @test glass_error(2, layers, yee) < 1e-12
        @test glass_error(3, layers, yee) < 1e-12
        @test glass_error(2, layers, _ -> NodalDGTD(mesh = triangles, degree = 4)) < 1e-10
        @test glass_error(3, layers, _ -> NodalDGTD(mesh = boxes, degree = 2)) < 1e-10
        @test glass_error(3, shell, _ -> NodalDGTD(mesh = ball, degree = 2)) < 1e-10
    end

    # A layer has one index over its whole cross-section, the smallest of its media, since a σ that
    # changes from the core of a guide to its cladding would scatter the modes.
    @testset "several media in one layer" begin
        core = Medium("core"; eps_inf = 4.0)
        # From below: glass, the core along x in the middle, vacuum above it.
        stack(lowest) = Scene(size = (L, L)) do s
            add!(s, Box(lowest; from = (-L, -L), to = (2L, 4L/9)))
            add!(s, Box(core; from = (-L, 4L/9), to = (2L, 5L/9)))
        end
        function indices(scene, settings; terms = (LinearMaxwell(),))
            ws = discretize(MaxwellModel(scene; terms, boundaries = layers), settings; backend = BACKEND, verbose = false)
            ws isa MP.YeeWorkspace && return MP.layer_index(only(layers), ws.grid, ws.raster, ws.units)
            return MP.layer_index(only(layers), ws.mesh, (1.2, 1.2), ws.units)
        end
        embedded = Scene(size = (L, L), background = glass) do s
            add!(s, Box(core; from = (-L, 4L/9), to = (2L, 5L/9)))
        end
        for settings in (YeeFDTD(dx = L / 45), YeeFDTD(dx = L / 40), NodalDGTD(mesh = triangles, degree = 2))
            @test indices(embedded, settings) == ((n, n), (n, n), (1, 1))
            @test indices(stack(glass), settings) == ((1, 1), (n, 1), (1, 1))
            @test indices(Scene(size = (L, L), background = core), settings) == ((2, 2), (2, 2), (1, 1))
        end
        # A dispersive medium has no one index: the layer keeps the strength it has in vacuum.
        @test indices(Scene(size = (L, L), background = gold), YeeFDTD(dx = L / 40); terms = (LinearMaxwell(), DispersivePoles())) ==
              ((1, 1), (1, 1), (1, 1))
    end
end
