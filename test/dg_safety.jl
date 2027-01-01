# Regression cases from the independent Stop 2.2 review.
@testset "DG stability and model validation" begin
    L = 1e-6
    sz = (L, L, L)
    tm = box_mesh_3d(size = sz, n = (1, 1, 1))
    tri = rectangle_mesh(size = (L, L), n = (2, 2))
    @testset "geometry and visibility" begin
        p = [(0., 0.), (L, 0.), (0., L)]
        @test TriangleMesh(p, [(1, 3, 2)]).triangles == [(1, 2, 3)]
        @test_throws ArgumentError TriangleMesh(p, [(1, 1, 3)])
        pts = [(0., 0., 0.), (L, 0., 0.), (0., L, 0.), (0., 0., L), (0.1L, 0.1L, 0.6L)]
        for other in ((1, 3, 2, 4), (1, 2, 3, 5))
            bad = TetrahedronMesh(pts, [(1, 2, 3, 4), other])
            @test_throws ArgumentError dg_workspace(Scene(size = sz), bad)
        end
        glass = Medium("glass"; eps_inf = 2.25)
        particle = Sphere(glass; center = (0.823L, 0.542L, 0.263L), radius = 10e-9)
        scene = Scene(size = sz)
        add!(scene, particle)
        for degree in (2, 4)
            @test_throws ArgumentError dg_workspace(scene, tm; degree)
        end
        # Same medium elsewhere does not rescue an unresolved inclusion.
        add!(scene, Box(glass; from = (0., 0., 0.), to = (L/2, L, L)))
        fine = box_mesh_3d(size = sz, n = (2, 2, 2))
        @test_throws ArgumentError dg_workspace(scene, fine; degree = 2)
        add!(scene, Box(vacuum; from = (L/2, 0., 0.), to = sz))
        add!(scene, Sphere(glass; center = (2L, 2L, 2L), radius = 10e-9))
        @test length(dg_workspace(scene, fine; degree = 2).mesh.media) == 2
        disk = Scene(size = (L, L))
        add!(disk, Sphere(glass; center = (0.31L, 0.14L), radius = 2e-9))
        @test_throws ArgumentError dg_workspace(disk, tri)
        # A quarter circle that leaves its element: the arc starts outside the side of triangle 2.
        corner = Scene(size = (L, 2L))
        add!(corner, Sphere(glass; center = (0., 0.), radius = 0.88L))
        bent = TriangleMesh([(0., 0.), (0.88L, 0.), (0., 0.88L), (L, 0.), (L, 2L), (0.5L, 2L), (0., 2L)],
                            [(1, 2, 3), (2, 6, 3), (2, 4, 5), (2, 5, 6), (3, 6, 7)])
        for degree in (2, 3)                     # found at a face point and inside the element
            @test_throws "ArgumentError: curved triangle 2 is inverted" dg_workspace(corner, bent; degree)
        end
    end
    @testset "invalid inputs and missing terms" begin
        if isnothing(Base.get_extension(MP, :MagnetoPhotonicGmshExt))
            model = MaxwellModel(Scene(size = sz); terms = (LinearMaxwell(),))
            @test_throws ArgumentError discretize(model, NodalDGTD(); verbose = false)
        end
        for c in (0., -1., NaN, Inf)
            @test_throws ArgumentError NodalDGTD(mesh = tri, courant = c)
            @test_throws ArgumentError YeeFDTD(dx = 1e-9, courant = c)
        end
        for n in (-1, 0)
            @test_throws ArgumentError FieldTrace(position = L/2, component = :Ey, every = n)
            @test_throws ArgumentError FieldTrace(position = L/2, component = :Ey, capacity = n)
        end
        for (size, settings) in ((L, YeeFDTD(dx = 10e-9)), ((L,L), NodalDGTD(mesh = tri)), (sz, NodalDGTD(mesh = tm)))
            missing = MaxwellModel(Scene(; size, background = gold_drude()); terms = (LinearMaxwell(),))
            @test_throws ArgumentError discretize(missing, settings; backend = BACKEND, verbose = false)
        end
        @test_throws ArgumentError dg_workspace(Scene(size = sz), tm;
            terms = (LinearMaxwell(), DispersivePoles(damping_scale = :absorbed_power)))
        for (size, settings, pos) in ((L, YeeFDTD(dx = 10e-9), L/2),
                                      ((L,L), NodalDGTD(mesh = tri), (L/2,L/2)))
            model = MaxwellModel(Scene(; size); terms = (LinearMaxwell(),),
                monitors = (p = FieldTrace(position = pos, component = :Ey, capacity = 2),))
            ws = discretize(model, settings; backend = BACKEND, verbose = false)
            step!(ws)
            @test !results(ws).p.truncated
            step!(ws)
            r = results(ws).p
            @test r.truncated && length(r.values) == 2
            @test r.position[1] ≈ L/2
        end
    end
    @testset "Drude mode in a coarse PEC box" begin
        a = 4e-6
        au = gold_drude()
        scene = Scene(size = (a,a,a), background = au)
        # Exact evolution of E, scaled H and J/(ε₀ ωp). Scale rates to fs⁻¹.
        e, w, g = au.eps_inf, au.poles[1].omega_p * 1e-15, au.poles[1].gamma * 1e-15
        k = MP.c₀ * sqrt(2) * π/a * 1e-15
        A = [0.0 -k/e -w/e; k 0.0 0.0; w 0.0 -g]
        function check_mode(n)
            mesh = box_mesh_3d(size = scene.size, n = (n,n,n))
            ws = dg_workspace(scene, mesh; degree = 4, terms = (LinearMaxwell(), DispersivePoles()))
            set_initial_field!(ws, (x,y,z) -> (0., sinpi(x/a)*sinpi(z/a), 0.))
            solve!(ws; tstop = 10.159028e-15)
            f = fields(ws)
            exact = exp(A * (f.t * 1e15))[1,1]
            @test abs(peak(f.E.y) - abs(exact)) < 0.002
            return peak(f.E.y .- exact .* sinpi.(f.x ./ a) .* sinpi.(f.z ./ a))
        end
        coarse, fine = check_mode(2), check_mode(4)
        @test coarse < 0.01
        @test fine < min(0.002, coarse/4)
        units = OpticalUnits()
        for md in (au, silver_like(), gold_cp())
            rate = MP.material_rate(md, units)
            @test isfinite(rate) && rate > 0
            model = MaxwellModel(Scene(size = scene.size, background = md);
                                 terms = (LinearMaxwell(), DispersivePoles()))
            mesh = box_mesh_3d(size = scene.size, n = (1,1,1))
            ws = discretize(model, NodalDGTD(; mesh, degree = 2); backend = BACKEND, verbose = false)
            @test ws.mesh.dt * rate ≤ 0.4
            @test MP.lsrk_amplification(complex(0., rate * ws.mesh.dt), MP.rk_method(ws)) ≤ 1
        end
    end
    @testset "layers too strong for their elements in 3D" begin
        a, silica, silicon = 2.4e-6, sqrt(2.085), 3.48
        build(cells; degree = 4, axes = (:x, :y), index = 1.0, reflection = 1e-8) =
            discretize(MaxwellModel(Scene(size = (a, a, a), background = Medium("inside"; eps_inf = index^2)); terms = (LinearMaxwell(),),
                                    boundaries = (CPML(; thickness = a / 3, axes, reflection),)),
                       NodalDGTD(mesh = box_mesh_3d(size = (a, a, a), n = (cells, cells, cells)); degree); backend = BACKEND, verbose = false)
        # Two elements across layers that overlap: fields of degree 4 grow by the factor e in a time d/c₀.
        @test_logs (:warn, r"along :x is too strong") (:warn, r"along :y is too strong") build(6)
        @test_logs build(6; axes = (:x,))
        @test_logs build(9)
        @test_logs build(6; reflection = 1e-4)
        # The layers are as strong in a medium as in vacuum.
        @test_logs (:warn, r"along :x is too strong") (:warn, r"along :y is too strong") build(6; index = silica)
        @test_logs build(9; index = silica)
        @test_logs build(9; index = silicon)
        # Fields of degree 3 stand about twice the strength.
        @test_logs build(9; degree = 3, reflection = 1e-16)
        @test_logs (:warn, r"along :x is too strong") (:warn, r"along :y is too strong") build(9; degree = 3, reflection = 1e-24)
    end
    @testset "thin CPML away from the initial pulse" begin
        a = 1.6e-6
        mesh = rectangle_mesh(size = (a,a), n = (10,10))
        for axes in ((:x,), (:x,:y))
            model = MaxwellModel(Scene(size = (a,a)); terms = (LinearMaxwell(),),
                                 boundaries = (CPML(thickness = 0.2a, axes = axes),))
            traces = map((0.9, 0.45)) do courant
                build() = discretize(model, NodalDGTD(; mesh, degree = 2, courant); backend = BACKEND, verbose = false)
                ws = if length(axes) == 1
                    @test_logs (:warn, r"CPML layer along :x .*4.0 nodes") build()
                else
                    @test_logs (:warn, r"CPML layer along :x .*4.0 nodes") (:warn, r"CPML layer along :y .*4.0 nodes") build()
                end
                pulse(x) = max(0., 1 - ((x-a/2)/(0.24a))^2)^4
                set_initial_field!(ws, (x,y) -> (0., pulse(x) * (length(axes) == 1 ? 1. : pulse(y)), 0.))
                steps = ceil(Int, 3.75163e-15 / MP.si(ws.units, ws.mesh.dt * (0.9/courant), MP.Time()))
                solve!(ws; tstop = steps * MP.si(ws.units, ws.mesh.dt * (0.9/courant), MP.Time()))
                fields(ws).E.y
            end
            @test all(isfinite, traces[1])
            @test peak(traces[1] .- traces[2]) < 1e-4
        end
    end
    @testset "the step is stable at every degree" begin
        # Before the release, 2D meshes of degree 1, and flat triangles of degree 2, had a step above the stable one.
        function largest_ratio(ws)
            set_noise!(ws)
            W = [MP.field_energy(ws)]
            for _ in 1:5
                foreach(_ -> step!(ws), 1:200)
                push!(W, MP.field_energy(ws))
            end
            return maximum(W[2:end] ./ W[1:end-1])
        end
        for degree in 1:5, (size, n) in (((L, L), (16, 16)), ((L, 8L), (16, 16)))
            for boundaries in ((), (Periodic(:x, :y),))
                ws = dg_workspace(Scene(; size), rectangle_mesh(; size, n); degree, boundaries)
                @test largest_ratio(ws) < 1
            end
        end
        for degree in 1:3
            @test largest_ratio(dg_workspace(Scene(size = sz), box_mesh_3d(size = sz, n = (3, 3, 3)); degree)) < 1
        end
    end
end
