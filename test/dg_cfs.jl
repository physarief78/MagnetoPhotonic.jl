using Unitful

@testset "Complex frequency shifted DG layers" begin
    # Test the transfer function independently of the time integrator. At a
    # complex frequency s, every auxiliary rate must equal s times its state.
    @testset "Cartesian face, edge and corner" begin
        U = 0.73 - 0.12im
        for α in (0., 0.1, 2.), s in (0.01im, 0.4 + 2im, 20im),
            (x,y,z) in ((1.,0.,0.), (0.,0.,3.), (1.,2.,0.), (1.,2.,3.))
            β = s + α
            P = U / (β + z)
            Q = P / β
            dU, dP, dQ = MP.cfs_rates(x, y, z, α, U, P, Q)
            Λ = (1 + x / β) * (1 + y / β) / (1 + z / β)
            @test dU ≈ s * (1 - Λ) * U atol = 2e-12
            @test dP ≈ s * P atol = 2e-12
            @test dQ ≈ s * Q atol = 2e-12
            if iszero(α)
                @test dU ≈ first(MP.uniaxial_pml_component(x,y,z,U,P)) atol = 2e-12
            end
        end
    end
    @testset "Radial and tangential stretches" begin
        r = [2., -2., 1.] / 3
        σ, σbar = 3., 0.6
        for α in (0., 0.1, 2.), s in (0.01im, 0.4 + 2im, 20im), U in (r, [1., 1., 0.], [1., 0., 0.])
            β = s + α
            Sr, St = 1 + σ / β, 1 + σbar / β
            ur = sum(r .* U)
            P = ur / (β + σ)
            Y = (1 - St^2 / Sr) * ur * r + (1 - Sr) * (U - ur * r)
            dx, dy, dz, dp = MP.radial_cfs_rates(r..., σ, σbar, α, U..., P, Y...)
            @test [dx, dy, dz] ≈ s * Y atol = 2e-12
            @test dp ≈ s * P atol = 2e-12
        end
    end
    @testset "Units, limits and storage" begin
        L = 1.2e-6
        α = 0.1 * MP.c₀ / 1e-6
        ball = (; center = (L/2, L/2, L/2), inner_radius = 0.3L, outer_radius = 0.45L)
        for alpha in (-1., NaN, Inf)
            @test_throws ArgumentError CPML(; thickness = L/3, alpha)
            @test_throws ArgumentError SphericalPML(; ball..., alpha)
        end
        @test CPML(thickness = L/3).alpha == SphericalPML(; ball...).alpha == 0
        @test CPML(thickness = L/3, alpha = α * u"s^-1").alpha ≈ α
        @test SphericalPML(; ball..., alpha = α * u"s^-1").alpha ≈ α
        p = CPML(thickness = L/3, alpha = α)
        model = MaxwellModel(Scene1D(length = L); terms = (LinearMaxwell(),), boundaries = (p,))
        @test_throws ArgumentError discretize(model, YeeFDTD(dx = L/60); backend = BACKEND, verbose = false)
        scene = Scene(size = (L, L))
        mesh = rectangle_mesh(size = (L, L), n = (12, 12))
        @test_throws ArgumentError dg_workspace(scene, mesh; boundaries = (CPML(thickness = L/3, alpha_max = α),))
        function build_layer(axes, alpha; units = OpticalUnits(), order = 3)
            layer = CPML(; thickness = L/3, axes, alpha, order)
            model = MaxwellModel(scene; terms = (LinearMaxwell(),), boundaries = (layer,))
            discretize(model, NodalDGTD(; mesh, degree = 2); backend = BACKEND, units, verbose = false)
        end
        # At the same eight-node resolution a fifth-order layer can still grow rapidly.
        @test_logs (:warn, r"layer along :x .*8.0 nodes.*12.0 nodes") build_layer((:x,), α; order = 5)
        plain = @test_logs build_layer((), 0.)
        @test isnothing(plain.states[2].shift)
        @test size(plain.states[2].aux, 2) == 3
        face = build_layer((:x,), α; units = OpticalUnits(L₀ = 2e-6))
        @test face.states[2].shift.α ≈ 0.2
        @test size(face.states[2].aux, 2) == 3
        corner = build_layer((), 1e4 * α)
        @test size(corner.states[2].aux, 2) == 4
        peak0 = MP.pml_sigma_peak(plain.model, plain.mesh, plain.units)
        @test MP.pml_sigma_peak(corner.model, corner.mesh, corner.units) ≈ peak0 + 1000
        @test corner.mesh.dt < plain.mesh.dt
        @test corner.mesh.dt * (peak0 + 1000) ≤ 0.75
        smodel(alpha) = MaxwellModel(Scene(size = (L,L,L)); terms = (LinearMaxwell(),),
                                      boundaries = (SphericalPML(; ball..., alpha),))
        cube = discretize(smodel(0.), NodalDGTD(mesh = box_mesh_3d(size = (L, L, L), n = (3, 3, 3)), degree = 2); backend = BACKEND, verbose = false)
        @test MP.pml_sigma_peak(smodel(α), cube.mesh, cube.units) ≈ MP.pml_sigma_peak(smodel(0.), cube.mesh, cube.units) + 0.1
    end
    @testset "3D corner feedback in a full stage" begin
        # Excite Q alone. The first field increment must be α σ_a σ_b Q
        # even in a fused kernel, and must vanish outside the overlaps.
        L = 1.2e-6
        size3 = (L, L, L)
        pml = CPML(thickness = L / 3, alpha = 0.1 * MP.c₀ / 1e-6)
        mesh = box_mesh_3d(size = size3, n = (3, 3, 3))
        build_corner() = dg_workspace(Scene(size = size3), mesh; degree = 2, boundaries = (pml,))
        ws = @test_logs (:warn, r"layer along :x") (:warn, r"layer along :y") (:warn, r"layer along :z") build_corner()
        p = ws.states[2]
        @test size(p.aux, 3) == 12
        @test MP.array_bytes(p.aux) == length(p.aux) * sizeof(eltype(p.aux))
        @test MP.array_bytes(p.r) == MP.array_bytes(p.aux)
        aux = Array(p.aux)
        for c in 1:6
            aux[:, :, c+6] .= c
        end
        copyto!(p.aux, aux)
        MP.run_stage!(ws.schedule, ws, MP.StageInfo(0, 0., 1., 0., 0.))
        σ = Array(p.σ)
        expected = zeros(size(ws.res))
        for (e, k) in enumerate(p.elements_host), c in 1:6
            a, b = mod1(c+1, 3), mod1(c+2, 3)
            expected[:, c, k] .= 0.1c .* σ[:, e, a] .* σ[:, e, b]
        end
        @test maximum(expected) > 0
        @test Array(ws.res) ≈ expected
    end
    @testset "Initial fields in single-axis shifted layers" begin
        L = 1.2e-6
        α = 0.1 * MP.c₀ / 1e-6
        scene = Scene(size = (L,L))
        mesh = rectangle_mesh(size = (L,L), n = (12,12))
        layer(axes, alpha) = CPML(; thickness = L/3, axes, alpha)
        plane = dg_workspace(scene, mesh; degree = 2, boundaries = (layer((:y,), α),))
        E(x, y) = (1., 2., 0.)
        H(x, y) = (0., 0., 3.)
        set_initial_field!(plane, E; H)
        q = Array(plane.q)
        set_initial_field!(plane, E; H, pml_initialization = :normal)
        @test Array(plane.q) == q
        p = plane.states[2]
        σ = Array(p.σ)
        expected = zeros(size(p.aux))
        for (e,k) in enumerate(Array(p.elements)), i in 1:MP.nnodes(plane.mesh)
            y = σ[i,2,e]
            y > 0 && (expected[i,2,e] = q[i,2,k] / (y + p.shift.α))
        end
        @test maximum(expected) > 0
        @test Array(p.aux) ≈ expected
        @test_throws ArgumentError set_initial_field!(plane, E; pml_initialization = :invalid)
        @test Array(plane.q) == q
        @test Array(p.aux) ≈ expected
        set_initial_field!(plane, E; H)
        @test all(iszero, Array(p.aux))
        for boundaries in ((), (layer((:x,), 0.),), (layer((), α),))
            ws = dg_workspace(scene, mesh; degree = 2, boundaries)
            @test_throws ArgumentError set_initial_field!(ws, E; pml_initialization = :normal)
        end

        # Constant Hx has zero curl. With normal equilibrium it remains constant.
        # With zero memory its outermost value follows 1 + σ/α (1 - exp(-αt)).
        sz = (L, L/6, L/6)
        box = box_mesh_3d(size = sz, n = (12, 1, 1))
        for mode in (:zero, :normal)
            ws = dg_workspace(Scene(size = sz), box; degree = 2, boundaries = (layer((:x,), α),))
            set_initial_field!(ws, (x,y,z) -> (0.,0.,0.); H = (x,y,z) -> (1.,0.,0.), pml_initialization = mode)
            for _ in 1:40
                step!(ws)
            end
            hx = fields(ws).H.x
            if mode == :normal
                @test maximum(abs, hx .- 1) < 1e-10
            else
                σmax = maximum(Array(ws.states[2].σ))
                @test maximum(hx) ≈ 1 - σmax / 0.1 * expm1(-0.1 * ws.t) rtol = 1e-9
            end
        end
    end
end
