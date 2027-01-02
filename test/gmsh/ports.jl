# Stop 3.2: ports on automatic meshes. The faces follow their planes, and a guide with a round
# core has the modes of the exact fibre.

@testset "Stop 3.2 ports on automatic meshes" begin
    silica, nitride = Medium("SiO2"; eps_inf = 2.085), Medium("Si3N4"; eps_inf = 4.0)
    λs = range(1.5e-6, 1.6e-6, 3)

    @testset "A pulse through a slab guide with a film on its core" begin
        d, L = 8e-9, 5e-6
        coating = Medium("coating"; eps_inf = 6.0)
        s = Scene(size = (L, 3.5e-6 + d), background = silica) do s
            add!(s, Slab(nitride; from = 1.5e-6, to = 2e-6, axis = :y))
            add!(s, Slab(coating; from = 2e-6, to = 2e-6 + d, axis = :y))
        end
        ports = (a = ModePort(position = 1.4e-6), b = ModePort(position = 3.6e-6, direction = -1))
        m = model(s; sources = (ModeSource(ports.a; wavelength = 1.55e-6, duration = 20e-15),), monitors = (; S = SParameterMonitor(ports; wavelengths = λs)),
                  boundaries = (CPML(thickness = 1e-6, axes = (:x,)),))
        mesh = generate_mesh(m, GmshMesher(h_max = 0.5e-6); degree = 5, film = SheetFilmGSTC())
        for (name, x) in ("port/1" => 1.4e-6, "port/2" => 3.6e-6)
            @test all(mesh.points[v][1] ≈ x for facet in mesh.tags.facets[name] for v in facet)
        end
        ws = discretize(m, NodalDGTD(; mesh, degree = 5, film = SheetFilmGSTC()); verbose = false)
        S = solve!(ws; tstop = 230e-15).S
        layers = [(2.085, 1.5), (4.0, 0.5), (6.0, 1e6d), (2.085, 1.5)]
        for (w, λ) in enumerate(λs)
            k = 2π / (1e6 * λ)
            n = propagation(LayeredGuide([(ComplexF64[ε 0 0; 0 ε 0; 0 0 ε], t) for (ε, t) in layers]), k, S.index_in.a[w] * k) / k
            @test S.index_in.a[w] ≈ n atol = 1e-7
            @test abs(S.S.b[w] - cis(2π * n * 2.2e-6 / λ)) < 1e-3
            @test abs(S.S.a[w]) < 1e-3
        end
    end

    # A round core: the faces of the port have curved edges. The two modes differ by a quarter turn.
    @testset "The HE₁₁ modes of a fibre" begin
        a, W = 0.5e-6, 4.4e-6
        s = Scene(size = (0.6e-6, W, W), background = silica)
        add!(s, Cylinder(nitride; center = (0.3e-6, W / 2, W / 2), radius = a, height = 0.6e-6, axis = :x))
        port = ModePort(position = 0.3e-6, modes = 2)
        m = model(s; sources = (ModeSource(port; wavelength = 1.55e-6, duration = 20e-15),))
        ws = discretize(m, NodalDGTD(; mesh = GmshMesher(h_max = 0.6e-6, curvature_grading = 12), degree = 4); verbose = false)
        n, modes = fibre_index(4.0, 2.085, 0.5, 2π / 1.55), guided_modes(ws, port; wavelength = 1.55e-6)
        axis = argmin(hypot.(modes[1].position[:, 2, :] .- W / 2, modes[1].position[:, 3, :] .- W / 2))
        for (i, mode) in enumerate(modes)
            @test mode.index ≈ n atol = 2e-7
            E = mode.E[axis[1], :, axis[2]]
            @test abs(E[4-i]) < 0.05 * abs(E[1+i])              # E along y, then along z
        end
    end

    # A pulse through ports whose faces have curved edges: a round core in a metal tube.
    @testset "A pulse through a guide with a round core" begin
        L, W = 4e-6, 1e-6
        s = Scene(size = (L, W, W), background = silica)
        add!(s, Cylinder(nitride; center = (L / 2, W / 2, W / 2), radius = 0.3e-6, height = L, axis = :x))
        ports = (a = ModePort(position = 1.4e-6, modes = 2), b = ModePort(position = 2.6e-6, direction = -1, modes = 2))
        m = model(s; sources = (ModeSource(ports.a; wavelength = 1.55e-6, duration = 20e-15),), monitors = (; S = SParameterMonitor(ports; wavelengths = λs)),
                  boundaries = (CPML(thickness = 1e-6, axes = (:x,)),))
        ws = discretize(m, NodalDGTD(; mesh = GmshMesher(h_max = 0.5e-6, curvature_grading = 12), degree = 3); verbose = false)
        section = ws.states[findfirst(x -> x isa MP.ModeSourceDGState, ws.states)].section
        @test any(((k, f),) -> MP.straight_face(ws.mesh, k, f) === nothing, section.faces)
        S = solve!(ws; tstop = 200e-15).S
        # The mesh splits the two polarizations by 2e-7, differently at the two ports, and both still lie along y and z.
        @test maximum(abs, S.S.b[:, 1] .- cis.(2π .* S.index_in.a[:, 1] .* 1.2e-6 ./ λs)) < 2e-3
        @test maximum(abs, S.S.a) < 5e-4 && maximum(abs, S.S.b[:, 2]) < 5e-4
    end
end
