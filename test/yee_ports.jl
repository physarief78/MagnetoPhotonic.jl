# Stop 4.1: guided modes, mode sources and ports on Yee grids, against exact guides. The helpers are
# those of dg_ports.jl.

@testset "4.1 guided modes, mode sources and ports with YeeFDTD" begin
    λs = range(1.5e-6, 1.6e-6, 3)
    slab = [(silica(), 1.0e-6, 0), (sin3n4(), 0.5e-6, 0), (silica(), 1.0e-6, 0)]
    coated = [(silica(), 1.0e-6, 0), (sin3n4(), 0.5e-6, 0), (transparent_magnet(), 0.25e-6, 0), (silica(), 1.0e-6, 0)]
    still(D, layers, dx; kwargs...) = yee_guide(D; layers, dx, L = 4e-6, kwargs...)
    port(modes = 2; kwargs...) = ModePort(; position = 2e-6, modes, kwargs...)
    indices(ws, count = 2; λ = 1.55e-6) = [[x.index for x in guided_modes(ws, port(count); wavelength = λ, direction)] for direction in (1, -1)]
    order(coarse, fine) = log2(coarse / fine)

    # In 2D a grid holds both polarizations: Eᶻ, then (Eˣ, Eʸ, Hᶻ).
    @testset "4.1-J modes of a grid" begin
        shifted = [(silica(), 1.007e-6, 0), (sin3n4(), 0.5e-6, 0), (silica(), 0.993e-6, 0)]
        for (layers, subpixel) in ((slab, VolumeAverage()), (shifted, AnisotropicSubpixel()))
            errors = map((50e-9, 25e-9)) do dx
                forward, backward = indices(still(2, layers, dx; subpixel))
                @test forward ≈ backward rtol = 1e-12
                abs.(forward .- [exact_index(layers, 1.55e-6, (0, 0, 0), n) for n in forward])
            end
            @test all(errors[2] .< 3e-3) && all(1.8 .< order.(errors...) .< 2.3)
        end
        # The fields of a mode of 1 W/m, taken to the nodes: Hᶻ, and Eʸ = β Hᶻ/(ωε).
        exact, k = SlabGuide(core = 4.0, clad = 2.085, width = 0.5, center = 1.25, wall = 1.25), 2π / 1.55
        β = propagation(exact, k)
        h(y) = mode_profile(exact, k, β, y - 1.25)[1]
        y = range(0, 2.5, 5001)
        power = MP.Z₀ / 2 * β / k * step(y) * 1e-6 * sum(h(v)^2 / (abs(v - 1.25) ≤ 0.25 ? 4.0 : 2.085) for v in (y[1:end-1] .+ y[2:end]) ./ 2)
        mode = guided_modes(still(2, slab, 25e-9), port(); wavelength = 1.55e-6)[2]
        smooth = [k for (k, v) in enumerate(mode.position[:, 2, 1]) if minimum(abs, v .- (0.0, 1.0e-6, 1.5e-6, 2.5e-6)) > 1e-9]      # Hᶻ has a kink at the others
        H = [h(1e6 * v) / sqrt(power) for v in mode.position[smooth, 2, 1]]
        @test maximum(abs, mode.H[smooth, 3, 1] .- H) < 5e-3 * maximum(H)
        # A window ends the port like a conductor. Too tight, it cuts the mode off.
        @test_logs (:warn, r"where the port ends") match_mode = :any guided_modes(still(2, slab, 50e-9), port(1; window = (0.85e-6, 1.65e-6)); wavelength = 1.55e-6)
        @test_throws "needs more than three cells" guided_modes(still(2, slab, 0.25e-6), port(1); wavelength = 0.8e-6)
    end

    # Nothing comes back but what the absorbing layers reflect, and the phase is that of the grid.
    @testset "4.1-K a pulse in a uniform guide" begin
        launched = 20e-15 / (2 * sqrt(log(2))) * sqrt(π)                            # J/m, for a peak of 1 W/m
        for (reverse, mode, precision, tolerance) in ((false, 1, Float64Precision(), 1e-7), (true, 2, Float64Precision(), 1e-7), (false, 2, MixedPrecision(), 2e-5))
            from, to = reverse ? (:b, :a) : (:a, :b)
            more = (ahead = FluxSpectrum(position = 2.5e-6, wavelengths = λs), ledger = EnergyLedger(every = 50, box = ((1.1e-6, 0.0), (3.9e-6, 2.5e-6))),
                    behind = FluxSpectrum(position = reverse ? 3.8e-6 : 1.2e-6, wavelengths = λs, field_domain = :scattered))
            r = solve!(driven_guide(2, slab; build = yee_guide, dx = 50e-9, reverse, modes = 2, mode, precision, more); tstop = 220e-15)
            (; S, index_in) = r.S
            @test maximum(abs, S[to][:, mode] .- cis.(2π .* index_in[from][:, mode] .* 2e-6 ./ λs)) < tolerance
            @test maximum(abs, S[from]) < 1e-5 && maximum(abs, S[to][:, 3-mode]) < 1e-7
            @test all(abs.(r.behind.flux) .< 1e-9 .* abs.(r.ahead.flux))
            @test drift(r.ledger) < (MP.field_type(precision) == Float32 ? 1e-6 : 1e-12)
            @test -r.ledger.dissipated[end, findfirst(contains("ModeSource"), string.(r.ledger.terms))] ≈ launched rtol = 1e-6
        end
    end

    # The gate of the ports: the index that M gives to one direction only, within 0.1 %. In 3D M points anywhere.
    @testset "4.1-L magnetized guides" begin
        for (D, dx, m, limit) in ((2, 12.5e-9, (0.0, 0.0, 1.0), 1e-3), (3, 25e-9, (0.6, 0.48, 0.64), 3e-3))
            forward, backward = getindex.(indices(still(D, coated, dx; m)), 2)
            @test abs((forward - backward) / (exact_index(coated, 1.55e-6, m, forward) - exact_index(coated, 1.55e-6, .-m, backward)) - 1) < limit
        end
        # −M swaps the two directions, and M along the guide or across the layers leaves them equal.
        ws(m) = indices(still(3, coated, 50e-9; m))
        (f, b), (f′, b′) = ws((0.6, 0.48, 0.64)), ws((-0.6, -0.48, -0.64))
        @test f ≈ b′ rtol = 1e-12
        @test b ≈ f′ rtol = 1e-12
        @test all(m -> isapprox(ws(m)...; rtol = 1e-12), ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)))
        # A pulse each way.
        run(D, reverse, mode; kwargs...) = solve!(driven_guide(D, coated; build = yee_guide, dx = 50e-9, reverse, modes = 2, mode, kwargs...); tstop = 220e-15).S
        for (D, m) in ((2, (0.0, 0.0, 1.0)), (3, (0.6, 0.48, 0.64))), (from, to) in ((:a, :b), (:b, :a))
            S = run(D, from == :b, 2; m)
            @test maximum(abs, S.S[to][:, 2] .- cis.(2π .* S.index_in[from][:, 2] .* 2e-6 ./ λs)) < 1e-4
            @test maximum(abs, S.S[from][:, 2]) < 1e-3 && maximum(abs, S.S[to][:, 1]) < 1e-3
        end
    end

    # A dielectric plug in an empty metal guide, along every axis and both ways.
    @testset "4.1-M reflection and transmission of a plug" begin
        a, L, from, d, ε = 1.2e-6, 5.6e-6, 2.4e-6, 0.4e-6, 2.25
        function errors(D, along, direction, dx)
            guide(x, across) = ntuple(t -> t == along ? x : across, D)
            axis, κ, modes = (:x, :y, :z)[along], D == 3 ? π / a : 0.0, D == 3 ? 2 : 1           # in 3D the second of a degenerate pair
            scene = Scene(size = guide(L, a)) do s
                add!(s, Box(Medium("plug"; eps_inf = ε); from = guide(from, 0.0), to = guide(from + d, a)))
            end
            ports = (a = ModePort(; position = 1.6e-6, axis, modes), b = ModePort(; position = 4.0e-6, axis, modes, direction = -1))
            near, far, l = direction > 0 ? (:a, :b, from - 1.6e-6) : (:b, :a, 4.0e-6 - from - d)
            model = MaxwellModel(scene; terms = (LinearMaxwell(),), sources = (ModeSource(ports[near]; wavelength = 1.55e-6, duration = 20e-15, mode = modes),),
                                 boundaries = (CPML(thickness = 1.2e-6, axes = (axis,)),), monitors = (; S = SParameterMonitor(ports; wavelengths = λs)))
            S = solve!(discretize(model, YeeFDTD(; dx, courant = 0.6); backend = BACKEND, verbose = false); tstop = 300e-15).S.S
            reflected, transmitted = S[near][:, modes], S[far][:, modes]
            @test abs2.(reflected) .+ abs2.(transmitted) ≈ ones(3) rtol = 1e-4
            maximum(enumerate(λs)) do (w, λ)
                r, t, β = plug_waves(ε, d, λ, κ)
                max(abs(reflected[w] - r * cis(2β * l)), abs(transmitted[w] - t * cis(β * (2.4e-6 - d))))
            end
        end
        for (D, along, direction, dx) in ((1, 1, 1, 25e-9), (2, 1, -1, 25e-9), (2, 2, 1, 25e-9), (3, 1, 1, 50e-9), (3, 2, -1, 50e-9), (3, 3, 1, 50e-9))
            coarse, fine = errors(D, along, direction, 2dx), errors(D, along, direction, dx)
            @test fine < 2e-2 && 1.8 < order(coarse, fine) < 2.2
        end
    end

    # Plane waves are the modes of a periodic cell: the S-parameters of 8 nm of GdFeCo are its transfer
    # matrix, with the Faraday and Kerr rotation between the two polarizations.
    @testset "4.1-N a magnetized film between two ports" begin
        L, at, d, m = 3e-6, 1.6e-6, 8e-9, (1.0, 0.0, 0.0)
        ports = (a = ModePort(position = 1.0e-6, modes = 2), b = ModePort(position = 2.0e-6, direction = -1, modes = 2))
        for D in (1, 3), mode in 1:2
            scene = Scene(size = (L, 8e-9, 8e-9)[1:D])
            add!(scene, Slab(gdfeco(); from = at, to = at + d))
            model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = m)),
                                 sources = (ModeSource(ports.a; wavelength = 1.55e-6, duration = 10e-15, mode),),
                                 boundaries = (CPML(thickness = 0.8e-6, axes = (:x,)), (D == 3 ? (Periodic(:y, :z),) : ())...),
                                 monitors = (; S = SParameterMonitor(ports; wavelengths = λs)))
            settings = YeeFDTD(dx = D == 1 ? 2e-9 : (2e-9, 4e-9, 4e-9), courant = 0.95)
            S = solve!(discretize(model, settings; backend = BACKEND, verbose = false); tstop = 100e-15).S
            for (w, λ) in enumerate(λs)
                r, t = layer_waves(permittivity(gdfeco(), 2π * c0 / λ, m), d, λ)
                R, T = S.S.a[w, :] .* cis(-2π / λ * 1.2e-6), S.S.b[w, :] .* cis(-2π / λ * (1.0e-6 - d))
                @test maximum(abs, R .- r[:, mode]) < 2e-3 && maximum(abs, T .- t[:, mode]) < 2e-3
                @test abs(R[3-mode] / r[3-mode, mode] - 1) < 5e-3 && abs(T[3-mode] / t[3-mode, mode] - 1) < 5e-3
            end
        end
    end

    # Four ports in two planes: light that enters one of two guides far apart leaves through that one.
    @testset "4.1-O two guides side by side" begin
        lower, upper = (0.0, 2.5e-6), (2.5e-6, 5e-6)
        near(window) = ModePort(; position = 1.5e-6, window)
        far(window) = ModePort(; position = 3.5e-6, window, direction = -1)
        ports = (a = near(lower), b = far(lower), c = near(upper), d = far(upper))
        beside = FluxSpectrum(box = ((1.2e-6, 0.1e-6), (3.8e-6, 2.4e-6)), wavelengths = λs)       # around the lower guide only
        for (from, to, others) in ((:a, :b, (:a, :c, :d)), (:d, :c, (:a, :b, :d)))
            ws = yee_guide(2; layers = [slab; slab], dx = 50e-9, sources = (ModeSource(ports[from]; wavelength = 1.55e-6, duration = 20e-15),),
                           monitors = (; S = SParameterMonitor(ports; wavelengths = λs), (from == :d ? (; beside) : (;))...))
            @test ws.monitors.S.ports.a.into === ws.monitors.S.ports.c.into === ws.monitors.S.ports.b.out     # one guide, computed once
            r = solve!(ws; tstop = 220e-15).S
            @test maximum(abs, r.S[to] .- cis.(2π .* r.index_in[from] .* 2e-6 ./ λs)) < 5e-3
            @test all(p -> maximum(abs, r.S[p]) < 5e-3, others)
        end
    end

    @testset "4.1-P what ports on a grid refuse" begin
        build(port; layers = slab, kwargs...) = yee_guide(2; layers, dx = 50e-9, sources = (ModeSource(port; wavelength = 1.55e-6, duration = 20e-15),), kwargs...)
        @test_throws "inside a CPML layer" build(ModePort(position = 0.5e-6))
        @test_throws "must lie inside the scene" build(ModePort(position = 5e-6))
        @test_throws "needs a scene with that axis" build(ModePort(position = 1.5e-6, axis = :z))
        @test_throws "needs 1 coordinate" build(ModePort(position = 1.5e-6, window = ((0.0, 0.0), (1e-6, 1e-6))))
        @test_throws "touches an absorbing layer" build(ModePort(position = 1.0e-6))
        closed = discretize(MaxwellModel(Scene(size = (4e-6, 1.2e-6)); terms = (LinearMaxwell(),)), YeeFDTD(dx = 50e-9); verbose = false)
        @test_throws "guides only 3 of the 4 modes" guided_modes(closed, port(4); wavelength = 1.55e-6)
        @test_throws "thinner than two cells" build(ModePort(position = 1.5e-6, window = (1.0e-6, 1.05e-6)))
        @test_throws "the guide changes at the ModePort at x = 1 µm: vacuum lies on one side and SiO2 on the other" begin
            scene = Scene(s -> add!(s, Box(silica(); from = (1e-6, 0.0), to = (2e-6, 1e-6))); size = (2e-6, 1e-6))
            guided_modes(discretize(MaxwellModel(scene; terms = (LinearMaxwell(),)), YeeFDTD(dx = 50e-9); verbose = false), ModePort(position = 1e-6); wavelength = 1.55e-6)
        end
        flux(position, domain) = build(ModePort(position = 1.5e-6); monitors = (; f = FluxSpectrum(; position, wavelengths = λs, field_domain = domain)))
        @test_throws "touches the boundary" flux(1.5e-6, :total)
        @test_throws "sees the scattered field" flux(1.3e-6, :total)
        @test_throws "sees the total field" flux(2.0e-6, :scattered)
        @test_throws "guided modes are real" begin
            model = MaxwellModel(Scene(size = (2e-6, 1e-6)); terms = (LinearMaxwell(),), boundaries = (CPML(thickness = 0.5e-6, axes = (:x,)), BlochPeriodic(y = 1e6)),
                                 sources = (ModeSource(ModePort(position = 1e-6); wavelength = 1.55e-6, duration = 20e-15),))
            discretize(model, YeeFDTD(dx = 50e-9); verbose = false)
        end
    end
end
