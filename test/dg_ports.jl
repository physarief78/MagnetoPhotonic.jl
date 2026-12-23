# Stop 3.2: waveguide modes, mode sources and ports on DG meshes (`ModePort`, `ModeSource`,
# `SParameterMonitor`), against exact guides.

"Permittivity of a medium with the axes (x, y, z) of the scene in the order (x, z, y) of a `LayeredGuide` whose layers are stacked along y."
stacked_along_y(medium, λ, m) = (ε = Matrix{ComplexF64}(permittivity(medium, 2π * c0 / λ, m)); ε[[1, 3, 2], [1, 3, 2]])

"The effective index of the mode closest to `guess` in the exact guide with the layers of `strip_guide`; negative along −x."
function exact_index(layers, λ, m, guess)
    k = 2π / (1e6 * λ)
    return propagation(LayeredGuide([(stacked_along_y(medium, λ, m), 1e6 * d) for (medium, d, _) in layers]), k, guess * k) / k
end

"""
    transmission(S, layers; m, span, reverse, mode) -> (; reflected, transmitted, exact, index, exact_index)

From the result `S` of the monitor of a `driven_guide`: the S-parameters of the mode that
drives it, the exact e^{iβL} between its ports `span` (m) apart, and the index of the mode.
"""
function transmission(S, layers; m = (0.0, 0.0, 1.0), span = 2e-6, reverse = false, mode = 1)
    from, to = reverse ? (:b, :a) : (:a, :b)
    sign = reverse ? -1 : 1
    index = S.index_in[from][:, mode]
    exact = [sign * exact_index(layers, λ, m, sign * n) for (λ, n) in zip(S.wavelength, index)]
    return (; reflected = S.S[from][:, mode], transmitted = S.S[to][:, mode], exact = cis.(2π .* exact .* span ./ S.wavelength), index, exact_index = exact)
end

"""
    plug_waves(ε, d, λ, κ) -> (r, t)

Reflection and transmission of a dielectric plug of thickness `d` in an empty metal guide whose
mode has the cutoff wavenumber κ (1/m); κ = 0 for the wave with E from wall to wall in 2D. Its
E lies across the guide in both parts, as for a slab under s-polarized light.
"""
function plug_waves(ε, d, λ, κ)
    β₁, β₂ = sqrt((2π / λ)^2 - κ^2), sqrt(ε * (2π / λ)^2 - κ^2)
    r, p = (β₁ - β₂) / (β₁ + β₂), cis(β₂ * d)
    return r * (1 - p^2) / (1 - r^2 * p^2), (1 - r^2) * p / (1 - r^2 * p^2), β₁
end

@testset "3.2 guided modes, mode sources and ports with NodalDGTD" begin
    λs = range(1.5e-6, 1.6e-6, 3)
    slab = [(silica(), 1.5e-6, 3), (sin3n4(), 0.5e-6, 1), (silica(), 1.5e-6, 3)]
    coated(medium, d, cells) = [(silica(), 1.5e-6, 3), (sin3n4(), 0.5e-6, 1), (medium, d, cells), (silica(), 1.5e-6, 3)]
    magnetized, filmed, metal = coated(transparent_magnet(), 0.25e-6, 1), coated(transparent_magnet(), 8e-9, 0), coated(gdfeco(), 8e-9, 0)
    port = ModePort(position = 1.5e-6)
    still(D, layers; kwargs...) = strip_guide(D; layers, sources = (), kwargs...)

    @testset "3.2-A modes of a slab guide" begin
        ws, exact = still(2, slab), SlabGuide(core = 4.0, clad = 2.085, width = 0.5, center = 1.75, wall = 1.75)
        for λ in λs
            k = 2π / (1e6 * λ)
            β = propagation(exact, k)
            mode = only(guided_modes(ws, port; wavelength = λ))
            @test mode.index ≈ β / k atol = 1e-10
            # Hᶻ, and Eʸ = β Hᶻ/(ωε), of a mode of 1 W/m.
            h(y) = mode_profile(exact, k, β, y - 1.75)[1]
            ε(y) = abs(y - 1.75) ≤ 0.25 ? 4.0 : 2.085
            y = range(0, 3.5, 7001)
            power = MP.Z₀ / 2 * β / k * step(y) * 1e-6 * sum(h(v)^2 / ε(v) for v in (y[1:end-1] .+ y[2:end]) ./ 2)
            H = [h(1e6 * v) / sqrt(power) for v in mode.position[:, 2, :]]
            @test maximum(abs, mode.H[:, 3, :] .- H) < 1e-6 * maximum(H)
            @test all(iszero, mode.H[:, 1:2, :]) && all(iszero, mode.E[:, 3, :])
        end
        # A window ends the port like a conductor. Too tight, it cuts the mode off.
        window(a) = ModePort(position = 1.5e-6, window = (a, 3.5e-6 - a))
        inner = SlabGuide(core = 4.0, clad = 2.085, width = 0.5, center = 1.75, wall = 1.25)
        k = 2π / 1.55
        @test only(guided_modes(ws, window(0.4e-6); wavelength = 1.55e-6)).index ≈ propagation(inner, k) / k atol = 1e-2
        @test_logs (:warn, r"where the port ends") guided_modes(ws, window(1.0e-6); wavelength = 1.55e-6)
    end

    # A magnet on the core, magnetized across the guide: the TM mode feels M, the TE mode does
    # not. Then other directions of M, in 3D, where all modes are hybrid.
    @testset "3.2-B modes of magnetized guides" begin
        indices(ws, λ, count; kwargs...) = [[x.index for x in guided_modes(ws, ModePort(position = 1.5e-6, modes = count); wavelength = λ, direction)] for direction in (1, -1)]
        for (layers, film) in ((magnetized, nothing), (filmed, SheetFilmGSTC()), (metal, SheetFilmGSTC()), (metal, VolumetricFilm())), λ in λs
            forward, backward = only.(indices(still(2, layers; film), λ, 1))
            n₊, n₋ = exact_index(layers, λ, (0, 0, 1), forward), -exact_index(layers, λ, (0, 0, 1), -backward)
            @test abs(forward - n₊) < 1e-9 && abs(backward - n₋) < 1e-9
            @test abs((forward - backward) / (n₊ - n₋) - 1) < 1e-3                  # the gate of stop 3.2: 0.1 %
            reversed = only.(indices(still(2, layers; film, m = (0.0, 0.0, -1.0)), λ, 1))
            @test reversed ≈ [backward, forward] rtol = 1e-10
        end
        for m in ((0.6, 0.48, 0.64), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), (layers, film) in ((magnetized, nothing), (metal, SheetFilmGSTC()))
            forward, backward = indices(still(3, layers; m, film, degree = 5), 1.55e-6, 2)
            for i in 1:2
                @test abs(forward[i] - exact_index(layers, 1.55e-6, m, forward[i])) < 1e-6
                @test abs(backward[i] + exact_index(layers, 1.55e-6, m, -backward[i])) < 1e-6
            end
        end
    end

    # The phase and the energy of a pulse in a uniform guide.
    @testset "3.2-C a pulse of one mode in a slab guide" begin
        launched = 20e-15 / (2 * sqrt(log(2))) * sqrt(π)                            # J/m, for a peak of 1 W/m
        more = (ahead = FluxSpectrum(position = 3e-6, wavelengths = λs), behind = FluxSpectrum(position = 1e-6, wavelengths = λs, field_domain = :scattered),
                ledger = EnergyLedger(every = 20, box = ((1.0e-6, 0.0), (4.0e-6, 3.5e-6))))
        for reverse in (false, true)
            r = solve!(driven_guide(2, slab; reverse, more = reverse ? (;) : more); tstop = 220e-15)
            s = transmission(r.S, slab; reverse)
            @test maximum(abs, s.index .- s.exact_index) < 1e-10
            @test maximum(abs, s.transmitted .- s.exact) < 5e-4
            @test maximum(abs, s.reflected) < 1e-3                                  # −60 dB
            reverse && continue
            @test all(abs.(r.behind.flux) .< 1e-6 .* r.ahead.flux)
            @test drift(r.ledger) < 1e-5
            @test -r.ledger.dissipated[end, 2] ≈ launched rtol = 1e-6
        end
    end

    # Both ways through a magnetized guide: S₂₁ ≠ S₁₂, and −M swaps them.
    @testset "3.2-D one-way phase and loss" begin
        for (layers, film) in ((magnetized, nothing), (filmed, SheetFilmGSTC()))
            run(reverse, m) = transmission(solve!(driven_guide(2, layers; film, reverse, m = (0.0, 0.0, m)); tstop = 220e-15).S, layers; reverse, m = (0.0, 0.0, m))
            there, back = run(false, 1.0), run(true, 1.0)
            for s in (there, back)
                @test maximum(abs, s.transmitted .- s.exact) < 5e-4
                @test maximum(abs, s.reflected) < 1e-3
            end
            ratio, exact = there.transmitted ./ back.transmitted, there.exact ./ back.exact
            @test all(abs.(ratio .- exact) .< 0.01 .* abs.(exact .- 1))
            @test run(false, -1.0).transmitted ≈ back.transmitted rtol = 1e-9
        end
        still_guide(reverse) = solve!(driven_guide(2, magnetized; reverse, m = (0.0, 0.0, 0.0)); tstop = 220e-15).S.S
        @test still_guide(false).b ≈ still_guide(true).a rtol = 1e-9
    end

    @testset "3.2-E two hybrid modes in 3D" begin
        m = (0.6, 0.48, 0.64)
        for mode in 1:2
            r = solve!(driven_guide(3, magnetized; m, modes = 2, mode, degree = 4); tstop = 250e-15)
            s = transmission(r.S, magnetized; m, mode)
            @test maximum(abs, s.transmitted .- s.exact) < 5e-3
            @test maximum(abs, r.S.S.b[:, 3-mode]) < 5e-3
        end
    end

    # What a device sends back and on: a plug that fills an empty guide with metal walls.
    @testset "3.2-F reflection and transmission of a dielectric plug" begin
        a, L, from, d, ε = 1.2e-6, 5.6e-6, 2.4e-6, 0.4e-6, 2.25
        for (D, along) in ((2, 1), (2, 2), (3, 2), (3, 3))
            guide(x, across) = ntuple(t -> t == along ? x : across, D)               # along the axis of the guide, and across it
            axis = (:x, :y, :z)[along]
            scene = Scene(size = guide(L, a)) do s
                add!(s, Box(Medium("plug"; eps_inf = ε); from = guide(from, 0.0), to = guide(from + d, a)))
            end
            modes = D - 1
            ports = (a = ModePort(; position = 1.6e-6, axis, modes), b = ModePort(; position = 3.6e-6, axis, direction = -1, modes))
            for mode in 1:modes
                model = MaxwellModel(scene; terms = (LinearMaxwell(),), sources = (ModeSource(ports.a; wavelength = 1.55e-6, duration = 20e-15, mode),),
                                     boundaries = (CPML(thickness = 1.2e-6, axes = (axis,)),), monitors = (; S = SParameterMonitor(ports; wavelengths = λs)))
                ws = discretize(model, NodalDGTD(; mesh = uniform_mesh(scene.size, guide(14, 3)), degree = 4); backend = BACKEND, verbose = false)
                S = solve!(ws; tstop = 250e-15).S
                for (w, λ) in enumerate(λs)
                    r, t, β = plug_waves(ε, d, λ, D == 2 ? 0.0 : π / a)
                    @test S.index_in.a[w, mode] ≈ β * λ / 2π atol = 1e-7
                    @test abs(S.S.a[w, mode] - r * cis(2β * 0.8e-6)) < 2e-3
                    @test abs(S.S.b[w, mode] - t * cis(β * 1.6e-6)) < 2e-3
                    D == 3 && @test abs(S.S.a[w, 3-mode]) < 1e-3 && abs(S.S.b[w, 3-mode]) < 1e-3
                end
            end
        end
    end

    # Four ports in two planes: light that enters one of two guides far apart leaves through that one.
    @testset "3.2-G two guides side by side" begin
        layers = [slab; slab]
        lower, upper = (0.0, 3.5e-6), (3.5e-6, 7e-6)
        near(window) = ModePort(; position = 1.5e-6, window)
        far(window) = ModePort(; position = 3.5e-6, window, direction = -1)
        ports = (a = near(lower), b = far(lower), c = near(upper), d = far(upper))
        for (from, to, others) in ((:a, :b, (:a, :c, :d)), (:d, :c, (:a, :b, :d)))
            ws = strip_guide(2; layers, sources = (ModeSource(ports[from]; wavelength = 1.55e-6, duration = 20e-15),),
                             monitors = (; S = SParameterMonitor(ports; wavelengths = λs)))
            r = solve!(ws; tstop = 220e-15).S
            exact = [exact_index(slab, λ, (0, 0, 0), n) for (λ, n) in zip(λs, r.index_in[from])]
            @test maximum(abs, r.index_in[from] .- exact) < 1e-4
            @test maximum(abs, r.S[to] .- cis.(2π .* exact .* 2e-6 ./ λs)) < 5e-3
            @test all(p -> maximum(abs, r.S[p]) < 5e-3, others)
        end
    end

    # Plane waves are the modes of a periodic cell: the S-parameters of 8 nm of GdFeCo are its
    # transfer matrix, with the Faraday and Kerr rotation between the two polarizations.
    @testset "3.2-H a magnetized film between two ports" begin
        L, h, at, d, m = 4e-6, 0.25e-6, 2e-6, 8e-9, (1.0, 0.0, 0.0)
        scene = Scene(size = (L + d, h, h))
        add!(scene, Slab(gdfeco(); from = at, to = at + d))
        ports = (a = ModePort(position = 1.5e-6, modes = 2), b = ModePort(position = 2.5e-6 + d, direction = -1, modes = 2))
        for mode in 1:2
            model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = m)),
                                 sources = (ModeSource(ports.a; wavelength = 1.55e-6, duration = 20e-15, mode),),
                                 boundaries = (CPML(thickness = 1e-6), Periodic(:y, :z)), monitors = (; S = SParameterMonitor(ports; wavelengths = λs)))
            mesh = cut_mesh(uniform_mesh((L, h, h), (16, 1, 1)), 1, at, d)
            S = solve!(discretize(model, NodalDGTD(; mesh, degree = 4, film = SheetFilmGSTC()); backend = BACKEND, verbose = false); tstop = 250e-15).S
            for (w, λ) in enumerate(λs)
                r, t = layer_waves(permittivity(gdfeco(), 2π * c0 / λ, m), d, λ)
                @test maximum(abs, S.S.a[w, :] .- r[:, mode] .* cis(2π / λ * 1e-6)) < 1e-4
                @test maximum(abs, S.S.b[w, :] .- t[:, mode] .* cis(2π / λ * 1e-6)) < 1e-4
            end
        end
    end

    @testset "3.2-I what ports and mode sources refuse" begin
        build(port; layers = slab, kwargs...) = strip_guide(2; layers, sources = (ModeSource(port; wavelength = 1.55e-6, duration = 20e-15),), degree = 2, kwargs...)
        @test_throws "no element faces in the plane" build(ModePort(position = 1.6e-6))
        @test_throws "inside a CPML layer" build(ModePort(position = 0.5e-6))
        @test_throws "must lie inside the scene" build(ModePort(position = 5e-6))
        @test_throws "needs a scene with that axis" build(ModePort(position = 1.5e-6, axis = :z))
        @test_throws "needs 1 coordinate" build(ModePort(position = 1.5e-6, window = ((0.0, 0.0), (1e-6, 1e-6))))
        @test_throws "touches an absorbing layer" build(ModePort(position = 1e-6))
        @test_throws "is not among" ModeSource(port; wavelength = 1.55e-6, duration = 20e-15, mode = 2)
        @test_throws "too wide a band" strip_guide(2; layers = slab, sources = (ModeSource(port; wavelength = 1.55e-6, duration = 5e-15),))
        # The long step in 3D resolves the pulse of a ModeSource as it does that of a plane wave.
        top(source) = MP.pulse_top_frequency(source, OpticalUnits())
        @test top(ModeSource(port; wavelength = 1.55e-6, duration = 20e-15)) == top(PlaneWavePulse(wavelength = 1.55e-6, duration = 20e-15, position = 1e-6)) > 0
        monitor = (; S = SParameterMonitor((a = port,); wavelengths = λs))
        @test_throws "needs one ModeSource" still(2, slab; monitors = monitor)
        flux(position, field_domain) = (; f = FluxSpectrum(; position, wavelengths = λs, field_domain))
        @test_throws "field_domain" build(port; monitors = flux(1.25e-6, :total))
        @test_throws "field_domain" build(port; monitors = flux(3e-6, :scattered))
        @test_throws "touches the boundary" build(port; monitors = flux(1.5e-6, :total))
        # A plug that begins at the port, and one of 8 nm that lies along the guide.
        at, d = 0.5e-6, 8e-9
        for (from, to, message) in ((0.0, 1e-6 + d, "the guide changes"), (at, at + d, "the film changes"))
            scene = Scene(size = (4e-6, 1e-6 + d)) do s
                add!(s, Slab(silica(); from = at, to = at + d, axis = :y))
                add!(s, Box(sin3n4(); from = (2e-6, from), to = (3e-6, to)))
            end
            model = MaxwellModel(scene; terms = (LinearMaxwell(),), sources = (ModeSource(ModePort(position = 2e-6); wavelength = 1.55e-6, duration = 20e-15),))
            mesh = cut_mesh(uniform_mesh((4e-6, 1e-6), (8, 2)), 2, at, d)
            @test_throws message discretize(model, NodalDGTD(; mesh, degree = 2, film = SheetFilmGSTC()); backend = BACKEND, verbose = false)
        end
        for wrong in (() -> ModePort(position = 1e-6, direction = 2), () -> ModePort(position = 1e-6, modes = 0), () -> ModePort(position = 1e-6, index = -1),
                      () -> ModePort(position = 1e-6, window = (1e-6, 0.0)), () -> ModeSource(port; wavelength = 1.55e-6, duration = 20e-15, power = 0),
                      () -> SParameterMonitor((;); wavelengths = λs), () -> SParameterMonitor((a = port,); wavelengths = Float64[]))
            @test_throws ArgumentError wrong()
        end
        yee(; kwargs...) = discretize(MaxwellModel(Scene(size = (5e-6, 3.5e-6)); terms = (LinearMaxwell(),), kwargs...), YeeFDTD(dx = 0.1e-6); verbose = false)
        @test_throws "use NodalDGTD" yee(sources = (ModeSource(port; wavelength = 1.55e-6, duration = 20e-15),))
        @test_throws "use NodalDGTD" yee(monitors = monitor)
        @test_throws "use NodalDGTD" guided_modes(yee(), port; wavelength = 1.55e-6)
        @test_logs (:warn, r"outside 1.271 µm to 1.985 µm") match_mode = :any build(port; monitors = (; S = SParameterMonitor((a = port,); wavelengths = [1.2e-6])))
    end
end
