# Stop 4.1: magnetized media (`VoigtGyrotropy`) on the Yee grid, against the exact layer, the
# energy of a closed box, and the DG solver.

"""
    layer_on_line(medium, d, dx; m, …) -> [(before, behind), …]

The DFT of (Eʸ, Eᶻ) before and behind a layer of thickness `d` (m) that a pulse polarized along y
meets on a 1D Yee grid, at each of the `wavelengths`. `medium = nothing` leaves the layer out.
"""
function layer_on_line(medium, d, dx; m = (0.0, 0.0, 0.0), wavelengths = [800e-9, 532e-9], precision = Float64Precision())
    L, at = 2.4e-6, 1.2e-6
    scene = Scene1D(length = L) do s
        medium === nothing || add!(s, Slab(medium; from = at, to = at + d))
    end
    magnet = medium === nothing ? () : (VoigtGyrotropy(magnetization = m),)
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), magnet...),
        sources = (PlaneWavePulse(wavelength = 640e-9, duration = 3.5e-15, position = 0.6e-6, polarization = :y),), boundaries = (MurBoundary(),),
        monitors = (; (Symbol(side, c) => FieldTrace(position = x, component = Symbol(:E, c)) for (side, x) in ((:before, 0.4e-6), (:behind, 2.0e-6)) for c in (:y, :z))...))
    r = solve!(discretize(model, YeeFDTD(; dx, courant = 1.0); backend = BACKEND, precision, verbose = false); tstop = 60e-15)
    return [([dft(r.beforey, λ), dft(r.beforez, λ)], [dft(r.behindy, λ), dft(r.behindz, λ)]) for λ in wavelengths]
end

"The largest error of the reflected and transmitted (Eʸ, Eᶻ) of the layer, in units of the incident wave."
function layer_error(medium, d, dx, m; wavelengths = [800e-9, 532e-9], kwargs...)
    free, run = layer_on_line(nothing, d, dx; wavelengths, kwargs...), layer_on_line(medium, d, dx; m, wavelengths, kwargs...)
    return maximum(zip(run, free, wavelengths)) do ((before, behind), (_, f), λ)
        k = 2π / λ
        r, t = layer_waves(permittivity(medium, k * c0, m), d, λ)
        max(maximum(abs, before ./ f[1] .- r[:, 1]), maximum(abs, behind ./ f[1] .* cis(k * d) .- t[:, 1]))        # both probes are 0.8 µm from the front
    end
end

"A closed cube with a magnetized box off the nodes, filled with a standing field."
function magnetized_cube(; m = (0.6, 0.5, -0.62), precision = Float64Precision(), boundaries = (), box = nothing, n = 12, dx = 10e-9)
    L = n * dx
    scene = Scene(size = (L, L, L)) do s
        add!(s, Box(strong_gyrotropy(); from = (0.3L, 0.25L, 0.4L), to = (0.7L + 3e-9, 0.8L, 0.8L + 2e-9)))
    end
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = m)), boundaries,
                         monitors = (; ledger = EnergyLedger(; every = 20, box)))
    ws = discretize(model, YeeFDTD(; dx, courant = 0.9); backend = BACKEND, precision, verbose = false)
    set_initial_field!(ws, (x, y, z) -> (sin(π * y / L) * sin(π * z / L), 0.7sin(π * z / L) * sin(π * x / L), -0.4sin(π * x / L) * sin(π * y / L)))
    return ws
end

"The relative reflected and transmitted powers of a film whose magnetization along z varies along it, in 2D."
function magnetization_grating(settings, free, magnetization; d = 24e-9)
    L, p, at = 2.4e-6, 1.2e-6, 1.2e-6
    plane(x; kwargs...) = FluxSpectrum(; position = x, axis = :x, wavelengths = [700e-9, 850e-9], kwargs...)
    function fluxes(settings, shapes...; terms = ())
        scene = Scene(s -> foreach(x -> add!(s, x), shapes); size = (L + d, p))
        model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), terms...),
            sources = (PlaneWavePulse(wavelength = 760e-9, duration = 6e-15, position = 0.7e-6, axis = :x, polarization = :y),),
            boundaries = (CPML(thickness = 0.4e-6, axes = (:x,)), Periodic(:y)), monitors = (before = plane(0.55e-6; field_domain = :scattered), behind = plane(1.7e-6)))
        r = solve!(discretize(model, settings; backend = BACKEND, verbose = false); tstop = 90e-15)
        return r.before.flux, r.behind.flux
    end
    before, behind = fluxes(settings, Slab(strong_gyrotropy(); from = at, to = at + d); terms = (VoigtGyrotropy(; magnetization),))
    incident = fluxes(free)[2]
    return [before ./ incident; behind ./ incident]
end

@testset "4.1 magnetized media on the Yee grid" begin
    @testset "4.1-A a layer against the transfer matrix, second order in dx" begin
        for (m, bound) in (((1.0, 0.0, 0.0), 3.6e-4), ((0.0, 0.0, 1.0), 3.6e-4), ((0.6, 0.5, -0.62), 3.6e-4))
            coarse, fine = layer_error(strong_gyrotropy(), 24e-9, 4e-9, m), layer_error(strong_gyrotropy(), 24e-9, 2e-9, m)
            @test fine < bound
            @test 3.7 < coarse / fine < 4.3
        end
        # Without a magnetization nothing turns.
        still = layer_on_line(strong_gyrotropy(), 24e-9, 4e-9)
        @test all(((before, behind),) -> iszero(before[2]) && iszero(behind[2]), still)
        # A film of a 3D cell is that of the line.
        d, dx, m = 24e-9, 4e-9, (0.6, 0.5, -0.62)
        traces = map((1, 3)) do D
            L, h = 0.6e-6, 12e-9
            scene = Scene(size = (L, h, h)[1:D]) do s
                add!(s, Slab(strong_gyrotropy(); from = 0.3e-6, to = 0.3e-6 + d))
            end
            model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = m)),
                sources = (PlaneWavePulse(wavelength = 640e-9, duration = 2e-15, position = 0.2e-6, polarization = :y),),
                boundaries = (CPML(thickness = 0.1e-6, axes = (:x,)), (D == 3 ? (Periodic(:y, :z),) : ())...),
                monitors = (; z = FieldTrace(position = D == 1 ? 0.4e-6 : (0.4e-6, 6e-9, 6e-9), component = :Ez)))
            solve!(discretize(model, YeeFDTD(; dx, courant = 0.5); backend = BACKEND, verbose = false); tstop = 12e-15).z
        end
        same = 1:min(length.(getfield.(traces, :values))...)
        @test traces[1].t[2] ≈ traces[2].t[2] * sqrt(3)
        reference = interp_trace(traces[2].t, traces[2].values, traces[1].t[1:end-1])
        @test maximum(abs, reference .- traces[1].values[1:end-1]) < 2e-3 * maximum(abs, traces[1].values)
    end

    @testset "4.1-B the turn of the currents takes no energy" begin
        for (precision, bound) in ((Float64Precision(), 1e-13), (MixedPrecision(), 1e-5)), boundaries in ((), (Periodic(:x, :y),), (BlochPeriodic(x = 1e7, y = 4e6),))
            ws = magnetized_cube(; precision, boundaries)
            @test ledger_drift(solve!(ws; tstop = 10e-15).ledger) < bound
        end
        # The matrix K of the turn is antisymmetric with the volumes of the entries.
        ws = magnetized_cube()
        s, r = state_of(ws, MP.VoigtGyrotropyYeeState), ws.raster
        V = MP.PoleEntries(state_of(ws, MP.DispersivePolesState), r, findall(MP.is_gyrotropic, r.media)).volume
        first, partner, value = Array(s.first), Array(s.partner), Array(s.value)
        K = zeros(length(V), length(V))
        for i in eachindex(V), k in first[i]:first[i + 1]-1
            K[i, partner[k]] += V[i] * value[k]
        end
        @test maximum(abs, K + K') < 1e-14 * maximum(abs, K) && maximum(abs, K) > 0
        # A ledger whose box cuts the magnet would miss what the turn carries through its faces.
        @test_throws "cuts the magnetized medium" magnetized_cube(box = ((0.0, 0.0, 0.0), (60e-9, 120e-9, 120e-9)))
    end

    @testset "4.1-C a magnetization that varies in space, against the DG mesh" begin
        wave(x, y) = (0.0, 0.0, cos(2π * y / 1.2e-6) + 0.3sin(4π * y / 1.2e-6))
        yee = map((12e-9, 8e-9)) do dx
            magnetization_grating(YeeFDTD(; dx, courant = 0.9), YeeFDTD(; dx, courant = 0.9), wave)
        end
        mesh(n) = rectangle_mesh(size = (2.4e-6, 1.2e-6), n = (2n, n))
        dg = map((12, 24)) do n
            magnetization_grating(NodalDGTD(; mesh = cut_mesh(mesh(n), 1, 1.2e-6, 24e-9), degree = 3, film = VolumetricFilm(max_thickness = 30e-9)),
                                  NodalDGTD(; mesh = mesh(n), degree = 3), wave)
        end
        # Both converge at second order, to the same values.
        limits = (9 .* yee[2] .- 4 .* yee[1]) ./ 5, (4 .* dg[2] .- dg[1]) ./ 3
        @test maximum(abs, limits[1] .- limits[2]) < 2e-4
        still = magnetization_grating(YeeFDTD(dx = 8e-9, courant = 0.9), YeeFDTD(dx = 8e-9, courant = 0.9), (x, y) -> (0.0, 0.0, 0.0))
        @test maximum(abs, still .- yee[2]) > 0.01
        # A function that returns the same everywhere is a uniform magnetization, in both solvers.
        for settings in (YeeFDTD(dx = 24e-9, courant = 0.9), NodalDGTD(; mesh = cut_mesh(mesh(12), 1, 1.2e-6, 24e-9), degree = 3, film = SheetFilmGSTC(max_thickness = 30e-9)))
            free = settings isa YeeFDTD ? settings : NodalDGTD(; mesh = mesh(12), degree = 3)
            a, b = (magnetization_grating(settings, free, m) for m in ((x, y) -> (0.0, 0.0, 0.8), (0.0, 0.0, 0.8)))
            @test a ≈ b rtol = 1e-12
        end
    end
end
