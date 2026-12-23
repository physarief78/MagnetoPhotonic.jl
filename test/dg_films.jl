# Stop 3.1: thin films as sheets (`SheetFilmGSTC`) or as layers of flat elements
# (`VolumetricFilm`), and magnetized media (`VoigtGyrotropy`), against the exact layer.

dft(trace, λ) = (trace.t[2] - trace.t[1]) * sum(trace.values .* cis.(2π * c0 / λ .* trace.t))

"A uniform mesh of `n` cells over `size`, both along (normal, tangents), turned to the axes of the scene with its elements in the same order."
function turned_mesh(D, axis, size, n)
    mesh = uniform_mesh(size[1:D], n[1:D])
    return typeof(mesh)(scene_axes(D, axis).(mesh.points), collect(MP.simplices(mesh)))
end

"""
    passing_light(D, medium, d; axis, film, m, …) -> [(before, behind), …]

A pulse polarized along the first tangent of a layer meets it at normal incidence: the DFT
of the tangential fields 0.45 µm before the layer, where only the reflected wave passes, and
0.45 µm behind it, at each of the `wavelengths`. The layer is `d` (m) thick, normal to `axis`
and magnetized along `m`; `medium = nothing` leaves it out, which gives the incident wave.
"""
function passing_light(D, medium = nothing, d = 0.0; axis = 1, film = SheetFilmGSTC(), m = (0.0, 0.0, 0.0), degree = 4, h = 0.1e-6,
                       wavelengths = [800e-9, 532e-9], precision = Float64Precision())
    L, at, order, lattice = 2.2e-6, 1.1e-6, scene_axes(D, axis), tangents(D, axis)
    base = turned_mesh(D, axis, (L, h, h), (round(Int, L / h), 1, 1))
    scene = Scene(size = order((L + d, h, h))) do s
        medium === nothing || add!(s, Slab(medium; from = at, to = at + d, axis = AXES[axis]))
    end
    traces(side, x) = [Symbol(side, i) => FieldTrace(position = order((x, 0.3h, 0.4h)), component = Symbol(:E, a)) for (i, a) in enumerate(lattice)]
    magnet = medium !== nothing && MP.is_gyrotropic(medium) ? (VoigtGyrotropy(magnetization = m),) : ()
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), magnet...),
        sources = (PlaneWavePulse(wavelength = 640e-9, duration = 3.5e-15, position = 0.8e-6, axis = AXES[axis], polarization = lattice[1]),),
        boundaries = (CPML(thickness = 0.5e-6), Periodic(lattice...)),
        monitors = (; traces(:before, at - 0.45e-6)..., traces(:behind, at + d + 0.45e-6)...))
    settings = medium === nothing ? NodalDGTD(; mesh = base, degree) : NodalDGTD(; mesh = cut_mesh(base, axis, at, d), degree, film)
    r = solve!(discretize(model, settings; backend = BACKEND, precision, verbose = false); tstop = 50e-15)
    waves(side, λ) = [dft(r[Symbol(side, i)], λ) for i in eachindex(lattice)]
    return [(waves(:before, λ), waves(:behind, λ)) for λ in wavelengths]
end

"The reflected and transmitted waves of `passing_light` in units of the incident one, from a run without the layer."
relative_waves(run, free) = [(before ./ f[1], behind ./ f[1]) for ((before, behind), (_, f)) in zip(run, free)]

"The same waves from the transfer matrix of the layer."
function exact_waves(D, medium, d, λ; axis = 1, m = (0.0, 0.0, 0.0))
    frame = collect(film_frame(D, axis))
    r, t = layer_waves(permittivity(medium, 2π * c0 / λ, m)[frame, frame], d, λ)
    return r[1:D-1, 1], t[1:D-1, 1]
end

"Angle from the first axis to the long axis of the ellipse that the field (E₁, E₂) draws, in degrees."
turned_by((E₁, E₂)) = rad2deg(atan(2real(conj(E₁) * E₂), abs2(E₁) - abs2(E₂)) / 2)

"Transmittance, reflectance and Faraday and Kerr angles (degrees) from the waves r and t."
polarimetry((r, t)) = (sum(abs2, t), sum(abs2, r), turned_by(t), turned_by(r))

"""
    dipole_array(D, medium, d; m, film, …) -> [right, left]

A dipole along (1, 1, 1) in a cell of period 0.9 µm radiates onto a layer 0.45 µm away at 0°
and ±46°: the energy that flows out behind the layer and before it, over that without the
layer, at each wavelength.
"""
function dipole_array(D, medium, d; axis = 1, m = (0.0, 0.0, 0.0), film = SheetFilmGSTC(), degree = 4, h = 0.15e-6, wavelengths = [630e-9, 670e-9])
    L, Λ, at, start, order, lattice = 2.7e-6, 0.9e-6, 1.65e-6, 1.2e-6, scene_axes(D, axis), tangents(D, axis)
    base = turned_mesh(D, axis, (L, Λ, h), (round(Int, L / h), round(Int, Λ / h), 1))
    function fluxes(medium, d, mesh; terms, settings...)
        scene = Scene(size = order((L + d, Λ, h))) do s
            medium === nothing || add!(s, Slab(medium; from = at, to = at + d, axis = AXES[axis]))
        end
        sources = Tuple(PointDipole(position = order((start, 0.43e-6, 0.4h)), polarization = AXES[a], wavelength = 650e-9, duration = 10e-15,
                                    moment = D == 2 ? 1e-24 : 1e-31) for a in 1:D)
        monitors = (right = FluxSpectrum(position = 1.95e-6 + d, axis = AXES[axis]; wavelengths), left = FluxSpectrum(position = 0.75e-6, axis = AXES[axis]; wavelengths))
        model = MaxwellModel(scene; terms, sources, monitors, boundaries = (CPML(thickness = 0.6e-6, axes = (AXES[axis],)), Periodic(lattice...)))
        r = solve!(discretize(model, NodalDGTD(; mesh, degree, settings...); backend = BACKEND, verbose = false); tstop = 130e-15)
        return r.right.flux, r.left.flux
    end
    with = fluxes(medium, d, cut_mesh(base, axis, at, d); film, terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = m)))
    without = fluxes(nothing, 0.0, base; terms = (LinearMaxwell(),))
    return map((a, b) -> a ./ b, with, without)
end

"The same from the transfer matrix, order by order."
function exact_array(D, medium, d, λ; axis = 1, m = (0.0, 0.0, 0.0))
    frame, ω, Λ, h = collect(film_frame(D, axis)), 2π / λ, 0.9e-6, 0.45e-6
    ε = permittivity(medium, 2π * c0 / λ, m)[frame, frame]
    flux(E, k₁) = ω / k₁ * abs2(E[1]) + k₁ / ω * abs2(E[2])
    p₃ = D == 2 ? 0.0 : 1.0
    total = zeros(4)
    for k in 2π / Λ .* (-1:1)
        k₁ = sqrt(ω^2 - k^2)
        right = [k₁ / ω * (k / k₁ - 1), -ω / k₁ * p₃]           # (E₂, E₃) that the dipole sends towards the layer …
        left = [-k₁ / ω * (k / k₁ + 1), -ω / k₁ * p₃]           # … and away from it
        r, t = layer_waves(ε, d, λ, k)
        total .+= flux(t * right, k₁), flux(left + r * right * cis(2k₁ * h), k₁), flux(right, k₁), flux(left, k₁)
    end
    return total[1] / total[3], total[2] / total[4]
end

@testset "3.1 thin films and magnetized media with NodalDGTD" begin
    glass = Medium("glass"; eps_inf = 4.0)
    @testset "3.1-A normal incidence against the exact layer, 2D" begin
        free = passing_light(2)
        m = (0.0, 0.0, 1.0)
        for (medium, d, film, bound) in ((vacuum, 8e-9, SheetFilmGSTC(), 1e-6), (glass, 8e-9, SheetFilmGSTC(), 2e-6), (glass, 20e-9, SheetFilmGSTC(), 5e-5),
                                         (gdfeco(), 8e-9, SheetFilmGSTC(), 1e-5), (gdfeco(), 20e-9, SheetFilmGSTC(), 2e-4),
                                         (strong_gyrotropy(), 8e-9, SheetFilmGSTC(), 5e-6), (strong_gyrotropy(), 8e-9, VolumetricFilm(), 2e-6))
            waves = relative_waves(passing_light(2, medium, d; film, m), free)
            for ((r, t), λ) in zip(waves, (800e-9, 532e-9))
                r₀, t₀ = exact_waves(2, medium, d, λ; m)
                @test maximum(abs, [r - r₀; t - t₀]) < bound
            end
        end
    end

    # The gate of stop 3.1: 0.001 in transmittance, reflectance and absorptance, and 0.001° in
    # the Faraday and Kerr angles, at 800 and 532 nm.
    @testset "3.1-B transmission, reflection, Faraday and Kerr angles of 8 nm of GdFeCo" begin
        free = passing_light(3)
        measure(m, film = SheetFilmGSTC(); kwargs...) = map(polarimetry, relative_waves(passing_light(3, gdfeco(), 8e-9; m = (m, 0.0, 0.0), film, kwargs...), free))
        exact(m) = [polarimetry(exact_waves(3, gdfeco(), 8e-9, λ; m = (m, 0.0, 0.0))) for λ in (800e-9, 532e-9)]
        up, down, zero_field = measure(1.0), measure(-1.0), measure(0.0)
        for (a, b, c, e) in zip(up, down, zero_field, exact(1.0))
            @test maximum(abs, (a .- e)[1:2]) < 1e-5 && maximum(abs, (a .- e)[3:4]) < 3e-4
            @test abs(e[3]) > 0.05 && abs(e[4]) > 0.1
            @test maximum(abs, (a .+ b)[3:4]) < 5e-4          # the angles change sign with M …
            @test maximum(abs, c[3:4]) < 3e-4                 # … and vanish with it
        end
        for (a, e) in zip(measure(1.0, VolumetricFilm()), exact(1.0))
            @test maximum(abs, (a .- e)[1:2]) < 2e-6 && maximum(abs, (a .- e)[3:4]) < 3e-4
        end
    end

    @testset "3.1-C sense of rotation" begin
        # Free carriers turn counterclockwise about M at ω_c > 0, and light that turns with them,
        # E₂ = iE₁ for M along the normal, meets S/(γ - i(ω - ω_c)); the other sense, ω + ω_c.
        ωp, γ, ω_c, d = 8e15, 5e14, 2.2e15, 8e-9
        medium = Medium("magnetized carriers"; eps_inf = 1.0, poles = (Drude(omega_p = ωp, gamma = γ, omega_c = ω_c),))
        waves = relative_waves(passing_light(3, medium, d; m = (1.0, 0.0, 0.0)), passing_light(3))
        for ((_, t), λ) in zip(waves, (800e-9, 532e-9)), sense in (1, -1)
            ω = 2π * c0 / λ
            ε = 1 + im * ωp^2 / (ω * (γ - im * (ω - sense * ω_c)))
            @test abs2(t[1] - im * sense * t[2]) ≈ slab_rt(ε, d, λ)[2] atol = 2e-4
        end
    end

    @testset "3.1-D oblique light and every direction of M" begin
        λs = (630e-9, 670e-9)
        errors(D, axis, m, medium, d, film; kwargs...) =
            maximum(maximum(abs, (right, left) .- exact_array(D, medium, d, λ; axis, m))
                    for (λ, right, left) in zip(λs, dipole_array(D, medium, d; axis, m, film, kwargs...)...))
        for m₃ in (1.0, -1.0)
            @test errors(2, 1, (0.0, 0.0, m₃), strong_gyrotropy(), 8e-9, SheetFilmGSTC()) < 5e-5
        end
        @test errors(3, 1, (0.6, 0.5, -0.62), strong_gyrotropy(), 8e-9, SheetFilmGSTC(); degree = 3) < 5e-4
    end

    @testset "3.1-E the same film along every axis and across a periodic end" begin
        # In 2D the turn mirrors the plane, and with it M along z.
        for D in (2, 3), film in (SheetFilmGSTC(), VolumetricFilm())
            waves = map(1:D) do axis
                m = D == 2 ? (0.0, 0.0, axis == 1 ? 1.0 : -1.0) : scene_axes(3, axis)((0.6, 0.5, -0.62))
                passing_light(D, strong_gyrotropy(), 8e-9; axis, m, film, degree = 2, h = 0.11e-6)
            end
            for other in waves[2:D], (a, b) in zip(waves[1], other)
                @test maximum(abs, [a[1] - b[1]; a[2] - b[2]]) < 1e-9 * maximum(abs, a[2])
            end
        end
        # A patch in the middle of a periodic cell and the same patch across its end.
        L, Λ, d = 2.4e-6, 0.4e-6, 8e-9
        mesh = cut_mesh(rectangle_mesh(size = (L, Λ), n = (24, 8)), 1, L / 2, d)
        for film in (SheetFilmGSTC(), VolumetricFilm())
            middle, across = map((Λ / 2, 0.0)) do y
                scene = Scene(size = (L + d, Λ)) do s
                    add!(s, Box(gdfeco(); from = (L / 2, y - Λ / 4), to = (L / 2 + d, y + Λ / 4)))
                end
                model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = (0, 0, 1))),
                                     sources = (PlaneWavePulse(wavelength = 640e-9, duration = 3.5e-15, position = 0.8e-6),),
                                     boundaries = (CPML(thickness = 0.5e-6), Periodic(:y)),
                                     monitors = (; t = FluxSpectrum(position = 1.8e-6, wavelengths = [532e-9, 800e-9])))
                solve!(discretize(model, NodalDGTD(; mesh, degree = 3, film); backend = BACKEND, verbose = false); tstop = 50e-15).t.flux
            end
            @test middle ≈ across rtol = 1e-9
        end
    end

    @testset "3.1-F energy of films" begin
        # The ledger of a box that the layer of the film crosses closes with the error of the time steps.
        for (D, film, axis) in ((2, SheetFilmGSTC(), 1), (2, SheetFilmGSTC(), 2), (2, VolumetricFilm(), 1), (3, SheetFilmGSTC(), 1))
            ws, tstop = dg_film(D; film, axis, every = 20)
            @test drift(solve!(ws; tstop).ledger) < 1e-5
        end
        # A closed box with a film and hardly any loss: the energy only falls.
        lossless = Medium("magnet"; eps_inf = 2.0, poles = (Drude(omega_p = 1e16, gamma = 0.0, omega_c = 2e15),))
        for (D, size, n) in ((2, (0.4e-6, 0.3e-6), (4, 3)), (3, (0.4e-6, 0.3e-6, 0.3e-6), (4, 3, 3))), precision in (Float64Precision(), MixedPrecision())
            scene = Scene(size = Base.setindex(size, size[1] + 8e-9, 1)) do s
                add!(s, Box(lossless; from = (0.2e-6, 0.1e-6, 0.0)[1:D], to = (0.208e-6, 0.3e-6, 0.2e-6)[1:D]))
            end
            model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = (0, 0, 1))),
                                 monitors = (; ledger = EnergyLedger(every = 20)))
            ws = discretize(model, NodalDGTD(mesh = cut_mesh(uniform_mesh(size, n), 1, 0.2e-6, 8e-9), degree = 3, film = SheetFilmGSTC());
                            backend = BACKEND, precision, verbose = false)
            bump(r...) = exp(-sum(abs2, r .- (0.12e-6, 0.13e-6, 0.17e-6)[1:D]) / (0.09e-6)^2)
            set_initial_field!(ws, (r...) -> (0.0, 0.0, 0.0); H = (r...) -> bump(r...) .* (D == 2 ? (0.0, 0.0, 1.0) : (0.3, 1.0, -0.6)))
            W = vec(sum(solve!(ws; tstop = 100e-15).ledger.stored; dims = 2))
            @test maximum(diff(W)) ≤ 0
            @test W[end] > 0.3W[1]
        end
    end

    @testset "3.1-G fluxes through boxes that cross a film" begin
        # Two boxes around a dipole and a part of the film enclose the same power, with the strip
        # of each box inside the film counted.
        L, d, at = 1.6e-6, 8e-9, 0.8e-6
        scene = Scene(size = (L, L + d)) do s
            add!(s, Box(glass; from = (0.4e-6, at), to = (1.2e-6, at + d)))
        end
        around(a) = FluxSpectrum(box = ((at - a, at - a), (at + a, at + d + a)), wavelengths = [500e-9, 600e-9, 750e-9])
        model = MaxwellModel(scene; terms = (LinearMaxwell(),), sources = (dg_dipole((0.81e-6, 0.9e-6 + d), :x),),
                             boundaries = (CPML(thickness = 0.4e-6),), monitors = (inner = around(0.2e-6), outer = around(0.3e-6)))
        ws = discretize(model, NodalDGTD(mesh = cut_mesh(rectangle_mesh(size = (L, L), n = (16, 16)), 2, at, d), degree = 4, film = SheetFilmGSTC());
                        backend = BACKEND, verbose = false)
        r = solve!(ws; tstop = 60e-15)
        @test maximum(abs, r.outer.flux ./ r.inner.flux .- 1) < 1e-5
        elements = [MP.surface_flux(m.surfaces[1]) for m in ws.monitors]
        @test maximum(abs, elements[2] ./ elements[1] .- 1) > 1e-4
    end

    @testset "3.1-H a film layer through an absorbing layer" begin
        # A glass film that enters the layers, and a patch of metal whose plane does.
        d, at = 8e-9, 0.7e-6
        for (axis, film_shape) in ((1, Slab(glass; from = at, to = at + d)), (2, Box(gdfeco(); from = (0.6e-6, at), to = (0.8e-6, at + d))))
            scene = Scene(size = scene_axes(2, axis)((1.5e-6 + d, 1.4e-6)))
            add!(scene, film_shape)
            box = FluxSpectrum(box = (scene_axes(2, axis)((0.5e-6, 0.5e-6)), scene_axes(2, axis)((1.0e-6 + d, 0.9e-6))), wavelengths = [500e-9, 650e-9, 800e-9])
            model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), (axis == 1 ? () : (VoigtGyrotropy(magnetization = (0, 0, 1)),))...),
                                 sources = (dg_dipole(scene_axes(2, axis)((0.63e-6, 0.66e-6)), :x), dg_dipole(scene_axes(2, axis)((0.63e-6, 0.66e-6)), :y)),
                                 boundaries = (CPML(thickness = 0.4e-6),), monitors = (; box))
            mesh = cut_mesh(turned_mesh(2, axis, (1.5e-6, 1.4e-6, 0.0), (15, 14, 0)), axis, at, d)
            sheet, layer = map((SheetFilmGSTC(), VolumetricFilm())) do film
                solve!(discretize(model, NodalDGTD(; mesh, degree = 4, film); backend = BACKEND, verbose = false); tstop = 45e-15).box.flux
            end
            @test maximum(abs, sheet ./ layer .- 1) < 1e-4
        end
        # A field in an open scene leaves it, and nothing grows in the layers later.
        scene = Scene(size = (1.2e-6 + d, 1.2e-6))
        add!(scene, Slab(glass; from = at, to = at + d))
        model = MaxwellModel(scene; terms = (LinearMaxwell(),), boundaries = (CPML(thickness = 0.4e-6),))
        ws = discretize(model, NodalDGTD(; mesh = cut_mesh(uniform_mesh((1.2e-6, 1.2e-6), (12, 12)), 1, at, d), degree = 3, film = SheetFilmGSTC());
                        backend = BACKEND, verbose = false)
        set_initial_field!(ws, (x, y) -> (0.0, 0.0, 0.0); H = (x, y) -> (0.0, 0.0, exp(-((x - 0.62e-6)^2 + (y - 0.57e-6)^2) / (0.1e-6)^2)))
        energies = [MP.field_energy(ws)]
        for _ in 1:12
            foreach(_ -> step!(ws), 1:500)
            push!(energies, MP.field_energy(ws))
        end
        @test issorted(energies; rev = true)
        @test energies[end] < 1e-4 * energies[1]
        # With the memories in equilibrium a constant field along the normal of a layer stays as it is.
        L = 1.2e-6
        scene = Scene(size = (L, L / 6 + d, L / 6))
        add!(scene, Slab(glass; from = L / 12, to = L / 12 + d, axis = :y))
        model = MaxwellModel(scene; terms = (LinearMaxwell(),), boundaries = (CPML(thickness = L / 3, axes = (:x,), alpha = 3e13),))
        ws = discretize(model, NodalDGTD(; mesh = cut_mesh(uniform_mesh((L, L / 6, L / 6), (12, 2, 1)), 2, L / 12, d), degree = 2, film = SheetFilmGSTC());
                        backend = BACKEND, verbose = false)
        set_initial_field!(ws, (r...) -> (0.0, 0.0, 0.0); H = (r...) -> (1.0, 0.0, 0.0), pml_initialization = :normal)
        foreach(_ -> step!(ws), 1:40)
        @test maximum(abs, fields(ws).H.x .- 1) < 1e-10
    end

    @testset "3.1-I the layers of a scene and what the films refuse" begin
        L, d, sheet = 1e-6, 8e-9, SheetFilmGSTC()
        layers(film, shapes...; size = (L, L)) = MP.film_layers(Scene(s -> foreach(x -> add!(s, x), shapes); size), film)
        slab(x, axis = :x; thickness = d, medium = glass) = Slab(medium; from = x, to = x + thickness, axis)
        found = layers(sheet, slab(0.7e-6), Slab(glass; from = 0.1e-6, to = 0.2e-6), Box(gdfeco(); from = (0.4e-6, 0.2e-6), to = (0.4e-6 + d, 0.6e-6)),
                       Box(glass; from = (0.4e-6, 0.7e-6), to = (0.4e-6 + d, 0.8e-6)))
        @test [(l.axis, l.lo) for l in found] == [(1, 0.4e-6), (1, 0.7e-6)]
        @test isempty(layers(nothing, slab(0.7e-6)))
        @test_throws "raise max_thickness" layers(sheet, slab(0.4e-6; thickness = 30e-9))
        @test length(layers(SheetFilmGSTC(max_thickness = 30e-9), slab(0.4e-6; thickness = 30e-9))) == 1
        @test_throws "thin along one axis" layers(sheet, Box(glass; from = (0.4e-6, 0.4e-6), to = (0.4e-6 + d, 0.4e-6 + d)))
        @test_throws "share one normal" layers(sheet, slab(0.4e-6), slab(0.4e-6, :y))
        @test_throws "touch or overlap" layers(sheet, slab(0.4e-6), slab(0.4e-6 + d))
        @test_throws "reaches an end" layers(sheet, slab(0.0))
        for wrong in (() -> SheetFilmGSTC(max_thickness = 0), () -> VolumetricFilm(layers = 0), () -> NodalDGTD(mesh = rectangle_mesh(size = (L, L), n = (2, 2)), film = :sheet))
            @test_throws ArgumentError wrong()
        end

        # Models and meshes. The film lies at 0.5 µm.
        at = 0.5e-6
        scene(shapes...) = Scene(s -> foreach(x -> add!(s, x), shapes); size = (L + d, L))
        square = rectangle_mesh(size = (L, L), n = (4, 4))
        cut = cut_mesh(square, 1, at, d)
        build(scene, mesh = cut; terms = (LinearMaxwell(), DispersivePoles()), film = sheet, kwargs...) =
            discretize(MaxwellModel(scene; terms, kwargs...), NodalDGTD(; mesh, degree = 2, film); backend = BACKEND, verbose = false)
        film = scene(slab(at))
        @test length(build(film).mesh.film) == 4
        @test_throws "must leave empty" build(film, rectangle_mesh(size = (L + d, L), n = (125, 4)))
        lopsided = TriangleMesh([p[1] > at + d / 2 && p[2] ≈ 0.25e-6 ? (p[1], 0.3e-6) : p for p in cut.points], cut.triangles)
        @test_throws "the mesh differs at the two sides" build(film, lopsided)
        @test_throws "follow the edges of the film" build(scene(Box(glass; from = (at, 0.1e-6), to = (at + d, 0.6e-6))))
        @test_throws "end the film before the layer" build(scene(slab(at; medium = silver_like())); boundaries = (CPML(thickness = 0.25e-6, axes = (:y,)),))
        trace(x) = (; p = FieldTrace(position = (x, 0.4e-6), component = :Ey))
        @test_throws "no element" build(film; monitors = trace(at + d / 2))
        @test_throws "no element" build(film; sources = (dg_dipole((at + d / 2, 0.4e-6), :y),))
        @test_throws "from one side to the other" build(film; monitors = (; f = FluxSpectrum(position = at, wavelengths = [600e-9])))
        @test_throws "a setting of the solver" build(film; terms = (LinearMaxwell(), sheet))
        yee(terms...; shapes = ()) = discretize(MaxwellModel(Scene(s -> foreach(x -> add!(s, x), shapes); size = (L, L)); terms = (LinearMaxwell(), terms...)),
                                                YeeFDTD(dx = 50e-9); verbose = false)
        @test_throws "a setting of the solver" yee(sheet)
        # A curved element next to the film: a disk that touches it.
        c, disk = (0.7e-6, 0.7e-6), disk_mesh(center = (0.7e-6, 0.7e-6), radius = 0.6e-6, rings = 6)
        halves = cut_mesh(disk, 2, c[2], d)
        rod = Scene(size = (1.4e-6, 1.4e-6 + d)) do s
            add!(s, Sphere(vacuum; center = c, radius = 0.6e-6))
            add!(s, Slab(glass; from = c[2], to = c[2] + d, axis = :y))
        end
        @test_throws ArgumentError build(rod, halves)

        # Magnetized media.
        magnet(m) = VoigtGyrotropy(magnetization = m)
        magnetized = scene(slab(at; medium = gdfeco()))
        @test_throws "omega_c" build(magnetized)                                          # no magnetization given
        @test_throws "omega_c" build(film; terms = (LinearMaxwell(), DispersivePoles(), magnet((0, 0, 1))))
        @test_throws "along z" build(magnetized; terms = (LinearMaxwell(), DispersivePoles(), magnet((1, 0, 0))))
        @test_throws "one VoigtGyrotropy" build(magnetized; terms = (LinearMaxwell(), DispersivePoles(), magnet((0, 0, 1)), magnet((0, 0, 1))))
        @test_throws "omega_c" yee(DispersivePoles(); shapes = (slab(at; medium = gdfeco()),))
        @test_throws "NodalDGTD only" yee(DispersivePoles(), magnet((0, 0, 1)))
        @test_throws ArgumentError magnet((1, 0))
        @test_throws ArgumentError magnet((0, 0, NaN))
    end
end
