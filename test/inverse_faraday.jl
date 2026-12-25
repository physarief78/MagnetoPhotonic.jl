# Stop 4.2: the field of circular light on a magnet (`InverseFaradayTorque`), in both solvers and on both kinds of magnets.

const β_IFE = 1e-13                                               # T m²/W

"A medium that light passes as if it were vacuum. Its weak pole gives a `FourTemperatureLLB` something to absorb."
magnetic_air() = Medium("magnetic air"; eps_inf = 1.0, poles = (Drude(omega_p = 1e8, gamma = 1e13),))

"""
    turning_light(D, settings, magnet; …) -> (got, exact)

The optical field (T) in the cells of a magnet in a cavity of the width a = 0.8 µm whose two lowest modes hold light that turns,

    E = A sin(πx/a) (0, cos ωt, sin ωt),  or in 2D  E = A (sin(πy/a) cos ωt, sin(πx/a) sin ωt, 0),

next to its exact value β c₀ε₀ A² sin²(πx/a) along x, or β c₀ε₀ A² sin(πx/a) sin(πy/a) along z, as the mean over each cell. The magnet is a layer of the
given `thickness`, in 2D a rectangle, of the kind `:llb` (`FourTemperatureLLB`) or `:llg` (`DynamicLLG`).
"""
function turning_light(D, settings, magnet; thickness = 160e-9, precision = Float64Precision(), steps = 48)
    A, width, plane, medium = 1e9, 40e-9, D == 2, magnetic_air()
    a = settings isa NodalDGTD && settings.film !== nothing ? 0.8e-6 + thickness : 0.8e-6         # a film adds its thickness to the mesh
    size = plane ? (a, a) : (a, 80e-9, 80e-9)[1:D]
    from = plane ? (0.2e-6, 0.4e-6) : (0.32e-6, 0.0, 0.0)[1:D]
    to = plane ? (0.36e-6, 0.48e-6) : (0.32e-6 + thickness, 80e-9, 80e-9)[1:D]
    term = magnet === :llb ? FourTemperatureLLB(medium; easy_axis = :x, cell = width) : DynamicLLG(medium; saturation = 1.0, damping = 0.0, cell = width)
    model = MaxwellModel(Scene(s -> add!(s, Box(medium; from, to)); size);
        terms = (LinearMaxwell(), DispersivePoles(), term, InverseFaradayTorque(medium; strength = β_IFE, wavelength = 2a)),
        boundaries = D == 3 ? (Periodic(:y, :z),) : ())
    ws = discretize(model, settings; precision, backend = BACKEND, verbose = false)
    s(x) = sin(π * x / a)
    c(x) = cos(π * x / a)
    ω, t = π * c0 / a, ws isa MP.YeeWorkspace ? -MP.si(ws.units, MP.time_step(ws), MP.Time()) / 2 : 0.0      # H of a Yee grid starts half a step early
    if plane
        set_initial_field!(ws, (x, y) -> (A * s(y), 0.0, 0.0); H = (x, y) -> (0.0, 0.0, A / MP.Z₀ * (c(x) * cos(ω * t) + c(y) * sin(ω * t))))
    else
        set_initial_field!(ws, (x...) -> (0.0, A * s(x[1]), 0.0); H = (x...) -> (0.0, -A / MP.Z₀ * c(x[1]) * cos(ω * t), -A / MP.Z₀ * c(x[1]) * sin(ω * t)))
    end
    foreach(_ -> step!(ws), 1:steps)
    f, B = fields(magnetic_state(ws)), Array(state_of(ws, MP.InverseFaradayState).field)
    d, I = min(thickness, width), β_IFE * MP.c₀ * MP.ε₀ * A^2
    mean_sine(x) = a / (π * width) * (c(x - width / 2) - c(x + width / 2))
    mean_square(x) = 1 / 2 - a / (4π * d) * (sin(2π * (x + d / 2) / a) - sin(2π * (x - d / 2) / a))
    x = thickness < width ? fill(0.32e-6 + thickness / 2, length(f.x)) : f.x
    exact = [plane ? (0.0, 0.0, I * mean_sine(x[i]) * mean_sine(f.y[i])) : (I * mean_square(x[i]), 0.0, 0.0) for i in eachindex(x)]
    return B, [e[i] for i in 1:3, e in exact]
end

"The largest error of that field, relative to its largest value."
turning_error(args...; kwargs...) = ((B, exact) = turning_light(args...; kwargs...); maximum(abs, B .- exact) / maximum(abs, exact))

"The directions of a transparent magnet after a pulse along x with the polarization p, which it does not reflect."
function pushed_magnet(D, settings, p)
    size, medium = (2.4e-6, 80e-9, 80e-9)[1:D], Medium("transparent magnet"; eps_inf = 1.0)
    scene = Scene(s -> add!(s, Slab(medium; from = 1.2e-6, to = 1.28e-6)); size)
    model = MaxwellModel(scene; terms = (LinearMaxwell(), InverseFaradayTorque(medium; strength = β_IFE, wavelength = 800e-9),
                                         DynamicLLG(medium; saturation = 1.0, damping = 0.0, cell = 20e-9)),
        sources = (HuygensSurfaceSource(PlaneWave(; wavelength = 800e-9, duration = 8e-15, direction = :x, polarization = p, amplitude = 1e9); position = 0.6e-6),),
        boundaries = (CPML(thickness = 0.4e-6, axes = (:x,)), (D == 1 ? () : (Periodic(:y, :z),))...))
    ws = discretize(model, settings; backend = BACKEND, verbose = false)
    solve!(ws; tstop = 90e-15)
    return fields(magnetic_state(ws)).m
end

"A film of GdFeCo after a circular pulse of the helicity `sign_`, from the equilibrium `initial`: ∫ B dt of the optical field (T s), and the values of the film."
function lit_film(D, solver, sign_, initial)
    d, L, a = 8e-9, 0.8e-6, 0.1e-6
    size = (L + d, a, a)[1:D]
    settings = solver === :yee ? YeeFDTD(dx = 2e-9, courant = 0.9) :
                                 NodalDGTD(; mesh = cut_mesh(uniform_mesh((L, a, a), (16, 2, 2)), 1, L / 2, d), degree = 3, film = SheetFilmGSTC())
    wave = PlaneWave(; wavelength = 800e-9, duration = 5e-15, direction = :x, polarization = (0, 1, sign_ * im), amplitude = 2e9)
    model = MaxwellModel(Scene(s -> add!(s, Slab(gdfeco(); from = L / 2, to = L / 2 + d)); size);
        terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(), FourTemperatureLLB(gdfeco(); easy_axis = :x, cell = 8e-9, initial),
                 InverseFaradayTorque(gdfeco(); strength = 1e-15, wavelength = 800e-9)),
        sources = (HuygensSurfaceSource(wave; position = 0.25L),),
        boundaries = (CPML(thickness = 0.2L, axes = (:x,)), (D == 1 ? () : (Periodic(:y, :z),))...))
    ws = discretize(model, settings; backend = BACKEND, verbose = false)
    dt, every = MP.si(ws.units, MP.time_step(ws), MP.Time()), 8
    total = 0.0
    while ws.n * dt < 50e-15
        foreach(_ -> step!(ws), 1:every)
        B = Array(state_of(ws, MP.InverseFaradayState).field)
        total += sum(B[1, :]) / Base.size(B, 2) * every * dt
    end
    return total, fields(magnetic_state(ws))
end

@testset "4.2 the inverse Faraday effect" begin
    a, d = 0.8e-6, 8e-9
    square, bar = rectangle_mesh(size = (a, a), n = (20, 10)), box_mesh_3d(size = (a, 80e-9, 80e-9), n = (10, 1, 1))

    @testset "4.2-J the field of light that turns, against its exact value" begin
        # Second order in the cells of a Yee grid, and to the order of the elements on a mesh.
        for D in (1, 2)
            coarse, fine = turning_error(D, YeeFDTD(dx = 20e-9, courant = 0.9), :llg), turning_error(D, YeeFDTD(dx = 10e-9, courant = 0.9), :llg)
            @test fine < 1e-3 && 3.7 < coarse / fine < 4.3
        end
        @test turning_error(3, YeeFDTD(dx = 10e-9, courant = 0.9), :llb) < 1e-3
        @test turning_error(1, YeeFDTD(dx = 10e-9, courant = 0.9), :llb; thickness = 2e-9) < 5e-3          # a film inside one cell of the grid
        for magnet in (:llg, :llb)
            @test turning_error(3, NodalDGTD(mesh = bar, degree = 4), magnet) < 1e-5
        end
        @test turning_error(1, YeeFDTD(dx = 10e-9, courant = 0.9), :llg; precision = MixedPrecision()) < 1e-3
        @test turning_error(2, NodalDGTD(mesh = square, degree = 4), :llb) < 1e-5
        thin(film) = NodalDGTD(; mesh = cut_mesh(bar, 1, 0.32e-6, d), degree = 4, film)
        @test turning_error(3, thin(VolumetricFilm()), :llb; thickness = d) < 1e-5
        @test turning_error(3, thin(SheetFilmGSTC()), :llb; thickness = d) < 1e-3
    end

    # The angle of m after a pulse is β γ ∫ I dt, for one helicity to one side and for the other to the other side.
    @testset "4.2-K the angle that a pulse turns" begin
        turn = MP.γ_e * β_IFE * MP.c₀ * MP.ε₀ * 1e18 / 2 * 8e-15 / (2sqrt(log(2))) * sqrt(π)
        for (D, settings, bound) in ((1, YeeFDTD(dx = 10e-9), 1e-4), (3, NodalDGTD(mesh = box_mesh_3d(size = (2.4e-6, 80e-9, 80e-9), n = (30, 1, 1)), degree = 3), 3e-4))
            left, right, linear = (pushed_magnet(D, settings, p) for p in ((0, 1, im), (0, 1, -im), (0, 1, 0)))
            @test all(x -> isapprox(x, turn; rtol = bound), atan.(-left[2, :], left[3, :]))
            @test maximum(abs, left[2, :] .+ right[2, :]) < 1e-5 * turn
            @test maximum(abs, linear[1:2, :]) < 1e-5 * turn
        end
    end

    @testset "4.2-L a ferrimagnet in the field of the light" begin
        # A field across the magnetization turns both sublattices alike, also at rest, where |m| does not grow.
        g = Ferrimagnet()
        table = MP.equilibrium_table(g)
        rest = MP.MagnetCell(300.0, 300.0, (300.0, 300.0), ntuple(i -> (MP.equilibrium(table, i, 300.0), 0.0, 0.0), 2), 0.0, 0.0, 0.0)
        turned(B) = MP.advance(g, table, rest, s -> 0.0, B, 1000, 1e-16, nothing)
        up, down = turned((0.0, 0.0, 10.0)), turned((0.0, 0.0, -10.0))
        for i in 1:2
            @test atan(up.m[i][2], up.m[i][1]) - (i - 1) * π * sign(up.m[i][2]) ≈ MP.γ_e * 1e-12 rtol = 1e-2
            @test up.m[i][2] ≈ -down.m[i][2] rtol = 1e-9
        end
        # A film of GdFeCo: the mirror image of a run has the other helicity and the other magnetization. Both solvers find the same field.
        runs = map(((1, :yee), (3, :sheet))) do (D, solver)
            (total, f), (other, g) = lit_film(D, solver, 1, :up), lit_film(D, solver, -1, :down)
            @test total > 0
            @test total ≈ -other rtol = 1e-9
            @test maximum(abs, f.m_TM[1, :] .+ g.m_TM[1, :]) < 1e-9
            @test f.Te ≈ g.Te rtol = 1e-5
            total
        end
        @test runs[1] ≈ runs[2] rtol = 1e-3
    end

    @testset "4.2-M what does not fit together says so" begin
        air, ife = magnetic_air(), InverseFaradayTorque(magnetic_air(); strength = β_IFE, wavelength = 800e-9)
        scene = Scene1D(s -> add!(s, Slab(air; from = 0.2e-6, to = 0.3e-6)); length = 0.8e-6)
        llg(; medium = air) = DynamicLLG(medium; saturation = 1.0, damping = 0.0, cell = 20e-9)
        build(terms...; boundaries = ()) = discretize(MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), terms...), boundaries), YeeFDTD(dx = 10e-9);
                                                      backend = BACKEND, verbose = false)
        @test_throws "needs a FourTemperatureLLB or a DynamicLLG" build(ife)
        @test_throws "the magnet of the model is" build(InverseFaradayTorque(gdfeco(); strength = β_IFE, wavelength = 800e-9), llg())
        @test_throws "must be positive" InverseFaradayTorque(air; strength = β_IFE, wavelength = 0)
        @test_throws "must be finite" InverseFaradayTorque(air; strength = NaN, wavelength = 800e-9)
        # The field comes before the magnet in every order of the terms, and the summary names both.
        for terms in ((ife, llg()), (llg(), ife))
            ws = build(terms...)
            @test ws.term_names[end-1:end] == ["InverseFaradayTorque", "DynamicLLG"]
            text = sprint(io -> MP.preflight(io, ws, YeeFDTD(dx = 10e-9)))
            @test occursin("InverseFaradayTorque (5 cells)", text) && occursin("DynamicLLG (5 cells of 20 nm × 20 nm × 20 nm)", text)
        end
    end
end
