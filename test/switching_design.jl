# Stop 6.2: the derivatives of a run in which light changes a magnet, by the numbers of the light and of the magnet.

"A small cell with a turning magnet, glass and gold, for a Yee grid, and one whose interfaces lie on the lines of a mesh."
function small_cell(D, ::YeeFDTD)
    corner(x...) = x[1:D]
    return Scene(size = corner(90e-9, 80e-9, 70e-9)) do s
        add!(s, Box(glass(); from = corner(0.0, 0.0, 0.0), to = corner(90e-9, 33e-9, 70e-9)))
        add!(s, Sphere(turning(); center = corner(43e-9, 41e-9, 35e-9), radius = 24e-9))
        add!(s, Box(gold_drude(); from = corner(60e-9, 50e-9, 0.0), to = corner(90e-9, 80e-9, 40e-9)))
    end
end
function small_cell(D, ::NodalDGTD)
    corner(x...) = 0.2e-6 .* x[1:D]
    return Scene(size = corner(1, 1, 1)) do s
        add!(s, Box(glass(); from = corner(0, 0, 0), to = corner(1, 1/4, 1)))
        add!(s, Box(turning(); from = corner(1/4, 1/4, 0), to = corner(3/4, 1/2, 1/2)))
        add!(s, Box(gold_drude(); from = corner(1/2, 3/4, 0), to = corner(1, 1, 1/2)))
    end
end
small_mesh(D; kw...) = NodalDGTD(; mesh = uniform_mesh(ntuple(_ -> 0.2e-6, D), ntuple(_ -> 4, D)), kw...)
round_cell() = Scene(s -> add!(s, Sphere(turning(); center = (0.25e-6, 0.25e-6), radius = 0.1e-6)); size = (0.5e-6, 0.5e-6))
round_mesh() = NodalDGTD(mesh = disk_mesh(center = (0.25e-6, 0.25e-6), radius = 0.2e-6, rings = 4), degree = 3)

"A scene whose magnet has cells of different directions, filled with reproducible light, and the light that goes back."
function light_there_and_back(scene, settings, boundaries; reverse = true, backend = BACKEND)
    magnet = FourTemperatureLLB(turning(); cell = 20e-9, every = 8, smooth = true, easy_axis = :z)
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(), magnet), boundaries, monitors = (; final = MagnetSnapshot()))
    options = (; backend, precision = Float64Precision(), units = OpticalUnits(), verbose = false)
    ws = scatter_light!(discretize(model, settings; options...), 5)
    s, gyrotropy = MP.magnet_of(ws.states), only(x for x in ws.states if x isa Union{MP.VoigtGyrotropyYeeState,MP.VoigtGyrotropyDGState})
    cells = map(enumerate(Array(s.cells))) do (c, x)
        m = ntuple(a -> 0.9 * cos(c + 2a), 3)
        MP.MagnetCell((500.0, 500.0, 500.0, 500.0, m..., (-0.8 .* m)..., 0.0, 0.0), x.sense)
    end
    copyto!(s.cells, cells)
    MP.optical_columns!(backend)(gyrotropy.provider.m, s.cells, s.weights, s.term.easy_axis, 1.0; ndrange = length(cells))
    MP.set_values!(gyrotropy)
    back = MP.light_back(model, ws, 8, settings, options; reverse)
    none(size...) = MP.device_zeros(backend, Float64, size...)
    MP.set_window!(back, s, s.cells, none(length(cells)), none(3, length(cells)), 8; reverse)
    scatter_light!(back.ws, 40)
    return ws, back, MP.LightRecord(ws, turning(), 4)
end

@testset "6.2-I. light takes its steps back through the reversed magnet" begin
    # ⟨μ, A y⟩ = ⟨B μ, y⟩ for three steps A of the run and the steps B of the light that goes back.
    function products(scene, settings, boundaries; kw...)
        ws, back, record = light_there_and_back(scene, settings, boundaries; kw...)
        y, μ = deepcopy(ws), deepcopy(back.ws)
        MP.record!(record, ws, 1)
        for n in 1:3
            MP.step_unwatched!(ws)
            MP.record!(record, ws, n + 1)
        end
        MP.take_light_back!(back, record, 0, 0, 3, (ws, phase, info) -> nothing)
        (there, size_), (back_, _) = light_product(μ, ws), light_product(back.ws, y)
        return abs(there - back_) / size_
    end
    grid(; subpixel = VolumeAverage()) = YeeFDTD(; dx = 10e-9, courant = 0.9, subpixel)
    tilted, tilted3 = (BlochPeriodic(x = 9e6, y = -2e7),), (BlochPeriodic(x = 9e6), Periodic(:z))
    square(D, settings, boundaries) = (small_cell(D, settings), settings, boundaries)
    for (scene, settings, boundaries) in (square(1, grid(), ()), square(2, grid(), (Periodic(:x, :y),)), square(2, grid(), tilted), square(3, grid(subpixel = AnisotropicSubpixel()), ()),
                                          square(3, grid(), tilted3), square(2, small_mesh(2; degree = 3), ()), square(2, small_mesh(2; degree = 4), (Periodic(:x, :y),)),
                                          square(2, small_mesh(2; degree = 2), tilted), (round_cell(), round_mesh(), ()), square(3, small_mesh(3; degree = 2), ()),
                                          square(3, small_mesh(3; degree = 2), tilted3))
        @test products(scene, settings, boundaries) < 1e-14
        @test products(scene, settings, boundaries; reverse = false) > 1e-7
    end
end

@testset "6.2-J. derivatives of a run that changes a magnet" begin
    # Against centred differences of the runs, for each kind of source, and with the magnetization kept as it is, which is wrong by the part `reversal` at least.
    for (kind, kw, reversal) in ((:film, (; behind = gold_cp()), 0.04), (:circular, (;), 0.1), (:circular, (; noise = true, after = 0.1e-12), 0.1), (:oblique, (;), 0.1), (:particle, (;), 0.03),
                                 (:dipole, (;), 0.01), (:guide, (;), 0.0))
        run = switching_run(kind; kw...)
        check = switching_check(run)
        size_ = maximum(abs, check.differences)
        @test check.value == check.plain
        @test all(abs.(check.gradient .- check.differences) .< 1e-6 * size_)
        wrong = switching_check(run; differences = false, reverse = false)
        @test maximum(abs, wrong.gradient .- check.gradient) ≥ reversal * size_
        # The record of the run in short stretches, with copies of its state in between, gives the same numbers.
        kind in (:film, :oblique) && @test switching_check(run; differences = false, stretch = 200).gradient == check.gradient
    end

    # On meshes by all parameters at once. The derivatives there are those for exact steps in time.
    for (kind, kw, reversal) in ((:film, (; every = 5), 0.04), (:circular, (;), 0.1), (:oblique, (; noise = true, after = 0.1e-12), 0.1), (:particle, (; every = 1), 0.03),
                                 (:dipole, (; every = 16), 0.01), (:guide, (; degree = 3), 0.1))
        run = switching_mesh_run(kind; kw...)
        check = switching_check(run; together = true, step = 5e-7)
        size_ = abs(only(check.differences))
        @test check.value == check.plain
        @test abs(only(check.gradient) - only(check.differences)) < 5e-6 * size_
        wrong = switching_check(run; differences = false, together = true, reverse = false)
        @test abs(only(wrong.gradient) - only(check.gradient)) ≥ reversal * size_
        kind in (:film, :circular) && @test switching_check(run; differences = false, together = true, stretch = 100).gradient == check.gradient
    end
end

@testset "6.2-K. what the gradient of a switching run holds" begin
    @test 0 < MP.free_host_memory() ≤ Sys.total_memory()
    options = (; backend = BACKEND, verbose = false)
    run = switching_run(:film)
    (; model, θ, settings, tstop, objective) = run
    gradient(f, model, θ; kw...) = design_gradient(f, model, θ, settings; tstop, options..., kw...)

    # The remainder f(θ + h d) − f(θ) − h ∇f · d falls as h² over three decades.
    back = gradient(objective, model, θ)
    d = NamedTuple{keys(θ)}(map(*, values(θ), (-0.47, -0.08, 0.57, -0.69)))
    remainder(h) = objective(solve!(discretize(model(map((x, y) -> x + h * y, θ, d)), settings; options...); tstop)) - back.value - h * sum(map(*, back.gradient, d))
    parts = [remainder(h) / h^2 for h in (1e-2, 1e-3, 1e-4, 1e-5)]
    @test all(x -> 0.7 < x / parts[end] < 1.3, parts) && abs(parts[end]) > 0.1

    # Other forms of θ, and an objective of two runs.
    @test back.unsettled == 0 && back.results[1].final.Te == solve!(discretize(model(θ), settings; options...); tstop).final.Te
    numbers = gradient(objective, x -> model(NamedTuple{keys(θ)}(x)), collect(θ))
    @test numbers.gradient == collect(back.gradient)
    late(θ) = merge(θ, (; delay = θ.delay + 1e-15))
    both = gradient((r, s) -> objective(r) - 2 * objective(s), θ -> (model(θ), model(late(θ))), θ)
    one = gradient(objective, model, late(θ))
    @test all(isapprox.(values(both.gradient), values(back.gradient) .- 2 .* values(one.gradient); rtol = 1e-6))
    # A parameter at zero, with given steps, and one that changes nothing.
    shifted = gradient(objective, x -> model(merge(θ, (; delay = θ.delay + x.later))), (later = 0.0, unused = 1.0); steps = (later = 1e-21, unused = 1.0))
    @test shifted.gradient.later ≈ back.gradient.delay rtol = 1e-6
    @test shifted.gradient.unused == 0

    # Every constant of the magnet but its Curie temperature can be a parameter. At whole kelvins the slope of the table of the equilibrium jumps, by 6e-4 at 300 K.
    names = filter(f -> !(f in (:curie_temperature, :switching)), fieldnames(Ferrimagnet))
    constants = merge(NamedTuple{names}(map(f -> getfield(Ferrimagnet(), f), names)), (; ambient_temperature = 300.5))
    with(g) = (m = model(θ); MaxwellModel(m.scene; m.sources, m.boundaries, m.monitors, terms = (m.terms[1:3]..., FourTemperatureLLB(turning(); magnet = Ferrimagnet(; g...), cell = 20e-9, smooth = true, easy_axis = :x))))
    all_ = MP.parameters(gradient(objective, with, constants).gradient) .* MP.parameters(constants)
    differences = map(eachindex(all_)) do i
        at(s) = objective(solve!(discretize(with(MP.with_parameters(constants, [x * (1 + s * (i == j)) for (j, x) in enumerate(MP.parameters(constants))])), settings; options...); tstop))
        (at(2e-6) - at(-2e-6)) / 4e-6
    end
    @test length(all_) == 26 && all(abs.(all_ .- differences) .< 1e-7 * maximum(abs, all_))

    # A pulse at the threshold, after which m of FeCo stays near zero for picoseconds. The derivatives are large there, and bend within changes of 10⁻⁶.
    film = switching_run(:film; after = 2e-12)
    pulse(a) = (; film.settings, film.tstop, θ = (amplitude = a, coupling = 6e17, damping = 0.05), model = θ -> film.model(merge(film.θ, θ)), objective = r -> r.final.m_TM[1, 1])
    left(a) = (r = pulse(a); r.objective(solve!(discretize(r.model(r.θ), r.settings; options...); r.tstop)))
    weak, strong = 1e9, 2e9
    for _ in 1:27
        middle = (weak + strong) / 2
        left(middle) > 0 ? (weak = middle) : (strong = middle)
    end
    undecided = switching_check(pulse(weak); step = 5e-9)
    @test abs(undecided.gradient[1]) > 1e3 && all(isapprox.(undecided.gradient, undecided.differences; rtol = 1e-5))

    # Fields in Float32 give the same derivatives to about 10⁻⁵.
    single = switching_check(run; precision = MixedPrecision(), differences = false).gradient
    @test all(abs.(single .- collect(back.gradient) .* collect(θ)) .< 1e-4 * maximum(abs, single))
    mesh = switching_mesh_run(:film)
    double = design_gradient(mesh.objective, mesh.model, mesh.θ, mesh.settings; mesh.tstop, options...)
    @test double.unsettled == 0 && propertynames(double.gradient) == propertynames(mesh.θ)
    single = switching_check(mesh; precision = MixedPrecision(), differences = false).gradient
    @test all(abs.(single .- values(double.gradient) .* values(mesh.θ)) .< 1e-5 * maximum(abs, single))
end

@testset "6.2-L. what the gradient of a switching run cannot take" begin
    (; model, θ, settings, tstop, objective) = switching_run(:film)
    refuses(message, model; f = objective, θ = θ, settings = settings, kw...) = @test_throws message design_gradient(f, model, θ, settings; tstop, backend = BACKEND, kw...)
    changed(; scene = model(θ).scene, terms = model(θ).terms, sources = model(θ).sources, boundaries = model(θ).boundaries, monitors = model(θ).monitors) =
        MaxwellModel(scene; terms, sources, boundaries, monitors)
    with_magnet(; medium = turning(), kw...) = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(), FourTemperatureLLB(medium; easy_axis = :x, cell = 20e-9, every = 8, kw...))
    refuses("smooth = true", θ -> changed(terms = with_magnet()))
    refuses("Curie temperature", x -> changed(terms = with_magnet(smooth = true, magnet = Ferrimagnet(curie_temperature = x))); θ = 540.0)
    refuses("changes the scene", x -> changed(scene = Scene(s -> add!(s, Box(turning(); from = (0.3e-6,), to = (x,))); size = (0.5e-6,))); θ = 0.32e-6)
    pulse(; kw...) = (PlaneWavePulse(; wavelength = 800e-9, duration = 3e-15, amplitude = 1e10, position = 0.15e-6, kw...),)
    refuses("rounds to whole cells", x -> changed(sources = pulse(position = x)); θ = 0.15e-6)
    refuses("is zero", x -> changed(sources = pulse(delay = x)); θ = 0.0)
    refuses("the form of the parameters", model; steps = 1e-6)
    refuses("the form of the parameters", model; steps = (strength = 1e-3, duration = 1e-21, delay = 1e-21, wavelength = 1e-12))
    for invalid in (Inf, NaN, 0.0, 1e-30)
        refuses("distinct finite", _ -> model(θ); θ = 1.0, steps = invalid)
    end
    refuses("number of models", x -> x > 1 ? (model(θ),) : (model(θ), model(θ)); θ = 1.0)
    refuses("changes a FourTemperatureLLB", x -> changed(terms = with_magnet(smooth = true, initial = z -> x > 1 ? :up : :down)); θ = 1.0)
    @test MP.matching_parameters((a = [1., 2.], b = 3.), (b = 0.1, a = [0.2, 0.3]), "steps") == [0.2, 0.3, 0.1]
    refuses("needs a parameter", x -> model(θ); θ = ())
    refuses("MagnetTrace or a MagnetSnapshot in the model", θ -> changed(monitors = (; light = FluxSpectrum(position = 0.4e-6, wavelengths = [800e-9]))))
    light = (; final = MagnetSnapshot(), light = FluxSpectrum(position = 0.4e-6, wavelengths = [800e-9]))
    refuses("cannot differentiate by. It can use a MagnetTrace or a MagnetSnapshot", x -> changed(monitors = light, sources = pulse(amplitude = x)); f = r -> sum(r.light.flux), θ = 1e10)
    still_yee = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = (0, 0, 1)))
    refuses("need a magnet that it changes", θ -> changed(terms = still_yee, monitors = (; light = FluxSpectrum(position = 0.4e-6, wavelengths = [800e-9]))))
    refuses("a tstop later than 0", model; tstop = 0.0)

    mesh = switching_mesh_run(:film)
    on_mesh(message; settings = (;), model = mesh.model, θ = mesh.θ, kw...) =
        @test_throws message design_gradient(objective, model, θ, NodalDGTD(; mesh.settings.mesh, degree = 2, settings...); mesh.tstop, backend = BACKEND, kw...)
    on_mesh("does not take ADER_LTS"; settings = (; stepper = ADER_LTS()))
    on_mesh("does not take a RefinementPolicy"; settings = (; refinement = RefinementPolicy(amplitude = 1e10)))
    on_mesh("does not take a SheetFilmGSTC"; settings = (; film = SheetFilmGSTC()))
    on_mesh("changes the scene"; model = x -> (m = mesh.model(mesh.θ); MaxwellModel(Scene(s -> add!(s, Box(turning(); from = (0.3e-6, 0.0), to = (x, 20e-9))); m.scene.size); m.terms, m.sources, m.boundaries, m.monitors)),
            θ = 0.32e-6)
    still = MaxwellModel(mesh.model(mesh.θ).scene; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = (0, 0, 1))),
                         boundaries = mesh.model(mesh.θ).boundaries, monitors = (; light = FluxSpectrum(position = 0.4e-6, wavelengths = [800e-9])))
    on_mesh("`steps`"; model = θ -> still, θ = 1.0, steps = 1e-6)
    on_mesh("needs a parameter"; θ = (), model = θ -> mesh.model(mesh.θ))
end

@testset "6.2-M. a snapshot of the magnet" begin
    (; model, θ, settings, tstop) = switching_run(:film; after = 0.2e-12)
    ws = discretize(model(θ), settings; backend = BACKEND, verbose = false)
    (; final) = solve!(ws; tstop)
    state = magnetic_state(ws)
    @test final.Te != fields(state).Te
    evolve!(state, 0.2e-12; step = 1e-15, smooth = true)
    @test all(isapprox(final[name], fields(state)[name]; rtol = 1e-10) for name in keys(final))
    @test_throws "FourTemperatureLLB" discretize(MaxwellModel(Scene(size = (1e-6,)); terms = (LinearMaxwell(),), monitors = (; final = MagnetSnapshot())), settings; verbose = false)
end

@testset "6.2-N. a run goes back to a copy of its state" begin
    single = (; precision = MixedPrecision())
    for ws in (first(noisy_magnet(2, :yee)), first(noisy_magnet(2, :sheet)), first(noisy_magnet(3, :volume; single...)), first(lit_ferromagnet(2, :yee)), first(lit_ferromagnet(3, :dg)))
        foreach(_ -> step!(ws), 1:51)
        state = MP.RunState(ws)
        start = MP.checkpoint(state)
        # An odd number of steps: on a graphics card the fields of a 3D mesh change places with their copy in each of the five stages of a step.
        foreach(_ -> step!(ws), 1:31)
        there = MP.checkpoint(state, start)
        MP.restore!(state, start)
        foreach(_ -> step!(ws), 1:31)
        again = MP.checkpoint(state, there)
        @test all(splat(===), zip(again.arrays, there.arrays)) && isequal(again.numbers, there.numbers)
        @test count(splat(!==), zip(start.arrays, there.arrays)) ≥ 5
    end
    # The record of a run takes a large part of a graphics card. A gradient gives it back at its end.
    (; model, θ, settings, tstop) = switching_run(:film)
    run = MP.SwitchingRun(model(θ), settings, tstop, (; backend = BACKEND, precision = Float64Precision(), units = OpticalUnits(), verbose = false), 200)
    @test all(isfinite, Array(run.record.currents))
    MP.give_back!(run)
    ON_CUDA && @test_throws "freed" Array(run.record.currents)
end

@testset "6.2-O. smooth steps of the magnet" begin
    # Cells whose electrons start at slightly different temperatures, all of which switch.
    function fate(Te; smooth)
        state = MagneticState(; cells = length(Te))
        (; Tl, Ts, m) = state.cells[1]
        copyto!(state.cells, [MP.MagnetCell(T, Tl, Ts, ((m[1][1], 0.02, 0.01), (m[2][1], -0.02, 0.0)), 0.0, 0.0, 0.0) for T in Te])
        evolve!(state, 0.5e-12; step = 1e-15, smooth, backend = BACKEND)
        return fields(state).m_TM[1, :]
    end
    smooth, sudden = (fate(range(1500.0, 1510.0, 1001); smooth) for smooth in (true, false))
    bend(y) = maximum(abs, y[3:end] .- 2 .* y[2:end-1] .+ y[1:end-2])
    @test bend(smooth) < 1e-7 && bend(sudden) > 1e-4
    @test all(<(-0.1), smooth) && maximum(abs, smooth .- sudden) < 1e-3

    # Where the drive of the switching rule and the damping hold each other, the magnetization of FeCo comes to rest near zero for some steps. Its direction must not decide
    # anything then, or the derivatives grow without bounds: once by 1e42, in seven of 14,400 cells of a film.
    rests = ((Ferrimagnet(electron_lattice = 6e17, damping = (0.05, 0.05)), 321.1, (774.2, 466.6), ((0.6246, -2.46e-5, -1.24e-4), (-0.8306, 1.41e-5, 1.49e-4)), 0.0, range(917.0, 918.0, 101)),
             (Ferrimagnet(), 400.0, (306.0, 353.0), ((0.021, 1e-4, -1e-4), (-0.814, 1e-4, 2e-4)), -1.0, [516.46, 518.62, 522.84, 526.9]))
    for (g, Tl, Ts, m, sense, temperatures) in rests
        state, δ, n, term = MagneticState(g; cells = 3 * length(temperatures)), 1e-5, length(temperatures), (; noise = false, smooth = true)
        copyto!(state.cells, [MP.MagnetCell(Te, Tl, Ts, m, sense, 0.0, 0.0) for Te in [temperatures; temperatures .- δ; temperatures .+ δ]])
        of_FeCo = fill(ntuple(i -> Float64(i == 5), 12), 3n)
        before(portion...) = MP.slopes_before(of_FeCo, state, term, 0.7e-12, 1e-15, BACKEND, portion...)[1:n]
        slopes = before()
        late = [c.m[1][1] for c in MP.magnet_after(state, state.cells, g, term, 0.7e-12, 1e-15, BACKEND)]
        @test maximum(l -> maximum(abs, l), slopes) < 10
        # A processor takes all derivatives of a cell at once, a graphics card one at a time.
        @test all(splat((a, b) -> all(isapprox.(a, b; atol = 1e-11))), zip(slopes, before(Val(1))))
        @test all(isapprox.(first.(slopes), (late[2n+1:3n] .- late[n+1:2n]) ./ 2δ; rtol = 1e-4))
    end
    # A magnetization exactly along the axis has derivatives too.
    along = [MP.Dual{Nothing}(x, ntuple(j -> Float64(i == j), 3)) for (i, x) in enumerate((0.5, 0.0, 0.0))]
    @test all(x -> all(isfinite, Tuple(MP.partials(x))), MP.turn_about(Tuple(along), (100.0, 20.0, 0.0), 0.05, 1e-15))
    @test all(x -> all(isfinite, Tuple(MP.partials(x))), MP.turn_about(Tuple(along), (-100.0, 0.0, 0.0), 0.05, 1e-15))
end
