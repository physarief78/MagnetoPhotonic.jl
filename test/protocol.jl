# A term that closes a cycle with ToyElectronHeat without a Lagged link.
struct NeedsHot <: MP.AbstractTerm end
MP.needs(::NeedsHot) = (:hot_damping,)
MP.provides(::NeedsHot) = (:absorbed_power,)

# A source that reads a quantity of the poles in the same step: not allowed.
struct EagerSource <: MP.AbstractTerm end
MP.needs(::EagerSource) = (:absorbed_power,)

@testset "term protocol and couplings" begin
    gold = gold_drude()
    scene = Scene1D(length = 2e-6) do s
        add!(s, Slab(gold; from = 0.9e-6, to = 1.0e-6))
    end
    heat = ToyElectronHeat(heat_capacity = 2e4, damping_per_kelvin = 0.01)

    # Providers run before their readers; a Lagged need does not constrain the order.
    terms = (heat, LinearMaxwell(), DispersivePoles(damping_scale = :hot_damping))
    @test MP.execution_order(terms) == [2, 3, 1]

    # A need without a provider, two providers, and a cycle without a Lagged link are errors.
    @test_throws ArgumentError MP.execution_order((LinearMaxwell(), heat))
    @test_throws ArgumentError MP.execution_order((LinearMaxwell(), DispersivePoles(), DispersivePoles()))
    @test_throws ArgumentError MP.execution_order((LinearMaxwell(), NeedsHot(), heat))

    # Sources and boundaries change the curl: they run right after LinearMaxwell, before
    # the poles, whatever the order in which they are listed; and they cannot wait for a
    # quantity that the poles compute in the same step.
    dipole = PointDipole(position = 1.5e-6, wavelength = 800e-9, duration = 5e-15, moment = 1e-20)
    mixed = MaxwellModel(scene; terms = (DispersivePoles(), LinearMaxwell()), sources = (dipole,),
                         boundaries = (CPML(thickness = 0.2e-6),))
    @test MP.execution_order(mixed) == [2, 3, 4, 1]
    @test_throws ArgumentError MP.execution_order((LinearMaxwell(), DispersivePoles(), EagerSource()), [false, false, true])

    # The model needs exactly one LinearMaxwell, and the schedule follows acts_on.
    @test_throws ArgumentError MaxwellModel(scene; terms = (DispersivePoles(),))
    model = MaxwellModel(scene; terms)
    ws = discretize(model, YeeFDTD(dx = 5e-9); backend = BACKEND, verbose = false)
    @test ws.term_names == ["LinearMaxwell", "DispersivePoles", "ToyElectronHeat"]
    @test length(ws.schedule.H) == 1 && length(ws.schedule.E) == 2 && length(ws.schedule.End) == 1
    @test keys(ws.coupling) == (:absorbed_power, :hot_damping, :pole_currents)

    # Loud errors before allocation.
    @test_throws ArgumentError discretize(model, YeeFDTD(dx = 3e-9); backend = BACKEND, verbose = false)    # 2 µm / 3 nm
    @test_throws ArgumentError discretize(model, YeeFDTD(dx = 5e-9, courant = 1.2); backend = BACKEND, verbose = false)
    near_gold = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()),
                             sources = (PlaneWavePulse(wavelength = 800e-9, duration = 5e-15, position = 0.95e-6),))
    @test_throws ArgumentError discretize(near_gold, YeeFDTD(dx = 5e-9); backend = BACKEND, verbose = false)
    wrong_domain = slab_setup(Scene1D(length = 4e-6))
    wrong_domain = MaxwellModel(wrong_domain.scene; terms = wrong_domain.terms, sources = wrong_domain.sources,
                                monitors = (r = FluxSpectrum(position = 0.8e-6, wavelengths = [800e-9]),))
    @test_throws ArgumentError discretize(wrong_domain, YeeFDTD(dx = 5e-9); backend = BACKEND, verbose = false)
    square = Scene(size = (1e-6, 1e-6))
    walls = MaxwellModel(square; terms = (LinearMaxwell(),),                # a plane wave needs periodic sides
                         sources = (PlaneWavePulse(wavelength = 800e-9, duration = 5e-15, position = 0.5e-6),))
    @test_throws ArgumentError discretize(walls, YeeFDTD(dx = 20e-9); backend = BACKEND, verbose = false)
    @test_throws ArgumentError discretize(MaxwellModel(square; terms = (LinearMaxwell(),),
                                                       boundaries = (CPML(thickness = 0.6e-6),)), YeeFDTD(dx = 20e-9); backend = BACKEND, verbose = false)
    @test_throws ArgumentError discretize(MaxwellModel(square; terms = (LinearMaxwell(),), boundaries = (MurBoundary(),)),
                                          YeeFDTD(dx = 20e-9); backend = BACKEND, verbose = false)
    @test_throws ArgumentError discretize(MaxwellModel(square; terms = (LinearMaxwell(),), boundaries = (CPML(thickness = 0.1e-6),),
                                                       monitors = (l = EnergyLedger(),)), YeeFDTD(dx = 20e-9); backend = BACKEND, verbose = false)
    @test_throws ArgumentError add!(square, Sphere(gold; center = (0, 0, 0), radius = 1e-7))   # 3D shape, 2D scene

    # The preflight summary names every term and coupling.
    io = IOBuffer()
    MP.preflight(io, ws, YeeFDTD(dx = 5e-9))
    summary = String(take!(io))
    @test occursin("DispersivePoles (", summary) && occursin(":hot_damping from ToyElectronHeat", summary)

    # Memory: arrays in tuples count, the summary shows the free memory of the device, and a
    # workspace above 95 % of it warns. The CPU reports no free memory.
    @test MP.array_bytes((; c = (zeros(10), zeros(Float32, 5)))) == 100
    needed = sum(MP.workspace_bytes(ws))
    MP.preflight(io, ws, YeeFDTD(dx = 5e-9), 2^30)
    @test occursin("1.00 GiB was free on the device", String(take!(io)))
    @test_logs (:warn, r"system memory") MP.warn_memory(ws, needed - 1)
    @test_logs (:warn, r"system memory") MP.warn_memory(ws, round(Int, 1.04needed))
    @test_logs MP.warn_memory(ws, round(Int, 1.06needed))
    @test_logs MP.warn_memory(ws, nothing)
    free = MP.free_memory(BACKEND)
    @test ON_CUDA ? free > needed : free === nothing

    # A value that is not finite stops the run with its place and time.
    blown = discretize(MaxwellModel(square; terms = (LinearMaxwell(),), boundaries = (Periodic(:x, :y),)),
                       YeeFDTD(dx = 20e-9); backend = BACKEND, verbose = false)
    set_initial_field!(blown, (x, y) -> (0.0, abs(x - 0.5e-6) < 1e-8 && abs(y - 0.51e-6) < 1e-8 ? NaN : 0.0, 0.0))
    @test_throws "after step" solve!(blown; tstop = 1e-15)
end
