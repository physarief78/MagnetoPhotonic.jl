# A term that closes a cycle with ToyElectronHeat without a Lagged link.
struct NeedsHot <: MP.AbstractTerm end
MP.needs(::NeedsHot) = (:hot_damping,)
MP.provides(::NeedsHot) = (:absorbed_power,)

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

    # The model needs exactly one LinearMaxwell, and the schedule follows acts_on.
    @test_throws ArgumentError MaxwellModel(scene; terms = (DispersivePoles(),))
    model = MaxwellModel(scene; terms)
    ws = discretize(model, YeeFDTD(dx = 5e-9); verbose = false)
    @test ws.term_names == ["LinearMaxwell", "DispersivePoles", "ToyElectronHeat"]
    @test length(ws.schedule.H) == 1 && length(ws.schedule.E) == 2 && length(ws.schedule.End) == 1
    @test keys(ws.coupling) == (:absorbed_power, :hot_damping)

    # Loud errors before allocation.
    @test_throws ArgumentError discretize(model, YeeFDTD(dx = 3e-9); verbose = false)    # 2 µm / 3 nm
    @test_throws ArgumentError discretize(model, YeeFDTD(dx = 5e-9, courant = 1.2); verbose = false)
    near_gold = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()),
                             sources = (PlaneWavePulse(wavelength = 800e-9, duration = 5e-15, position = 0.95e-6),))
    @test_throws ArgumentError discretize(near_gold, YeeFDTD(dx = 5e-9); verbose = false)
    wrong_domain = slab_setup(Scene1D(length = 4e-6))
    wrong_domain = MaxwellModel(wrong_domain.scene; terms = wrong_domain.terms, sources = wrong_domain.sources,
                                monitors = (r = FluxSpectrum(position = 0.8e-6, wavelengths = [800e-9]),))
    @test_throws ArgumentError discretize(wrong_domain, YeeFDTD(dx = 5e-9); verbose = false)

    # The preflight summary names every term and coupling.
    io = IOBuffer()
    MP.preflight(io, ws, YeeFDTD(dx = 5e-9))
    summary = String(take!(io))
    @test occursin("DispersivePoles (", summary) && occursin(":hot_damping from ToyElectronHeat", summary)
end
