"""
    heated_slab(κ; initial_center = 0.7e-6) -> workspace, ledger

A 30 nm gold slab in a closed 3 µm box, hit by a 10⁹ V/m pulse that starts at
`initial_center`, with the toy electron heating fed back into the pole damping at κ per
kelvin.
"""
function heated_slab(κ; initial_center = 0.7e-6)
    scene = Scene1D(length = 3e-6) do s
        add!(s, Slab(gold_drude(); from = 1.4013e-6, to = 1.4313e-6))
    end
    heat = ToyElectronHeat(heat_capacity = 2e4, damping_per_kelvin = κ)
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(damping_scale = :hot_damping), heat),
                         monitors = (ledger = EnergyLedger(every = 50),))
    ws = discretize(model, YeeFDTD(dx = 2e-9, courant = 0.9); backend = BACKEND, verbose = false)
    pulse(x) = 1e9 * exp(-((x - initial_center) / 0.08e-6)^2) * cos(2π * x / 0.8e-6)
    set_initial_field!(ws, x -> (0.0, pulse(x), 0.0))
    return ws, solve!(ws; tstop = 60e-15).ledger
end

"""
    heated_spheres_3d() -> workspace, ledger

A closed 3D box with perfectly conducting walls, a graded z axis, two dispersive spheres
(Drude; Drude and Lorentz), the toy heating on both, an initial field over the first
sphere and a dipole that fires later.
"""
function heated_spheres_3d()
    z = [0.0; cumsum([fill(40e-9, 10); fill(25e-9, 8); fill(15e-9, 20); fill(25e-9, 8); fill(40e-9, 9)])]
    scene = Scene(size = (1.2e-6, 1.0e-6, z[end])) do s
        add!(s, Sphere(gold_drude(); center = (0.40e-6, 0.50e-6, 0.70e-6), radius = 0.20e-6))
        add!(s, Sphere(silver_like(); center = (0.85e-6, 0.45e-6, 0.85e-6), radius = 0.18e-6))
    end
    heat = ToyElectronHeat(heat_capacity = 2e4, damping_per_kelvin = 0.02)
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(damping_scale = :hot_damping), heat),
        sources = (PointDipole(position = (0.6e-6, 0.5e-6, 0.3e-6), wavelength = 600e-9, duration = 4e-15,
                               delay = 12e-15, moment = 1e-22),),
        monitors = (ledger = EnergyLedger(every = 25),))
    ws = discretize(model, YeeFDTD(dx = (40e-9, 40e-9, z), courant = 0.95); backend = BACKEND, verbose = false)
    blob(x, y, z) = 1e9 * exp(-((x - 0.4e-6)^2 + (y - 0.5e-6)^2 + (z - 0.6e-6)^2) / (0.15e-6)^2)
    set_initial_field!(ws, (x, y, z) -> (0.3, -0.5, 1.0) .* blob(x, y, z))
    return ws, solve!(ws; tstop = 40e-15).ledger
end

@testset "4. the energy ledger closes with a lagged two-way coupling" begin
    hot, res = heated_slab(0.02)
    @test ledger_drift(res) < 1e-13
    @test res.t[1] == 0                          # the ledger starts before the first step
    @test all(iszero, res.outflow)               # a closed box: nothing leaves

    # The electrons received exactly the energy the poles dissipated.
    dissipated = MP.term_energetics(state_of(hot, MP.DispersivePolesState), hot).dissipated
    electrons = state_of(hot, ToyElectronHeatState)
    @test thermal_energy(electrons, hot) ≈ dissipated rtol = 1e-12
    @test dissipated > 0.01 * MP.internal(hot.units, res.total[1], MP.EnergyPerArea())   # a real share was absorbed
    @test maximum(Array(electrons.ΔT)) > 10                                               # kelvin

    # The feedback changes the fields: compare with the damping held fixed.
    fixed, _ = heated_slab(0.0)
    E_hot, E_fixed = Array(hot.E), Array(fixed.E)
    @test maximum(abs.(E_hot .- E_fixed)) > 1e-3 * maximum(abs, E_fixed)

    # A field set inside the gold: the poles start from it (stop 0.2 lost 0.14 % at step 1).
    _, inside = heated_slab(0.02; initial_center = 1.42e-6)
    @test ledger_drift(inside) < 1e-13
end

@testset "1.1-C the energy ledger closes in 3D on a graded grid" begin
    ws, res = heated_spheres_3d()
    @test ledger_drift(res) < 1e-12
    @test res.terms == ["LinearMaxwell", "PointDipole", "DispersivePoles", "ToyElectronHeat"]
    poles = state_of(ws, MP.DispersivePolesState)
    @test MP.term_energetics(poles, ws).dissipated > 0.05 * res.total[1] / MP.unit_scale(ws.units, MP.Energy())
    @test -res.dissipated[end, 2] > 0                    # the dipole put energy in
    @test thermal_energy(state_of(ws, ToyElectronHeatState), ws) ≈ MP.term_energetics(poles, ws).dissipated rtol = 1e-12
end
