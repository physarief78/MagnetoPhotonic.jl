"""
    heated_slab(κ) -> workspace, results

A 30 nm gold slab in a closed 3 µm box, hit by a 10⁹ V/m pulse, with the toy electron
heating fed back into the pole damping at κ per kelvin.
"""
function heated_slab(κ)
    scene = Scene1D(length = 3e-6) do s
        add!(s, Slab(gold_drude(); from = 1.4013e-6, to = 1.4313e-6))
    end
    heat = ToyElectronHeat(heat_capacity = 2e4, damping_per_kelvin = κ)
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(damping_scale = :hot_damping), heat),
                         monitors = (ledger = EnergyLedger(every = 50),))
    ws = discretize(model, YeeFDTD(dx = 2e-9, courant = 0.9); verbose = false)
    set_initial_field!(ws, x -> 1e9 * exp(-((x - 0.7e-6) / 0.08e-6)^2) * cos(2π * x / 0.8e-6))
    return ws, solve!(ws; tstop = 60e-15)
end

@testset "4. the energy ledger closes with a lagged two-way coupling" begin
    hot, res = heated_slab(0.02)
    total = res.ledger.total
    @test maximum(abs.(total .- total[1])) / total[1] < 1e-13

    # The electrons received exactly the energy the poles dissipated.
    dissipated = MP.term_energetics(state_of(hot, MP.DispersivePolesState), hot).dissipated
    electrons = state_of(hot, ToyElectronHeatState)
    @test thermal_energy(electrons, hot) ≈ dissipated rtol = 1e-12
    @test dissipated > 0.01 * MP.internal(hot.units, total[1], MP.EnergyPerArea())   # a real share was absorbed
    @test maximum(Array(electrons.ΔT)) > 10                                           # kelvin

    # The feedback changes the fields: compare with the damping held fixed.
    fixed, _ = heated_slab(0.0)
    E_hot, E_fixed = Array(hot.E), Array(fixed.E)
    @test maximum(abs.(E_hot .- E_fixed)) > 1e-3 * maximum(abs, E_fixed)
end
