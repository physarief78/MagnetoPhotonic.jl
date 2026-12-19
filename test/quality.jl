using Aqua
using JET

"A gold slab between a pulse and two flux monitors on a line of length `L` (m)."
function slab_line(L)
    scene = Scene1D(length = L) do s
        add!(s, Slab(gold_drude(); from = 2.0013e-6, to = 2.0213e-6))
    end
    return discretize(slab_setup(scene), YeeFDTD(dx = 2e-9, courant = 1.0); verbose = false)
end

"The heated slab of check 4 without its ledger: every kind of term and the lagged loop."
function coupled_line()
    scene = Scene1D(length = 3e-6) do s
        add!(s, Slab(gold_drude(); from = 1.4013e-6, to = 1.4313e-6))
    end
    heat = ToyElectronHeat(heat_capacity = 2e4, damping_per_kelvin = 0.02)
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(damping_scale = :hot_damping), heat))
    return discretize(model, YeeFDTD(dx = 2e-9, courant = 0.9); verbose = false)
end

@testset "7. no allocations, type stability, package quality" begin
    # step! allocates nothing, on a small and on a large grid.
    for ws in (slab_line(4e-6), slab_line(400e-6), coupled_line())
        for _ in 1:20
            step!(ws)
        end
        @test (@allocated step!(ws)) == 0
    end

    # No runtime dispatch and no possible method errors inside step!.
    for ws in (slab_line(4e-6), coupled_line())
        @test_opt target_modules = (MagnetoPhotonic,) step!(ws)
        @test_call target_modules = (MagnetoPhotonic,) step!(ws)
    end
    JET.test_package(MagnetoPhotonic; target_modules = (MagnetoPhotonic,))

    Aqua.test_all(MagnetoPhotonic)
end
