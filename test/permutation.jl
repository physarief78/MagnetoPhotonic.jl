"Two slabs added in the given order, after 12 000 steps (the pulse is at the slabs)."
function two_slabs(first::Slab, second::Slab)
    scene = Scene1D(length = 4e-6) do s
        add!(s, first)
        add!(s, second)
    end
    ws = discretize(slab_setup(scene), YeeFDTD(dx = 1e-9, courant = 1.0); verbose = false)
    for _ in 1:12_000
        step!(ws)
    end
    return ws
end

@testset "3. the order of disjoint shapes does not matter" begin
    a = Slab(gold_drude(); from = 2.0013e-6, to = 2.0331e-6)
    b = Slab(silver_like(); from = 2.1107e-6, to = 2.1449e-6)
    ab, ba = two_slabs(a, b), two_slabs(b, a)
    @test ab.raster.fills == ba.raster.fills
    @test same_arrays(state_of(ab, MP.DispersivePolesState), state_of(ba, MP.DispersivePolesState))
    @test Array(ab.E) == Array(ba.E)
    @test Array(ab.H) == Array(ba.H)
    @test maximum(abs, Array(ab.E)) > 0.01
end
