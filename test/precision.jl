@testset "5. mixed precision with a 10⁹ V/m pulse" begin
    gold = gold_drude()
    scene = Scene1D(length = 4e-6) do s
        add!(s, Slab(gold; from = 2.0013e-6, to = 2.0213e-6))
    end
    model = slab_setup(scene; amplitude = 1e9)
    runs = map((Float64Precision(), MixedPrecision())) do precision
        ws = discretize(model, YeeFDTD(dx = 2e-9, courant = 1.0); precision, backend = BACKEND, verbose = false)
        for _ in 1:5_500              # 37 fs: the pulse is inside and around the slab
            step!(ws)
        end
        return ws
    end
    E64, E32 = Array(runs[1].E), Array(runs[2].E)       # all components
    @test eltype(E32) == Float32
    @test all(isfinite, E32)
    @test maximum(abs, E64) > 1e8
    @test maximum(abs.(E32 .- E64)) / maximum(abs, E64) < 1e-4

    # The pole coefficients in Float32 are finite and close to the Float64 ones.
    c64 = Array(state_of(runs[1], MP.DispersivePolesState).coeff)[1, 1]
    c32 = Array(state_of(runs[2], MP.DispersivePolesState).coeff)[1, 1]
    @test all(isfinite, (c32.a, c32.b, c32.S, c32.γ))
    @test c32.b ≈ c64.b rtol = 1e-6
end
