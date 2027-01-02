@testset "2. slab of $name: R and T converge to the exact solution as dx²" for (name, medium, limit) in (
        ("Drude gold", gold_drude(), 3e-5), ("gold with critical points", gold_cp(), 3e-5))
    # Slab faces on a node (φ = 0), a third of the way to the next, and midway. At each
    # fixed φ the error falls by 4 with every halving of dx; midway faces err the most.
    offsets = (0.0, 0.3, 0.5)
    dxs = (2e-9, 1e-9, 0.5e-9)
    errors = [slab_errors(medium, dx; offsets) for dx in dxs]       # errors[grid][offset]
    for j in eachindex(offsets)
        e = [errors[k][j] for k in eachindex(dxs)]
        @test all(3.8 .< e[1:end-1] ./ e[2:end] .< 4.2)
    end
    @test maximum(errors[end]) < limit
    @info "$name: slab errors by grid (rows dx = 2, 1, 0.5 nm) and face offset (φ = $offsets): $errors"
end
