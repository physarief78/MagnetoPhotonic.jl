# A constant Hx has zero curl in this PEC channel with x-only absorbing ends.
# Superposing it on a pulse should add just that constant, including in the layer.
@testset "Mixed-precision pulse on a static magnetic field" begin
    sz = (1.2e-6, 0.2e-6, 0.2e-6)
    layer = CPML(thickness = 0.4e-6, axes = (:x,), alpha = 0.1 * MP.c₀ / 1e-6)
    model = MaxwellModel(Scene(size = sz); terms = (LinearMaxwell(),), boundaries = (layer,))
    settings = NodalDGTD(mesh = box_mesh_3d(size = sz, n = (12, 1, 1)), degree = 2)
    channel() = discretize(model, settings; backend = BACKEND, precision = MixedPrecision(), verbose = false)
    pulse, biased = channel(), channel()
    E(x,y,z) = (0., exp(-((x - sz[1]/2) / 0.07e-6)^2) * sinpi(z / sz[3]), 0.)
    H(x,y,z) = (1 / MP.Z₀, 0., 0.)
    set_initial_field!(pulse, E)
    set_initial_field!(biased, E; H, pml_initialization = :normal)
    offset = Array(biased.q) - Array(pulse.q)
    for _ in 1:10
        for _ in 1:40
            step!(pulse)
            step!(biased)
        end
        residual = Array(biased.q) - Array(pulse.q) - offset
        @test maximum(abs, residual) < 1e-3 * maximum(abs, offset)
    end
end
