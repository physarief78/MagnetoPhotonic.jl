# Extended test, run separately from the quick mesh checks.
using MagnetoPhotonic, Gmsh, Test
const MP = MagnetoPhotonic

# :disk and :sphere stand in a closed box, :guide runs into a CPML along x, and :ball is the
# sphere inside a SphericalPML.
function energy_test(kind, backend)
    d = kind in (:sphere, :ball) ? 3 : 2
    s = Scene(size = ntuple(_ -> 1e-6, d))
    core = Medium("core"; eps_inf = 4.)
    if kind == :guide
        add!(s, Slab(core; from = 0.4e-6, to = 0.6e-6, axis = :y))
    else
        add!(s, Sphere(core; center = s.size ./ 2, radius = 0.22e-6))
    end
    layers = kind == :guide ? (CPML(thickness = 0.32e-6, axes = (:x,), alpha = 3e13),) :
             kind == :ball ? (SphericalPML(center = s.size ./ 2, inner_radius = 0.28e-6, outer_radius = 0.5e-6),) : ()
    model = MaxwellModel(s; terms = (LinearMaxwell(),), boundaries = layers)
    options = GmshMesher(h_max = 0.25e-6, curvature_grading = 18)
    ws = discretize(model, NodalDGTD(mesh = options, degree = 3); backend, verbose = false)
    pulse(x...) = exp(-sum(t -> ((t - 0.5e-6) / 0.08e-6)^2, x))
    # The curl of pulse ẑ has no divergence. A field with one leaves a static field behind,
    # which no layer absorbs.
    curl(x, y, z) = (-2(y - 0.5e-6), 2(x - 0.5e-6), 0.) ./ 0.08e-6 .* pulse(x, y, z)
    set_initial_field!(ws, (x...) -> (0., 0., 0.); H = kind == :ball ? curl : (x...) -> (0., 0., pulse(x...)))
    W = [MP.field_energy(ws)]
    @info "Starting energy test" kind cells=MP.nelements(ws.mesh) dt=ws.mesh.dt
    for i in 1:100
        for _ in 1:100
            step!(ws)
        end
        push!(W, MP.field_energy(ws))
        all(isfinite, W) || break
    end
    @info "Energy sampled every 100 steps" kind steps=ws.n final=W[end]/W[1] peak=maximum(W)/W[1] increase=maximum(diff(W))/W[1]
    @test ws.n == 10_000
    @test 0 < W[end] < W[1]
    @test maximum(W) ≤ W[1] * (1 + 1e-12)
    # The field alone can exchange energy with the PML auxiliaries.
    isempty(layers) && @test maximum(diff(W)) ≤ 1e-12 * W[1]
    kind == :ball && @test W[end] < 0.01W[1]
end

if get(ENV, "MP_TEST_BACKEND", "cpu") == "cuda"
    using CUDA
    const backend = CUDA.CUDABackend()
else
    const backend = MP.KernelAbstractions.CPU()
end
@testset "Generated meshes over 10,000 steps" begin
    for kind in (isempty(ARGS) ? (:disk, :guide, :sphere, :ball) : Symbol.(ARGS))
        @testset "$kind" energy_test(kind, backend)
    end
end
