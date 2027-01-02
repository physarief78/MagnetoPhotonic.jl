# Run in an environment with CUDA, Gmsh and the local MagnetoPhotonic checkout.
using MagnetoPhotonic, Gmsh, CUDA, Test
const MP = MagnetoPhotonic

function advance(model, mesh, backend)
    ws = discretize(model, NodalDGTD(; mesh, degree = 3); backend, verbose = false)
    set_initial_field!(ws, (x...) -> (0., 0., 0.);
        H = (x...) -> (0., 0., exp(-sum(t -> ((t - 0.5e-6) / 0.1e-6)^2, x))))
    for _ in 1:24
        step!(ws)
    end
    return Array(ws.q)[1:MP.nnodes(ws.mesh), :, :]
end

@testset "CPU and CUDA on generated meshes" begin
    for dim in (2, 3)
        s = Scene(size = ntuple(_ -> 1e-6, dim))
        add!(s, Sphere(Medium("glass"; eps_inf = 2.25); center = s.size ./ 2, radius = 0.22e-6))
        model = MaxwellModel(s; terms = (LinearMaxwell(),))
        mesh = generate_mesh(model, GmshMesher(h_max = 0.25e-6, curvature_grading = 18); degree = 3)
        cpu = advance(model, mesh, MP.KernelAbstractions.CPU())
        gpu = advance(model, mesh, CUDA.CUDABackend())
        error = maximum(abs, gpu .- cpu) / maximum(abs, cpu)
        @info "Relative maximum field difference" dim error
        @test error < 1e-11
    end
end
