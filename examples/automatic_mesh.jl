# Generates a mesh from a scene, saves it and reads it again.
#     julia --project=examples examples/automatic_mesh.jl
using MagnetoPhotonic, Gmsh

scene = Scene(size = (1e-6, 1e-6)) do s
    add!(s, Sphere(Medium("glass"; eps_inf = 2.25);
                   center = (0.5e-6, 0.5e-6), radius = 0.22e-6))
end
model = MaxwellModel(scene; terms = (LinearMaxwell(),))
options = GmshMesher(h_max = 0.125e-6, curvature_grading = 64)
yee = discretize(model, YeeFDTD(dx = 0.02e-6))
dg = discretize(model, NodalDGTD(mesh = options, degree = 3))

# Save the first-order geometry and recover its physical groups. The solver
# curves the interfaces at assembly, so the same file can serve several degrees.
mktempdir() do dir
    path = joinpath(dir, "disk.msh")
    generate_mesh(model, options; degree = 3, save = path)
    mesh = read_msh(path)
    @show mesh.tags.names keys(mesh.tags.facets)
    restored = discretize(model, NodalDGTD(; mesh, degree = 3); verbose = false)
    @assert restored.mesh.medium == dg.mesh.medium
end
