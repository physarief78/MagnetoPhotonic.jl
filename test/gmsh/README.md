# Automatic DG meshes

Gmsh is optional. Load it in your simulation environment to enable meshing on the
host. A supplied `TriangleMesh` or `TetrahedronMesh` still works without Gmsh.

```julia
using MagnetoPhotonic, Gmsh

scene = Scene(size = (1e-6, 1e-6)) do s
    add!(s, Slab(Medium("guide"; eps_inf = 4.0);
                 from = 0.4e-6, to = 0.6e-6, axis = :y))
end
model = MaxwellModel(scene; terms = (LinearMaxwell(),),
                     boundaries = (CPML(thickness = 0.32e-6, axes = (:x,)),))
ws = discretize(model, NodalDGTD(degree = 3))
```

To control sizing, pass `mesh = GmshMesher(h_max = 0.15e-6, curvature_grading = 64)`
to `NodalDGTD`. The default maximum target is one eighth of the shortest scene
side. The minimum target defaults to zero. Curvature grading requests elements
per full circle where a disk, sphere or cylinder side meets another medium.
From there the target grows by `growth` (0.3 by default) per unit distance, up to
the maximum. The default 64 elements per circle resolves the near field of a small
metal particle or a narrow gap. It costs little in 2D and much more in 3D: on a
60 nm gold sphere, 48 ran in 43 % of the time with up to 1.8 times the error in E
outside the gold. Choose mesh sizes for your wavelength, materials and smallest
features, then check convergence. A target size is approximate.

## Geometry and units

The OpenCASCADE model uses normalized lengths. The package accepts and returns
SI coordinates. It fragments slabs, boxes, disks, spheres and axis-aligned
cylinders together. Later shapes take precedence. A plane wave's total-field box
or sphere creates a conformal cut. A `FieldTrace` embeds a point. These cuts
do not enable additional types of DG sources or monitors. Keep the total-field
boundary in vacuum, separated from curved material cells and absorbers.

A `SphericalPML` makes its outer sphere the mesh domain. It must fit inside the
scene. A Cartesian layer covers both ends of each requested axis. Refinement
checks projected vertex widths against the empirical Stop 2.2 guideline.
The mesher makes up to six attempts, refining the layer or the curved interfaces
when needed. The outer sphere stays faceted, because the layer hides it. Set `refine_pml = false` only for a controlled resolution study.
The existing DG layer warning still applies. Fine layers on a large 3D surface
can require many tetrahedra. Inspect the mesh before allocating device arrays.

## Reusing a mesh

```julia
options = GmshMesher(h_max = 0.15e-6)
mesh = generate_mesh(model, options; degree = 3, save = "guide.msh")
@show mesh.tags.names mesh.tags.facet_ids
restored = read_msh("guide.msh")
ws = discretize(model, NodalDGTD(mesh = restored, degree = 3))
```

The file stores first-order simplices. At assembly the solver projects
high-order material interface nodes onto analytic circles, spheres and cylinder
walls, extends the boundary coordinates harmonically into each tagged element,
and checks Jacobians at volume and face quadrature points. The scene must still
describe the materials and their geometry. The source cut remains faceted.

External files must have planar 2D triangles at z = 0 or 3D tetrahedra, one
physical region per cell, and medium names matching the scene. For coordinates
in micrometres and an unnamed physical group, use
`read_msh(path; scale = 1e-6, regions = Dict(17 => "guide"))`.
Imported numeric IDs remain in `tags.regions`. The solver separately orders its
medium table by name. The reserved facet names `outer`, `interface/i/j`,
`source/i` and `pml/...` carry incidence checks. Custom facet labels remain
available in `tags.facets`. The model and `boundary` setting determine the
physics. Higher-order file elements and mixed cell types are rejected.

## Checks from the repository root

```sh
julia --project=test/gmsh -e 'using Pkg; Pkg.instantiate()'
julia --project=test/gmsh test/gmsh/runtests.jl
julia --project=test/gmsh examples/automatic_mesh.jl
julia --project=test/gmsh test/gmsh/energy.jl disk guide
```

For CUDA, activate an environment with this checkout, Gmsh and CUDA. Run
`test/gmsh/parity.jl` and set `MP_TEST_BACKEND=cuda` for
`test/gmsh/energy.jl sphere`. The energy checks sample fields every 100
steps. The guide checks bounded field energy because its PML has memory.
See [the Stop 2.2 TODO](../../TODO.md) for outstanding absorption measurements.
