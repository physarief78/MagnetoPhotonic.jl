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
side. `h_media = (guide => 0.05e-6,)` gives the elements of single media a size of
their own, from which the target grows with the distance as it does from a curve. The minimum target defaults to zero. Curvature grading requests elements
per full circle where a disk, sphere or cylinder side meets another medium.
From there the target grows by `growth` (0.3 by default) per unit distance, up to
the maximum. The default is 64 elements per circle in 2D and 48 in 3D, where finer
surfaces cost much more: on a 60 nm gold sphere, 64 took 2.3 times as long as 48
and lowered the error in E outside the gold by up to 45 %. Choose mesh
sizes for your wavelength, materials and smallest features, then check convergence.
A target size is approximate.

## Geometry and units

The OpenCASCADE model uses normalized lengths. The package accepts and returns
SI coordinates. It fragments slabs, boxes, disks, spheres, axis-aligned
cylinders and prisms (`Polygon` and `Strip`) together. Later shapes take precedence. A plane wave's total-field box
or sphere creates a conformal cut, and so does the plane where a wave without a
box enters. The surfaces of a `FluxSpectrum` (a plane, box or sphere) and the box
or sphere of an `EnergyLedger` are cut in the same way, under the facet names
`monitor/<name>`, and the planes of the `ModePort`s under `port/<i>`, across the whole
scene. A `FieldTrace` embeds a point. Keep the total-field
boundary in vacuum, separated from curved material cells and absorbers.

Along a `Periodic` axis the mesh at one end repeats the mesh at the other. A shape
that crosses an end continues at the other end, so draw it once, for example a
sphere centred on a corner of the cell. The box of a source or monitor must
either stay clear of both ends or span the axis.

A `SphericalPML` makes its outer sphere the mesh domain. It must fit inside the
scene. A Cartesian layer covers both ends of each requested axis. Refinement
checks projected vertex widths against the empirical Stop 2.2 guideline.
The mesher makes up to six attempts, refining the layer or the curved interfaces
when needed. A tiny change of a size can add an attempt: a 60 nm gold sphere in a
`SphericalPML` got 32,364 or 40,333 tetrahedra when `h_max` changed in its last digit.
Save the mesh to repeat a run exactly. The outer sphere stays faceted, because the
layer hides it. Set `refine_pml = false` only for a controlled resolution study.
The existing DG layer warning still applies. Fine layers on a large 3D surface
can require many tetrahedra. Inspect the mesh before allocating device arrays.

## Thin films

With `NodalDGTD(film = SheetFilmGSTC())` or `film = VolumetricFilm()` the mesh leaves the
layer of each thin box or slab empty over the whole cross-section of the scene. Its two sides
carry the same faces under the facet names `film/<i>/below` and `film/<i>/above`.
A film face must follow every visible material edge, and the medium over it must
be constant across the thickness. A later shape that partly covers a film can
violate this condition. Split the geometry at the actual material boundary.
A round hole or a disk inside the layer needs `VolumetricFilm`, whose flat elements
follow the side of a cylinder along the normal of the film.

Waves can propagate through a sheet. Keep the total-field injection boundary
on one side of the entire gap, including regions containing only vacuum.
Place dipoles and point traces outside the gap. A flux surface can cross it
along film edges. Keep every part of a dispersive coating outside the CPML.

Pass the same film selection when reusing a mesh. You can switch between
sheet and volumetric treatments when they select the same layers.

```julia
film = SheetFilmGSTC()
mesh = generate_mesh(model, GmshMesher(h_max = 0.1e-6); degree = 3, film, save = "film.msh")
ws = discretize(model, NodalDGTD(; mesh, degree = 3, film))
```

## Reusing a mesh

```julia
options = GmshMesher(h_max = 0.15e-6)
mesh = generate_mesh(model, options; degree = 3, save = "guide.msh")
@show mesh.tags.names mesh.tags.facet_ids
restored = read_msh("guide.msh")
ws = discretize(model, NodalDGTD(mesh = restored, degree = 3))
```

Generated files use ASCII MSH 4.1 with SI coordinates, bounding boxes and
periodic translations. Regenerate earlier periodic or sheet files whose
translations were saved in normalized CAD units. Keep the physical groups
`film/<i>/below` and `film/<i>/above` intact.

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
`source/i`, `monitor/...`, `port/i` and `pml/...` carry incidence checks. Custom facet labels remain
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
`test/gmsh/energy.jl sphere ball` (`ball` takes about 25 minutes on an RTX 3050).
The energy checks sample fields every 100
steps. The guide and the ball check bounded field energy because a PML has memory.
See [the Stop 2.2 TODO](../../TODO.md) for outstanding absorption measurements.
