# Examples

The folder [`examples`](https://github.com/physarief78/MagnetoPhotonic.jl/tree/main/examples) contains complete scripts, which share a single
environment. From a copy of the repository, they are run as follows:

```
julia --project=examples -e "using Pkg; Pkg.instantiate()"
julia -t auto --project=examples examples/drude_slab_1d.jl
```

Each script prints its results, in most cases alongside an exact solution or the results of another solver.

## Light

| Script | What it shows |
|:--|:--|
| `drude_slab_1d.jl` | a gold film in one dimension, next to the exact result |
| `rod_both_solvers.jl` | the scattering width of a dielectric rod, from grid and mesh |
| `compare_cavity_2d.jl` | a mode of a cavity, from grid and mesh |
| `y_branch.jl` | two guides that join, with light in one or both arms |
| `photonic_bands.jl` | the bands of a photonic crystal |
| `dipole_beside_sphere.jl` | the Purcell factor of a dipole beside a silicon sphere |
| `automatic_mesh.jl` | a mesh from a scene, saved and read again |

## Metals and small gaps

| Script | What it shows |
|:--|:--|
| `hybrid_gold_cylinder.jl` | a gold cylinder from a grid, and from a grid with a mesh inside |
| `nanogap.jl` | two gold rods 5 nm apart, with local time steps |
| `adaptive_mesh.jl` | square gold rods, on a mesh that follows the light |

## Magnets

| Script | What it shows |
|:--|:--|
| `film_rotation.jl` | the light that a magnetized film turns, next to the exact result |
| `switch_and_read.jl` | a pulse switches a GdFeCo film, and a second one reads it |
| `one_way_guide.jl` | a guide with a magnetized film, where S₂₁ and S₁₂ differ |
| `oblique_grating.jl` | diffraction orders of a magnetized grating at 25° |
| `ferromagnetic_resonance.jl` | the resonance of a film, next to Kittel's formulas |
| `light_driven_precession.jl` | the precession that a circular pulse starts |

## Inverse design

| Script | What it shows |
|:--|:--|
| `isolator_design.jl` | a pattern of 3,600 values that lets light through one way |
| `dimer_design.jl` | radii and gap of two rods beside a magnet |
| `switching_threshold.jl` | how much light it takes to switch a film, and what moves the threshold |
| `magnon_design.jl` | a pulse that excites a standing spin wave |

## Restart files and performance

| Script | What it shows |
|:--|:--|
| `checkpoint_and_resume.jl` | a run that stops and goes on from a file |
| `roofline_benchmark.jl` | the speed of your hardware |
| `scaling_benchmark.jl`, `slurm/` | strong and weak scaling on several processes |
