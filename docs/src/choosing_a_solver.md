# Choosing a solver

The same model can be solved on a Yee grid, on a mesh, or on a grid with a mesh embedded in it. It is therefore possible to begin with the least
expensive option and to verify the result with another.

| Your scene | Start with |
|:--|:--|
| Layers, in one dimension | [`YeeFDTD`](@ref) with `courant = 1` |
| Dielectric guides, bends, gratings, photonic crystals | [`YeeFDTD`](@ref) with [`AnisotropicSubpixel`](@ref) |
| Curved metal particles, narrow gaps | [`NodalDGTD`](@ref), with [`ADER_LTS`](@ref) if a few elements are tiny |
| A magnetic film a few nanometres thick on a guide | [`NodalDGTD`](@ref) with [`VolumetricFilm`](@ref) and [`ADER_LTS`](@ref), or with [`SheetFilmGSTC`](@ref) |
| A small curved metal in a scene of many wavelengths | [`HybridFDTD_DGTD`](@ref) |
| A pattern with thousands of free values | [`YeeFDTD`](@ref) with a [`DesignRegion`](@ref) |
| Radii, gaps or corners as free values | [`NodalDGTD`](@ref) |

## Curved metals on a Yee grid

A cell at the surface of a metal contains both metal and vacuum, and if their properties are averaged, the cell absorbs too much light. On cells of 2
nm, for instance, the absorption of a gold rod with a radius of 50 nm is overestimated by 37 to 410 % between 600 and 800 nm. `discretize` issues a
warning when a scene is affected, and two remedies are available:

- [`NodalDGTD`](@ref) and [`HybridFDTD_DGTD`](@ref) follow the curved surface, and their errors are far smaller. For a small particle in 3D, the
  hybrid solver is also the fastest of the available options.
- `YeeFDTD(; dx, whole_cell_metals = true)` constructs the metal from whole cells, which reduces the error for the same rod to between 5 and 9 %. In
  3D the result is only a rough estimate, since the staircase surface shifts the resonance of a gold sphere by 25 nm on cells of 5 nm.

The errors and run times of all four approaches are given in [Verification](@ref).

## What each solver supports

| | `YeeFDTD` | `NodalDGTD` | `HybridFDTD_DGTD` |
|:--|:--|:--|:--|
| Dimensions | 1D, 2D, 3D | 2D, 3D | 2D, 3D |
| Fields in 2D | all six | Eˣ, Eʸ, Hᶻ | Eˣ, Eʸ, Hᶻ |
| Dispersive media | yes | yes | away from the faces of the box |
| Films as sheets ([`SheetFilmGSTC`](@ref)) | no | yes | along periodic axes |
| [`FourTemperatureLLB`](@ref) | yes | yes | one magnet, inside or outside the box |
| [`DynamicLLG`](@ref) | 1D, 2D, 3D | 3D | one magnet, in 3D |
| [`BlochPeriodic`](@ref) | yes | yes | yes |
| Ports and guided modes | 2D, 3D | 2D, 3D | on the grid |
| Local time steps, moving meshes | no | yes | no |
| [`design_gradient`](@ref) | densities, pulse and magnet | shapes, pulse and magnet | no |
| Several processes | yes | yes, without sheets | no |

If a combination is not supported, `discretize` stops with an error that states what has to be changed.

## Cost

A Yee step is inexpensive but requires small cells. A DG step is more costly, yet it permits large elements: at degree 4, two to three elements per
shortest wavelength in each medium are a suitable starting point for refinement. Two measurements on an RTX 3050 indicate the scale:

- On a Yee grid of 192³ cells, a step in mixed precision takes 4.3 ms.
- On a mesh of 24,576 straight tetrahedra of degree 4, the solver reaches about 60 % of the memory bandwidth of the card, likewise in mixed precision.
  Further figures are given in [Performance](@ref).

As the balance depends on the scene, both solvers should be measured on the problem at hand. Before a run begins, `discretize` prints the memory, the
time step and the work per step.
