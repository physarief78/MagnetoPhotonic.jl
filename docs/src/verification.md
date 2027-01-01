# Verification

Every solver has been compared with exact solutions, with the other solvers or with its own energy balance. This page presents the results. The
corresponding scripts and their output are available in the folder
[`validation`](https://github.com/physarief78/MagnetoPhotonic.jl/tree/main/validation), so every comparison can be repeated:

```
julia -t auto --project=examples validation/convergence.jl
```

## Convergence

On a Yee grid, halving the cells reduces the error to a quarter. For a gold film of 20 nm in one dimension, the largest error of R and T between 700
and 900 nm is:

| Cells | 5 nm | 2.5 nm | 1.25 nm | 0.625 nm |
|:--|:--|:--|:--|:--|
| Error | 7e-4 | 2e-4 | 4e-5 | 1e-5 |

On a mesh, the error decreases more rapidly as the degree increases. For a standing wave in a 2D cavity, halving the elements divides the error by
approximately 2 to the power of the degree plus one:

![Relative error against elements per wavelength for degrees 1 to 5. The lines fall more steeply with every degree, to 1e-9 at degree 5.](assets/convergence.svg)

| Elements per wavelength | 2.83 | 5.66 | 11.3 | 22.6 |
|:--|:--|:--|:--|:--|
| Degree 1 | 6e-1 | 1e-1 | 2e-2 | 4e-3 |
| Degree 2 | 7e-2 | 1e-2 | 2e-3 | 2e-4 |
| Degree 3 | 2e-2 | 1e-3 | 7e-5 | 4e-6 |
| Degree 4 | 3e-3 | 9e-5 | 3e-6 | 9e-8 |
| Degree 5 | 3e-4 | 5e-6 | 9e-8 | 1e-9 |

Both sets of values were computed with `validation/convergence.jl`.

## A gold cylinder

A gold cylinder with a radius of 80 nm scatters and absorbs light in 2D, for which a series of Bessel functions provides the exact solution. The table
lists the relative errors over 13 wavelengths from 550 to 850 nm:

| Solver | Cells or elements | Scattered | Absorbed | Time |
|:--|:--|:--|:--|:--|
| [`YeeFDTD`](@ref), averaged cells | 10 nm | 22 % | 136 % | 2 s |
| [`YeeFDTD`](@ref), averaged cells | 5 nm | 9.3 % | 82 % | 11 s |
| [`YeeFDTD`](@ref), averaged cells | 2.5 nm | 4.5 % | 58 % | 70 s |
| [`YeeFDTD`](@ref), whole cells | 10 nm | 17 % | 30 % | 2 s |
| [`YeeFDTD`](@ref), whole cells | 5 nm | 8.4 % | 15 % | 11 s |
| [`YeeFDTD`](@ref), whole cells | 2.5 nm | 4.3 % | 7.6 % | 61 s |
| [`NodalDGTD`](@ref) | 16 elements around | 0.001 % | 0.001 % | 8 s |
| [`NodalDGTD`](@ref) | 32 elements around | 0.001 % | 0.001 % | 17 s |
| [`NodalDGTD`](@ref) | 64 elements around | 0.001 % | 0.001 % | 48 s |
| [`HybridFDTD_DGTD`](@ref) | 20 nm and 32 elements around | 1 % | 0.45 % | 13 s |
| [`HybridFDTD_DGTD`](@ref) | 10 nm and 32 elements around | 0.27 % | 0.12 % | 14 s |
| [`HybridFDTD_DGTD`](@ref) | 5 nm and 64 elements around | 0.069 % | 0.031 % | 54 s |

![Scattered and absorbed light of the cylinder against wavelength. The markers of the mesh and the hybrid lie on the exact line.](assets/gold_cylinder.svg)

The mesh and the hybrid solver follow the circular surface, and their results coincide with the exact curve. On a Yee grid with whole cells, the error
is halved when the cells are halved. Averaged cells perform less well, with an error of 58 % in the absorption even at 2.5 nm. The times refer to the
processor, a Ryzen 5 8500G with six threads.

The table was computed with `validation/gold_cylinder.jl`.

## A gold sphere

The corresponding test in three dimensions uses a gold sphere with a radius of 60 nm and the Mie series as the reference. The runs were performed on
an RTX 3050 in mixed precision:

| Solver | Cells or elements | Scattered | Absorbed | Time |
|:--|:--|:--|:--|:--|
| [`YeeFDTD`](@ref), averaged cells | 5 nm | 13 % | 58 % | 159 s |
| [`YeeFDTD`](@ref), whole cells | 5 nm | 39 % | 44 % | 147 s |
| [`NodalDGTD`](@ref) | 16 elements around | 0.076 % | 0.051 % | 551 s |
| [`NodalDGTD`](@ref) | 24 elements around | 0.061 % | 0.049 % | 692 s |
| [`HybridFDTD_DGTD`](@ref) | 20 nm and 24 elements around | 1.8 % | 0.37 % | 50 s |

![Scattered and absorbed light of the sphere against wavelength, next to Mie's series.](assets/gold_sphere.svg)

On the mesh, both errors remain below 0.1 %. The hybrid solver, with cells of 20 nm outside and a mesh around the sphere, stays within 2 % in a tenth
of the time. On a Yee grid of 5 nm, neither treatment of the surface is satisfactory. Averaged cells introduce spurious absorption at long
wavelengths, which reaches 25 times the exact value at 750 nm, whereas whole cells shift the resonance from 542 to about 568 nm. Since the error of
whole cells is halved with the cell size, an accuracy of 5 % would require cells of about 0.6 nm.

The table was computed with `validation/gold_sphere.jl`.

## A magnetic film

A film of GdFeCo with a thickness of 8 nm, magnetized along its normal, rotates the polarization of the light by less than a fifth of a degree. The
exact angles follow from the two circularly polarized waves in the film. At 532 nm the results are:

| Solver | Cells or elements | Transmitted | Reflected | Faraday | Kerr |
|:--|:--|:--|:--|:--|:--|
| Exact |  | 0.46132 | 0.11807 | −0.08918° | −0.12982° |
| [`YeeFDTD`](@ref) in 1D | 4 nm cells | 0.46084 | 0.11795 | −0.08864° | −0.13057° |
| [`YeeFDTD`](@ref) in 1D | 2 nm cells | 0.46120 | 0.11804 | −0.08904° | −0.13001° |
| [`YeeFDTD`](@ref) in 1D | 1 nm cells | 0.46129 | 0.11807 | −0.08914° | −0.12986° |
| [`NodalDGTD`](@ref), [`SheetFilmGSTC`](@ref) | 100 nm elements | 0.46131 | 0.11807 | −0.08914° | −0.12979° |
| [`NodalDGTD`](@ref), [`SheetFilmGSTC`](@ref) | 50 nm elements | 0.46131 | 0.11807 | −0.08919° | −0.12980° |
| [`NodalDGTD`](@ref), [`VolumetricFilm`](@ref) | 100 nm elements | 0.46132 | 0.11807 | −0.08913° | −0.12980° |
| [`NodalDGTD`](@ref), [`VolumetricFilm`](@ref) | 50 nm elements | 0.46132 | 0.11807 | −0.08918° | −0.12981° |

On the finer mesh, both treatments of the film reproduce the exact angles to within 2e-5 degrees. The table and the corresponding values at 800 nm
were computed with `validation/thin_film.jl`.

## Absorbing layers

The reflection of the absorbing layers, from normal to grazing incidence, is tabulated in [Numerical limits](@ref).

## Magnets

| What | Compared with | Difference |
|:--|:--|:--|
| Ferromagnetic resonance of a garnet film | Kittel's formulas | below 4e-5 |
| Heat that the magnetic cells receive | energy that the poles take up | rounding errors on grids and in resolved films, 1e-9 in a sheet |
| Temperatures and magnetization of GdFeCo after a pulse | v0.3.0, with the anisotropy left out of both | below 5e-7 |
| Energy of the light, a ferromagnet and the losses together | zero change, on a grid | rounding errors |
| Spread of the directions of a magnet in a heat bath | the distribution of Boltzmann | within the scatter of the samples |

The rule that switches GdFeCo is calibrated to experiments. These tests therefore demonstrate that the package solves the model correctly, but they do
not establish the validity of the model for other materials.

## Gradients

| Gradient | Compared with | Difference |
|:--|:--|:--|
| By a pattern on a Yee grid | centred differences | 1e-9 |
| By shapes on a mesh | centred differences | 3e-7 in 2D, 4e-5 in 3D |
| By the radius of a gold cylinder | the exact series | 1e-7 scattered, 3e-5 absorbed |
| By the numbers of a pulse that switches a magnet | centred differences | 1e-9 on a grid, 4e-6 and less on a mesh |

## Consistency between backends and solvers

| Runs | Agreement |
|:--|:--|
| Processor and graphics card, double precision | rounding errors, below 1e-11 |
| A run and its continuation from a restart file | bit for bit on the same backend |
| 1, 2 and 4 MPI processes | bit for bit on meshes, 1.3e-14 on grids |
| Hybrid solver and a Yee grid alone, in vacuum and glass | 4e-6 to 5e-5 of the peak |

## The test suite

The test suite consists of 18 parts. GitHub runs all of them after every push, with Julia 1.12 and with the latest version of Julia, and they are also
run on a graphics card before each release. A single part is run as follows:

```julia
using Pkg
Pkg.test("MagnetoPhotonic"; test_args = ["dg"])
```
