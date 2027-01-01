# Solvers and runs

The solvers, their settings, and the functions that run a simulation.

## Yee grids

```@docs
YeeFDTD
VolumeAverage
AnisotropicSubpixel
```

## Meshes

```@docs
NodalDGTD
TriangleMesh
TetrahedronMesh
GmshMesher
generate_mesh
read_msh
```

## Steps, refinement and films on a mesh

```@docs
RungeKutta
ADER_LTS
RefinementPolicy
SheetFilmGSTC
VolumetricFilm
```

## A mesh inside a grid

```@docs
HybridFDTD_DGTD
```

## Precision

```@docs
PrecisionPolicy
Float64Precision
MixedPrecision
```

## Running

```@docs
discretize
set_initial_field!
step!
solve!
results
fields
```
