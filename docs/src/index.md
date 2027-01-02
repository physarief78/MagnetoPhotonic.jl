# MagnetoPhotonic.jl

```@raw html
<p style="text-align: center">
<img class="docs-light-only" src="assets/magnetophotonic.png" width="460" alt="MagnetoPhotonic.jl: a laser pulse is reflected by a magnetic film and turns the spins of one domain from down to up">
<img class="docs-dark-only" src="assets/magnetophotonic-dark.png" width="460" alt="MagnetoPhotonic.jl: a laser pulse is reflected by a magnetic film and turns the spins of one domain from down to up">
</p>
```

MagnetoPhotonic.jl simulates light in structures that contain magnets. It solves Maxwell's equations in the time domain together with the heat and the
magnetization of the magnets, within a single time loop. A light pulse can therefore heat a film and reverse its magnetization, and a second pulse can
subsequently read the new state.

The physics is described once, as a [`MaxwellModel`](@ref) in SI units, and the solver is then chosen to suit the scene:

| Solver | Use it for |
|:--|:--|
| [`YeeFDTD`](@ref) | Cartesian grids in 1D, 2D and 3D: guides, gratings, layered films, design by density |
| [`NodalDGTD`](@ref) | triangles and tetrahedra that follow curved metals, thin films and narrow gaps |
| [`HybridFDTD_DGTD`](@ref) | a large scene on a Yee grid with one small box of curved or magnetic detail |

All three run on the processor and on NVIDIA graphics cards. The same simulations can also be written in [Python](@ref).

## What it can do

- **Media** with Drude, Lorentz and critical-point dispersion, including the magneto-optic response of a magnetized medium.
- **Magnets that change under light:** the heat and magnetization of a ferrimagnet ([`FourTemperatureLLB`](@ref)), the precession of a ferromagnet
  ([`DynamicLLG`](@ref)), and the inverse Faraday effect ([`InverseFaradayTorque`](@ref)).
- **Sources:** plane waves and Gaussian beams of any direction and polarization, dipoles, and the guided modes of waveguides.
- **Results:** spectra, scattering parameters, far fields, diffraction orders, energy balances, and the history of the magnet.
- **Inverse design:** the derivatives of a result with respect to a material pattern, to shapes, or to the parameters of the pulse and the magnet
  ([`design_gradient`](@ref)).
- **Long and large runs:** restart files, and simulations shared among several processes with MPI.

## Installation

The package requires Julia 1.12 or later and is installed from GitHub:

```julia
using Pkg
Pkg.add(url = "https://github.com/physarief78/MagnetoPhotonic.jl")
```

Several optional packages each enable a part of MagnetoPhotonic when they are loaded, and only those required need to be added:

| Package | What it adds |
|:--|:--|
| `CUDA` | runs on NVIDIA cards |
| `Gmsh` | meshes made from the scene |
| `HDF5` | restart files |
| `MPI` | runs on several processes |
| `Unitful` | inputs with units |

[Getting started](@ref) presents a first simulation.

!!! note "The research paper uses version 0.3.0"
    Version 1 is a new code with a new interface. To reproduce the results of the paper on all-optical switching and readout, install the release with
    which they were obtained: `Pkg.add(url = "https://github.com/physarief78/MagnetoPhotonic.jl", rev = "v0.3.0")`. The differences are described in
    [Coming from v0.3.0](@ref).

## Citing

Please cite both the software and the paper. `CITATION.cff` in the repository contains the two entries, and the
[Zenodo record](https://doi.org/10.5281/zenodo.21866442) lists the DOI of every version.
