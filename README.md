<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/magnetophotonic-dark.png">
    <img src="docs/src/assets/magnetophotonic.png" width="460" alt="MagnetoPhotonic.jl: a laser pulse is reflected by a magnetic film and turns the spins of one domain from down to up">
  </picture>
</p>

# MagnetoPhotonic.jl

[![CI](https://github.com/physarief78/MagnetoPhotonic.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/physarief78/MagnetoPhotonic.jl/actions/workflows/CI.yml)
[![Documentation](https://img.shields.io/badge/docs-stable-blue.svg)](https://physarief78.github.io/MagnetoPhotonic.jl/stable)
![Julia](https://img.shields.io/badge/julia-%E2%89%A51.12-blue.svg)
![License: GPL v3](https://img.shields.io/badge/license-GPL--3.0-blue.svg)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21866442.svg)](https://doi.org/10.5281/zenodo.21866442)

MagnetoPhotonic.jl is a Julia package that simulates light in structures containing magnets. It solves Maxwell's equations in the time domain together
with the heat and the magnetization of the magnets, within a single time loop. A light pulse can therefore heat a film and reverse its magnetization,
and a second pulse can subsequently read the new state.

The physics is described once, in SI units, and the solver is then chosen to suit the scene:

| Solver | Use it for |
|---|---|
| `YeeFDTD` | Cartesian grids in 1D, 2D and 3D: guides, gratings, layered films, design by density |
| `NodalDGTD` | triangles and tetrahedra that follow curved metals, thin films and narrow gaps |
| `HybridFDTD_DGTD` | a large scene on a Yee grid with one small box of curved or magnetic detail |

All three run on the processor and on NVIDIA graphics cards.

> **Code of the research paper:** the paper is based on version 0.3.0, which can be installed with
> `Pkg.add(url = "https://github.com/physarief78/MagnetoPhotonic.jl", rev = "v0.3.0")`. The README at the
> [tag v0.3.0](https://github.com/physarief78/MagnetoPhotonic.jl/tree/v0.3.0) explains how to reproduce the results.
> Version 1 has a new interface, and scripts written for 0.3.0 do not run with it.

## Getting started

The package requires Julia 1.12 or later and is installed from GitHub:

```julia
using Pkg
Pkg.add(url = "https://github.com/physarief78/MagnetoPhotonic.jl")
```

The following example computes the light transmitted through a gold film of 20 nm in one dimension:

```julia
using MagnetoPhotonic

gold  = Medium("Au"; eps_inf = 1.1431, poles = (Drude(omega_p = 1.3202e16, gamma = 1.0805e14),))
scene = Scene(s -> add!(s, Slab(gold; from = 2.0e-6, to = 2.02e-6)); size = 4e-6)

model = MaxwellModel(scene;
    terms      = (LinearMaxwell(), DispersivePoles()),
    sources    = (PlaneWavePulse(wavelength = 800e-9, duration = 5e-15, position = 1e-6),),
    boundaries = (MurBoundary(),),
    monitors   = (; ahead = FluxSpectrum(position = 3.2e-6, wavelengths = [700e-9, 800e-9, 900e-9])))

ws = discretize(model, YeeFDTD(dx = 1e-9, courant = 1.0))
r = solve!(ws; tstop = 100e-15)
r.ahead.flux
```

To use a graphics card, load CUDA.jl and pass `backend = CUDABackend()` to `discretize`. Further optional packages add automatic meshes (Gmsh.jl),
restart files (HDF5.jl), runs on several processes (MPI.jl) and inputs with units (Unitful.jl).

The package is also available in Python. The folder [python](python) contains the package `magnetophotonic`, which runs the same simulations and
returns NumPy arrays. Three [notebooks](python/notebooks) introduce it.

The [documentation](https://physarief78.github.io/MagnetoPhotonic.jl/stable) provides a guide to every part of the package, the underlying equations
and a complete reference. Ready-to-run scripts are available in the folder [examples](examples).

## Capabilities

- **Media** with Drude, Lorentz and critical-point dispersion, including the magneto-optic response of a magnetized medium.
- **Magnets that change under light:** the heat and magnetization of a ferrimagnet, the precession of a ferromagnet, and the inverse Faraday effect.
- **Sources:** plane waves and Gaussian beams of any direction and polarization, dipoles, and the guided modes of waveguides.
- **Results:** spectra, scattering parameters, far fields, diffraction orders, energy balances, and the history of the magnet.
- **Inverse design:** the derivatives of a result with respect to a material pattern, to shapes, or to the parameters of the pulse and the magnet.
- **Long and large runs:** restart files, and simulations shared among several processes with MPI.
- **Extensions:** new terms, monitors and magnetic energies, defined through a small public protocol.

## Accuracy

Every solver has been tested against exact solutions. The table lists the relative errors over 550 to 850 nm for the cylinder and 500 to 750 nm for
the sphere:

| Scene | Yee grid, whole cells | Mesh | Hybrid |
|---|---|---|---|
| Gold cylinder in 2D, scattered light | 4.3 % (2.5 nm cells, 61 s) | 0.001 % (8 s) | 0.27 % (14 s) |
| Gold cylinder in 2D, absorbed light | 7.6 % | 0.001 % | 0.12 % |
| Gold sphere in 3D, scattered light | 39 % (5 nm cells, 147 s) | 0.08 % (551 s) | 1.8 % (50 s) |
| Gold sphere in 3D, absorbed light | 44 % | 0.05 % | 0.37 % |

The cylinder was computed on six threads of a Ryzen 5 8500G, and the sphere on an RTX 3050 in mixed precision. Curved metals are a demanding case for
a Yee grid, whereas flat films are reproduced accurately. For a metal film of 20 nm on cells of 1.25 nm, the error is 4e-5, and for an 8 nm film of
GdFeCo on cells of 1 nm, the rotation of the light agrees with the exact angle to 0.0001°. The scripts are available in the folder
[validation](validation).

The complete results are presented in [Verification](https://physarief78.github.io/MagnetoPhotonic.jl/stable/verification/), and the cases in which
results require particular care are described in [Numerical limits](https://physarief78.github.io/MagnetoPhotonic.jl/stable/limits/).

Two limitations should be noted from the outset: the rule that switches GdFeCo is calibrated to experiments, and the speed on several graphics cards
has not been measured.

## Philosophy & origin

This package grew out of an undergraduate physics thesis at **Universitas Padjadjaran (UNPAD)**
and underpins the study
*[Multiphysics simulation of all-optical switching and sequential magneto-optic readout in an integrated Si₃N₄/GdFeCo waveguide](https://arxiv.org/abs/2608.22969)*
by Muhammad Arief Mulyana, Budi Adiperdana, and Ayi Bahtiar. The study models a guided pump pulse
that writes a magnetic state through all-optical switching in a GdFeCo film, followed by a
separate magneto-optical probe that reads the relaxed state on a silicon-nitride (Si₃N₄) platform.

That study could not be done with an off-the-shelf electromagnetic solver. Established FDTD
packages (Meep, commercial tools) treat magneto-optics as a **static** input: you fix a
magnetization or bias field and they compute the Faraday/Kerr response of that frozen state.
All-optical switching is the opposite problem: the magnetization is a **dynamical unknown** that
*reverses* because the guided pulse heats the film through its Curie point. Capturing that needs
the electromagnetic field, the absorbed-power → temperature path, and the magnetization to evolve
**self-consistently, in one time loop**.

So the thesis built that loop *from scratch in Julia*, on a consumer GPU, “to ensure full
transparency and control over all numerical assumptions.” Version 0.3.0 turned that solver into a
library. Version 1 is a new code that pursues the same aim with one model, several solvers and physics that users can extend.

The design principles inherited from the thesis:

1. **Transparency over black-box.** Every kernel is readable Julia you can audit and modify.
2. **Coupled multiphysics as a first-class citizen,** not a post-processing add-on.
3. **Runs on accessible hardware.** The reference results come from a 6 GB consumer GeForce RTX 3050.
4. **Internally validated,** against exact solutions, energy balances and a second solver.

## Relationship to Meep

[Meep](https://meep.readthedocs.io/) is a mature and general FDTD package and the better choice for general nanophotonics. MagnetoPhotonic.jl is
intended for problems in which the magnetization has to *evolve*, and for those to which a mesh and a graphics card are better suited.

| | Meep | MagnetoPhotonic.jl |
|---|---|---|
| Magnetization | **static** input (fixed bias / saturated gyrotropy) | **dynamical**, coupled to light and heat |
| Discretization | Yee grid | Yee grid, curved mesh, or both in one run |
| Hardware | clusters of processors with MPI | processors and NVIDIA cards, with MPI for both |
| Inverse design | adjoint solver | adjoint solver, also through runs that change a magnet |
| Language | C++ core, Python/Scheme front-end | pure **Julia** |

Meep offers cylindrical coordinates, nonlinear media and a library of materials, and it has a large community and years of use on large clusters.

## Contributing

Error reports, corrections and new physics are welcome. [CONTRIBUTING.md](CONTRIBUTING.md) explains how to submit them.

## Use of AI assistants

Version 1 was developed with extensive use of AI assistants, which wrote large parts of the code, the tests and the documentation according to the
specifications of the author. Claude Opus 5.5 and 5.6 managed and implemented the code, Gemini Neon 4 was used for literature research and for the first
implementation of the physics, and GPT Astra 6.3 assessed the implemented code. The author is responsible for the physics, the mathematics, the
verification and the review. [AI_POLICY.md](AI_POLICY.md) contains the full statement and the rules for contributions.

## Citing

Please cite the software record of the release that was used. The concept DOI [10.5281/zenodo.21866442](https://doi.org/10.5281/zenodo.21866442)
covers all versions and resolves to the latest one, and the Zenodo record lists the DOI of each version.

```bibtex
@software{Mulyana2026MagnetoPhotonicSoftware,
  author  = {Muhammad Arief Mulyana},
  title   = {MagnetoPhotonic.jl},
  doi     = {10.5281/zenodo.21866442},
  url     = {https://doi.org/10.5281/zenodo.21866442}
}
```

Please also cite the related [research paper](https://arxiv.org/abs/2608.22969):

```bibtex
@misc{Mulyana2026MagnetoPhotonic,
  author        = {Muhammad Arief Mulyana and Budi Adiperdana and Ayi Bahtiar},
  title         = {Multiphysics simulation of all-optical switching and sequential
                   magneto-optic readout in an integrated {Si$_3$N$_4$/GdFeCo} waveguide},
  year          = {2026},
  eprint        = {2608.22969},
  archivePrefix = {arXiv},
  primaryClass  = {physics.optics},
  doi           = {10.48550/arXiv.2608.22969},
  url           = {https://arxiv.org/abs/2608.22969}
}
```

The paper is based on version 0.3.0, with the version DOI [10.5281/zenodo.24913992](https://doi.org/10.5281/zenodo.24913992). The results of its first
version were produced with v0.2.0, with the version DOI [10.5281/zenodo.21866443](https://doi.org/10.5281/zenodo.21866443).

## License

Licensed under the [GNU General Public License v3.0 only](LICENSE)
(`GPL-3.0-only`). Copyright © 2026 Muhammad Arief Mulyana.
