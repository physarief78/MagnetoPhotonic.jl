# Python

The package `magnetophotonic` makes MagnetoPhotonic.jl available in Python scripts and notebooks. The simulations run in Julia, in the same process,
and therefore return the same numbers at the same speed. Results are NumPy arrays.

!!! note "State of the interface"
    The interface covers media, shapes, sources, boundaries, monitors and the three solvers on the processor. Magnets, graphics cards, restart files,
    automatic meshes and inverse design are available only in Julia at present.

## Installation

Python 3.10 or later is required:

```
pip install "magnetophotonic @ git+https://github.com/physarief78/MagnetoPhotonic.jl@v1-dev#subdirectory=python"
```

The first simulation prepares Julia, which takes some minutes and happens once for each version of the package. An installed Julia 1.12 or later is
used if there is one, and otherwise Julia is downloaded. The following command performs this step in advance and then describes the installation:

```
python -m magnetophotonic
```

After an update of a development version, `python -m magnetophotonic --update` also updates the Julia code.

## A first simulation

This is the gold film of [Getting started](@ref):

```python
import numpy as np
import magnetophotonic as mp

wavelengths = np.array([700e-9, 800e-9, 900e-9])
gold = mp.Medium("Au", eps_inf=1.1431, poles=[mp.Drude(omega_p=1.3202e16, gamma=1.0805e14)])
pulse = mp.PlaneWavePulse(wavelength=800e-9, duration=5e-15, position=1e-6)

model = mp.MaxwellModel(
    mp.Scene([mp.Slab(gold, start=2.0e-6, stop=2.02e-6)], size=4e-6),
    terms=[mp.LinearMaxwell(), mp.DispersivePoles()],
    sources=[pulse],
    boundaries=[mp.MurBoundary()],
    monitors={"ahead": mp.FluxSpectrum(position=3.2e-6, wavelengths=wavelengths)},
)
ws = mp.discretize(model, mp.YeeFDTD(dx=1e-9, courant=1.0))
r = ws.solve(tstop=100e-15)

r.ahead.flux / mp.incident_spectrum(pulse, wavelengths)     # array([0.1412, 0.1114, 0.0898])
```

The folder [python/examples](https://github.com/physarief78/MagnetoPhotonic.jl/tree/v1-dev/python/examples) contains complete scripts. One of them
computes the light scattered by a glass rod and compares it with the exact series:

![Scattering width of a glass rod between 500 and 700 nm and its angular distribution at 600 nm, where the simulation follows the exact series](assets/python_glass_rod.png)

On cells of 10 nm, the largest error of the scattering width is 0.13 %, and that of the angular distribution is 0.17 % of its maximum.

## Differences from Julia

Names, units and default values are those of the Julia package, so its [guide](@ref "Scenes and media") and its [reference](@ref "Models, scenes and media")
apply to Python as well. `help(mp.FluxSpectrum)` shows the description of a class in Python. The following table lists the differences:

| Julia | Python |
|---|---|
| `Slab(gold; from = a, to = b)` | `mp.Slab(gold, start=a, stop=b)`, because `from` is reserved |
| `Scene(s -> add!(s, shape); size)` | `mp.Scene([shape], size=...)` or `scene.add(shape)` |
| `:x`, `:scattered` | `"x"`, `"scattered"` |
| `monitors = (ahead = ..., back = ...)` | `monitors={"ahead": ..., "back": ...}` |
| `MixedPrecision()` | `precision="mixed"` |
| `solve!(ws; tstop)`, `step!(ws)` | `ws.solve(tstop=...)`, `ws.step()` |
| `fields(ws)`, `results(ws)` | `ws.fields()`, `ws.results()` |
| `TriangleMesh(points, triangles)`, vertices counted from 1 | `mp.TriangleMesh(points, triangles)`, vertices counted from 0 |
| `OpticalUnits(L₀ = ..., E₀ = ...)` | `mp.OpticalUnits(L0=..., E0=...)` |

Positions are numbers, tuples, lists or arrays. Points and the vertices of a mesh are arrays with one row for each of them.

## Results

`ws.solve` returns one record for each monitor. Its values are available as attributes and as entries, `r.ahead.flux` and `r["ahead"]["flux"]`, and
`list(r.ahead)` contains their names. Arrays are copies, which a script can change freely. Their indices have the same order as in Julia: the first
index of a field on a Yee grid runs along x.

```python
f = ws.fields()
f.t, f.E.y, f.half_nodes.x        # time (s), a component of the field (V/m) and the positions of its values (m)
```

Spectra refer to fields that vary as e^(−iωt), so absorption corresponds to a positive imaginary part of the permittivity.

## Meshes

`NodalDGTD` and `HybridFDTD_DGTD` accept the vertices and elements of any mesh generator as two arrays. The mesh has to follow the interfaces between
media:

```python
mesh = mp.TriangleMesh(points, triangles)               # shapes (n, 2) and (m, 3), lengths in metres
ws = mp.discretize(model, mp.NodalDGTD(mesh=mesh, degree=4))
```

Messages that refer to an element by its number count from 1.

## Errors, warnings and interruptions

Incorrect inputs raise `ValueError` or `TypeError` with the message of the Julia package. If a run becomes unstable, it raises `MagnetoPhotonicError`.
Warnings belong to the category `MagnetoPhotonicWarning`, which the module `warnings` can filter.

Ctrl-C, or the stop button of a notebook, interrupts a run between two steps. The workspace remains valid, and a further call of `ws.solve` continues
the run.

## Threads, clusters and other Julia packages

Simulations use all threads of the processor. The environment variable `JULIA_NUM_THREADS` sets another number, which has to be done before the
first object is created.

The Julia packages are installed in the folder `environments` of the Julia depot (`~/.julia` or `JULIA_DEPOT_PATH`). On a cluster whose compute nodes
have no access to the internet, `python -m magnetophotonic` should be run once on a login node.

To use an environment of your own, for example with other Julia packages, set the two variables of
[juliacall](https://juliapy.github.io/PythonCall.jl/stable/juliacall/) before Python starts. The environment has to contain MagnetoPhotonic and the
version of PythonCall that belongs to `juliacall`:

```
PYTHON_JULIACALL_EXE=/path/to/julia
PYTHON_JULIACALL_PROJECT=/path/to/environment
```

If a script also uses other Python packages that are based on `juliacall`, an object of `magnetophotonic` should be created first.
