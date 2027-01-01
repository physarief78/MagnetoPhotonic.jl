# Python

The package `magnetophotonic` makes MagnetoPhotonic.jl available in Python scripts and notebooks. The simulations run in Julia, in the same process,
and therefore return the same numbers at the same speed. Results are NumPy arrays.

!!! note "State of the interface"
    The interface covers the whole package with two exceptions: functions as input, for example for initial fields, and the gradients of
    `design_gradient`. The section [Available only in Julia](@ref) lists the details.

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

Graphics cards, automatic meshes and restart files each require a further Julia package, which the same command installs:

```
python -m magnetophotonic --add cuda gmsh hdf5
```

They are loaded when a script first uses them. If one is missing, for example after the installation of a new version, the error message contains the
command that installs it.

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

The folder [python/examples](https://github.com/physarief78/MagnetoPhotonic.jl/tree/v1-dev/python/examples) contains four complete scripts. One of them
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
| `magnetic_state(ws)`, `evolve!(state, t)` | `ws.magnetic_state()`, `state.evolve(t)` |
| `save_checkpoint(path, ws)`, `load_checkpoint!(ws, path)` | `ws.save_checkpoint(path)`, `ws.load_checkpoint(path)` |
| `step_work(ws)`, `roofline_report(ws)` | `ws.step_work()`, `ws.roofline_report()` |
| `backend = CUDABackend()` | `backend="cuda"` |
| `h_media = (gold => 5e-9,)` | `h_media={gold: 5e-9}` |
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

## Magnets

The terms and energies of [Magnetophotonics](@ref) have the same names in Python. This film absorbs a strong pulse, and its magnet then evolves
without light:

```python
conduction = mp.Drude(omega_p=1.006e16, gamma=1e15, omega_c=-5.1e13)
gdfeco = mp.Medium("GdFeCo", eps_inf=4.545, poles=[conduction])
pulse = mp.PlaneWavePulse(wavelength=800e-9, duration=10e-15, position=1e-6, amplitude=1e9)
model = mp.MaxwellModel(
    mp.Scene([mp.Slab(gdfeco, start=2.0e-6, stop=2.01e-6)], size=4e-6),
    terms=[mp.LinearMaxwell(), mp.DispersivePoles(),
           mp.FourTemperatureLLB(gdfeco, easy_axis="x"), mp.VoigtGyrotropy()],
    sources=[pulse],
    boundaries=[mp.MurBoundary()],
    monitors={"magnet": mp.MagnetTrace()},
)
ws = mp.discretize(model, mp.YeeFDTD(dx=2e-9))
r = ws.solve(tstop=80e-15)
state = ws.magnetic_state()                 # a copy, which the run does not change
dark = state.evolve(20e-12, step=1e-15)     # 20 ps without light
dark.t, dark.Te, dark.m_TM                  # the history as arrays
state.fields().m                            # the magnetization, with the shape (3, cells)
```

A state can also start another run, as `FourTemperatureLLB(..., initial=state)`, or act as a fixed magnetization, as
`VoigtGyrotropy(magnetization=state)`. The script `switch_and_read.py` uses the second option to read out a film before and after its magnetization
has reversed:

![Temperatures of the electrons and the lattice, and the magnetizations of both sublattices, during the 5 ps after the pulse, in which both magnetizations change sign](assets/python_switching.png)

`state.evolve` runs in a single call, so Ctrl-C takes effect at its end.

## Meshes

By default, Gmsh generates the mesh for `NodalDGTD` and `HybridFDTD_DGTD`. `GmshMesher` sets the sizes of its elements, and `generate_mesh` returns
the mesh itself:

```python
glass = mp.Medium("glass", eps_inf=2.25)
disk = mp.MaxwellModel(
    mp.Scene([mp.Sphere(glass, center=(0.5e-6, 0.5e-6), radius=0.2e-6)], size=(1e-6, 1e-6)),
    terms=[mp.LinearMaxwell()],
)
mesher = mp.GmshMesher(h_max=0.1e-6, h_media={glass: 0.05e-6})
ws = mp.discretize(disk, mp.NodalDGTD(mesh=mesher, degree=3))

mesh = mp.generate_mesh(disk, mesher, degree=3, save="disk.msh")
mesh.points, mesh.elements, mesh.media      # vertices (m), elements and their media
```

`read_msh` reads a file of Gmsh. The vertices and elements of any other program are passed as two arrays, and the mesh has to follow the interfaces
between media:

```python
mesh = mp.TriangleMesh(points, triangles)   # shapes (n, 2) and (m, 3), lengths in metres
ws = mp.discretize(disk, mp.NodalDGTD(mesh=mesh, degree=4))
```

Messages that refer to an element by its number count from 1.

## Graphics cards

NVIDIA cards are available for runs, for restarted runs and for the states of magnets:

```python
ws = mp.discretize(model, mp.YeeFDTD(dx=2e-9), backend="cuda", precision="mixed")
```

A card pays off for large simulations. On an RTX 3050, a step of a grid with 128³ cells and absorbing layers takes 1.6 ms in mixed and 3.0 ms in
double precision, compared with 8.8 ms in double precision on a processor with six cores. Small simulations are faster on the processor: a grid of 2000
cells in one dimension takes 15 µs per step there and 43 µs on the card. `print(ws.roofline_report())` measures the speed of a simulation.

## Restart files

A run can write its state to a file, from which the same or another script continues it:

```python
ws = mp.discretize(model, mp.YeeFDTD(dx=2e-9))
ws.solve(tstop=60e-15, checkpoint_path="run.h5", checkpoint_every=5000)

ws = mp.resume_from("run.h5", model, mp.YeeFDTD(dx=2e-9))
r = ws.solve(tstop=80e-15)
```

On the same backend, the results are identical to those of an uninterrupted run. A file is written every 5000 steps and at the end, and it replaces
the previous one only after it is complete. `mp.checkpoint_info("run.h5")` describes a file. Julia and Python can read each other's files. The state of
a magnet has the same methods, and `mp.load_checkpoint` reads it.

## Errors, warnings and interruptions

Incorrect inputs raise `ValueError` or `TypeError` with the message of the Julia package. If a run becomes unstable, it raises `MagnetoPhotonicError`.
Warnings belong to the category `MagnetoPhotonicWarning`, which the module `warnings` can filter.

On Windows, the module `faulthandler` of Python reports each garbage collection of Julia as an access violation, although no error has occurred. The
package therefore switches it off when Julia starts.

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

In such an environment, CUDA, Gmsh and HDF5 are added with `Pkg.add` in Julia.

If a script also uses other Python packages that are based on `juliacall`, an object of `magnetophotonic` should be created first.

## Available only in Julia

- **Functions as input.** Initial fields (`set_initial_field!`), magnetizations that depend on the position, the absorbed power `power(t)` of `evolve!`
  and the objectives of `design_gradient` are functions, which Python cannot pass yet. They are planned for the next stage of the interface.
- **Runs on several processes.** They start from a Julia script, as described in [Restart files and several processes](@ref). `mpi_ranks` is
  therefore absent.
- **Own terms, monitors and energies.** Their methods run within each step and have to be written in Julia.
- **`PrecisionPolicy`.** Python accepts the names `"float64"` and `"mixed"`, as well as `Float64Precision()` and `MixedPrecision()`.
