# Python

The package `magnetophotonic` lets Python scripts and notebooks use the same Julia solvers as MagnetoPhotonic.jl. Julia runs in the Python process
and returns results as NumPy arrays. The first call can take longer while Julia compiles the solver. Passing data between languages and evaluating
callbacks in Python can also add time.

## Installation

Python 3.10 or later is required:

```
pip install magnetophotonic
```

The same version can also be installed from the repository:

```
pip install "magnetophotonic @ git+https://github.com/physarief78/MagnetoPhotonic.jl@v1.0.0#subdirectory=python"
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

The notebook [first_simulation.ipynb](https://github.com/physarief78/MagnetoPhotonic.jl/blob/v1.0.0/python/notebooks/first_simulation.ipynb)
explains this simulation step by step and varies the film and the grid. Two further notebooks switch a magnet with light and design a flat lens. They
require Jupyter, Matplotlib and SciPy. [Examples](@ref) lists them together with five scripts, one of which computes the light scattered by a glass rod
and compares it with the exact series:

![Scattering width of a glass rod between 500 and 700 nm and its angular distribution at 600 nm, where the simulation follows the exact series](assets/python_glass_rod.png)

On cells of 10 nm, the largest error of the scattering width is 0.13 %, and that of the angular distribution is 0.17 % of its maximum.

## Differences from Julia

Names, units and default values are those of the Julia package, so its [guide](@ref "Scenes and media") applies to Python as well. The
[Python reference](@ref) describes every class and function, as does `help(mp.FluxSpectrum)` in Python. The following table lists the differences:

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
| `set_initial_field!(ws, E; H)` | `ws.set_initial_field(E, H=...)` |
| `design_gradient(f, model, θ, settings)`, `moved_mesh(mesh, model, θ, θ′)` | `mp.design_gradient(f, model, settings, parameters=θ)`, `mp.moved_mesh(mesh, model, θ′, parameters=θ)` |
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

## Functions as input

Initial fields, magnetizations, the initial states of magnets and the absorbed power of `state.evolve` can be functions in Python:

```python
def spot(x, y):
    return 0, 0, np.exp(-((x - 1e-6) ** 2 + (y - 1e-6) ** 2) / (0.2e-6) ** 2)

cavity = mp.MaxwellModel(mp.Scene(size=(2e-6, 2e-6)), terms=[mp.LinearMaxwell()])
ws = mp.discretize(cavity, mp.YeeFDTD(dx=20e-9))
ws.set_initial_field(spot)                  # E (V/m) at each position, before the first step

film = mp.MagneticState(cells=10)
heated = film.evolve(2e-12, power=lambda t: 2e22 if t < 50e-15 else 0)      # W/m³
```

The same applies to `VoigtGyrotropy(magnetization=function)` and to `initial=function` of `FourTemperatureLLB`, `DynamicLLG` and `SpinState`. These
functions receive one number for each axis and return three numbers, except for `FourTemperatureLLB`, where they return `"up"` or `"down"`. An error in
such a function appears in Python with its own type and traceback.

Julia calls them for one position after the other, or once in each step of `evolve`, which takes 1 to 3 µs per call. On a grid, each component has its own
positions, so an initial electric field on 128³ cells takes 10 to 20 s. The steps of the run keep their speed.

For larger grids, a function written in Julia avoids this delay. It is accepted wherever a Python function is, and `juliacall` creates it once the first
object of `magnetophotonic` exists: `juliacall.Main.seval("(x, y, z) -> (0, 0, sinpi(x / 2e-6))")`.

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

## Gradients for inverse design

`mp.design_gradient` returns the value of an objective together with its derivatives by all parameters of a design, as described in
[Inverse design](guide/inverse_design.md). The objective is a function in Python, which receives the results of the run:

```python
def layers(density):
    return mp.MaxwellModel(
        mp.Scene([mp.DesignRegion(glass, start=1.2e-6, stop=1.8e-6, density=density)], size=3e-6),
        terms=[mp.LinearMaxwell()],
        sources=[mp.PlaneWavePulse(wavelength=800e-9, duration=8e-15, position=0.8e-6)],
        boundaries=[mp.CPML(thickness=0.4e-6)],
        monitors={"ahead": mp.FluxSpectrum(position=2.2e-6, wavelengths=[700e-9, 800e-9])},
    )

def contrast(r):
    return np.log(r.ahead.flux[1] / r.ahead.flux[0])

design = mp.design_gradient(contrast, layers(np.full(10, 0.5)), mp.YeeFDTD(dx=10e-9), tstop=250e-15)
design.value, design.gradient               # a number and an array with the shape of the density
```

The sizes of shapes on a mesh, and the numbers of the light and of a magnet, are parameters of a function that returns the model. They are a number, an
array, a tuple or a dictionary, and the gradient has the same form:

```python
def rod(p):
    return mp.MaxwellModel(
        mp.Scene([mp.Sphere(glass, center=(0.7e-6, 0.5e-6), radius=p["radius"])], size=(1.2e-6, 1e-6)),
        terms=[mp.LinearMaxwell()],
        sources=[mp.PointDipole(position=(0.2e-6, 0.5e-6), polarization="y", wavelength=600e-9, duration=3e-15, moment=1e-20)],
        monitors={"behind": mp.FieldSpectrum(position=(1.1e-6, 0.5e-6), wavelengths=[600e-9])},
    )

settings = mp.NodalDGTD(mesh=mp.GmshMesher(h_max=0.1e-6), degree=3, boundary="absorbing")
design = mp.design_gradient(lambda r: np.log(np.sum(np.abs(r.behind.E) ** 2)), rod, settings,
                            parameters={"radius": 0.15e-6}, tstop=40e-15)
design.gradient.radius                      # per metre
```

The script `bend_design.py` designs a pattern of 2500 cells that guides light around a corner. Its search consists of a few lines of NumPy. After 40 steps,
which take three minutes on a processor with six cores, the pattern transmits 99.5 % of the light:

![Transmission of the bend during the search, and the field of the final pattern, in which the light leaves the square through the upper guide](assets/python_bend.png)

The solver propagates gradients through the simulation with its adjoint. For a Python objective, the package estimates the derivative
with respect to each real and imaginary component of the differentiable monitor outputs using extrapolated centred differences. A change to several
components at once can cancel, so it checks each component separately, even when the objective reads only a few samples. This repeats the
objective evaluation without rerunning the simulation. For long traces, an objective written in Julia, such as
`"r -> log(r.ahead.flux[2] / r.ahead.flux[1])"`, lets the package use automatic differentiation. Its indices count from 1.

Use a deterministic objective that is smooth at the current design. A maximum, such as `np.max(r.ahead.flux)`, is suitable as well, because the package
repeats differences that do not converge at shorter distances. An objective that rounds its result, calculates in single precision or contains random
numbers causes a warning. A warning cannot catch every discontinuity, so check important gradients against a change in the design.

Like `state.evolve`, `mp.design_gradient` runs in a single call, which Ctrl-C interrupts at its end.

## Graphics cards

NVIDIA cards are available for runs, for restarted runs, for gradients and for the states of magnets:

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

A file contains the names of the functions in a model, and the model of the continued run has to use the same names. Whether their code has changed is not
checked.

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
[juliacall](https://juliapy.github.io/PythonCall.jl/stable/juliacall/) before Python starts. Install MagnetoPhotonic and PythonCall in that environment.
The PythonCall version must match the installed `juliacall` version exactly. Even a different patch version can prevent Julia from starting.

```
PYTHON_JULIACALL_EXE=/path/to/julia
PYTHON_JULIACALL_PROJECT=/path/to/environment
```

In such an environment, CUDA, Gmsh and HDF5 are added with `Pkg.add` in Julia.

If a script also uses other Python packages that are based on `juliacall`, an object of `magnetophotonic` should be created first.

## Available only in Julia

- **Runs on several processes.** They start from a Julia script, as described in [Restart files and several processes](@ref). `mpi_ranks` is
  therefore absent.
- **Own terms, monitors and energies.** Their methods run within each step and have to be written in Julia.
- **`PrecisionPolicy`.** Python accepts the names `"float64"` and `"mixed"`, as well as `Float64Precision()` and `MixedPrecision()`.
