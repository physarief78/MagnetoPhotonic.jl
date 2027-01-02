# Developer guide

A model is a list of terms, to which user-defined terms can be added. This page develops a term, a monitor and an energy, and then describes how the
package is organized and tested.

The names on this page are public and remain valid throughout version 1. They are extended with the module name as a prefix, as in
`MagnetoPhotonic.apply_term!`.

## A term

A term is a small struct that contains SI values. [`MagnetoPhotonic.instantiate_term`](@ref) converts it into a state whose arrays are in the units of
the solver, and [`MagnetoPhotonic.apply_term!`](@ref) advances this state in one phase of the step.

The following term adds the loss due to a conductivity σ between two positions on a line in vacuum, ``∂_t \mathbf E = ∇×\mathbf H - σ\mathbf E/ε_0``.
It evaluates E at the end of the step, which is stable for any σ:

```@example term
using MagnetoPhotonic, Printf
using MagnetoPhotonic: AbstractTerm, EStep, Rate, ElectricField, internal, si, ε₀
import MagnetoPhotonic as MP

struct Conductor <: AbstractTerm
    σ::Float64                                     # S/m
    from::Float64                                  # m
    to::Float64
end

struct ConductorState{A}
    rate::A                                        # σ/ε₀ at each site of E, in the units of the solver
end

MP.acts_on(::Conductor) = (EStep(),)               # after the curl has advanced E

function MP.validate_term(c::Conductor, model, grid)
    length(model.scene.size) == 1 || throw(ArgumentError("a Conductor needs a 1D scene"))
    return nothing
end

function MP.instantiate_term(c::Conductor, grid, ctx)
    T = MP.field_type(ctx.precision)
    x = grid.axes[1].nodes_si                      # Eʸ and Eᶻ of a 1D grid sit at the nodes
    rate = [c.from ≤ x[i] ≤ c.to ? T(internal(ctx.units, c.σ / ε₀, Rate())) : zero(T) for i in eachindex(x)]
    return ConductorState(MP.to_device(ctx.backend, rate))
end

function MP.apply_term!(s::ConductorState, ws, ::EStep, info)
    ws.E ./= 1 .+ s.rate .* info.dt
    return nothing
end
nothing # hide
```

Since `ws.E` has the size (Nˣ, Nʸ, Nᶻ, 3), the vector `rate` acts along x on all components. The term is written as a broadcast and therefore also
runs on a graphics card.

## A monitor

A monitor inspects the fields after every step and reports its result in SI units:

```@example term
struct PeakField <: MP.AbstractMonitor end
struct PeakFieldState
    peak::Base.RefValue{Float64}
end

MP.instantiate_monitor(::PeakField, grid, ctx) = PeakFieldState(Ref(0.0))
MP.sample!(s::PeakFieldState, ws) = (s.peak[] = max(s.peak[], maximum(abs, ws.E)); nothing)
MP.result(s::PeakFieldState, ws) = (; peak = si(ws.units, s.peak[], ElectricField()))
nothing # hide
```

## Using the term and the monitor

Light transmitted through a sheet whose thickness d is much smaller than the wavelength has the amplitude ``1/(1 + σ d Z_0/2)``:

```@example term
σ, d = 5e5, 4e-9
through(terms...) = begin
    model = MaxwellModel(Scene(size = 4e-6); terms = (LinearMaxwell(), terms...), boundaries = (MurBoundary(),),
        sources = (PlaneWavePulse(wavelength = 800e-9, duration = 5e-15, position = 1e-6),),
        monitors = (ahead = FluxSpectrum(position = 3e-6, wavelengths = [800e-9]), largest = PeakField()))
    solve!(discretize(model, YeeFDTD(dx = 1e-9, courant = 1.0); verbose = false); tstop = 80e-15)
end
with, without = through(Conductor(σ, 2e-6, 2e-6 + 0.9d)), through()
@printf("transmitted amplitude %.4f, thin sheet %.4f\n", sqrt(with.ahead.flux[1] / without.ahead.flux[1]), 1 / (1 + σ * d * 376.730 / 2))
@printf("largest field %.3f V/m\n", with.largest.peak)
```

## Order, clocks and couplings

A term may read quantities that another term writes. The package determines the order of the terms from the following traits:

| Trait | Meaning |
|:--|:--|
| [`MagnetoPhotonic.acts_on`](@ref) | the phases in which the term runs |
| [`MagnetoPhotonic.provides`](@ref) | names of the quantities it writes, whose arrays [`MagnetoPhotonic.provided`](@ref) returns |
| [`MagnetoPhotonic.needs`](@ref) | names it reads, or [`MagnetoPhotonic.Lagged`](@ref)`(name)` for the value of the last step |
| [`MagnetoPhotonic.clock`](@ref) | every step, or every n-th |

On a Yee grid, [`DispersivePoles`](@ref) provides `:absorbed_power`. A heat model can request this quantity and in turn provide a factor for the
damping, which `DispersivePoles(damping_scale = :name)` reads one step later. `test/toy_electron_heat.jl` implements such a model in 65 lines. A cycle
of couplings requires one `Lagged` link.

On a mesh, most terms run in every Runge–Kutta stage ([`MagnetoPhotonic.RKStage`](@ref)) and add their rates to the register. Slow local processes can
be deferred to the end of the step, as described at [`MagnetoPhotonic.runs_in_stages`](@ref).

## Energy, restart files and several processes

- **Energy.** If a term defines [`MagnetoPhotonic.term_energetics`](@ref) and sets [`MagnetoPhotonic.reports_energy`](@ref), the
  [`EnergyLedger`](@ref) verifies it to rounding error. Without these definitions, a ledger rejects any term that changes fields within its box.
- **Restart files.** Numeric arrays and mutable numbers of a state are saved automatically. Any other content requires
  [`MagnetoPhotonic.checkpoint_state`](@ref) and [`MagnetoPhotonic.restore_checkpoint_state!`](@ref).
- **Several processes.** A term runs on one process until [`MagnetoPhotonic.supports_ranks`](@ref) is defined for it. This definition is appropriate
  only if the term is correct on a part of the grid with ghost cells. A term that stores a local history also requires a `rank_layout`, an internal
  function that may still change.

## A magnetic energy

A new magnetic energy requires a single formula. The example below defines a cubic anisotropy for [`DynamicLLG`](@ref) and [`SpinState`](@ref):

```@example term
struct CubicAnisotropy <: MP.MagneticEnergy
    K::Float64                                     # J/m³
end
MP.energy_density(e::CubicAnisotropy, m, M_s) = e.K * (m[1]^2 * m[2]^2 + m[2]^2 * m[3]^2 + m[3]^2 * m[1]^2)

state = SpinState(saturation = 8e5, damping = 0.1, cell = 5e-9, energies = (CubicAnisotropy(5e4),), initial = (0.5, 0.2, 1.0))
evolve!(state, 5e-9; step = 1e-13)
round.(fields(state).m[:, 1]; digits = 3)          # the nearest easy axis
```

## Organization of the code

| Folder | Content |
|:--|:--|
| `src/core` | units, precision, devices, restart files, performance reports |
| `src/materials`, `src/geometry` | media, shapes, scenes |
| `src/terms`, `src/monitors` | everything that a model can hold |
| `src/fdtd`, `src/dgtd`, `src/hybrid` | the solvers |
| `src/ports` | guided modes |
| `src/design` | derivatives |
| `src/parallel` | runs on several processes |
| `ext` | CUDA, Gmsh, HDF5, MPI, Unitful |

User-defined terms can safely read `ws.E`, `ws.H`, `ws.grid`, `ws.units`, `ws.n` and `ws.t` of a [`MagnetoPhotonic.YeeWorkspace`](@ref), and `ws.q`,
`ws.mesh`, `ws.units`, `ws.n` and `ws.t` of a [`MagnetoPhotonic.DGWorkspace`](@ref). All other fields may change.

The kernels are written with KernelAbstractions.jl and run on every backend. A step allocates no memory, which `test/quality.jl` verifies.

## Tests

The test suite consists of parts that can be run separately:

```
julia --project -e "using Pkg; Pkg.test(test_args = [\"yee\", \"quality\"])"
```

All parts are listed in `test/runtests.jl`. The tests with Gmsh are located in `test/gmsh`, and those with actual MPI processes in `test/mpi`. To run
the parts on a graphics card, set `MP_TEST_BACKEND=cuda` in an environment that contains CUDA.jl.

The Python package has tests of its own. They compare each class and complete simulations with Julia, and they also run the notebooks:

```
pip install -e "python[test,examples]"
python -m magnetophotonic --add gmsh hdf5
pytest python
```

The page [Python reference](@ref) is generated from the docstrings of the Python package. After a change of a docstring or a signature,
`python docs/python_reference.py` writes it again. The notebooks are stored with their outputs, so they have to be run from the first to the last cell before a
change is committed.

GitHub runs the Julia tests on Linux and the Python tests on Linux and Windows. Both also run on a Mac with an Apple processor after each change of
`main` and on request, since GitHub has few such computers. The installation jobs also build and install a wheel.
On a branch or pull request they pair that wheel with the Julia source from the same checkout, even before the release tag exists.
On a tag they check that the wheel names this exact tag and let it fetch the Julia package as it would for a user.

This site is built with the following commands:

```
julia --project=docs -e "using Pkg; Pkg.instantiate()"
julia --project=docs docs/make.jl
```

All examples on the site are executed during the build.
