# Coming from v0.3.0

Version 1 is a new code. Scripts written for v0.3.0 do not run with it, and it cannot read the restart files of that version.

**The research paper on switching and readout in a Si₃N₄/GdFeCo waveguide is based on v0.3.0.** To reproduce its results, install that version:

```julia
using Pkg
Pkg.add(url = "https://github.com/physarief78/MagnetoPhotonic.jl", rev = "v0.3.0")
```

The tag [`v0.3.0`](https://github.com/physarief78/MagnetoPhotonic.jl/tree/v0.3.0) contains the scripts of the paper together with their description,
and an archived copy is available on [Zenodo](https://doi.org/10.5281/zenodo.24913992).

## One simulation in both versions

Version 0.3.0:

```julia
p = FDTDParams()
pulse = GaussianPulse(; amplitude = 1.0, tau = 4e-15, t0 = 16e-15, omega = 2pi * p.c0 / 800e-9)
sim = Simulation(; cell = (4e-6,), dx = 10e-9, dimension = 1,
                 sources = [PointSource(pulse, :Ez, 2e-6)], boundary = PML(20), courant = 0.5)
mon = PointMonitor(:Ez, 3e-6)
run!(sim; until = 120e-15, monitors = [mon])
mon.values
```

Version 1:

```@example migration
using MagnetoPhotonic

model = MaxwellModel(Scene(size = 4e-6);
    terms = (LinearMaxwell(),),
    sources = (PlaneWavePulse(wavelength = 800e-9, duration = 4e-15, position = 1e-6, polarization = :z),),
    boundaries = (CPML(thickness = 0.4e-6),),
    monitors = (; probe = FieldTrace(position = 3e-6, component = :Ez)))
ws = discretize(model, YeeFDTD(dx = 10e-9); verbose = false)
r = solve!(ws; tstop = 120e-15)
maximum(abs, r.probe.values)
```

## Correspondence of names

| Version 0.3.0 | Version 1 |
|:--|:--|
| `Simulation` | [`MaxwellModel`](@ref), then [`discretize`](@ref) |
| `run!(sim; until)` | [`solve!`](@ref)`(ws; tstop)` |
| `Scene`, `add_shape!` | [`Scene`](@ref), [`add!`](@ref) |
| `Waveguide`, `cosine_bend`, `PolygonShape` | [`Strip`](@ref), [`cosine_bend`](@ref), [`Polygon`](@ref) |
| `DLPole`, `create_pole` | [`Drude`](@ref), [`Lorentz`](@ref) in a [`Medium`](@ref) |
| `PML(cells)` | [`CPML`](@ref)`(thickness = …)` in metres |
| `PEC()` | no boundary |
| `PlaneSource`, `PointSource` | [`PlaneWavePulse`](@ref), [`PointDipole`](@ref) |
| `ModeSource`, `solve_waveguide_mode` | [`ModeSource`](@ref) on a [`ModePort`](@ref), [`guided_modes`](@ref) |
| `PointMonitor`, `FluxMonitor`, `DFTMonitor` | [`FieldTrace`](@ref), [`FluxSpectrum`](@ref), [`FieldSpectrum`](@ref) |
| `FerrimagnetParameters`, `ferrimagnet` | [`Ferrimagnet`](@ref) in a [`FourTemperatureLLB`](@ref) |
| `MagnetoOpticModel` | [`VoigtGyrotropy`](@ref), and an `omega_c` in the poles |
| `Relax` phase, `relax_step!` | [`magnetic_state`](@ref), then [`evolve!`](@ref) |
| `Probe` phase, `run_pump_probe_sim` | a second model with `VoigtGyrotropy(magnetization = state)` |
| `save_hdf5_state`, `load_hdf5_state` | [`save_checkpoint`](@ref), [`resume_from`](@ref) |
| `compute_type = Float32` | `precision = `[`MixedPrecision`](@ref)`()` |
| `CUDABackend()` of this package | `CUDABackend()` of CUDA.jl |

The script `examples/switch_and_read.jl` demonstrates the entire sequence in version 1: a pump pulse switches a film, the film relaxes, and a probe
pulse reads it.

## Changes in conventions

- **Sign of the time dependence.** All spectra use ``e^{+iωt}``, and loss corresponds to Im ε > 0. Since version 0.3.0 used both signs, phases and the
  sign of Im ε may be reversed.
- **Precision.** Double precision is the default on every backend, whereas version 0.3.0 computed in single precision on a graphics card.
- **Absorbing layers.** Their thickness is given in metres, and they lie inside the scene.
- **Spectra.** The wavelengths are chosen before the run.
- **μ₀.** The value is that of CODATA 2022, which differs from 4π × 10⁻⁷ by 5.5e-10.

## Changes in the physics

The following corrections alter the results for a magnet:

- **Anisotropy energy.** The energy that the spins release now heats them. In v0.3.0 it was subtracted from their heat, in violation of energy
  conservation. The effect was small: in four test pulses it amounted to at most 0.04 K, and to 1.3e-4 in the magnetization.
- **Noise.** Its strength is now that of thermal equilibrium. At 300 K, the transverse variance in v0.3.0 was about 1.2 times this value.
- **Motion near full order.** In v0.3.0 the magnetization ceased to move altogether near full order, so a cold magnet remained static. In version 1
  only the growth of its length stops, and its direction can change freely. Together with the corrected noise, this shifts the threshold at which
  single cells switch.
- **Magnetic cells.** They are separate boxes and no longer depend on the grid.

## Features no longer included

Version 1 contains no plotting, no video output and no predefined device layouts. Since all results are plain arrays, any plotting package can be
used. The fits for Si₃N₄, SiO₂ and GdFeCo are not built in and have to be defined as shown in [Scenes and media](@ref).
