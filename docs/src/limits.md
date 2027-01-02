# Numerical limits

This page describes the cases in which results require particular care, the checks that the package performs automatically, and the effects that it
does not model.

## Absorbing layers

A [`CPML`](@ref) absorbs light at normal incidence almost completely. Light that travels along the layer, in contrast, penetrates only a short
distance and is partly returned. In the continuum, the power reflected at the angle θ from the normal is ``R^{2\cos θ}``, where R is the `reflection`
of the layer. The computed values are as follows:

| | 0° | 45° | 60° | 75° | 80° |
|:--|:--|:--|:--|:--|:--|
| Continuum, R = 1e-8 | 1e-16 | 5e-12 | 1e-8 | 7e-5 | 2e-3 |
| Yee, 0.4 µm | 3e-12 | 2e-12 | 1e-12 | 6e-7 | 6e-5 |
| Yee, 0.8 µm | 1e-14 | 7e-15 | 2e-10 | 9e-6 | 4e-4 |
| DG, 0.4 µm | 2e-12 | 2e-11 | 7e-10 | 2e-5 | 8e-4 |
| DG, 0.8 µm | 4e-17 | 1e-13 | 1e-9 | 3e-5 | 8e-4 |
| Continuum, R = 1e-16 | 1e-32 | 2e-23 | 1e-16 | 5e-9 | 3e-6 |
| Yee, 1.6 µm, R = 1e-16 | 2e-16 | 1e-16 | 5e-17 | 8e-11 | 1e-7 |
| DG, 1.6 µm, R = 1e-16 | 3e-20 | 6e-17 | 7e-17 | 2e-9 | 1e-6 |

The values are fractions of the incident power at 800 nm, for cells of 20 nm and elements of 0.1 µm with degree 4. They were computed with
`validation/absorbing_layers.jl`.

The default layer is thus reliable up to about 60°. Larger angles require both a smaller `reflection` and a thicker layer. Increasing the thickness
alone brings no improvement, because the default `reflection` then sets the limit.

Three further points apply to meshes:

- **Thin layers.** A layer needs a sufficient number of nodes across its thickness: for the default grading, degree × thickness / element width has to
  be at least 8. `discretize` issues a warning below this value.
- **Overlapping layers in 3D.** Where strong layers overlap at edges and corners, the fields can grow. `discretize` warns if the layers are too strong
  for their elements. Possible remedies are a thicker layer, smaller elements across it, or a larger `reflection`.
- **Fields inside the layer at the start.** If [`set_initial_field!`](@ref) places a field within a layer, slow growth can result, and initial fields
  should therefore be kept outside the layers. For a layer along one axis, the combination of `alpha > 0` and `pml_initialization = :normal` removes
  the growth.

The layers are also limited at low frequencies, since they absorb neither a static field nor the near field of a structure. A distance of about half a
wavelength between a layer and any scattering object is recommended.

On a mesh, dispersive media and magnets have to remain outside the layers. On a Yee grid they may extend through them.

## Curved metals on a Yee grid

With averaged cells, a curved metal surface absorbs too much light: 1.4 to 5 times the correct amount for a gold rod, and 25 times for a gold sphere
at 750 nm. `discretize` issues a warning in such cases. Whole cells (`whole_cell_metals = true`) absorb less, but their staircase surface shifts the
resonances towards the red, by 25 nm for a gold sphere on cells of 5 nm. For curved metals, a mesh or the hybrid solver is therefore preferable, as
explained in [Choosing a solver](@ref).

At right-angled corners of a metal with ε between −3 and −1/3, every solver converges very slowly because the field is unbounded there. Such corners
should be rounded; otherwise, the element size should be reported together with the result.

## Meshes

- **Loss.** A coarse mesh absorbs light, as the table for guides in [Sources, boundaries and monitors](@ref) shows. In an [`EnergyLedger`](@ref), this
  loss appears as dissipation of `LinearMaxwell`.
- **Weak components at a single point.** A [`FieldTrace`](@ref) reads one node of one element and is subject to the error of that element. A Faraday
  or Kerr angle should therefore be obtained from the median of several points. In a test with a film of 8 nm, one point in six deviated by 0.0003°,
  whereas the others were accurate to 0.00001° or better. This procedure is implemented in `validation/thin_film.jl`.
- **Agreement between mesh and scene.** Each element is checked at its integration points. In a user-supplied mesh, a particle smaller than the
  distance between these points can escape the check.
- **Surfaces of sources and monitors.** These surfaces consist of straight faces and cannot cross a curved interface.
- **Refinement and the initial mesh.** Refinement retains the shape of the first mesh. With 12 elements around a gold sphere, an error of 4e-4 in the
  scattered light and 2e-3 in the absorbed light remains at any tolerance.
- **Reproducibility.** A minute change in a dimension can alter the number of elements. To repeat a run exactly, the mesh should be saved.

## Time

- **Duration of the run.** Spectra are incorrect as long as light remains in the scene. The package gives no warning of this, except in
  [`design_gradient`](@ref), which reports `unsettled`.
- **Time step.** The step follows from stability. With default settings, the error in time is usually far smaller than the error in space. For long
  runs, this can be verified by repeating one of them with a smaller `courant`.

## Precision

Fields in single precision carry about seven digits. A Kerr angle of 0.001° or an absorption of 1e-4 is a small difference between large numbers and
should be verified in double precision.

Runs on the processor and on a graphics card agree to rounding error but are not identical bit for bit. Restarts on the same backend are identical.

## Magnets

- The **switching rule** of [`FourTemperatureLLB`](@ref) is calibrated to experiments on GdFeCo. As long as the spins of a switched cell
  remain above the Curie temperature, it holds the TM sublattice at about half of its saturation, although a real film would lose its magnetization.
  The state during this time should not be interpreted.
- The magnetic cells of a [`FourTemperatureLLB`](@ref) exchange neither heat nor magnetization, and domain walls consequently do not move.
- [`DynamicLLG`](@ref) starts from zero field. The stray field of an initial magnetization that varies in space is therefore absent from the run,
  while that of a uniform magnetization can be specified through the `demagnetization` factors.
- With noise, the fluctuations of each sublattice of a [`Ferrimagnet`](@ref) have the correct strength at equilibrium, whereas the joint equilibrium
  of the two is approximate.

## Effects that are not modelled

- magnetic permeability other than that of vacuum, with the exception of a [`DynamicLLG`](@ref);
- permittivity tensors other than that of a magnetized medium;
- nonlinear optics, such as second-harmonic generation and the Kerr nonlinearity, and optical gain;
- electron transport and the nonlocal response of metals;
- particles on a substrate illuminated by a [`HuygensSurfaceSource`](@ref), whose surface has to lie in a single medium.

## Hardware

The package is tested on processors under Linux, Windows and macOS, and on NVIDIA graphics cards. Support for other cards is planned. The extent of
the tests with MPI is described in [Restart files and several processes](@ref).
