# Python reference

This page lists the classes and functions of the Python package `magnetophotonic`, which is described in [Python](@ref). In an interactive session,
`help(mp.FluxSpectrum)` shows the same text. All quantities are in SI units. A parameter without a stated default that is marked as optional uses the
default of the Julia package.

## Media in Python

### `CriticalPoint`

```python
mp.CriticalPoint(*, amplitude, phase, omega, gamma)
```

An interband transition (Etchegoin et al. 2006; Vial and Laroche 2008).

χ(ω) = A Ω \[exp(iφ)/(Ω − ω − iΓ) + exp(−iφ)/(Ω + ω + iΓ)\]

Parameters:

- `amplitude` (float): A, without a unit.
- `phase` (float): φ (rad).
- `omega`, `gamma` (float): Ω and Γ (rad/s).

### `Drude`

```python
mp.Drude(*, omega_p, gamma, omega_c=None)
```

Free electrons, with the susceptibility χ(ω) = −ωₚ² / (ω² + iγω) for fields ∝ exp(−iωt).

Parameters:

- `omega_p`, `gamma` (float): Plasma frequency and damping rate (rad/s).
- `omega_c` (float, optional): Cyclotron frequency (rad/s), which acts together with a `VoigtGyrotropy` term only.

### `Lorentz`

```python
mp.Lorentz(*, delta_eps, omega_0, gamma, omega_c=None)
```

Bound electrons, with the susceptibility χ(ω) = Δε ω₀² / (ω₀² − ω² − iγω).

Parameters:

- `delta_eps` (float): Contribution to the static permittivity.
- `omega_0`, `gamma` (float): Resonance frequency and damping rate (rad/s).
- `omega_c` (float, optional): Cyclotron frequency (rad/s), which acts together with a `VoigtGyrotropy` term only.

### `Medium`

```python
mp.Medium(name, *, eps_inf=None, poles=())
```

A material with the instantaneous permittivity `eps_inf` and any number of poles.

The name identifies the medium. Two media with the same name have to be identical.

Parameters:

- `name` (str)
- `eps_inf` (float, optional): Permittivity at frequencies far above all poles (default 1).
- `poles` (sequence of Drude, Lorentz and CriticalPoint, optional)

### `permittivity`

```python
mp.permittivity(medium, omega, magnetization=None)
```

The complex relative permittivity of a medium at the angular frequency `omega` (rad/s).

`omega` is a number or an array, and the result has its shape. With a `magnetization` (three components, in
units of the one to which `omega_c` refers), the result is the 3 × 3 tensor of the magnetized medium, in the
last two dimensions. The imaginary part is positive in an absorbing medium.

## Scenes and shapes in Python

### `Box`

```python
mp.Box(medium, *, start, stop)
```

The box between the opposite corners `start` and `stop` (m), with one coordinate for each axis of the scene.

### `Cylinder`

```python
mp.Cylinder(medium, *, center, radius, axis=None, height=None)
```

A circular cylinder along `axis` in a 3D scene, centred at `center` and of the given `radius` and `height` (m).

By default, the axis is "z" and the height is unlimited.

### `DesignRegion`

```python
mp.DesignRegion(medium, *, start, stop, density, radius=None, steepness=None)
```

A box that a medium fills partially, with the local fraction ρ between 0 and 1.

At each point the permittivity is ρ ε\_medium + (1 − ρ) ε\_below, where ε\_below belongs to the shapes added before.
The region is available with `YeeFDTD`.

Parameters:

- `medium` (Medium)
- `start`, `stop` (sequence of floats): Opposite corners (m).
- `density` (array): Values from 0 to 1 at the centres of equal cells, with one dimension for each axis of the scene. An axis with a single value carries a uniform pattern, as if etched through a layer.
- `radius` (float, optional): Radius (m) over which neighbouring values are averaged, which removes finer details.
- `steepness` (float, optional): Strength with which the averages are driven towards 0 and 1 (default 0, no change).

`DesignRegion.fraction` (attribute): ρ at the centres of the cells, after averaging and steepening.

### `Polygon`

```python
mp.Polygon(medium, *, points, axis=None, start=None, stop=None)
```

The area inside a closed line, which in a 3D scene is the cross-section of a prism along `axis`.

Parameters:

- `medium` (Medium)
- `points` (array of the shape (n, 2)): The corners (m), in either sense of rotation. In 3D, they contain the coordinates along the two axes across the prism, in the order x, y, z.
- `axis` (str, optional): Direction of the prism (default "z").
- `start`, `stop` (float, optional): Ends of the prism along `axis` (m), by default unlimited.

### `Scene`

```python
mp.Scene(shapes=(), *, size, background=None)
```

The computational domain, which extends from 0 to `size` along each axis.

Where shapes overlap, the shape added last takes precedence. A `DesignRegion` is an exception, because it mixes
with the shapes below it.

Parameters:

- `shapes` (sequence of shapes, optional): The shapes in the order in which they are added.
- `size` (float or sequence of 1 to 3 floats): Extent along x, y and z (m). Its length is the number of dimensions, and a number stands for 1D.
- `background` (Medium, optional): The medium outside all shapes (default vacuum).

```python
Scene.add(shape)
```

Add one shape on top of the others, and return the scene.

### `Scene1D`

```python
mp.Scene1D(shapes=(), *, length, background=None)
```

A scene with the single axis x, which extends from 0 to `length` (m).

```python
Scene1D.add(shape)
```

Add one shape on top of the others, and return the scene.

### `Slab`

```python
mp.Slab(medium, *, start, stop, axis=None)
```

The layer between `start` and `stop` (m) along `axis`, unbounded along the other axes.

### `Sphere`

```python
mp.Sphere(medium, *, center, radius)
```

A sphere in a 3D scene, or a disk in a 2D scene, with the given `center` and `radius` (m).

### `Strip`

```python
mp.Strip(medium, *, path, width, axis=None, start=None, stop=None)
```

A waveguide of constant or varying width along a path.

Parameters:

- `medium` (Medium)
- `path` (array of the shape (n, 2)): Points of the centre line (m). `cosine_bend` and `circular_bend` supply those of bends, and `numpy.vstack` joins several pieces.
- `width` (float or sequence of n floats): One width (m), or one for each point of the path.
- `axis`, `start`, `stop`: Direction and ends of the prism in a 3D scene, as for a `Polygon`.

### `circular_bend`

```python
mp.circular_bend(center, radius, start, stop, *, segments=None)
```

The points (m) of an arc about `center`, from the angle `start` to the angle `stop` (rad).

The result has the shape (n, 2). By default, one segment covers at most 0.05 rad.

### `cosine_bend`

```python
mp.cosine_bend(start, stop, *, segments=None)
```

The points (m) of an S-bend from `start` to `stop`, as an array of the shape (n, 2).

The bend begins and ends along the first coordinate and therefore continues straight guides without a kink. Its
second coordinate follows a cosine in `segments` pieces (default 60).

## Models and terms in Python

### `DispersivePoles`

```python
mp.DispersivePoles(*, damping_scale=None)
```

The pole currents of every dispersive medium in the scene.

`damping_scale` names a quantity of another term that multiplies the damping of the poles. This coupling is
available on Yee grids.

### `LinearMaxwell`

```python
mp.LinearMaxwell()
```

Maxwell's curl equations with the instantaneous permittivity of each medium.

### `MaxwellModel`

```python
mp.MaxwellModel(scene, *, terms, sources=(), boundaries=(), monitors=None)
```

The physics of a simulation in SI units, independent of any grid or mesh.

Parameters:

- `scene` (Scene)
- `terms` (sequence of terms): The equations to be solved. They have to include one `LinearMaxwell()`, and dispersive media additionally require `DispersivePoles()`.
- `sources`, `boundaries` (sequence, optional)
- `monitors` (dict, optional): The monitors under freely chosen names, for example `{"transmitted": FluxSpectrum(...)}`. The results of a run appear under the same names.

### `VoigtGyrotropy`

```python
mp.VoigtGyrotropy(*, magnetization=None)
```

The magneto-optic response of media whose poles have a cyclotron frequency `omega_c`.

The magnetization rotates the current of each pole about itself, without doing work.

Parameters:

- `magnetization` (three floats, function, MagneticState or SpinState, optional): A magnetization that remains fixed, in units of the one to which `omega_c` refers: uniform, a function of the position (m, one argument for each axis of the scene) that returns three numbers, or the state of a magnet. On a mesh in 2D, it has to point along z. By default, the magnetization is that of the `FourTemperatureLLB` or `DynamicLLG` in the same model, and follows its changes.

## Light in Python

### `GaussianBeam`

```python
mp.GaussianBeam(*, wavelength, duration, direction, polarization, waist, focus, amplitude=None, delay=None)
```

A focused pulse for a `HuygensSurfaceSource`, which satisfies Maxwell's equations for any degree of focusing.

Parameters:

- `wavelength`, `duration`, `direction`, `polarization`: As for a `PlaneWave`.
- `waist` (float): Radius at the focus at which the electric field has decreased to 1/e (m).
- `focus` (sequence of floats): Position of the focus (m).
- `amplitude` (float, optional): Peak electric field at the focus (V/m, default 1).
- `delay` (float, optional): Time at which the peak passes the focus (s). By default, the beam enters the region six durations after the start.

### `HuygensSurfaceSource`

```python
mp.HuygensSurfaceSource(wave, *, box=None, sphere=None, position=None, axis=None)
```

Introduces a `PlaneWave` or a `GaussianBeam` into one region of the scene.

The region contains the total field, and the rest of the scene contains only the scattered field. Give one of
`box`, `sphere` and `position`. The surface has to lie in one medium without poles and outside absorbing layers.

Parameters:

- `wave` (PlaneWave or GaussianBeam)
- `box` (pair of corners): `((x0, ...), (x1, ...))` (m).
- `sphere` ((center, radius)): A sphere, or a circle in 2D, with `NodalDGTD` (m).
- `position` (float): Plane through which the wave enters (m). The other axes have to be periodic.
- `axis` (str, optional): Normal of that plane (default "x").

### `ModePort`

```python
mp.ModePort(*, position, axis=None, direction=None, modes=None, window=None, index=None)
```

The cross-section of a waveguide, for a `ModeSource` and an `SParameterMonitor`.

Parameters:

- `position` (float): Plane of the port (m).
- `axis` (str, optional): Direction of the guide (default "x").
- `direction` ({1, -1}, optional): 1 if the device lies at larger coordinates (default), −1 if it lies at smaller ones.
- `modes` (int, optional): Number of modes (default 1).
- `window` (pair, optional): Part of the plane that belongs to the port: two numbers in 2D, two corners in 3D (m).
- `index` (float, optional): Effective index around which the modes are selected, by default the largest index of a transparent medium in the port.

### `ModeSource`

```python
mp.ModeSource(port, *, wavelength, duration, mode=None, power=None, delay=None)
```

Launches a pulse of one guided mode at a `ModePort`, towards the device.

Parameters:

- `port` (ModePort)
- `wavelength`, `duration` (float): Central wavelength (m) and duration (s).
- `mode` (int, optional): Number of the mode, counted from 1 (default).
- `power` (float, optional): Mean power at the peak of the pulse (W, or W/m in 2D; default 1).
- `delay` (float, optional)

### `PlaneWave`

```python
mp.PlaneWave(*, wavelength, duration, direction, polarization, amplitude=None, delay=None, origin=None)
```

A plane-wave pulse in any direction, for a `HuygensSurfaceSource`.

Parameters:

- `wavelength`, `duration` (float): Central wavelength in vacuum (m) and duration (s).
- `direction` (str or sequence of floats): An axis, or a vector of any length.
- `polarization` (str or sequence of numbers): An axis, or a vector, of which the component across `direction` is used. A complex vector produces elliptically polarized light, for example `(0, 1, 1j)` for propagation along x.
- `amplitude` (float, optional): Peak electric field (V/m, default 1).
- `delay` (float, optional)
- `origin` (sequence of floats, optional): Point that the peak passes at the time `delay` (m), by default the point of the region that the wave reaches first.

### `PlaneWavePulse`

```python
mp.PlaneWavePulse(
    *, wavelength, duration, position, axis=None, polarization=None, amplitude=None, delay=None,
    box=None, sphere=None
)
```

A Gaussian plane-wave pulse that travels towards the positive end of `axis` in vacuum.

The total field is present in a region of the scene, and only the scattered field outside it. The region begins
at the plane `position`, or consists of a `box` or a `sphere`.

Parameters:

- `wavelength`, `duration` (float): Central wavelength (m) and duration (s).
- `position` (float): Plane that the peak passes at the time `delay` (m).
- `axis`, `polarization` (str, optional): Direction of propagation (default "x") and of the electric field (default "y").
- `amplitude` (float, optional): Peak electric field (V/m, default 1).
- `delay` (float, optional)
- `box` (pair of corners, optional): Total-field region `((x0, ...), (x1, ...))` (m).
- `sphere` ((center, radius), optional): Total-field region of a 3D scene with `NodalDGTD` (m).

### `PointDipole`

```python
mp.PointDipole(*, position, polarization=None, wavelength, duration, moment, delay=None)
```

A point electric dipole with a Gaussian pulse of its moment.

Parameters:

- `position` (float or sequence of floats): Location (m).
- `polarization` (str, optional): Axis of the moment (default "z").
- `wavelength`, `duration` (float): Central wavelength (m) and duration (s).
- `moment` (float): Peak moment (C m in 3D, C in 2D, C/m in 1D).
- `delay` (float, optional)
- `The radiated power should be obtained from a `FluxSpectrum` around the dipole. `dipole_spectrum` returns the`
- `corresponding value in a uniform medium.`

### `dipole_spectrum`

```python
mp.dipole_spectrum(dipole, wavelengths, *, index=None)
```

The energy that a `PointDipole` radiates in a uniform medium, at each of the `wavelengths` (m).

The unit is that of a `FluxSpectrum`, so a flux divided by this value is a Purcell factor. `index` is the
refractive index of the medium (default 1).

### `incident_spectrum`

```python
mp.incident_spectrum(wave, wavelengths, *, index=None)
```

The energy of a wave through a unit area across its direction, at each of the `wavelengths` (m).

The unit is that of a `FluxSpectrum` per m², so a flux divided by this value is a cross-section. `index` is the
refractive index of the surrounding medium (default 1).

## Boundaries in Python

### `BlochPeriodic`

```python
mp.BlochPeriodic(wave=None, *axes, x=None, y=None, z=None, index=None)
```

Periodic boundaries with a phase between neighbouring cells, for waves at an angle to the axis.

The components of the wavevector are either given directly, as in `BlochPeriodic(x=2e6)`, or obtained from a
`PlaneWave`, as in `BlochPeriodic(wave, "x")`. The fields are complex in this case, and their real part is the
physical field.

Parameters:

- `wave` (PlaneWave, optional)
- `*axes` (str): Axes that the wave crosses at an angle.
- `x`, `y`, `z` (float, optional): Components of the wavevector (rad/m).
- `index` (float, optional): Refractive index of the medium around the wave (default 1).

### `CPML`

```python
mp.CPML(*, thickness, axes=(), reflection=None, order=None, kappa_max=None, alpha_max=None, alpha=None)
```

Absorbing layers at both ends of the given axes (convolutional perfectly matched layers).

Parameters:

- `thickness` (float): Thickness of each layer (m), inside the scene.
- `axes` (str or sequence of str, optional): Axes with layers, by default every axis that is not periodic.
- `reflection` (float, optional): Theoretical reflection at normal incidence (default 1e-8).
- `order` (float, optional): Exponent with which the absorption increases into the layer (default 3).
- `kappa_max`, `alpha_max` (float, optional): Further parameters of the layers on Yee grids; `alpha_max` is in rad/s.
- `alpha` (float, optional): Constant frequency shift of the layers on DG meshes (rad/s, default 0).

### `MurBoundary`

```python
mp.MurBoundary()
```

First-order absorbing boundaries at both ends of a 1D Yee grid, which has to end in vacuum.

### `Periodic`

```python
mp.Periodic(*axes)
```

Periodic boundaries along the given axes, for example `Periodic("x", "y")`.

### `SphericalPML`

```python
mp.SphericalPML(*, center, inner_radius, outer_radius, reflection=None, order=None, alpha=None)
```

A spherical absorbing layer for 3D scenes with `NodalDGTD`.

Parameters:

- `center` (sequence of 3 floats)
- `inner_radius`, `outer_radius` (float): Extent of the layer (m).
- `reflection`, `order`, `alpha` (float, optional): As for a `CPML`; the default reflection is 1e-6.

## Monitors in Python

### `EnergyLedger`

```python
mp.EnergyLedger(*, every=None, box=None, sphere=None)
```

The energy balance of the scene, or of a region in it.

Results: the times `t` (s), the energies `stored` and `dissipated` by each of the `terms` (times × terms), the
energy `outflow` through the surface, and the `total`, which remains constant (J in 3D, J/m in 2D, J/m² in 1D).
The energy supplied by a source counts as negative dissipation. Absorbing layers have to lie outside the region.

Parameters:

- `every` (int, optional): Number of steps between samples (default 10).
- `box`, `sphere` (optional): The region (m), by default the whole scene.

### `FieldSpectrum`

```python
mp.FieldSpectrum(*, position, wavelengths)
```

The spectrum of the electric field at a point.

Results: `wavelength` (m) and `E` of the shape (3, wavelengths) (V s/m).

### `FieldTrace`

```python
mp.FieldTrace(*, position, component, every=None, capacity=None)
```

One field component at a point as a function of time.

Results: the times `t` (s), the `values` (V/m or A/m), the `position` of the sampled site (m), and `truncated`,
which is true if the capacity did not suffice. On DG meshes, `element` is the index of the element in the arrays
of `Workspace.fields`, and `medium` its medium.

Parameters:

- `position` (float or sequence of floats): (m)
- `component` ({"Ex", "Ey", "Ez", "Hx", "Hy", "Hz"})
- `every` (int, optional): Number of steps between samples (default 1).
- `capacity` (int, optional): Largest number of samples (default 131072).

### `FluxSpectrum`

```python
mp.FluxSpectrum(
    *, position=None, box=None, sphere=None, wavelengths, axis=None, field_domain=None,
    include_layers=None
)
```

The energy that passes through a surface at each wavelength.

Results: `wavelength` (m) and `flux` (V A s² in 3D, per m in 2D, per m² in 1D), which is positive towards the
positive end of `axis` or out of a closed surface. Division by `incident_spectrum` yields a cross-section or, for
a plane in 1D, a transmittance or reflectance.

Parameters:

- `position`, `box`, `sphere`: One surface (m).
- `wavelengths` (sequence of floats): (m)
- `axis` (str, optional): Normal of the plane (default "x").
- `field_domain` ({"total", "scattered"}, optional)
- `include_layers` (bool, optional): Whether a plane extends into the absorbing layers at its sides (default False).

### `MagnetSnapshot`

```python
mp.MagnetSnapshot(*, after=None, step=None)
```

The state of the magnet at the end of a run, or at a later time without light.

The results are those of `MagneticState.fields` or `SpinState.fields`. The run itself is not affected.

Parameters:

- `after` (float, optional): Time after the end of the run, during which the magnet continues without light (s, default 0).
- `step` (float, optional): Largest step during this time (s, default 1e-15).

### `MagnetTrace`

```python
mp.MagnetTrace(*, position=None, every=None)
```

The history of the magnet of a model, as means over its volume or for one cell.

Results for a `FourTemperatureLLB`: the time `t` (s), the temperatures `Te`, `Tl`, `Ts_TM` and `Ts_RE` (K), the
components `m_TM` and `m_RE` along the easy axis, and the heat `absorbed` from the light and `lost` to the
substrate (J/m³). Results for a `DynamicLLG`: `t`, the components `mx`, `my` and `mz`, and the energy `lost` to the
damping (J/m³).

Parameters:

- `position` (sequence of floats, optional): A point in the cell to be recorded (m), by default the whole magnet.
- `every` (int, optional): Number of steps between two records (default 8).

### `NearToFarMonitor`

```python
mp.NearToFarMonitor(
    *, position=None, box=None, sphere=None, wavelengths, directions=None, orders=None, axis=None,
    field_domain=None
)
```

The far field of the light that leaves a structure, obtained from the fields on a surface around it.

With a closed surface (`box` or `sphere`) and `directions`, the results are `wavelength`, `directions`, the
amplitude `E` of the shape (3, directions, wavelengths), the `intensity` per unit solid angle (per unit angle in
2D), and the total `flux`. With a plane (`position`) across a periodic cell, they are the `orders` of diffraction
and, for the waves in the two directions along the axis, the records `forward` and `backward` with `E`, `flux` and
`directions`.

Parameters:

- `position`, `box`, `sphere`: One surface (m).
- `wavelengths` (sequence of floats): (m)
- `directions` (array of the shape (n, 2) or (n, 3), optional): Vectors of any length towards the observer.
- `orders` (sequence of int or array of the shape (n, 2), optional): Orders of diffraction, by default all that propagate.
- `axis`, `field_domain`: As for a `FluxSpectrum`.

### `SParameterMonitor`

```python
mp.SParameterMonitor(ports, *, wavelengths)
```

The scattering parameters between the ports of a device that a `ModeSource` drives.

Results: `wavelength` (m), and the records `S`, `index_in` and `index_out` with one complex array for each port.
|S|² is the fraction of the power that leaves through the port.

Parameters:

- `ports` (dict of ModePort): The ports under freely chosen names.
- `wavelengths` (sequence of floats): (m)

## Magnets in Python

### `DynamicLLG`

```python
mp.DynamicLLG(
    medium, *, saturation, damping, cell, energies=None, initial=None, demagnetization=None,
    temperature=None, gyromagnetic_ratio=None, seed=None
)
```

The precession of a ferromagnet, a term of `MaxwellModel`.

The magnetization obeys the Landau–Lifshitz–Gilbert equation in the field of the simulation and acts back on it.
The term is available on Yee grids and on meshes in 3D.

Parameters:

- `medium` (Medium)
- `saturation` (float): Saturation magnetization (A/m).
- `damping` (float)
- `cell` (float or three floats): Size of the boxes that divide the magnet (m).
- `energies` (sequence of energies, optional): Any of `Zeeman`, `UniaxialAnisotropy` and `Exchange`.
- `initial` (three floats, function or SpinState, optional): Direction of the magnetization at the start (default (0, 0, 1)), which may be given by a function of the position (m, one argument for each axis of the scene).
- `demagnetization` (three floats, optional): Demagnetizing factors, which add the stray field of the initial magnetization (default (0, 0, 0)).
- `temperature` (float, optional): Above zero, a random field leads to thermal equilibrium (K, default 0).
- `gyromagnetic_ratio` (float, optional): (rad/(s T), default 1.76085963023e11)
- `seed` (int, optional): Determines the random field (default 1).

### `Exchange`

```python
mp.Exchange(A)
```

The energy A |∇m|² with the exchange stiffness `A` in J/m.

### `Ferrimagnet`

```python
mp.Ferrimagnet(
    *, curie_temperature=None, ambient_temperature=None, electron_heat=None, lattice_heat=None,
    spin_heat=None, electron_lattice=None, demagnetization_time=None, recovery_time=None,
    cooling_time=None, saturation=None, moment=None, spin=None, damping=None, exchange=None,
    anisotropy=None, optical_weight=None, switching=None
)
```

The magnetic and thermal parameters of a ferrimagnet for `FourTemperatureLLB`.

A ferrimagnet has two sublattices with antiparallel magnetizations, the transition metal (TM) and the rare earth
(RE). A pair of values belongs to (TM, RE). The defaults describe GdFeCo.

Parameters:

- `curie_temperature`, `ambient_temperature` (float, optional): (K), by default 540 and 300. The substrate has the ambient temperature, and so does the magnet at the start.
- `electron_heat` (float, optional): γ of the heat γ T²/2 of the electrons (J/(m³ K²), default 300).
- `lattice_heat` (float, optional): (J/(m³ K), default 2.3e6)
- `spin_heat` (pair of floats, optional): (J/(m³ K), default (5e4, 2e4))
- `electron_lattice` (float, optional): Coupling between electrons and lattice (W/(m³ K), default 6e17).
- `demagnetization_time`, `recovery_time` (pair of floats, optional): (s), by default (100e-15, 430e-15) and (2.8e-12, 3.2e-12).
- `cooling_time` (float, optional): Of the lattice into the substrate (s, default 50e-12).
- `saturation` (pair of floats, optional): (A/m, default (1.10e6, 0.55e6))
- `moment` (pair of floats, optional): Of one atom, in Bohr magnetons (default (1.92, 7.63)).
- `spin` (pair of floats, optional): (default (1, 3.5))
- `damping` (pair of floats, optional): (default (0.05, 0.05))
- `exchange` (three floats, optional): Between TM and TM, RE and RE, TM and RE (J per neighbour, default (3.46e-21, 1.389e-21, -4.77e-21)).
- `anisotropy` (pair of floats, optional): Along the easy axis (J/m³, default (1.9e4, 1.9e4)).
- `optical_weight` (pair of floats, optional): Shares of the sublattices in the magneto-optic response (default (1, 0.3)).
- `switching` (bool, optional): Whether the calibrated rule for all-optical switching applies (default True). It reproduces the measured sequence of switching in GdFeCo and does not follow from a microscopic theory.

### `FourTemperatureLLB`

```python
mp.FourTemperatureLLB(
    medium, *, easy_axis, magnet=None, cell=None, every=None, step=None, initial=None, noise=None,
    seed=None, smooth=None
)
```

Heat and magnetization of a ferrimagnet under light, a term of `MaxwellModel`.

The light absorbed by `medium` heats the electrons. Electrons, lattice and the spins of both sublattices have
their own temperatures, and the Landau–Lifshitz–Bloch equation describes how the magnetizations respond.
`VoigtGyrotropy()` in the same model returns the changing magnetization to the light, `Workspace.magnetic_state`
yields the state of the magnet, and the monitor `MagnetTrace` records its history.

Parameters:

- `medium` (Medium)
- `easy_axis` ({"x", "y", "z"}): Normal of the film for perpendicular anisotropy.
- `magnet` (Ferrimagnet, optional)
- `cell` (float or three floats, optional): Size of the boxes that divide the magnet (m, default 10e-9).
- `every` (int, optional): Steps of the light between two updates of the magnet (default 8).
- `step` (float, optional): Largest step of the magnet (s, default 1e-16).
- `initial` ({"up", "down", "demagnetized"}, function or MagneticState, optional): With "up", the default, the TM sublattice points along the easy axis. A function of the position (m, one argument for each axis of the scene) returns one of the three names for each cell.
- `noise` (bool, optional): Whether the heat bath of the spins also acts at random (default False).
- `seed` (int, optional): Determines the random numbers (default 1).
- `smooth` (bool, optional): Whether thresholds take effect within a step, which derivatives require (default False).

### `InverseFaradayTorque`

```python
mp.InverseFaradayTorque(medium, *, strength, wavelength)
```

Circularly polarized light acts on a magnet like a magnetic field along its spin, a term of `MaxwellModel`.

The field acts on the magnet of the `FourTemperatureLLB` or the `DynamicLLG` of the same medium.

Parameters:

- `medium` (Medium)
- `strength` (float): Field that a circularly polarized wave with an intensity of 1 W/m² in vacuum would produce (T m²/W).
- `wavelength` (float): Of the light, in vacuum (m).

### `MagneticState`

```python
mp.MagneticState(magnet=None, *, cells=None, volume=None, initial=None, seed=None)
```

Temperatures and magnetizations of the cells of a ferrimagnet.

`Workspace.magnetic_state` extracts such a state from a run with a `FourTemperatureLLB`. This constructor creates
`cells` separate cells. A state can be advanced without the light of a simulation (`evolve`), start another run
(`FourTemperatureLLB(..., initial=state)`) or serve as a fixed magnetization
(`VoigtGyrotropy(magnetization=state)`).

The values returned by `fields` are the centres `x`, `y`, `z` of the cells (m) and their `volume` (m³), the
temperatures `Te`, `Tl`, `Ts_TM` and `Ts_RE` (K), the magnetizations `m_TM`, `m_RE` and `m` of the shape
(3, cells), the heat `absorbed` and `lost` (J/m³), and the time `t` (s).

Parameters:

- `magnet` (Ferrimagnet, optional)
- `cells` (int, optional): (default 1)
- `volume` (float, optional): Of each cell (m³, default 1e-24).
- `initial` ({"up", "down", "demagnetized"}, optional)
- `seed` (int, optional)

```python
MagneticState.evolve(duration, *, power=None, step=None, noise=None, smooth=None, every=None, backend='cpu')
```

Advance the cells by `duration` (s) without the light of a simulation, and return their history.

The history contains the means over the magnet at every multiple of `every` (s): the time `t`, the
temperatures `Te`, `Tl`, `Ts_TM` and `Ts_RE` (K), the components `m_TM` and `m_RE` along the easy axis, and the
heat `absorbed` and `lost` (J/m³). Ctrl-C takes effect at the end of the call.

Parameters:

- `duration` (float)
- `power` (function, optional): The absorbed power (W/m³) in every cell as a function of the time (s), counted from the start of the call.
- `step` (float, optional): Largest step (s, default 1e-16). While a magnet cools, 1e-15 to 4e-15 are sufficient.
- `noise`, `smooth` (bool, optional): As in `FourTemperatureLLB`.
- `every` (float, optional): (s), by default 1/200 of the duration.
- `backend` ({"cpu", "cuda"}, optional)

```python
MagneticState.fields()
```

The values in the cells of the magnet, as a `Record` of NumPy arrays.

```python
MagneticState.save_checkpoint(path, *, metadata=None)
```

Write the present state to a restart file (HDF5), and return its full path.

An existing file is replaced only after the new one is complete. `metadata` is a dict of texts, numbers,
truth values or arrays of numbers, which `checkpoint_info` returns.

```python
MagneticState.load_checkpoint(path, *, check_model=None)
```

Replace the present state by that of a restart file.

By default, the file has to belong to the same model, precision and grid or mesh. The processor and a graphics
card can exchange files. `check_model=False` omits the comparison of the model.

### `SpinState`

```python
mp.SpinState(
    *, saturation, damping, cell, count=None, periodic=None, energies=None, initial=None,
    demagnetization=None, temperature=None, gyromagnetic_ratio=None, seed=None
)
```

The magnetization of the cells of a ferromagnet.

`Workspace.magnetic_state` extracts such a state from a run with a `DynamicLLG`. This constructor creates a block of
`count` cells with its corner at the origin. Its other parameters are those of `DynamicLLG`, where a function for
`initial` always receives three coordinates. A state can be advanced without light (`evolve`), start another run
(`DynamicLLG(..., initial=state)`) or serve as a fixed magnetization (`VoigtGyrotropy(magnetization=state)`).

The values returned by `fields` are the centres `x`, `y`, `z` of the cells (m) and their `volume` (m³), the unit
vectors `m` of the shape (3, cells), the total `energy` (J) and the time `t` (s).

Parameters:

- `count` (three ints, optional): Number of cells along each axis (default (1, 1, 1)).
- `periodic` (three bools, optional): Axes along which the block repeats (default none).

```python
SpinState.evolve(duration, *, step, every=None, backend='cpu')
```

Advance the cells by `duration` (s) without light, and return their history.

The history contains the means over the magnet at every multiple of `every` (s): the time `t`, the components
`mx`, `my` and `mz`, and the energy `lost` to the damping (J/m³). Ctrl-C takes effect at the end of the call.

Parameters:

- `duration` (float)
- `step` (float): Largest step (s).
- `every` (float, optional): (s), by default 1/200 of the duration.
- `backend` ({"cpu", "cuda"}, optional)

```python
SpinState.fields()
```

The values in the cells of the magnet, as a `Record` of NumPy arrays.

```python
SpinState.save_checkpoint(path, *, metadata=None)
```

Write the present state to a restart file (HDF5), and return its full path.

An existing file is replaced only after the new one is complete. `metadata` is a dict of texts, numbers,
truth values or arrays of numbers, which `checkpoint_info` returns.

```python
SpinState.load_checkpoint(path, *, check_model=None)
```

Replace the present state by that of a restart file.

By default, the file has to belong to the same model, precision and grid or mesh. The processor and a graphics
card can exchange files. `check_model=False` omits the comparison of the model.

### `UniaxialAnisotropy`

```python
mp.UniaxialAnisotropy(K, *, axis)
```

The energy K \[1 − (m · u)²\] with `K` in J/m³.

The `axis` u is "x", "y", "z" or a vector. It is the easy axis for K > 0 and the hard one for K < 0.

### `Zeeman`

```python
mp.Zeeman(B)
```

The energy of a magnet in a constant external field `B` of three components (T).

## Solver settings in Python

### `ADER_LTS`

```python
mp.ADER_LTS(*, levels=None, overhead=None)
```

A time step for each element according to its size.

Local steps reduce the computing time if a few elements are much smaller than the others.

Parameters:

- `levels` (int, optional): Largest number of different steps, each half as long as the one before (default 8).
- `overhead` (int, optional): Time required to start the kernels of one level, in updates of elements (default 200).

### `AnisotropicSubpixel`

```python
mp.AnisotropicSubpixel()
```

Averages the permittivity as a tensor at interfaces between media without poles.

This treatment is recommended for dielectric waveguides and resonators, where it converges faster than
`VolumeAverage`.

### `HybridFDTD_DGTD`

```python
mp.HybridFDTD_DGTD(*, yee, dg=None, box, padding=None)
```

A Yee grid that covers the scene, coupled in both directions to a DG mesh inside a box.

Parameters:

- `yee` (YeeFDTD)
- `dg` (NodalDGTD, optional): A mesh given as arrays fills the box, in coordinates of the scene or relative to the first corner of the box. By default, Gmsh generates it.
- `box` (pair of corners): `((x0, ...), (x1, ...))` (m), moved to the nearest nodes of the grid.
- `padding` (int, optional): Width of the coupling zone inside the box in cells of the grid (at least 2, default 3).

### `NodalDGTD`

```python
mp.NodalDGTD(*, mesh=None, degree=None, courant=None, boundary=None, film=None, stepper=None, refinement=None)
```

The nodal discontinuous Galerkin method on a mesh of triangles (2D) or tetrahedra (3D).

Parameters:

- `mesh` (TriangleMesh, TetrahedronMesh or GmshMesher, optional): By default, Gmsh generates a mesh with the settings `GmshMesher()`.
- `degree` (int, optional): Degree of the polynomials in each element (default 4).
- `courant` (float, optional): Time step relative to the estimated stability limit (default 0.9).
- `boundary` ({"auto", "conductor", "absorbing"}, optional): Outer faces of the mesh. By default, they absorb behind an absorbing layer and conduct elsewhere.
- `film` (SheetFilmGSTC or VolumetricFilm, optional): Treatment of thin films.
- `stepper` (RungeKutta or ADER\_LTS, optional): Time stepping, by default `RungeKutta()`.
- `refinement` (RefinementPolicy, optional): Adapts the mesh to the fields during the run.

### `RefinementPolicy`

```python
mp.RefinementPolicy(*, tolerance=None, halvings=None, every=None, amplitude=None, max_elements=None)
```

Splits and merges elements during a run according to the fields, together with `stepper=ADER_LTS()`.

Parameters:

- `tolerance` (float, optional): Largest share of the highest polynomial degree in the fields of an element (default 1e-2).
- `halvings` (int, optional): How often an edge of the given mesh can be halved (default 3).
- `every` (int, optional): Number of steps between decisions (default 4).
- `amplitude` (float, optional): Scale of the field (V/m), which has to be given if the source is a `PointDipole`.
- `max_elements` (int, optional)

### `RungeKutta`

```python
mp.RungeKutta()
```

One time step for all elements, which the smallest of them determines. This is the default of `NodalDGTD`.

### `SheetFilmGSTC`

```python
mp.SheetFilmGSTC(*, max_thickness=None)
```

Represents films of at most `max_thickness` (m, default 20 nm) as sheets without elements across them.

The mesh has to leave the layer of the film empty.

### `VolumeAverage`

```python
mp.VolumeAverage()
```

Averages the permittivity over the volume of each cell, the default of `YeeFDTD`.

### `VolumetricFilm`

```python
mp.VolumetricFilm(*, layers=None, max_thickness=None)
```

Resolves films of at most `max_thickness` (m, default 20 nm) by `layers` (default 1) of flat elements.

### `YeeFDTD`

```python
mp.YeeFDTD(*, dx, courant=None, subpixel=None, whole_cell_metals=None)
```

Finite differences on a Yee grid, in one, two or three dimensions.

Parameters:

- `dx` (float or sequence): Size of the cells (m): one value for all axes, or one entry for each axis. An entry can also be an array of node positions from 0 to the size of the scene, which creates a graded axis.
- `courant` (float, optional): Time step relative to the stability limit in vacuum (default 0.99).
- `subpixel` (VolumeAverage or AnisotropicSubpixel, optional): Treatment of interfaces that cross cells.
- `whole_cell_metals` (bool, optional): Whether curved or slanted metal surfaces follow the cells, which avoids mixed cells (default False).

## Meshes in Python

### `GmshMesher`

```python
mp.GmshMesher(*, h_max=None, h_min=None, h_media=None, curvature_grading=None, growth=None, refine_pml=None)
```

Settings for the automatic generation of a mesh with Gmsh, for `NodalDGTD(mesh=...)`. All lengths are in m.

Parameters:

- `h_max` (float, optional): Largest size of the elements, by default one eighth of the shortest side of the scene.
- `h_min` (float, optional): Smallest size (default 0).
- `h_media` (dict, optional): Smaller sizes in certain media, such as `{nitride: 0.12e-6}`.
- `curvature_grading` (float, optional): Number of elements on a full circle of a curved interface, by default 64 in 2D and 48 in 3D. Zero disables it.
- `growth` (float, optional): Increase of the size with the distance from small elements (default 0.3).
- `refine_pml` (bool, optional): Whether the size in absorbing layers follows their grading (default True).

### `TetrahedronMesh`

A mesh of tetrahedra for `NodalDGTD` in 3D.

No tetrahedron may contain two media. Faces on a sphere or on the side of a cylinder are bent onto it.

Parameters:

- `points` (array of the shape (n, 3)): Coordinates of the vertices (m).
- `tetrahedra` (integer array of the shape (m, 4)): Vertices of each tetrahedron, as indices that count from 0, in either orientation.

`TetrahedronMesh.points` (attribute): Coordinates of the vertices (m), one row for each.

`TetrahedronMesh.elements` (attribute): Vertices of each element, as indices that count from 0. Their order may differ from the one given.

`TetrahedronMesh.media` (attribute): Name of the medium of each element, or None for a mesh given as arrays.

### `TriangleMesh`

A mesh of triangles for `NodalDGTD` in 2D.

No triangle may contain two media. Edges between points on the circle of a 2D `Sphere` are bent onto it.

Parameters:

- `points` (array of the shape (n, 2)): Coordinates of the vertices (m).
- `triangles` (integer array of the shape (m, 3)): Vertices of each triangle, as indices that count from 0, in either orientation.

`TriangleMesh.points` (attribute): Coordinates of the vertices (m), one row for each.

`TriangleMesh.elements` (attribute): Vertices of each element, as indices that count from 0. Their order may differ from the one given.

`TriangleMesh.media` (attribute): Name of the medium of each element, or None for a mesh given as arrays.

### `generate_mesh`

```python
mp.generate_mesh(model, options=None, *, degree=None, film=None, save=None)
```

Generate the mesh of a model with Gmsh, and return a `TriangleMesh` or `TetrahedronMesh`.

`NodalDGTD` performs this step itself if its `mesh` is a `GmshMesher`. Calling it separately is useful for
inspecting the mesh or for several runs on the same one.

Parameters:

- `model` (MaxwellModel)
- `options` (GmshMesher, optional)
- `degree` (int, optional): The degree of `NodalDGTD` (default 4).
- `film` (SheetFilmGSTC or VolumetricFilm, optional): The `film` of `NodalDGTD`.
- `save` (path, optional): A file with the extension .msh to which the mesh is also written.

### `moved_mesh`

```python
mp.moved_mesh(mesh, model, moved, *, parameters=None, degree=None, film=None)
```

Move the mesh of `model` to fit the model `moved`, and return it.

Both models contain the same shapes with different positions and sizes. The elements remain the same and their
vertices follow the surfaces, so results vary smoothly with the shapes. `degree` and `film` are those of
`NodalDGTD`.

To verify a gradient of `design_gradient`, `model` is the function that returns the model for given parameters. The
mesh belongs to the model for `parameters`, and `moved` contains the new ones. All points that the gradient would
move then follow the shapes. For a function that returns several models, the result is a tuple of meshes.

### `read_msh`

```python
mp.read_msh(path, *, scale=None, regions=None)
```

Read a mesh of triangles or tetrahedra from a file of Gmsh (.msh), and return it.

The names of its physical groups have to be those of the media in the scene.

Parameters:

- `path` (path)
- `scale` (float, optional): Factor that converts the coordinates of the file to metres (default 1).
- `regions` (dict, optional): Names of the media for the numbers of physical groups, such as `{1: "glass"}`.

## Runs in Python

### `Float64Precision`

```python
mp.Float64Precision()
```

Double precision for all quantities. This is the default.

### `MixedPrecision`

```python
mp.MixedPrecision()
```

Single precision for the fields, which halves their memory, and double precision for sums and spectra.

### `OpticalUnits`

```python
mp.OpticalUnits(*, L0=None, E0=None)
```

The internal units of a run, given by a length `L0` (m, default 1e-6) and a field `E0` (V/m, default 1).

All inputs and results are in SI units irrespective of this choice.

### `RooflineReport`

The result of `Workspace.roofline_report`. `print` shows a summary, and the values are its attributes.

Among them are the median `step_time_s` of a step (s), the `effective_bandwidth_gbs` (GB/s), the
`effective_gflops`, the `dofs_per_second` and the memory in use, `device_used_bytes`.

### `Workspace`

A model on a grid or mesh, with its fields. `discretize` and `resume_from` create it.

`Workspace.steps` (attribute): Number of steps taken so far.

`Workspace.time` (attribute): Time reached (s).

`Workspace.time_step` (attribute): Duration of one step (s).

```python
Workspace.set_initial_field(E, *, H=None, pml_initialization=None)
```

Set the fields before the first step.

`E` and `H` are functions of the position (m) with one argument for each axis of the scene. They return the
three components in V/m and A/m, which are complex only for a model with `BlochPeriodic`. By default, H is
zero. The functions are called for one position after the other, so they receive numbers rather than arrays.

A Yee grid evaluates each component at its own position, and H half a time step before E. On a mesh in 2D, only
Ex, Ey and Hz exist, and the other components have to be zero.

Parameters:

- `E` (function)
- `H` (function, optional)
- `pml_initialization` ({"zero", "normal"}, optional): On a mesh, the start of the memory in the absorbing layers. "normal" suits a field that extends into a `CPML` along a single axis with `alpha` above zero (default "zero").

```python
Workspace.step(count=1)
```

Advance by `count` steps, where `count` is a non-negative integer.

```python
Workspace.solve(*, tstop, checkpoint_path=None, checkpoint_every=0)
```

Advance until the time reaches `tstop` (s), and return the results of all monitors.

Every 1024 steps and at the end, the fields are checked, and a `MagnetoPhotonicError` is raised if the
simulation has become unstable. Ctrl-C interrupts the run between two steps, after which it can be continued.

With a `checkpoint_path`, the run writes a restart file at the end, and additionally whenever the number of
steps is a multiple of `checkpoint_every`.

```python
Workspace.results()
```

The results of the monitors so far, as a `Record` under the names given in the model.

```python
Workspace.fields()
```

The present fields in SI units, as a `Record` of NumPy arrays.

On a Yee grid, it contains the time `t`, the components `E.x`, `E.y`, `E.z`, `H.x`, `H.y` and `H.z` with one
index for each axis, and the positions `nodes` and `half_nodes` along each axis. The component of E along an
axis lies at the half nodes of that axis and at the nodes of the others, and the component of H along an axis
lies at its nodes and at the half nodes of the others. H is half a step behind E.

On a DG mesh, it contains `t`, the coordinates `x`, `y` (and `z`) and the components of E and H, each of the
shape (nodes of an element, elements). The hybrid solver returns both as `yee` and `dg`, and its `box`.

```python
Workspace.magnetic_state()
```

A copy of the state of the magnet: a `MagneticState` from a `FourTemperatureLLB`, which includes all the
light absorbed so far, or a `SpinState` from a `DynamicLLG`.

```python
Workspace.step_work()
```

An estimate of the work of one step, as a `Record`.

It contains, among others, the `bytes` moved, the floating-point operations `flops`, and the number of
unknowns `dofs`. The counts are derived from a model of the kernels.

```python
Workspace.roofline_report(
    *, warmup_seconds=None, batch_seconds=None, batches=None, include_monitors=None, measure_stream=None,
    measure_peak=None
)
```

Measure the speed of the steps, and compare it with the limits of the hardware.

The measurement advances the simulation, so it should use a workspace of its own.

Parameters:

- `warmup_seconds`, `batch_seconds` (float, optional): Durations of the preparation and of one measurement (s).
- `batches` (int, optional): Number of measurements (default 5).
- `include_monitors` (bool, optional): Whether the monitors record during the steps (default False).
- `measure_stream` (bool, optional): Whether the bandwidth of the memory is measured as well (default False).
- `measure_peak` (bool, optional): Whether the largest use of memory on the card is determined (default False).

```python
Workspace.refinement_history()
```

The changes of a mesh with a `RefinementPolicy`: step, time and numbers of elements.

```python
Workspace.save_checkpoint(path, *, metadata=None)
```

Write the present state to a restart file (HDF5), and return its full path.

An existing file is replaced only after the new one is complete. `metadata` is a dict of texts, numbers,
truth values or arrays of numbers, which `checkpoint_info` returns.

```python
Workspace.load_checkpoint(path, *, check_model=None)
```

Replace the present state by that of a restart file.

By default, the file has to belong to the same model, precision and grid or mesh. The processor and a graphics
card can exchange files. `check_model=False` omits the comparison of the model.

### `discretize`

```python
mp.discretize(model, settings, *, backend='cpu', precision='float64', units=None, verbose=True)
```

Place a model on the grid or mesh of a solver, and return a `Workspace` that is ready to run.

The model is checked during this step, and errors refer to the input that caused them.

Parameters:

- `model` (MaxwellModel)
- `settings` (YeeFDTD, NodalDGTD or HybridFDTD\_DGTD)
- `backend` ({"cpu", "cuda"}, optional): The processor (default) or an NVIDIA graphics card.
- `precision` ({"float64", "mixed"}, optional): "mixed" stores the fields in single precision, which is considerably faster on most graphics cards.
- `units` (OpticalUnits, optional)
- `verbose` (bool, optional): Whether to print a summary of the grid, the time step and the memory (default True).

### `guided_modes`

```python
mp.guided_modes(ws, port, *, wavelength, direction=None)
```

The guided modes of a `ModePort` at one wavelength (m), as a list with one record for each mode.

Each record contains the effective `index` (complex), the fields `E` (V/m) and `H` (A/m) of the shape
(points, 3, faces) for a power of 1 W (1 W/m in 2D), and the `position` of the points (m). `direction` is 1 or −1
along the axis of the port, by default that of the port.

### `resume_from`

```python
mp.resume_from(
    path, model, settings, *, backend='cpu', precision=None, units=None, verbose=False, check_model=None
)
```

Place a model on a grid or mesh, and continue from the restart file that a run has written.

The other parameters are those of `discretize`. `precision` and `units` are by default those of the file. The
backend may differ from that of the first run. On the same backend, the continued run returns the same numbers as
an uninterrupted one. `check_model=False` omits the comparison of the model with that of the file.

### `stream_bandwidth`

```python
mp.stream_bandwidth(
    backend='cpu', dtype='float32', *, n=None, warmup_seconds=None, batch_seconds=None, batches=None
)
```

Measure the bandwidth of the memory with the operations Copy and Triad of the STREAM benchmark.

The result contains `copy_gbs`, `triad_gbs` and `peak_gbs` (GB/s). `n` is the length of the arrays, and `dtype` is
"float32" or "float64".

## Design gradients in Python

### `design_gradient`

```python
mp.design_gradient(
    objective, model, settings, *, tstop, parameters=None, steps=None, backend='cpu',
    precision='float64', units=None, tolerance=None, verbose=False
)
```

The value of an objective together with its derivatives by all parameters of a design, at the cost of a few runs.

There are three kinds of parameters:

- The `density` of each `DesignRegion` in a model on a Yee grid. `model` is a `MaxwellModel`.
- The sizes and positions of shapes on a mesh. `model` is a function that returns the `MaxwellModel` for given
  `parameters`.
- The numbers of the light and of the magnet in a run in which light changes the magnet, on a Yee grid or a mesh.
  `model` is such a function as well.

Several models can contribute to one objective, for example light from both sides of an isolator. They are given or
returned as a tuple.

Parameters:

- `objective` (function or str): Receives the results of each model, as `Workspace.solve` returns them, and returns a real number. It can use the monitors `FluxSpectrum`, `FieldSpectrum`, `SParameterMonitor` and `NearToFarMonitor`, or `MagnetTrace` and `MagnetSnapshot` if light changes the magnet. A function in Python may use NumPy and other libraries. It is called several times for each number of these monitors, and its arrays are read-only. A text is a function in Julia, such as `"r -> abs2(r.S.S.out[1, 1])"`, whose indices count from 1. It suits results with more than some thousand numbers.
- `model` (MaxwellModel, sequence of them, or function)
- `settings` (YeeFDTD or NodalDGTD)
- `tstop` (float): End of the run (s). The light has to leave the scene before.
- `parameters` (float, array, tuple or dict): The parameters at which a model function is evaluated. Tuples and dictionaries may contain further ones.
- `steps` (in the form of the parameters, optional): Distances for the derivatives of the model by the numbers of the light and the magnet. A parameter with the value zero requires them.
- `backend`, `precision`, `units`, `verbose`: As in `discretize`.
- `tolerance` (float, optional): Relative accuracy of the spectra that the second run sends back (default 1e-6).

Returns:

- `Record`: `value`; `gradient`, in the form of the density or of the parameters, and as a list for several regions; `unsettled`, the relative change of the gradient during the last tenth of the runs; and the `results` of the run, as a tuple for several models. Ctrl-C takes effect at the end of the call.

## Restart files in Python

### `checkpoint_info`

```python
mp.checkpoint_info(path)
```

Describe a restart file without reading its fields, as a `Record`.

It contains, among others, the kind of the solver, the versions, the precision, the number of steps, the time (s),
the terms and monitors, and the `metadata` given to `save_checkpoint`.

### `load_checkpoint`

```python
mp.load_checkpoint(path)
```

Read the `MagneticState` or `SpinState` that `save_checkpoint` has written.

For the file of a run, use `resume_from` or `Workspace.load_checkpoint`.

## Results and errors in Python

### `Record`

Named values, such as the results of a monitor. `r.flux` and `r["flux"]` are the same.

### `vacuum`

The medium of every point outside the shapes of a scene.

### `MagnetoPhotonicError`

A simulation failed while it was running, for example because it became unstable.

### `MagnetoPhotonicWarning`

A warning of MagnetoPhotonic.jl.
