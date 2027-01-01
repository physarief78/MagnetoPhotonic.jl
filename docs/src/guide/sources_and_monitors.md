# Sources, boundaries and monitors

## Sources

| Source | Light it brings |
|:--|:--|
| [`PlaneWavePulse`](@ref) | a plane wave along an axis |
| [`HuygensSurfaceSource`](@ref) | a [`PlaneWave`](@ref) or a [`GaussianBeam`](@ref) of any direction and polarization |
| [`PointDipole`](@ref) | a dipole |
| [`ModeSource`](@ref) | a guided mode of a waveguide |

All sources emit pulses. The keyword `wavelength` specifies the central wavelength, and `duration` is the full width at half maximum of the intensity.
A single short pulse is sufficient to obtain an entire spectrum.

Plane waves and beams fill a **total-field region**, which lies beyond a plane or inside a box or a sphere. Outside this region only the scattered
light is present. The setting `field_domain = :total` or `:scattered` of a monitor has to match its position, and the package reports an error if it
does not.

```julia
around(b) = ((1e-6 - b, 1e-6 - b), (1e-6 + b, 1e-6 + b))      # a square around the particle
wave = PlaneWave(wavelength = 700e-9, duration = 6e-15, direction = :x, polarization = :y)
sources = (HuygensSurfaceSource(wave; box = around(0.5e-6)),)
monitors = (scattered = FluxSpectrum(; box = around(0.7e-6), wavelengths, field_domain = :scattered),
            inside = FluxSpectrum(; box = around(0.3e-6), wavelengths))
```

[`incident_spectrum`](@ref)`(wave, wavelengths)` converts these fluxes into cross sections, where the absorbed power is minus the flux out of the
inner box. For a dipole, [`dipole_spectrum`](@ref) serves the same purpose and yields the Purcell factor.

## Boundaries

An axis for which no boundary is specified ends on perfect conductors.

| Boundary | Use |
|:--|:--|
| [`CPML`](@ref) | absorbs light at both ends of an axis |
| [`SphericalPML`](@ref) | absorbs light around a sphere, on a 3D mesh |
| [`Periodic`](@ref) | repeats the scene |
| [`BlochPeriodic`](@ref) | repeats it for light at an angle |
| [`MurBoundary`](@ref) | absorbs light in 1D, exactly if `courant = 1` |

An absorbing layer requires a certain thickness, and it reflects light that travels along it more strongly than light that crosses it. Quantitative
values are given in [Numerical limits](@ref).

## Light at an angle

In a periodic cell, light at oblique incidence changes its phase from one cell to the next:

```julia
wave = PlaneWave(wavelength = 600e-9, duration = 8e-15, direction = (cosd(25), sind(25)), polarization = :y)
sources = (HuygensSurfaceSource(wave; position = 0.6e-6),)
boundaries = (CPML(thickness = 0.4e-6), BlochPeriodic(wave, :y))
monitors = (; ahead = NearToFarMonitor(position = 1.4e-6, wavelengths = [560e-9, 600e-9, 650e-9]))
```

Since the fields are complex, such a run requires twice the memory and approximately twice the time. It holds the wavevector along the cell fixed, so
the angle varies with the wavelength across the pulse. A spectrum at one fixed angle consequently requires a separate run for each wavelength.

## Waveguides

A [`ModePort`](@ref) marks a cross-section of a guide. [`guided_modes`](@ref) returns the modes of that cross-section, [`ModeSource`](@ref) launches
one of them, and [`SParameterMonitor`](@ref) measures the light that leaves through each port:

```julia
ports = (left = ModePort(position = 2e-6), right = ModePort(position = 6e-6, direction = -1))
sources = (ModeSource(ports.left; wavelength = 1.55e-6, duration = 20e-15),)
monitors = (; S = SParameterMonitor(ports; wavelengths = range(1.5e-6, 1.6e-6, 11)))
```

This run yields S₁₁ and S₂₁, whereas S₁₂ and S₂₂ require a second run in which the light starts at the other port. In a magnetized guide S₂₁ and S₁₂
differ, and the ports take this difference into account.

A coarse mesh absorbs part of the guided light. It is therefore advisable to run the empty guide once and to confirm that all the power arrives. Over
4 µm of a Si₃N₄ guide at 1.55 µm, the following losses were found:

| Degree | `h_max` | Power lost |
|:--|:--|:--|
| 3 | 0.5 µm | 3.9 % |
| 4 | 0.4 µm | 0.07 % |
| 5 | 0.4 µm | 0.002 % |

The setting `GmshMesher(h_media = (nitride => 0.15e-6,))` confines the small elements to the core. A Yee grid loses no power, but its waves propagate
slightly too slowly: with [`AnisotropicSubpixel`](@ref), the index of a 0.4 × 0.4 µm² guide at 800 nm is 0.3 % too high on cells of 20 nm and 0.07 %
too high on cells of 10 nm.

## Monitors

| Monitor | Result |
|:--|:--|
| [`FluxSpectrum`](@ref) | power through a plane, a box or a sphere, by wavelength |
| [`NearToFarMonitor`](@ref) | far fields and diffraction orders |
| [`SParameterMonitor`](@ref) | scattering parameters of ports |
| [`FieldTrace`](@ref) | one field component at a point, by time |
| [`FieldSpectrum`](@ref) | the spectrum of **E** at a point |
| [`MagnetTrace`](@ref), [`MagnetSnapshot`](@ref) | the history and the final state of a magnet |
| [`EnergyLedger`](@ref) | where the energy of a box went, term by term |

The [`EnergyLedger`](@ref) provides a stringent test of a simulation. On a Yee grid, the sum of the energy stored, lost and emitted remains constant
to rounding error, and any drift therefore indicates a faulty term. This makes the ledger particularly useful when new terms are developed.

[`fields`](@ref)`(ws)` copies the fields at any moment, and [`results`](@ref)`(ws)` returns the results recorded so far.
