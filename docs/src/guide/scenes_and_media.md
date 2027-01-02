# Scenes and media

## Scenes

A [`Scene`](@ref) is a box that extends from 0 to `size` along each axis, in metres. Shapes are placed in it with [`add!`](@ref), and where two of
them overlap, the one added last takes precedence:

```@example media
using MagnetoPhotonic

glass = Medium("SiO2"; eps_inf = 2.085)
nitride = Medium("Si3N4"; eps_inf = 4.0)
scene = Scene(size = (6e-6, 3e-6), background = glass) do s
    add!(s, Strip(nitride; path = [(0, 1.5e-6), (6e-6, 1.5e-6)], width = 0.5e-6))
    add!(s, Sphere(vacuum; center = (3e-6, 1.5e-6), radius = 0.1e-6))
end
nothing # hide
```

| Shape | What it is |
|:--|:--|
| [`Slab`](@ref) | a layer, unbounded along the other axes |
| [`Box`](@ref) | a box between two corners |
| [`Sphere`](@ref) | a sphere in 3D, a disk in 2D |
| [`Cylinder`](@ref) | a circular cylinder in 3D |
| [`Polygon`](@ref) | a prism with any straight-edged outline |
| [`Strip`](@ref) | a guide along a path, with [`cosine_bend`](@ref) and [`circular_bend`](@ref) for bends |
| [`DesignRegion`](@ref) | a box that a medium fills in part, for [inverse design](inverse_design.md) |

Along a periodic axis, a shape that crosses one end of the scene reappears at the opposite end.

## Media

A [`Medium`](@ref) consists of a name, an instantaneous permittivity `eps_inf` and a set of poles. Since the fields vary as ``e^{-iωt}``, loss
corresponds to a positive imaginary part:

```@example media
gold = Medium("Au"; eps_inf = 1.1431,
    poles = (Drude(omega_p = 1.3202e16, gamma = 1.0805e14),
             CriticalPoint(amplitude = 0.26698, phase = -1.2371, omega = 3.8711e15, gamma = 4.4642e14),
             CriticalPoint(amplitude = 3.0834, phase = -1.0968, omega = 4.1684e15, gamma = 2.3555e15)))
permittivity(gold, 2π * 299792458 / 600e-9)
```

These values are the fit of Vial and Laroche, Appl. Phys. B 93, 139 (2008). Three types of pole are available:

| Pole | Susceptibility |
|:--|:--|
| [`Drude`](@ref) | ``-ω_p^2 / (ω^2 + iγω)`` |
| [`Lorentz`](@ref) | ``Δε\, ω_0^2 / (ω_0^2 - ω^2 - iγω)`` |
| [`CriticalPoint`](@ref) | an interband transition with a phase |

Two media with the same name have to be identical, and a dispersive medium requires [`DispersivePoles`](@ref)`()` among the terms of the model.

!!! warning "Data from tables"
    Many published tables adopt the convention ``e^{+iωt}``, in which loss has a negative imaginary part. The sign of Im ε has to be reversed before
    such data are fitted.

## Magnetized media

When a pole is given an `omega_c`, its current rotates about the magnetization. This rotation produces the off-diagonal part of the permittivity,
which is the origin of the Faraday and Kerr effects. The following fit describes Gd₂₆Fe₆₅Co₉ at 532 and 800 nm:

```@example media
gdfeco = Medium("GdFeCo"; eps_inf = 4.545, poles = (
    Drude(omega_p = 1.006e16, gamma = 1e15, omega_c = -5.1e13),
    Lorentz(delta_eps = 8.458, omega_0 = 2.5e15, gamma = 2e15, omega_c = -5.3e13),
    Lorentz(delta_eps = 3.228, omega_0 = 5e15, gamma = 4e15)))
permittivity(gdfeco, 2π * 299792458 / 800e-9, (0, 0, 1))
```

The off-diagonal part takes effect only if the model contains a [`VoigtGyrotropy`](@ref), which is introduced in [Magnetophotonics](@ref).

Because the products ``m × J`` do no work, a magnetized medium cannot supply energy to the light, irrespective of the values chosen.

## Units

Plain numbers are interpreted as SI values. When Unitful is loaded, units can be written explicitly, and the package checks their dimensions:

```julia
using Unitful: nm, fs
PlaneWavePulse(wavelength = 800nm, duration = 50fs, position = 300nm)
```

Internally, the solver uses lengths of 1 µm and fields of 1 V/m ([`OpticalUnits`](@ref)). All results are returned in SI units.

## How a scene reaches the grid or the mesh

- On a Yee grid, each site takes the mean of the media within its box ([`VolumeAverage`](@ref)). For dielectrics, `subpixel = AnisotropicSubpixel()`
  is 13 to 120 times more accurate at 160 cells per period and adds little to the cost. Curved metals require a different approach, which is described
  in [Choosing a solver](@ref).
- For `NodalDGTD`, the package generates a mesh that follows the scene once Gmsh is loaded, and [`GmshMesher`](@ref) determines the element sizes.
  Alternatively, a [`TriangleMesh`](@ref), a [`TetrahedronMesh`](@ref) or a file read with [`read_msh`](@ref) can be supplied, provided that no
  element contains two media.
