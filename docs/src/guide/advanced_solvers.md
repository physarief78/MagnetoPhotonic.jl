# Advanced solvers

## Local time steps

In a mesh with a few very small elements, these elements impose their short time step on all others. [`ADER_LTS`](@ref) avoids this restriction by
assigning each element a step close to its own limit:

```julia
settings = NodalDGTD(; mesh, degree = 3, stepper = ADER_LTS())
```

For two gold spheres separated by 5 nm (63,925 tetrahedra on an RTX 3050), the run time falls from 495 s to 165 s at the same error. Sources, media,
layers, monitors and magnets function as before, with two exceptions: [`SheetFilmGSTC`](@ref) requires the default [`RungeKutta`](@ref), and a
[`PointDipole`](@ref) has to lie outside dispersive media.

## Meshes that follow the light

With a [`RefinementPolicy`](@ref), the solver halves elements where the fields require finer resolution and merges them again once the light has
passed:

```julia
settings = NodalDGTD(; mesh, degree = 3, stepper = ADER_LTS(), refinement = RefinementPolicy(tolerance = 1e-2))
```

The mesh supplied is the coarsest one that will be used. It has to resolve both the light far from small structures and the shape of curved surfaces.
Two types of scene benefit from refinement:

- **A short pulse in a long scene.** Over 25 wavelengths in a 3D bar, the run takes 18 s, compared with 87 s on a fixed mesh of equal accuracy.
- **Sharp edges,** at which the field is unbounded. For a row of square gold rods, no more than 980 elements yield the transmission at 550 nm to
  within 0.4 % in 7.5 s, whereas a fixed mesh with elements of 5 nm deviates by 0.7 % after 86 s.

Around smooth curved metals the mesher already generates small elements, and a fixed mesh performs equally well. Refinement does not yet support
magnets that change, [`ModeSource`](@ref), [`SParameterMonitor`](@ref) or the setting `film`.

## Thin films

On a mesh, films a few nanometres thick can be treated in three ways:

| Setting | How it works |
|:--|:--|
| `film = SheetFilmGSTC()` | no elements across the film. Its fields vary linearly through the thickness. |
| `film = VolumetricFilm()` | one or more layers of flat elements |
| neither | the film is meshed like any other shape |

Both film settings reproduce the transmittance and reflectance of 8 nm of GdFeCo to 1e-5, and its Faraday and Kerr angles to 2e-5 degrees, on a fine
mesh. Flat elements can be combined with [`ADER_LTS`](@ref), which is the faster choice for a film on a guide. The following times refer to an 8 nm
film across a Si₃N₄ guide on an RTX 3050, with all results within 0.001 in transmission:

| Treatment | Time |
|:--|:--|
| [`VolumetricFilm`](@ref) with [`ADER_LTS`](@ref) | 20 s |
| [`SheetFilmGSTC`](@ref) | 39 s |
| [`VolumetricFilm`](@ref) with [`RungeKutta`](@ref) | 76 s |
| [`YeeFDTD`](@ref), 2 nm cells in the film | 177 s |

Dispersive films should be kept out of the absorbing layers. If a mesh is generated separately, it has to be given the same `film` setting as the
solver.

## A mesh inside a grid

[`HybridFDTD_DGTD`](@ref) embeds a mesh in one box of a Yee grid:

```julia
settings = HybridFDTD_DGTD(
    yee = YeeFDTD(dx = 12.5e-9, courant = 0.95),
    dg  = NodalDGTD(mesh = GmshMesher(h_max = 60e-9, curvature_grading = 36), degree = 4),
    box = ((1.5e-6, 1.5e-6), (2.1e-6, 2.1e-6)))
ws = discretize(model, settings)
```

The grid carries the light through the scene, while the mesh resolves the curved detail. For a gold sphere in 3D on an RTX 3050, this approach
required 95 s in double precision, compared with 575 s for a mesh throughout the scene.

In pulse tests, the coupling altered a trace by 4e-6 to 5e-5 of its peak, and the reflection from a Si₃N₄ guide was −76.5 dB. Since the coupling can
absorb a small amount of energy, long-lived resonances should be verified with a larger box and a finer grid. Two minimum distances from the faces of
the box apply:

- the width of the collar (`padding`, three cells) for dispersive media, magnets and sources;
- two cells for the absorbing layers.

Straight dielectrics such as a guide may cross the faces. A [`SheetFilmGSTC`](@ref) has to span the scene along periodic axes, and a film of finite
extent therefore requires [`VolumetricFilm`](@ref).
