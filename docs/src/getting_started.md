# Getting started

This page simulates a gold film in one dimension and compares the result with the exact solution. The complete calculation takes a few seconds.

## Describe the scene

All inputs are given in SI units. Below its interband transitions, gold behaves as a Drude metal:

```@example film
using MagnetoPhotonic, Printf

gold = Medium("Au"; eps_inf = 1.1431, poles = (Drude(omega_p = 1.3202e16, gamma = 1.0805e14),))

with_film = Scene(size = 4e-6) do s
    add!(s, Slab(gold; from = 2.0e-6, to = 2.02e-6))
end
empty_line = Scene(size = 4e-6)
nothing # hide
```

The number of lengths passed as `size` determines the dimension of the scene: one length defines a line, two a plane and three a box.

## Write the model

A [`MaxwellModel`](@ref) comprises the physics of the problem, namely its terms, sources, boundaries and monitors. It is independent of the grid,
which is introduced only in the next step.

```@example film
wavelengths = [700e-9, 800e-9, 900e-9]

model(scene) = MaxwellModel(scene;
    terms = (LinearMaxwell(), DispersivePoles()),
    sources = (PlaneWavePulse(wavelength = 800e-9, duration = 5e-15, position = 1e-6),),
    boundaries = (MurBoundary(),),
    monitors = (back = FluxSpectrum(; position = 0.8e-6, wavelengths, field_domain = :scattered),
                ahead = FluxSpectrum(; position = 3.2e-6, wavelengths)))
nothing # hide
```

- [`LinearMaxwell`](@ref) is part of every model, whereas [`DispersivePoles`](@ref) adds the currents that flow in the gold. Without the latter, the
  gold would act as a plain dielectric; the package therefore stops with an error if the term is missing.
- The pulse enters at 1 µm. Ahead of this plane the computed field is the total field, while behind it only the reflected light is present. The
  keyword `field_domain` states which of the two a monitor records.

## Solve it

[`discretize`](@ref) places the model on a grid, checks it and prints a summary. [`solve!`](@ref) then performs the run and returns the results under
the names of the monitors:

```@example film
ws = discretize(model(with_film), YeeFDTD(dx = 1e-9, courant = 1.0))
film = solve!(ws; tstop = 100e-15)
nothing # hide
```

A second run without the film provides the incident light:

```@example film
empty = solve!(discretize(model(empty_line), YeeFDTD(dx = 1e-9, courant = 1.0); verbose = false); tstop = 100e-15)
R = -film.back.flux ./ empty.ahead.flux
T = film.ahead.flux ./ empty.ahead.flux
nothing # hide
```

The minus sign in `R` arises because the reflected light flows towards smaller x.

## Compare with the exact film

```@example film
function exact(λ; d = 20e-9)
    n = sqrt(permittivity(gold, 2π * 299792458 / λ))
    r, phase = (1 - n) / (1 + n), cis(2π * n * d / λ)
    return abs2(r * (1 - phase^2) / (1 - r^2 * phase^2)), abs2((1 - r^2) * phase / (1 - r^2 * phase^2))
end
for (i, λ) in enumerate(wavelengths)
    @printf("%3.0f nm   R = %.4f (exact %.4f)   T = %.4f (exact %.4f)\n", 1e9λ, R[i], exact(λ)[1], T[i], exact(λ)[2])
end
```

## Run it on a graphics card

To use a graphics card, load CUDA.jl and pass its backend to `discretize`. The model itself remains unchanged:

```julia
using CUDA
ws = discretize(model(with_film), YeeFDTD(dx = 1e-9); backend = CUDABackend(), precision = MixedPrecision())
```

[`Float64Precision`](@ref) is the default on every backend. [`MixedPrecision`](@ref) stores the fields in single precision while retaining double
precision for the sums, which makes runs on consumer cards considerably faster. The choice is discussed in [Performance](@ref).

## Where to go next

- [Choosing a solver](@ref) compares the grid, the mesh and the combination of the two.
- [Magnetophotonics](@ref) introduces magnets into a scene.
- [Examples](@ref) lists the complete scripts in the repository.
- [Numerical limits](@ref) identifies the cases in which results require particular care.
