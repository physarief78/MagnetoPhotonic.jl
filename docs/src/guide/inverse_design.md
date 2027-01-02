# Inverse design

[`design_gradient`](@ref) returns the value of an objective together with its derivatives with respect to all parameters. The cost amounts to a few
runs and does not increase with the number of parameters.

| Parameters | Solver | Cost |
|:--|:--|:--|
| the values of a [`DesignRegion`](@ref) | [`YeeFDTD`](@ref) | about two runs |
| sizes and places of the shapes | [`NodalDGTD`](@ref) | about three runs |
| numbers of the pulse and of the magnet, if light changes the magnet | both | depends on the record of the run |

The package supplies the derivatives, while the search itself is left to the user. It may consist of a few lines of gradient ascent or rely on an
optimizer such as Optim.jl or NLopt.jl. In [Python](@ref), the objective can be written with NumPy.

## A pattern

A [`DesignRegion`](@ref) is a box that is partially filled by a medium, with a density between 0 and 1 in each of its cells. In this small example,
ten layers in one dimension determine how much light is transmitted:

```@example pattern
using MagnetoPhotonic, Printf

glass = Medium("glass"; eps_inf = 4.0)
function model(density)
    scene = Scene(size = 3e-6) do s
        add!(s, DesignRegion(glass; from = 1.2e-6, to = 1.8e-6, density))
    end
    return MaxwellModel(scene; terms = (LinearMaxwell(),), boundaries = (CPML(thickness = 0.4e-6),),
        sources = (PlaneWavePulse(wavelength = 800e-9, duration = 8e-15, position = 0.8e-6),),
        monitors = (; ahead = FluxSpectrum(position = 2.2e-6, wavelengths = [800e-9])))
end

light(ρ) = solve!(discretize(model(ρ), YeeFDTD(dx = 10e-9); verbose = false); tstop = 250e-15)
incident = light(zeros(10)).ahead.flux[1]
transmittance(r) = r.ahead.flux[1] / incident

density = [0.5 + 0.4sinpi(0.37i) for i in 1:10]

(; value, gradient, unsettled) = design_gradient(transmittance, model(density), YeeFDTD(dx = 10e-9); tstop = 250e-15)

h, step = 1e-4, [i == 4 for i in 1:10]
centred = (transmittance(light(density + h * step)) - transmittance(light(density - h * step))) / 2h
@printf("transmittance                     %.4f\n", value)
@printf("derivative by the fourth density  %.8f\n", gradient[4])
@printf("from two more runs                %.8f\n", centred)
```

Two operations keep a pattern simple enough to fabricate: `radius` averages each value with its neighbours, and `steepness` drives the result towards
0 and 1. The steepness is best increased gradually in the course of a search.

Several models can contribute to a single objective. An isolator, for example, requires two, with light from the left and from the right respectively;
see `examples/isolator_design.jl`.

## Shapes

On a mesh, the dimensions themselves serve as parameters, and the model is written as a function of them:

```julia
settings = NodalDGTD(mesh = GmshMesher(h_max = 80e-9), degree = 4)
(; value, gradient) = design_gradient(r -> sum(abs2, r.middle.E), model, (gap = 20e-9, radius = 60e-9), settings; tstop = 60e-15)
```

The returned `gradient` has the same form as the parameters, here `(gap = …, radius = …)`. Existing elements move with the shapes, so no remeshing
introduces noise into the derivatives. Moving surfaces should remain at least two elements away from sources, monitors, ports, films and absorbing
layers.

For a gold cylinder, the derivatives agree with the exact theory to 1e-7 for the scattered light and to 3e-5 for the absorbed light.

## Runs that change a magnet

If light heats a magnet or rotates its magnetization, the parameters are those of the pulse and of the magnet:

```julia
magnet = FourTemperatureLLB(gdfeco; easy_axis = :x, smooth = true)
monitors = (; final = MagnetSnapshot(after = 2e-12))
(; value, gradient) = design_gradient(r -> r.final.m_TM[1, 1], model, (amplitude = 2.6e8, duration = 50e-15), YeeFDTD(dx = 2e-9); tstop = 300e-15)
```

The option `smooth = true` is required for [`FourTemperatureLLB`](@ref), as it gives the thresholds of the model well-defined derivatives. A parameter
whose value is zero also needs `steps`, which takes the same form as the parameters. With noise, the derivative refers to a single realization, and
the seed should therefore be kept fixed.

## Verifying a gradient

Three checks are recommended before a gradient is used.

- The run has to be long enough. `unsettled` states how much the gradient still changed in the last tenth of the run, and a warning is issued above 1
  %. For magnetic objectives this value is always zero and carries no information.
- At least one derivative should be verified with two additional runs, as shown above. For shapes, this comparison requires [`moved_mesh`](@ref),
  because a newly generated mesh alters the result by itself.
- Step-like objectives need caution. A cell of GdFeCo has either switched or not, so the mean over many cells resembles a staircase, and its
  derivative reveals little about large changes.
