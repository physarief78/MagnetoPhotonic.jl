# Magnetophotonics

A magnet can be included in a model in three ways:

| You want | Use |
|:--|:--|
| the light that a given magnetization turns | [`VoigtGyrotropy`](@ref)`(magnetization = …)` |
| a ferrimagnet that light heats and switches | [`FourTemperatureLLB`](@ref) |
| a ferromagnet that precesses | [`DynamicLLG`](@ref) |

In addition, [`InverseFaradayTorque`](@ref) allows circularly polarized light to rotate the magnetization of either type of magnet.

## A fixed magnetization

```julia
terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = (1, 0, 0)))
```

The magnetization can be a vector, a function of position, or the state obtained from a previous run. It acts on every pole that has an `omega_c`
([Scenes and media](@ref)). The Faraday or Kerr angle follows from the ratio of the two components of the transmitted or reflected light, as
demonstrated in `examples/film_rotation.jl`.

## Heat and switching

[`FourTemperatureLLB`](@ref) describes the temperatures of the electrons, the lattice and the spins, together with the magnetizations of the two
sublattices. The light heats the electrons through the poles of the medium, while `VoigtGyrotropy()` without an argument couples the changing
magnetization back to the light:

```julia
terms = (LinearMaxwell(), DispersivePoles(), FourTemperatureLLB(gdfeco; easy_axis = :x), VoigtGyrotropy())
```

The magnet continues to evolve for picoseconds after the light has left. [`magnetic_state`](@ref) extracts it from the run, after which its evolution
in the dark can be computed at little cost:

```julia
solve!(ws; tstop = 80e-15)
state = magnetic_state(ws)
evolve!(state, 20e-12)
probe = VoigtGyrotropy(magnetization = state)       # a term of the next model
```

The magnet can also be studied without any light field. In the following example, a pulse of absorbed power heats a single cell:

```@example magnet
using MagnetoPhotonic, Printf

function after_pulse(energy; duration = 50e-15)                   # J/m³, s
    state = MagneticState()
    σ, t₀ = duration / 2sqrt(2log(2)), 2duration
    power(t) = energy / (σ * sqrt(2π)) * exp(-(t - t₀)^2 / 2σ^2)
    hot = evolve!(state, 0.5e-12; power)
    cold = evolve!(state, 20e-12; step = 1e-15)
    return maximum(hot.Te), cold.m_TM[end], cold.m_RE[end]
end

println("absorbed (J/m³)   hottest electrons (K)   m of FeCo   m of Gd")
for energy in (2e8, 5e8, 8e8)
    @printf("    %.0e              %5.0f             %+.3f     %+.3f\n", energy, after_pulse(energy)...)
end
```

!!! warning "The switching rule is calibrated"
    The rule that switches GdFeCo was fitted to experiments and does not follow from a microscopic theory. Its use should be restricted to GdFeCo near
    the published conditions, and `Ferrimagnet(switching = false)` disables it. The sources of the other constants are listed at
    [`Ferrimagnet`](@ref).

The cells of the magnet exchange neither heat nor magnetization. Domain walls and heat flow along a film are therefore beyond the scope of this model.

## Precession

[`DynamicLLG`](@ref) solves the Landau–Lifshitz–Gilbert equation in the field of the simulation. The changing magnetization emits waves, which carry
energy away from the magnet. The energies of the magnet are specified as separate terms:

```julia
film = Medium("ferromagnet"; eps_inf = 10.0)
energies = (Zeeman((0, 0, 0.5)), UniaxialAnisotropy(1e4; axis = :z), Exchange(1.3e-11))
magnet = DynamicLLG(film; saturation = 8e5, damping = 0.01, cell = 5e-9, energies)
```

A new energy requires only one formula, since the field it exerts is obtained by automatic differentiation ([`MagnetoPhotonic.MagneticEnergy`](@ref)).

The field of a simulation is initially zero and therefore contains only the stray field that results from changes in **M**. If the initial
magnetization has a stray field of its own, it has to be specified through the `demagnetization` factors, which are 1 along the normal of a wide film
and 1/3 along each axis of a sphere.

## Light that turns a magnet

```julia
torque = InverseFaradayTorque(film; strength = 3e-16, wavelength = 800e-9)
model = MaxwellModel(scene; terms = (LinearMaxwell(), magnet, torque), …)
```

The value of `strength` is taken from experiment or theory. Linearly polarized light has no effect, whereas the two helicities act in opposite
directions.

## Noise

The options `FourTemperatureLLB(…; noise = true)` and `DynamicLLG(…; temperature = 300)` add the random field of the heat bath, with the strength at
which the magnet reaches thermal equilibrium. The random numbers are determined by the `seed`, the cell and the step, so a given seed produces the
same numbers on every backend.
