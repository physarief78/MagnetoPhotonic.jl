# Extension protocol

The names required to define new terms, monitors and energies, with examples in the [Developer guide](@ref). They are public but not exported and are therefore written with the prefix `MagnetoPhotonic.`

## Terms

```@docs
MagnetoPhotonic.AbstractTerm
MagnetoPhotonic.validate_term
MagnetoPhotonic.instantiate_term
MagnetoPhotonic.apply_term!
MagnetoPhotonic.refresh_term!
MagnetoPhotonic.check_time_step
```

## Order and clocks

```@docs
MagnetoPhotonic.acts_on
MagnetoPhotonic.runs_at
MagnetoPhotonic.runs_in_stages
MagnetoPhotonic.clock
MagnetoPhotonic.EveryStep
MagnetoPhotonic.Every
MagnetoPhotonic.provides
MagnetoPhotonic.provided
MagnetoPhotonic.needs
MagnetoPhotonic.uses
MagnetoPhotonic.Lagged
MagnetoPhotonic.just_updated
```

## Phases

```@docs
MagnetoPhotonic.HStep
MagnetoPhotonic.EStep
MagnetoPhotonic.EndStep
MagnetoPhotonic.RKStage
MagnetoPhotonic.StepInfo
MagnetoPhotonic.StageInfo
```

## Energy

```@docs
MagnetoPhotonic.term_energetics
MagnetoPhotonic.reports_energy
MagnetoPhotonic.changes_inside
MagnetoPhotonic.box_weight
```

## Monitors

```@docs
MagnetoPhotonic.AbstractMonitor
MagnetoPhotonic.validate_monitor
MagnetoPhotonic.instantiate_monitor
MagnetoPhotonic.sample!
MagnetoPhotonic.result
```

## Energies of a ferromagnet

```@docs
MagnetoPhotonic.MagneticEnergy
MagnetoPhotonic.energy_density
MagnetoPhotonic.couples_cells
```

## Restart files and ranks

```@docs
MagnetoPhotonic.checkpoint_state
MagnetoPhotonic.restore_checkpoint_state!
MagnetoPhotonic.supports_ranks
```

## Workspaces

```@docs
MagnetoPhotonic.YeeWorkspace
MagnetoPhotonic.DGWorkspace
MagnetoPhotonic.HybridWorkspace
```

## Units

```@docs
MagnetoPhotonic.internal
MagnetoPhotonic.si
MagnetoPhotonic.to_si
MagnetoPhotonic.unit_scale
MagnetoPhotonic.Dimension
MagnetoPhotonic.Length
MagnetoPhotonic.Time
MagnetoPhotonic.Rate
MagnetoPhotonic.Wavenumber
MagnetoPhotonic.ElectricField
MagnetoPhotonic.MagneticField
MagnetoPhotonic.FluxDensity
MagnetoPhotonic.EnergyDensity
MagnetoPhotonic.PowerDensity
MagnetoPhotonic.EnergyPerArea
MagnetoPhotonic.EnergyPerLength
MagnetoPhotonic.Energy
MagnetoPhotonic.HeatCapacity
MagnetoPhotonic.DipoleMoment
```

## Constants

```@docs
MagnetoPhotonic.c₀
MagnetoPhotonic.ε₀
MagnetoPhotonic.μ₀
MagnetoPhotonic.Z₀
```

## Number types and arrays

```@docs
MagnetoPhotonic.field_type
MagnetoPhotonic.geometry_type
MagnetoPhotonic.accum_type
MagnetoPhotonic.time_type
MagnetoPhotonic.to_device
MagnetoPhotonic.device_zeros
```
