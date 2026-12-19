"""
    MagnetoPhotonic

Time-domain electromagnetics for magneto-photonics. One physical model, written as a set
of terms, is discretized by Yee FDTD (and, from stop 2, by nodal DGTD) and solved on the CPU
or GPU through KernelAbstractions.

This is version 1 under development (branch `v1-dev`). Version 0.3.0, used in the paper,
is at tag `v0.3.0`.
"""
module MagnetoPhotonic

using KernelAbstractions
using Printf

export OpticalUnits, PrecisionPolicy, Float64Precision, MixedPrecision
export Medium, Drude, Lorentz, permittivity, vacuum
export Scene1D, Slab, add!
export MaxwellModel, LinearMaxwell, DispersivePoles, PlaneWavePulse, MurBoundary
export FluxSpectrum, EnergyLedger
export YeeFDTD, discretize, step!, solve!, results, fields, set_initial_field!

# The protocol for writing new terms and monitors.
public AbstractTerm, validate_term, instantiate_term, apply_term!, term_energetics
public acts_on, clock, provides, needs, provided, Lagged, EveryStep, Every
public HStep, EStep, EndStep, StepInfo
public AbstractMonitor, validate_monitor, instantiate_monitor, sample!, result
public internal, si, to_si, unit_scale

include("core/physical_constants.jl")
include("core/units.jl")
include("core/precision_policy.jl")
include("core/schedule.jl")
include("core/device.jl")
include("materials/laws.jl")
include("materials/medium.jl")
include("geometry/scene1d.jl")
include("terms/protocol.jl")
include("monitors/protocol.jl")
include("model.jl")
include("fdtd/yee1d.jl")
include("terms/linear_maxwell.jl")
include("terms/dispersive_poles.jl")
include("terms/plane_wave_pulse.jl")
include("terms/mur_boundary.jl")
include("monitors/flux_spectrum.jl")
include("monitors/energy_ledger.jl")
include("fdtd/discretize.jl")
include("preflight.jl")

end
