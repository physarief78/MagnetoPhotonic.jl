"""
Unitful quantities as inputs: every user-facing constructor passes its arguments through
`MagnetoPhotonic.to_si`, which this extension teaches to convert quantities. A quantity
of the wrong dimension throws a `DimensionError`. No Unitful type reaches the solver.
"""
module MagnetoPhotonicUnitfulExt

using MagnetoPhotonic
using Unitful

const MP = MagnetoPhotonic

si_unit(::MP.Length) = u"m"
si_unit(::MP.Time) = u"s"
si_unit(::MP.Rate) = u"s^-1"
si_unit(::MP.Wavenumber) = u"m^-1"
si_unit(::MP.ElectricField) = u"V/m"
si_unit(::MP.MagneticField) = u"A/m"
si_unit(::MP.FluxDensity) = u"T"
si_unit(::MP.EnergyDensity) = u"J/m^3"
si_unit(::MP.PowerDensity) = u"W/m^3"
si_unit(::MP.EnergyPerArea) = u"J/m^2"
si_unit(::MP.EnergyPerLength) = u"J/m"
si_unit(::MP.Energy) = u"J"
si_unit(::MP.HeatCapacity) = u"J/(m^3*K)"
si_unit(::MP.DipoleMoment) = u"C*m"

MP.to_si(x::Unitful.Quantity, d::MP.Dimension) = Float64(ustrip(si_unit(d), x))

end
