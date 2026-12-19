# A test-only term that closes a two-way coupling loop with DispersivePoles:
# field → absorbed power → electron heating → pole damping → field.

using MagnetoPhotonic.KernelAbstractions: @kernel, @index, @Const

"""
    ToyElectronHeat(; heat_capacity, damping_per_kelvin)

The poles' absorbed power heats the electrons of each (node, medium) entry,

    f C ∂ₜΔT = p_abs,

and the temperature rise multiplies the pole damping on the next step by 1 + κ ΔT. The
temperature rise is kept in Float64 as an increment, never as an absolute temperature.
"""
Base.@kwdef struct ToyElectronHeat <: MP.AbstractTerm
    heat_capacity::Float64        # C, J m⁻³ K⁻¹
    damping_per_kelvin::Float64   # κ, K⁻¹
end

MP.acts_on(::ToyElectronHeat) = (MP.EndStep(),)
MP.needs(::ToyElectronHeat) = (:absorbed_power,)
MP.provides(::ToyElectronHeat) = (:hot_damping,)

struct ToyElectronHeatState{A,Acc,K}
    ΔT::Acc           # temperature rise of each entry, Float64
    scale::A          # damping factor of each entry, provided as :hot_damping
    fill::A           # fill fraction of each entry
    C::Float64        # heat capacity, internal units per kelvin
    κ::Float64
    update!::K
end

function MP.instantiate_term(t::ToyElectronHeat, grid, ctx)
    poles = ctx.providers[:absorbed_power]
    T, Tacc = MP.field_type(ctx.precision), MP.accum_type(ctx.precision)
    n = length(poles.p_abs)
    C = MP.internal(ctx.units, t.heat_capacity, MP.HeatCapacity())
    return ToyElectronHeatState(MP.device_zeros(ctx.backend, Tacc, n), MP.to_device(ctx.backend, ones(T, n)),
                                poles.entry_fill, C, t.damping_per_kelvin, toy_heat!(ctx.backend))
end

MP.provided(s::ToyElectronHeatState) = (; hot_damping = s.scale)

@kernel function toy_heat!(ΔT, scale, @Const(p), @Const(f), dt_over_C, κ)
    e = @index(Global)
    @inbounds begin
        ΔT[e] += dt_over_C * p[e] / f[e]
        scale[e] = 1 + κ * ΔT[e]
    end
end

function MP.apply_term!(s::ToyElectronHeatState, ws, ::MP.EndStep, info)
    isempty(s.ΔT) && return nothing
    s.update!(s.ΔT, s.scale, ws.coupling.absorbed_power, s.fill, info.dt / s.C, s.κ; ndrange = length(s.ΔT))
    return nothing
end

"Heat given to the electrons so far, internal units, per area."
thermal_energy(s::ToyElectronHeatState, ws) = sum(Array(s.fill) .* s.C .* Array(s.ΔT); init = 0.0) * ws.grid.dx
