"""
    MagnetSnapshot(; after = 0, step = 1e-15)

The state of the magnet of a [`FourTemperatureLLB`](@ref) or a [`DynamicLLG`](@ref) at the end of a run, or at the time `after` (s) later, once its
cells have continued without light in steps of at most `step` (s), as in [`evolve!`](@ref). A short run of the light is therefore sufficient to
determine the later state in the dark. The result contains the [`fields`](@ref) of a [`MagneticState`](@ref) or [`SpinState`](@ref). The run itself is
not affected.
"""
struct MagnetSnapshot <: AbstractMonitor
    after::Float64
    step::Float64
end

function MagnetSnapshot(; after = 0.0, step = 1e-15)
    T = to_si(after, Time())
    isfinite(T) && T ≥ 0 || throw(ArgumentError("the time `after` of a MagnetSnapshot must not be negative; got $after"))
    return MagnetSnapshot(T, checked_step(step))
end

validate_monitor(::MagnetSnapshot, model, grid) = any(t -> t isa Union{FourTemperatureLLB,DynamicLLG}, all_terms(model)) ? nothing :
    throw(ArgumentError("a MagnetSnapshot needs a FourTemperatureLLB or a DynamicLLG in terms"))
supports_dg(::MagnetSnapshot) = true

struct MagnetSnapshotState
    after::Float64
    step::Float64
end
instantiate_monitor(m::MagnetSnapshot, grid, ctx) = MagnetSnapshotState(m.after, m.step)
sample!(::MagnetSnapshotState, ws) = nothing

function result(s::MagnetSnapshotState, ws)
    state, term = magnetic_state(ws), magnet_of(ws.states).term
    if s.after > 0
        if state isa MagneticState
            evolve!(state, s.after; s.step, term.noise, term.smooth, every = s.after, ws.backend)
        else
            evolve!(state, s.after; s.step, every = s.after, ws.backend)
        end
    end
    return fields(state)
end
