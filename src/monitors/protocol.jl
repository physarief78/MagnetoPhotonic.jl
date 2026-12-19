"""
    AbstractMonitor

Something that measures the fields without changing them. A monitor implements

    validate_monitor(monitor, model, grid)      # optional
    instantiate_monitor(monitor, grid, ctx) -> state
    sample!(state, ws)                          # before the first step and after every step
    result(state, ws) -> NamedTuple             # in SI units
"""
abstract type AbstractMonitor end

"""
    validate_monitor(monitor, model, grid)

Throw an `ArgumentError` that says what to change if the monitor cannot run.
"""
validate_monitor(::AbstractMonitor, model, grid) = nothing

"""
    instantiate_monitor(monitor, grid, ctx) -> state

Build the monitor's state. `ctx` holds what [`instantiate_term`](@ref) sees, plus every
term and its state in execution order (`ctx.terms`, `ctx.states`).
"""
function instantiate_monitor end

"""
    sample!(state, ws)

Called once before the first step (`ws.n == 0`) and after every step, when the
workspace holds E at time `ws.t` and H at `ws.t − dt/2`. Must not allocate, except on
the steps where it records to the host, as an [`EnergyLedger`](@ref) does every
`every` steps.
"""
function sample! end

"""
    result(state, ws) -> NamedTuple

What the monitor measured, in SI units.
"""
function result end
