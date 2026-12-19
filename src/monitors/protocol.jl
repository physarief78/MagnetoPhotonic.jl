"""
    AbstractMonitor

Something that measures the fields without changing them. A monitor implements

    validate_monitor(monitor, model, settings)  # optional
    instantiate_monitor(monitor, grid, ctx) -> state
    sample!(state, ws)                          # after every step; must not allocate
    result(state, ws) -> NamedTuple             # in SI units
"""
abstract type AbstractMonitor end

"""
    validate_monitor(monitor, model, settings)

Throw an `ArgumentError` that says what to change if the monitor cannot run.
"""
validate_monitor(::AbstractMonitor, model, settings) = nothing

"""
    instantiate_monitor(monitor, grid, ctx) -> state
"""
function instantiate_monitor end

"""
    sample!(state, ws)

Called after every step, when the workspace holds E at time `ws.t` and H at `ws.t − dt/2`.
"""
function sample! end

"""
    result(state, ws) -> NamedTuple

What the monitor measured, in SI units.
"""
function result end
