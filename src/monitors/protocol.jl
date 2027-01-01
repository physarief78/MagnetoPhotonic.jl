"""
    AbstractMonitor

The supertype of monitors, which measure the fields without changing them. A monitor
implements

    validate_monitor(monitor, model, grid)      # optional
    instantiate_monitor(monitor, grid, ctx) -> state
    sample!(state, ws)                          # before the first step and after every step
    result(state, ws) -> NamedTuple             # in SI units
"""
abstract type AbstractMonitor end

"""
    validate_monitor(monitor, model, grid)

Throw an `ArgumentError` that states what has to be changed if the monitor cannot run.
"""
validate_monitor(::AbstractMonitor, model, grid) = nothing

"""
    instantiate_monitor(monitor, grid, ctx) -> state

Build the state of the monitor. `ctx` contains the same information as for
[`instantiate_term`](@ref), together with every term and its state in execution order
(`ctx.terms`, `ctx.states`).
"""
function instantiate_monitor end

"""
    sample!(state, ws)

Called once before the first step (`ws.n == 0`) and after every step, when the workspace
contains E at time `ws.t` and H at `ws.t − dt/2`. The method may not allocate, except in the
steps in which it records to the host, as an [`EnergyLedger`](@ref) does every `every`
steps.
"""
function sample! end

"""
    result(state, ws) -> NamedTuple

The result of the monitor, in SI units.
"""
function result end

# A monitor may watch a box `(from, to)`, two opposite corners, or a sphere `(center, radius)`.

box_si(::Nothing) = nothing
box_si((from, to)) = (point_si(from), point_si(to))

sphere_si(::Nothing) = nothing
function sphere_si((center, radius))
    R = to_si(radius, Length())
    R > 0 || throw(ArgumentError("a sphere needs a positive radius; got $R m"))
    return (point_si(center), R)
end

"The box or the sphere of a monitor, for messages."
function describe_region(m)
    (; box, sphere) = m
    place(r) = "(" * join(format_length.(r), ", ") * ")"
    sphere === nothing || return "the sphere of radius $(format_length(sphere[2])) around $(place(sphere[1]))"
    return box === nothing ? "the whole scene" : "the box from $(place(box[1])) to $(place(box[2]))"
end

"Check that the box or the sphere of a monitor has one coordinate per axis of the scene."
function check_region(m, D)
    (; box, sphere) = m
    points = box !== nothing ? box : sphere !== nothing ? (sphere[1],) : ()
    all(p -> length(p) == D, points) || throw(ArgumentError(
        "the box or sphere of a $(nameof(typeof(m))) in a $(D)D scene needs $D coordinates per point"))
    return nothing
end
