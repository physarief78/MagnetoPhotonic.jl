"""
    YeeWorkspace

The complete run-time state of a Yee simulation: the grid, the scene on the grid, the fields
E and H in internal units on the backend, the term states in execution order with their
schedule per phase, the monitors and the coupling quantities. It is created by
[`discretize`](@ref).

`E` and `H` are arrays of size `(Nx, Ny, Nz, 3)`; the last index is the component. After a
step, E is at the time `t` and H at t − Δt/2.
"""
mutable struct YeeWorkspace{N,P<:PrecisionPolicy,B,A,Mat,St<:Tuple,Sc<:NamedTuple,Mo,C<:NamedTuple,Mod}
    const model::Mod
    const grid::YeeGrid{N}
    const raster::Raster
    const material::Mat
    const units::OpticalUnits
    const precision::P
    const backend::B
    const E::A
    const H::A
    const states::St
    const term_names::Vector{String}
    const schedule::Sc
    const monitors::Mo
    const coupling::C
    n::Int
    t::Float64
end

dimension(::YeeWorkspace{N}) where {N} = N

"""
    step!(ws)

Advance the simulation by one time step, which consists of the H half step, the E half step
and the end of the step. Each of them runs its terms in execution order, after which the
monitors sample. Before the first step, the monitors also sample the initial state. The
function allocates nothing.
"""
function step!(ws::YeeWorkspace)
    ws.n == 0 && sample_all!(Tuple(ws.monitors), ws)
    step_unwatched!(ws)
    sample_all!(Tuple(ws.monitors), ws)
    return ws
end

"A time step without the monitors."
function step_unwatched!(ws::YeeWorkspace)
    info = StepInfo(ws.n, ws.t, ws.grid.dt)
    run_phase!(ws.schedule.H, ws, HStep(), info)
    run_phase!(ws.schedule.E, ws, EStep(), info)
    run_phase!(ws.schedule.End, ws, EndStep(), info)
    ws.n += 1
    ws.t = ws.n * ws.grid.dt
    return ws
end

# Recursion over tuples of (state, clock) pairs: unrolled by the compiler, so type-stable.
@inline run_phase!(::Tuple{}, ws, phase, info) = nothing
@inline function run_phase!(entries::Tuple, ws, phase, info)
    state, c = first(entries)
    fires(c, info.n) && apply_term!(state, ws, phase, info)
    return run_phase!(Base.tail(entries), ws, phase, info)
end

@inline sample_all!(::Tuple{}, ws) = nothing
@inline function sample_all!(monitors::Tuple, ws)
    sample!(first(monitors), ws)
    return sample_all!(Base.tail(monitors), ws)
end

"""
    solve!(ws; tstop, checkpoint_path = nothing, checkpoint_every = 0) -> results

Advance the simulation until the time reaches `tstop` (s) and return the results of the
monitors in SI units. Every 1024 steps, and at the end, the fields are checked for values
that are not finite. If one is found, the run stops and reports its step, time and position.

If `checkpoint_path` is given (requires `using HDF5`), an atomic HDF5 checkpoint is saved
every `checkpoint_every` steps (when `checkpoint_every > 0`) and at the end of the run.
"""
function solve!(ws::YeeWorkspace; tstop, checkpoint_path = nothing, checkpoint_every::Integer = 0)
    run_to!(ws, tstop; checkpoint_path, checkpoint_every)
    return results(ws)
end

"Step until the time reaches `tstop` (s), optionally saving periodic and final HDF5 checkpoints."
function run_to!(ws::YeeWorkspace, tstop; checkpoint_path = nothing, checkpoint_every::Integer = 0)
    every = check_checkpoint_args(checkpoint_path, checkpoint_every)
    t_end = internal(ws.units, to_si(tstop, Time()), Time())
    nsteps = max(0, ceil(Int, (t_end - ws.t) / ws.grid.dt - 1e-9))
    last_saved = -1
    for s in 1:nsteps
        step!(ws)
        (s % 1024 == 0 || s == nsteps) && check_finite(ws)
        if checkpoint_path !== nothing && every > 0 && ws.n % every == 0
            save_checkpoint(checkpoint_path, ws)
            last_saved = ws.n
        end
    end
    KernelAbstractions.synchronize(ws.backend)
    if checkpoint_path !== nothing && last_saved != ws.n
        save_checkpoint(checkpoint_path, ws)
    end
    return ws
end

"""
    check_finite(ws)

Throw an error naming the step, time and position of the first E or H value that is not
finite. One reduction on the device when all is well.
"""
function check_finite(ws::YeeWorkspace)
    fine = all(isfinite, ws.E) && all(isfinite, ws.H)
    all_ranks(ranks_of(ws.grid), fine) && return nothing
    fine && error("the fields of another rank are not finite after step $(ws.n): the simulation is unstable or a source is not finite")
    u, g = ws.units, ws.grid
    for (name, F) in (("E", ws.E), ("H", ws.H))
        values = Array(F)
        i = findfirst(!isfinite, values)
        i === nothing && continue
        I = CartesianIndices(values)[i]
        c = I[4]
        r = site_position(g, Symbol(name), c, Tuple(I)[1:3])
        where_ = join((string(AXIS_NAMES[a], " = ", format_length(si(u, r[a], Length()))) for a in 1:dimension(g)), ", ")
        error("$(name)$(AXIS_NAMES[c]) is $(values[i]) at $where_ after step $(ws.n) " *
              "(t = $(format_time(si(u, ws.t, Time())))): the simulation is unstable or a source is not finite")
    end
end

"""
    results(ws)

The results of all monitors, in SI units, under the names given in the model.
"""
function results(ws::YeeWorkspace)
    KernelAbstractions.synchronize(ws.backend)
    return map(m -> result(m, ws), ws.monitors)
end

"""
    fields(ws) -> (; t, E, H, nodes, half_nodes)

Return copies of the fields in SI units: `E.x`, `E.y`, `E.z` (V/m) at the time `t` (s), and `H.x`, `H.y`,
`H.z` (A/m) at t − Δt/2, each as an array over the axes of the scene. Component c of E lies at the half nodes
along axis c and at the nodes along the other axes, and the reverse applies to H. `nodes` and `half_nodes`
contain the positions (m) along each axis. With a [`BlochPeriodic`](@ref) the values are complex. If several
ranks share the run, each receives the sites that it owns.
"""
function fields(ws::YeeWorkspace{N}) where {N}
    ws.grid.part === nothing || return own_fields(ws)
    KernelAbstractions.synchronize(ws.backend)
    u, g = ws.units, ws.grid
    shape(F) = reshape(F, size(F)[1:N])
    E = host64(ws.E) .* unit_scale(u, ElectricField())
    H = host64(ws.H) .* unit_scale(u, MagneticField())
    comps(F) = NamedTuple{(:x, :y, :z)}(ntuple(c -> shape(F[:, :, :, c]), 3))
    nodes = NamedTuple{AXIS_NAMES[1:N]}(ntuple(a -> g.axes[a].nodes_si[1:nsites(g.axes[a])], N))
    half = NamedTuple{AXIS_NAMES[1:N]}(ntuple(a -> [si(u, half_node(g.axes[a], i), Length()) for i in 1:ncells(g.axes[a])], N))
    return (; t = si(u, ws.t, Time()), E = comps(E), H = comps(H), nodes, half_nodes = half)
end

function own_fields(ws::YeeWorkspace{N}) where {N}
    KernelAbstractions.synchronize(ws.backend)
    u, g = ws.units, ws.grid
    own(F) = reshape(F[owned_nodes(g)..., :], map(length, owned_nodes(g))[1:N]..., 3)
    E = own(host64(ws.E)) .* unit_scale(u, ElectricField())
    H = own(host64(ws.H)) .* unit_scale(u, MagneticField())
    comps(F) = NamedTuple{(:x, :y, :z)}(ntuple(c -> copy(selectdim(F, N + 1, c)), 3))
    nodes = NamedTuple{AXIS_NAMES[1:N]}(ntuple(a -> g.axes[a].nodes_si[owned_nodes(g)[a]], N))
    half = NamedTuple{AXIS_NAMES[1:N]}(ntuple(a -> [si(u, half_node(g.axes[a], i), Length()) for i in owned_cells(g)[a]], N))
    return (; t = si(u, ws.t, Time()), E = comps(E), H = comps(H), nodes, half_nodes = half)
end

"""
    set_initial_field!(ws, E; H = nothing)

Set the fields before the first step. `E(r...)` receives the position in m (one coordinate
per dimension) and returns the three components of E in V/m, evaluated at the site of each
component. `H(r...)`, in A/m, is evaluated at −Δt/2, the time at which H starts, and if it
is omitted, H starts at zero. Sites on perfectly conducting walls remain zero. With a
[`BlochPeriodic`](@ref), both functions may return complex amplitudes.

All terms subsequently refresh their copies of the fields ([`refresh_term!`](@ref)).
"""
function set_initial_field!(ws::YeeWorkspace{N}, Efun; H = nothing) where {N}
    ws.n == 0 || throw(ArgumentError("set_initial_field! works only before the first step"))
    fill_field!(ws, ws.E, :E, Efun, ElectricField())
    H === nothing ? fill!(ws.H, zero(eltype(ws.H))) : fill_field!(ws, ws.H, :H, H, MagneticField())
    for s in ws.states
        refresh_term!(s, ws)
    end
    return ws
end

function fill_field!(ws::YeeWorkspace{N}, F, field, f, dimension) where {N}
    u, g = ws.units, ws.grid
    T = eltype(F)
    all_of_it = whole(g)
    n, periodic = ncells(all_of_it), periodic_axes(all_of_it)
    values = zeros(T, size(F))
    for I in CartesianIndices(values)
        c = I[4]
        J, factor = whole_index(g, Tuple(I)[1:3])               # a ghost cell takes the field where it belongs
        active = field === :E ? is_active_E(c, J, n, periodic) : is_active_H(c, J, n)
        active && !is_padding(g, field, c, Tuple(I)[1:3]) || continue
        r = site_position(all_of_it, field, c, J)
        v = f(ntuple(a -> si(u, r[a], Length()), N)...)
        value = internal(u, to_si(v[c], dimension), dimension)
        values[I] = factor == 1 ? T(value) : T(value * factor)
    end
    copyto!(F, values)
    return F
end
