"""
    YeeFDTD(; dx, courant = 0.99)

Yee finite differences on a uniform grid with spacing `dx` (m) and time step
dt = `courant` × dx / c₀. In 1D, stability needs courant ≤ √(ε∞ μ∞) of every medium,
and `courant = 1` makes propagation in vacuum exact.
"""
struct YeeFDTD
    dx::Float64
    courant::Float64
end
YeeFDTD(; dx, courant = 0.99) = YeeFDTD(to_si(dx, Length()), Float64(courant))

"""
    YeeGrid1D

The 1D Yee grid in internal units: Eʸ at the nodes xᵢ = (i − 1) dx, i = 1, …, nx + 1, and
Hᶻ at the half nodes (k − ½) dx, k = 1, …, nx. The end nodes belong to the boundaries:
without a boundary term they stay zero (perfect conductors).
"""
struct YeeGrid1D
    nx::Int
    dx::Float64
    dt::Float64
end

node_position(g::YeeGrid1D, i) = (i - 1) * g.dx
half_node_position(g::YeeGrid1D, k) = (k - 0.5) * g.dx

"Index of the E node nearest to the internal position x."
nearest_node(g::YeeGrid1D, x) = round(Int, x / g.dx) + 1

"""
    Raster1D

The scene on the grid. `media` lists the distinct media ordered by name; `fills[i]` gives,
for E node i, the media covering its cell [xᵢ − dx/2, xᵢ + dx/2] as `id => fraction`; and
`eps_inf[i]` is the fraction-weighted ε∞, exact for the tangential Eʸ of a 1D grid.
"""
struct Raster1D
    media::Vector{Medium}
    fills::Vector{Vector{Pair{Int,Float64}}}
    eps_inf::Vector{Float64}
end

function rasterize(scene::Scene1D, grid::YeeGrid1D)
    painted = segments(scene)
    media = sort!(unique(m.name for (_, _, m) in painted))
    lookup = Dict{String,Int}(name => id for (id, name) in enumerate(media))
    by_name = Dict{String,Medium}()
    for (_, _, m) in painted
        known = get!(by_name, m.name, m)
        known == m || throw(ArgumentError("two different media are both named \"$(m.name)\""))
    end
    dx = scene.length / grid.nx
    fills = Vector{Vector{Pair{Int,Float64}}}(undef, grid.nx + 1)
    eps_inf = zeros(grid.nx + 1)
    for i in 1:grid.nx+1
        lo = max((i - 1.5) * dx, 0.0)
        hi = min((i - 0.5) * dx, scene.length)
        share = zeros(length(media))
        for (x0, x1, m) in painted
            overlap = min(x1, hi) - max(x0, lo)
            overlap > 0 && (share[lookup[m.name]] += overlap / (hi - lo))
        end
        share[share .< 1e-12] .= 0          # rounding slivers where a boundary meets a cell edge
        share ./= sum(share)
        fills[i] = [id => share[id] for id in eachindex(media) if share[id] > 0]
        eps_inf[i] = sum(share[id] * by_name[media[id]].eps_inf for id in eachindex(media))
    end
    return Raster1D([by_name[name] for name in media], fills, eps_inf)
end

"""
    YeeWorkspace1D

Everything a 1D Yee simulation needs at run time: the grid, the fields Eʸ and Hᶻ in
internal units on the backend, the term states in execution order, their schedule per
phase, the monitors and the coupling quantities. Made by [`discretize`](@ref).
"""
mutable struct YeeWorkspace1D{P<:PrecisionPolicy,B,A,St<:Tuple,Sc<:NamedTuple,Mo,C<:NamedTuple,Mod}
    const model::Mod
    const grid::YeeGrid1D
    const raster::Raster1D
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

"""
    step!(ws)

Advance the simulation by one time step: the H half step, the E half step and the end of
step, each running its terms in execution order; then the monitors sample. Allocates nothing.
"""
function step!(ws::YeeWorkspace1D)
    info = StepInfo(ws.n, ws.t, ws.grid.dt)
    run_phase!(ws.schedule.H, ws, HStep(), info)
    run_phase!(ws.schedule.E, ws, EStep(), info)
    run_phase!(ws.schedule.End, ws, EndStep(), info)
    ws.n += 1
    ws.t = ws.n * ws.grid.dt
    sample_all!(Tuple(ws.monitors), ws)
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
    solve!(ws; tstop) -> results

Step until the time reaches `tstop` (s), then return the monitor results in SI units.
"""
function solve!(ws::YeeWorkspace1D; tstop)
    t_end = internal(ws.units, to_si(tstop, Time()), Time())
    nsteps = max(0, ceil(Int, (t_end - ws.t) / ws.grid.dt - 1e-9))
    for _ in 1:nsteps
        step!(ws)
    end
    KernelAbstractions.synchronize(ws.backend)
    return results(ws)
end

"""
    results(ws)

The results of all monitors, in SI units, under the names given in the model.
"""
function results(ws::YeeWorkspace1D)
    KernelAbstractions.synchronize(ws.backend)
    return map(m -> result(m, ws), ws.monitors)
end

"""
    fields(ws) -> (; t, x_E, E, x_H, H)

Copies of the fields in SI units: Eʸ (V/m) at the E nodes `x_E` (m) at time `t` (s), and
Hᶻ (A/m) at the half nodes `x_H` at time t − dt/2.
"""
function fields(ws::YeeWorkspace1D)
    KernelAbstractions.synchronize(ws.backend)
    u, g = ws.units, ws.grid
    x_E = [si(u, node_position(g, i), Length()) for i in 1:g.nx+1]
    x_H = [si(u, half_node_position(g, k), Length()) for k in 1:g.nx]
    E = [si(u, Float64(e), ElectricField()) for e in Array(ws.E)]
    H = [si(u, Float64(h), MagneticField()) for h in Array(ws.H)]
    return (; t = si(u, ws.t, Time()), x_E, E, x_H, H)
end

"""
    set_initial_field!(ws, E)

Set Eʸ at t = 0 from a function `E(x)` of the position in m, returning V/m; Hᶻ starts at
zero. Only before the first step. The end nodes stay zero.
"""
function set_initial_field!(ws::YeeWorkspace1D, Efun)
    ws.n == 0 || throw(ArgumentError("set_initial_field! works only before the first step"))
    u, g = ws.units, ws.grid
    T = eltype(ws.E)
    values = [T(internal(u, to_si(Efun(si(u, node_position(g, i), Length())), ElectricField()), ElectricField()))
              for i in 1:g.nx+1]
    values[1] = values[end] = zero(T)
    copyto!(ws.E, values)
    fill!(ws.H, zero(T))
    return ws
end
