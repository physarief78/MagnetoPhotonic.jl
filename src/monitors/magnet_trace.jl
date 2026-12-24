"""
    MagnetTrace(; position = nothing, every = 8)

The history of the magnet of a [`FourTemperatureLLB`](@ref), recorded every `every` steps: the time `t` (s), the
temperatures `Te`, `Tl`, `Ts_TM` and `Ts_RE` (K), the easy-axis components `m_TM` and `m_RE`, and the heat `absorbed` from the
light and `lost` to the substrate (J/m³). They are means over the volume of the magnet, or those of the cell
at `position` (m).

The magnet follows the light in windows of the `every` steps of its term, so a record holds its state at the end
of the last window.
"""
struct MagnetTrace <: AbstractMonitor
    position::Union{Nothing,Vector{Float64}}
    every::Int
    function MagnetTrace(; position = nothing, every::Integer = 8)
        every > 0 || throw(ArgumentError("MagnetTrace every must be positive"))
        return new(position === nothing ? nothing : point_si(position), Int(every))
    end
end

function validate_monitor(m::MagnetTrace, model, grid)
    any(t -> t isa FourTemperatureLLB, all_terms(model)) || throw(ArgumentError("a MagnetTrace needs a FourTemperatureLLB in terms"))
    N = length(model.scene.size)
    m.position === nothing || length(m.position) == N || throw(ArgumentError("a MagnetTrace in a $(N)D scene needs $N coordinates"))
    return nothing
end
supports_dg(::MagnetTrace) = true

struct MagnetTraceState{S,V}
    magnet::S
    share::V                         # of each cell in the mean
    every::Int
    t::Vector{Float64}
    rows::Vector{NTuple{8,Float64}}
end

function instantiate_monitor(m::MagnetTrace, grid, ctx)
    s = magnet_of(ctx.states)
    V, number = s.heat.volume, s.heat.number
    share = if m.position === nothing
        V ./ sum(V)
    else
        c = cell_at(s.grid, m.position)
        c in number || throw(ArgumentError("the cell at the position of the MagnetTrace holds none of the magnet"))
        Float64.(number .== c)
    end
    return MagnetTraceState(s, to_device(ctx.backend, share), m.every, Float64[], NTuple{8,Float64}[])
end

function sample!(s::MagnetTraceState, ws)
    ws.n % s.every == 0 || return nothing
    push!(s.t, si(ws.units, s.magnet.done * time_step(ws), Time()))
    push!(s.rows, trace_mean(s.magnet.cells, s.share))
    return nothing
end

result(s::MagnetTraceState, ws) = trace_table(s.t, s.rows)
