# The state of a magnet outside a run of the light: a snapshot of a run, the start of the next one, or
# cells of their own that evolve without light or with a given heating.

"""
    MagneticState(magnet = Ferrimagnet(); cells = 1, volume = 1e-24, initial = :up, seed = 1)

The temperatures and magnetizations of the cells of a magnet, stored on the host. [`magnetic_state`](@ref)
extracts such a state from a run with a [`FourTemperatureLLB`](@ref). This constructor creates `cells`
separate cells, each with `volume` (m³) of the magnet.

A state has three uses:

- `evolve!(state, duration; power)` advances it on its own, for cooling after a pulse or a study without
  light;
- `FourTemperatureLLB(medium; initial = state, …)` starts another run from it, on any grid or mesh with
  the same magnetic cells;
- `VoigtGyrotropy(magnetization = state)` uses it as a static magnetization, for a probe.

[`fields`](@ref)`(state)` returns its values. Where the electrons of a cell have cooled below ``0.92\\,T_C``,
the switching rule is reset in the next run and can respond to another pulse.
"""
mutable struct MagneticState
    const medium::Union{Nothing,Medium}
    const magnet::Ferrimagnet
    const easy_axis::Int
    const grid::MagneticCells
    const number::Vector{Int}        # of each cell in the grid
    const volume::Vector{Float64}    # of the magnet in it (m³)
    const cells::Vector{MagnetCell{Float64}}
    const seed::UInt64
    t::Float64                       # s
    substeps::Int
end

function MagneticState(magnet::Ferrimagnet = Ferrimagnet(); cells::Integer = 1, volume = 1e-24, initial::Symbol = :up, seed::Integer = 1)
    check_ferrimagnet(magnet)
    check_start(initial)
    cells ≥ 1 && volume > 0 || throw(ArgumentError("a MagneticState needs at least one cell with a positive volume; got $cells of $volume m³"))
    w, table = cbrt(volume), equilibrium_table(magnet)
    grid = MagneticCells((0.0, 0.0, 0.0), (w, w, w), (Int(cells), 1, 1), (Inf, Inf, Inf))
    return MagneticState(nothing, magnet, 1, grid, collect(1:cells), fill(Float64(volume), cells),
                         [first_cell(magnet, table, initial, c, UInt64(seed)) for c in 1:cells], UInt64(seed), 0.0, 0)
end

Base.show(io::IO, s::MagneticState) = print(io, "MagneticState of $(length(s.cells)) cells at $(format_time(s.t))")

"""
    magnetic_state(ws) -> MagneticState or SpinState

Return the state of the magnet of a run: a [`MagneticState`](@ref) from a [`FourTemperatureLLB`](@ref), which includes all the
light absorbed so far, or a [`SpinState`](@ref) from a [`DynamicLLG`](@ref). The run itself is not affected.
"""
function magnetic_state(ws)
    s = magnet_of(ws.states)
    s === nothing && throw(ArgumentError("the model has no magnet: add a FourTemperatureLLB or a DynamicLLG"))
    return snapshot(s, ws)
end

function snapshot(s::FourTemperatureLLBState, ws)
    cells, substeps, t = copy(s.cells), s.substeps, s.term
    if ws.n > s.done                                    # the light since the last window
        absorbed = absorbed_energy!(similar(s.absorbed), s.heat)
        substeps += follow_light!(cells, similar(s.m), copy(s.taken), absorbed, s, ws.n, si(ws.units, time_step(ws), Time()))
    end
    KernelAbstractions.synchronize(ws.backend)
    return MagneticState(t.medium, t.magnet, t.easy_axis, s.grid, copy(s.heat.number), copy(s.heat.volume), Array(cells), t.seed,
                         si(ws.units, ws.t, Time()), substeps)
end

"The state of the magnet among the states of a workspace, or nothing."
function magnet_of(states)
    i = findfirst(s -> s isa Union{FourTemperatureLLBState,DynamicLLGState}, states)
    return i === nothing ? nothing : states[i]
end

time_step(ws::YeeWorkspace) = ws.grid.dt
time_step(ws::DGWorkspace) = ws.mesh.dt

"The cells of a state for a run whose magnet has the cells `number` of the `grid`."
function cells_from(state::MagneticState, t::FourTemperatureLLB, grid, number)
    check_same_magnet(state, t.medium, grid)
    state.magnet == t.magnet && state.easy_axis == t.easy_axis ||
        throw(ArgumentError("the MagneticState has another Ferrimagnet or easy axis than the FourTemperatureLLB"))
    cells = state.cells[nearest_cells(state, number)]
    hot = 0.92 * t.magnet.curie_temperature
    return [MagnetCell(c.Te, c.Tl, c.Ts, c.m, c.Te > hot ? c.sense : 0.0, 0.0, 0.0) for c in cells]
end

function check_same_magnet(state, medium, grid)
    a, b = state.grid, grid
    same = a.count == b.count && all(abs.(a.lo .- b.lo) .≤ 1e-6 .* b.width) && all(abs.(a.width .- b.width) .≤ 1e-6 .* b.width)
    same && state.medium == medium || throw(ArgumentError(
        "the $(nameof(typeof(state))) belongs to another magnet: the medium, the box around its shapes and the size of the cells must be the same"))
    return nothing
end

"The positions in the state of the cells `number`, or of the nearest cell for one at the rim that the state lacks."
function nearest_cells(state, number)
    at = Dict(c => i for (i, c) in enumerate(state.number))
    centres = [cell_centre(state.grid, c) for c in state.number]
    return [get(at, c) do
                r = cell_centre(state.grid, c)
                argmin(i -> sum((centres[i] .- r) .^ 2), eachindex(centres))
            end for c in number]
end

# A state that turns the light: VoigtGyrotropy(magnetization = state).
checked_magnetization(s::Union{MagneticState,SpinState}) = s
largest_magnetization(t::VoigtGyrotropy{MagneticState}, model, m, units) = largest_optical(t.magnetization.magnet)
function magnetization_columns(t::VoigtGyrotropy{<:Union{MagneticState,SpinState}}, ctx)
    s = t.magnetization
    (; medium) = s
    medium === nothing && throw(ArgumentError("the $(nameof(typeof(s))) has cells of its own, not those of a scene"))
    scene = ctx.model.scene
    N = length(scene.size)
    periodic = periodic_axes(ctx.model, Val(N))
    grid = MagneticCells(scene, medium, s.grid.width, ntuple(a -> a ≤ N && periodic[a], 3))
    check_same_magnet(s, medium, grid)
    number = collect(1:length(grid))
    return CellColumns(grid, Dict(c => c for c in number), medium, optical_columns(s)[:, nearest_cells(s, number)]), nothing
end

"The magnetization that turns the light, 3 × cells along the axes of the scene."
function optical_columns(s::MagneticState)
    w, m = optical_weights(s.magnet), zeros(3, length(s.cells))
    for (i, c) in enumerate(s.cells)
        m[:, i] .= along_scene(optical_magnetization(w, c.m), s.easy_axis)
    end
    return m
end

"A vector given along (easy axis, next, next but one) in the axes of the scene, and the other way round."
along_scene(v, axis) = ntuple(a -> v[mod1(a - axis + 1, 3)], 3)
@inline along_easy_axis(v, axis) = @inbounds (v[axis], v[mod1(axis + 1, 3)], v[mod1(axis + 2, 3)])

"""
    fields(state::MagneticState)

Return the values in the cells of a magnet: their centres `x`, `y`, `z` (m) and the `volume` (m³) of magnet; the
temperatures `Te`, `Tl`, `Ts_TM`, `Ts_RE` (K); the magnetizations of the sublattices `m_TM` and `m_RE`, and `m`, which acts
on the light, as 3 × cells along the axes of the scene; and the heat `absorbed` from the light and `lost` to the substrate
(J/m³). `t` is the time (s).
"""
function fields(s::MagneticState)
    centre = [cell_centre(s.grid, c) for c in s.number]
    column(f) = map(f, s.cells)
    vectors(i) = reduce(hcat, [collect(along_scene(c.m[i], s.easy_axis)) for c in s.cells])
    return (; s.t, x = getindex.(centre, 1), y = getindex.(centre, 2), z = getindex.(centre, 3), volume = copy(s.volume),
            Te = column(c -> c.Te), Tl = column(c -> c.Tl), Ts_TM = column(c -> c.Ts[1]), Ts_RE = column(c -> c.Ts[2]),
            m_TM = vectors(1), m_RE = vectors(2), m = optical_columns(s), absorbed = column(c -> c.absorbed), lost = column(c -> c.lost))
end

"The values of a cell of the LLB equation that a trace records, times the share of the cell in the volume."
@inline trace_values(c::MagnetCell, share) = share .* (c.Te, c.Tl, c.Ts[1], c.Ts[2], c.m[1][1], c.m[2][1], c.absorbed, c.lost)
const TRACE_NAMES = (:Te, :Tl, :Ts_TM, :Ts_RE, :m_TM, :m_RE, :absorbed, :lost)
trace_names(::FourTemperatureLLBState) = TRACE_NAMES

"The mean over the volume of the magnet of the values of `trace_values`."
trace_mean(cells, share) = mapreduce(trace_values, (a, b) -> a .+ b, cells, share; init = ntuple(_ -> 0.0, length(TRACE_NAMES)))

trace_mean(s::FourTemperatureLLBState, share) = trace_mean(s.cells, share)

trace_table(t, rows, names) = merge((; t), NamedTuple{names}(ntuple(i -> [r[i] for r in rows], length(names))))

"The numbers of the cells of a magnet and its volume in them (m³), and the time (internal units) that its state belongs to."
magnet_volumes(s::FourTemperatureLLBState) = s.heat.number, s.heat.volume
magnet_time(s::FourTemperatureLLBState, ws) = s.done * time_step(ws)

"""
    evolve!(state, duration; power = nothing, step = 1e-16, noise = false, smooth = false, every = duration / 200, backend = CPU())

Advance the cells of a [`MagneticState`](@ref) by `duration` (s) in steps of at most `step` (s), without light or with the absorbed
power `power(t)` (W/m³) in every cell, where t (s) is counted from the present. The function returns the means over the volume of
the magnet at every multiple of `every` (s): the time `t`, the temperatures `Te`, `Tl`, `Ts_TM`, `Ts_RE` (K), the easy-axis
components `m_TM` and `m_RE`, and the heat `absorbed` and `lost` to the substrate (J/m³). A pulse requires steps of 0.1 fs, whereas
1 to 4 fs are sufficient while a magnet cools. `noise` and `smooth` have the same meaning as in the [`FourTemperatureLLB`](@ref).
"""
function evolve!(state::MagneticState, duration; power = nothing, step = 1e-16, noise::Bool = false, smooth::Bool = false, every = nothing, backend = CPU())
    T = to_si(duration, Time())
    isfinite(T) && T ≥ 0 || throw(ArgumentError("the duration must not be negative; got $duration"))
    n = ceil(Int, T / checked_step(step) - 1e-9)
    n == 0 && return trace_table([state.t], [trace_mean(state.cells, state.volume ./ sum(state.volume))], TRACE_NAMES)
    dt = T / n
    stride = every === nothing ? max(1, n ÷ 200) : max(1, round(Int, to_si(every, Time()) / dt))
    share = to_device(backend, state.volume ./ sum(state.volume))
    t, rows = [state.t], NTuple{length(TRACE_NAMES),Float64}[]
    cells = evolved_cells(state, state.cells, state.magnet, n, dt, stride; power, noise, smooth, backend) do cells, done
        done == 0 || push!(t, state.t + done * dt)
        push!(rows, trace_mean(cells, share))
    end
    copyto!(state.cells, Array(cells))
    state.t += T
    state.substeps += n
    return trace_table(t, rows, TRACE_NAMES)
end

"""
    evolved_cells(watch, state, cells, g, n, dt, stride; power, noise, smooth, backend, table) -> cells

The `cells` of a [`MagneticState`](@ref) on the device, after `n` steps dt with the constants g. `watch(cells, done)` sees them before the first step and after every
`stride` steps. There can be several cells in a row for each cell of the state.
"""
function evolved_cells(watch::W, state::MagneticState, cells, g, n, dt, stride; power = nothing, noise, smooth, backend, table = equilibrium_table(g)) where {W}
    device(x) = to_device(backend, x)
    each = length(cells) ÷ length(state.volume)
    cells, table, volume, number = device(cells), device(table), device(repeat(state.volume; inner = each)), device(repeat(Int32.(state.number); inner = each))
    # Short launches: a display driver stops a kernel that runs for seconds.
    batch = min(stride, clamp(10^7 ÷ length(cells), 1, 1000))
    p = device_zeros(backend, Float64, batch)
    evolve_cells! = evolve_batch!(backend)
    watch(cells, 0)
    done = 0
    while done < n
        steps = min(batch, stride - done % stride, n - done)
        power === nothing || copyto!(p, [Float64(power((done + s - 0.5) * dt)) for s in 1:batch])
        evolve_cells!(cells, volume, number, table, p, g, dt, steps, state.substeps + done, state.seed, Val(noise), Val(smooth); ndrange = length(cells))
        done += steps
        if done % stride == 0 || done == n
            KernelAbstractions.synchronize(backend)
            watch(cells, done)
        end
    end
    return cells
end

@kernel function evolve_batch!(cells, @Const(volume), @Const(number), @Const(table), @Const(power), g, dt, steps, done, seed, ::Val{noise}, smooth) where {noise}
    c = @index(Global)
    @inbounds begin
        random = noise ? (s -> (normals(seed, number[c], done + s), volume[c])) : nothing
        cells[c] = advance(g, table, cells[c], s -> (@inbounds power[s]), (0.0, 0.0, 0.0), steps, dt, random, smooth)
    end
end
