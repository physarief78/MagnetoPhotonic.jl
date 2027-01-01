# The magnetization of a ferromagnet outside a run of the light: a snapshot of a run, the start of the next one, or cells of
# their own that evolve without light.

"""
    SpinState(; saturation, damping, cell, count = (1, 1, 1), periodic = (false, false, false), energies = (),
              initial = (0, 0, 1), demagnetization = (0, 0, 0), temperature = 0, seed = 1)

The magnetization of the cells of a ferromagnet, stored on the host. [`magnetic_state`](@ref) extracts such a state from a run
with a [`DynamicLLG`](@ref). This constructor creates a block of `count` cells of the size `cell` (m) with its corner at the
origin. The other keywords are those of `DynamicLLG`.

A state has three uses:

- `evolve!(state, duration; step)` advances it on its own, for the slow motion after a pulse or a study without
  light;
- `DynamicLLG(medium; initial = state, …)` starts another run from it, on any grid or mesh with the same
  magnetic cells;
- `VoigtGyrotropy(magnetization = state)` uses it as a static magnetization, for a probe.

[`fields`](@ref)`(state)` returns its values.
"""
mutable struct SpinState{L<:SpinLaw}
    const medium::Union{Nothing,Medium}
    const law::L
    const grid::MagneticCells
    const number::Vector{Int}        # of each cell in the grid
    const volume::Vector{Float64}    # of the magnet in it (m³)
    const m::Vector{NTuple{3,Float64}}
    const seed::UInt64
    t::Float64                       # s
    steps::Int
end

function SpinState(; cell, count = (1, 1, 1), periodic = (false, false, false), initial = (0, 0, 1), seed::Integer = 1, law...)
    parameters, width = SpinLaw(; law...), cell_widths(cell, "SpinState")
    length(count) == 3 && all(n -> n isa Integer && n ≥ 1, count) || throw(ArgumentError("count needs three numbers of cells; got $count"))
    grid = MagneticCells((0.0, 0.0, 0.0), width, Int.(Tuple(count)), ntuple(a -> periodic[a] ? count[a] * width[a] : Inf, 3))
    number = collect(1:length(grid))
    m = if initial isa Union{Tuple,AbstractVector}
        fill(direction(initial, "the initial magnetization"), length(number))
    else
        [direction(initial(cell_centre(grid, c)...), "the initial magnetization") for c in number]
    end
    return SpinState(nothing, parameters, grid, number, fill(prod(width), length(number)), m, UInt64(seed), 0.0, 0)
end

Base.show(io::IO, s::SpinState) = print(io, "SpinState of $(length(s.m)) cells at $(format_time(s.t))")

"The state of a run with a DynamicLLG."
function snapshot(s::DynamicLLGState, ws)
    KernelAbstractions.synchronize(ws.backend)
    return SpinState(s.term.medium, s.term.law, s.grid, copy(s.coupling.number), copy(s.volume), Array(s.spins.m), s.term.seed,
                     si(ws.units, ws.t, Time()), s.steps)
end

"The directions in a state for a run whose magnet has the cells `number` of the `grid`."
function directions_from(state::SpinState, medium, grid, number)
    check_same_magnet(state, medium, grid)
    return state.m[nearest_cells(state, number)]
end

"The values of a state along the axes of the scene, 3 × cells."
optical_columns(s::SpinState) = [v[a] for a in 1:3, v in s.m]
largest_magnetization(::VoigtGyrotropy{<:SpinState}, model, m, units) = 1.0

"""
    fields(state::SpinState)

Return the values in the cells of a ferromagnet: their centres `x`, `y`, `z` (m), the `volume` (m³) of magnet in them and the unit
vectors `m`, 3 × cells. `energy` is that of all cells (J), including their stray field from the demagnetizing factors. `t` is the time
(s).
"""
function fields(s::SpinState)
    centre = [cell_centre(s.grid, c) for c in s.number]
    return (; s.t, x = getindex.(centre, 1), y = getindex.(centre, 2), z = getindex.(centre, 3), volume = copy(s.volume),
            m = optical_columns(s), energy = magnetic_energy(s))
end

"The energy (J) of the cells of a state."
function magnetic_energy(s::SpinState)
    links = any(couples_cells, s.law.energies) ? cell_links(s.grid, s.number, s.volume, CPU()) : nothing
    links = host_links(links)
    return sum(s.volume[c] * (cell_energy(s.law, links, s.m, c) - s.law.saturation * dot3(s.m[c], stray_field(s.law, s.m[c])) / 2)
               for c in eachindex(s.m))
end

"""
    evolve!(state::SpinState, duration; step, every = duration / 200, backend = CPU())

Advance a ferromagnet by `duration` (s) in steps of at most `step` (s), without light. Its motion is determined by its energies, the stray
field of the demagnetizing factors, the damping and, at a temperature above zero, the heat bath. The function returns the means over the
volume of the magnet at every multiple of `every` (s): the time `t`, the components `mx`, `my`, `mz` and the energy `lost` to the damping
(J/m³).
"""
function evolve!(state::SpinState, duration; step, every = nothing, backend = CPU())
    T = to_si(duration, Time())
    isfinite(T) && T ≥ 0 || throw(ArgumentError("the duration must not be negative; got $duration"))
    n = ceil(Int, T / checked_step(step) - 1e-9)
    share = state.volume ./ sum(state.volume)
    cells = SpinCells(state.law, state.m, state.grid, state.number, state.volume, state.seed, Float64, backend)
    n == 0 && return trace_table([state.t], [trace_mean(cells, to_device(backend, share))], SPIN_NAMES)
    dt = T / n
    check_turn(state.law, state.grid, cells.links !== nothing, dt)
    stride = every === nothing ? max(1, n ÷ 200) : max(1, round(Int, to_si(every, Time()) / dt))
    weight = to_device(backend, share)
    t, rows = [state.t], [trace_mean(cells, weight)]
    for k in 1:n
        advance!(cells, nothing, WholeStrayField(), nothing, dt, state.steps + k)
        if k % stride == 0 || k == n
            KernelAbstractions.synchronize(backend)
            push!(t, state.t + k * dt)
            push!(rows, trace_mean(cells, weight))
        end
    end
    KernelAbstractions.synchronize(backend)
    copyto!(state.m, Array(cells.m))
    state.t += T
    state.steps += n
    return trace_table(t, rows, SPIN_NAMES)
end

const SPIN_NAMES = (:mx, :my, :mz, :lost)
trace_names(::DynamicLLGState) = SPIN_NAMES

"The means over the volume of the magnet of m and of the energy lost, for the share of each cell."
trace_mean(s::SpinCells, share) = mapreduce(spin_values, (a, b) -> a .+ b, s.m, s.lost, share; init = (0.0, 0.0, 0.0, 0.0))
@inline spin_values(m, lost, share) = share .* (m[1], m[2], m[3], lost)
trace_mean(s::DynamicLLGState, share) = trace_mean(s.spins, share)

magnet_volumes(s::DynamicLLGState) = s.coupling.number, s.volume
"On a Yee grid m belongs to the times of H, half a step before those of E."
magnet_time(s::DynamicLLGState, ws) = s.last === nothing ? ws.t : ws.t - time_step(ws) / 2
