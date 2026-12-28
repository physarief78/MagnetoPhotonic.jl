# The way back through a magnet that light has switched.
#
# In a window of some steps of the light, the state x of a cell (its temperatures and magnetizations) goes over into Φ(x, E, B; g). It depends on the energy E that the cell
# takes from the light, on the field B of the light, and on the constants g of the magnet. Given the derivatives λ⁺ of an objective by the state after the window,
#
#     λ = (∂Φ/∂x)ᵀ λ⁺,     ∂f/∂E = λ⁺ · ∂Φ/∂E,     ∂f/∂B = λ⁺ · ∂Φ/∂B .
#
# A cell has few numbers, so each takes its window once more with numbers that carry derivatives, fourteen in all. Nothing is stored within a window. For a parameter that sets
# constants of the magnet, they carry the derivative ∂g/∂θ, and the cells take the window with them for λ⁺ · ∂Φ/∂g · ∂g/∂θ. Differences between two magnets would not do: close to
# the threshold of switching, what a cell becomes after some picoseconds bends within changes of 10⁻⁶.

"The derivatives of an objective by the [`cell_numbers`](@ref) of a cell."
const CellSlopes = NTuple{12,Float64}
const NO_SLOPES = ntuple(_ -> 0.0, 12)

"The number x as number i of all, with derivatives by the numbers skip + 1 to skip + N."
@inline seeded(x, i, skip, ::Val{N}) where {N} = Dual{Nothing}(x, ntuple(j -> Float64(i == skip + j), Val(N)))

"The cell with derivatives by the numbers skip + 1 to skip + N. Its ten temperatures and magnetizations come first."
@inline seeded_cell(c::MagnetCell, skip, v::Val) = MagnetCell(ntuple(i -> seeded(cell_numbers(c)[i], i ≤ 10 ? i : 0, skip, v), Val(12)), c.sense)

"The cell without derivatives yet, for a magnet with [`sloped`](@ref) constants."
@inline unseeded_cell(c::MagnetCell) = MagnetCell(map(x -> seeded(x, 0, 0, Val(1)), cell_numbers(c)), c.sense)

"""
How many of `all` derivatives a cell carries at a time. A processor takes all of them, which suits its vector units. On a graphics card each work item takes one, which is faster, and
needs little of the stack that the card reserves for all of its threads at once: with fourteen that was 100 kB for each thread, 2.7 GB on an RTX 3050.
"""
portion(backend, all) = backend isa CPU ? all : Val(1)

"""
    sloped(x, x⁺, x⁻, width)

The number x with its derivative by a parameter, from the numbers for two values of the parameter that are `width` apart; the same for a tuple, for all constants of a
[`Ferrimagnet`](@ref) and for its [`equilibrium_table`](@ref).
"""
sloped(x::Float64, x⁺, x⁻, width) = Dual{Nothing}(x, ((x⁺ - x⁻) / width,))
sloped(x::Bool, x⁺, x⁻, width) = x
sloped(x::Tuple, x⁺, x⁻, width) = map((a, b, c) -> sloped(a, b, c, width), x, x⁺, x⁻)
sloped(x::Vector, x⁺, x⁻, width) = map((a, b, c) -> sloped(a, b, c, width), x, x⁺, x⁻)
function sloped(g::Ferrimagnet, g⁺, g⁻, width)
    names = map(Symbol, fieldnames(Ferrimagnet))
    return NamedTuple{names}(map(name -> sloped(getfield(g, name), getfield(g⁺, name), getfield(g⁻, name), width), names))
end

"Σ λᵢ ∂xᵢ over the numbers of a cell x with derivatives."
@inline product_of_slopes(λ, x::MagnetCell) = reduce(+, map((l, y) -> l * partials(y), λ, cell_numbers(x))).values

cell_group(backend) = backend isa CPU ? 2 : 64

# λ⁺ · ∂Φ by the ten numbers of a cell that change, by its energy, and by the field of the light. Each work item takes N of the fourteen.
@kernel function window_back!(slopes, @Const(λ), @Const(cells), @Const(energy), optical, @Const(volume), @Const(number), @Const(table), g, axis, whole, dt, steps, done, seed,
                              ::Val{noise}, smooth, v::Val{N}) where {noise,N}
    i = @index(Global)
    @inbounds begin
        parts = 14 ÷ N
        c, skip = (i - 1) ÷ parts + 1, (i - 1) % parts * N
        p = seeded(energy[c], 11, skip, v) / (steps * dt)
        light = optical_field(optical, c)
        B = whole .* along_easy_axis((seeded(light[1], 12, skip, v), seeded(light[2], 13, skip, v), seeded(light[3], 14, skip, v)), axis)
        random = noise ? (s -> (normals(seed, number[c], done + s), volume[c])) : nothing
        products = product_of_slopes(λ[c], advance(g, table, seeded_cell(cells[c], skip, v), s -> p, B, steps, dt, random, smooth))
        for j in 1:N
            slopes[skip + j, c] = products[j]
        end
    end
end

@kernel function take_slopes!(λ, by_energy, by_field, @Const(slopes))
    c = @index(Global)
    @inbounds begin
        λ[c] = (ntuple(i -> (@inbounds slopes[i, c]), Val(10))..., λ[c][11], λ[c][12])
        by_energy[c] = slopes[11, c]
        for a in 1:3
            by_field[a, c] = slopes[11 + a, c]
        end
    end
end

# λ⁺ · ∂Φ/∂g · ∂g/∂θ, for constants g with their derivatives by a parameter θ.
@kernel function follow_constants!(sum, @Const(λ), @Const(cells), @Const(energy), optical, @Const(volume), @Const(number), @Const(table), g, axis, whole, dt, steps,
                                   done, seed, ::Val{noise}, smooth) where {noise}
    c = @index(Global)
    @inbounds begin
        p = energy[c] / (steps * dt)
        B = whole .* along_easy_axis(optical_field(optical, c), axis)
        random = noise ? (s -> (normals(seed, number[c], done + s), volume[c])) : nothing
        sum[c] += product_of_slopes(λ[c], advance(g, table, unseeded_cell(cells[c]), s -> p, B, steps, dt, random, smooth))[1]
    end
end

"The magnetization m that turns the light, times `scale`, along the axes of the scene."
@kernel function optical_columns!(m, @Const(cells), weights, axis, scale)
    c = @index(Global)
    @inbounds begin
        total = optical_magnetization(weights, cells[c].m)
        for a in 1:3
            m[mod1(axis + a - 1, 3), c] = scale * total[a]
        end
    end
end

"Add to λ what comes from the derivatives `by_m` of the objective by that magnetization."
@kernel function add_optical_slopes!(λ, @Const(by_m), weights, axis)
    c = @index(Global)
    @inbounds begin
        v = along_easy_axis((Float64(by_m[1, c]), Float64(by_m[2, c]), Float64(by_m[3, c])), axis)
        l = λ[c]
        λ[c] = (l[1], l[2], l[3], l[4], (ntuple(a -> l[4 + a], Val(3)) .+ weights[1] .* v)..., (ntuple(a -> l[7 + a], Val(3)) .+ weights[2] .* v)..., l[11], l[12])
    end
end

"""
    magnet_after(state, cells, g, term, after, step, backend, table) -> cells
    slopes_before(λ, state, term, after, step, backend) -> λ

The cells of a [`MagneticState`](@ref) a time `after` without light, with the constants g and their `table`, and the way back through that time.
"""
function magnet_after(state::MagneticState, cells, g, term, after, step, backend, table = equilibrium_table(g))
    n = ceil(Int, after / step - 1e-9)
    n == 0 && return cells
    return Array(evolved_cells((cells, done) -> nothing, state, cells, g, n, after / n, n; term.noise, term.smooth, backend, table))
end

slopes_before(λ, state::MagneticState, term, after, step, backend) = slopes_before(λ, state, term, after, step, backend, portion(backend, Val(10)))
function slopes_before(λ, state, term, after, step, backend, v::Val{N}) where {N}
    x = magnet_after(state, [seeded_cell(c, skip, v) for skip in 0:N:9, c in state.cells], state.magnet, term, after, step, backend)
    return map(λ, eachcol(x)) do l, parts
        products = map(y -> product_of_slopes(l, y), parts)
        CellSlopes((ntuple(i -> products[cld(i, N)][mod1(i, N)], Val(10))..., l[11], l[12]))
    end
end

"""
    MagnetBack

The way back of the magnet of a run: the derivatives λ of the objective by the state of each cell, and, after each window, those by the energy that it took from the light and
by the mean field of the inverse Faraday effect in the window. `changes` are the parameters that set constants of the magnet, and `spins` those of that field.
"""
struct MagnetBack{S,L,V,B,O,C,K<:NamedTuple}
    state::S                         # the FourTemperatureLLBState of the run
    λ::L
    slopes::B                        # 14 × cells: λ · ∂Φ of a window
    energy::V                        # J/m³, in the window
    by_energy::V
    by_field::B                      # 3 × cells
    field_product::O                 # Σ B · ∂f/∂B of each cell over all windows, or nothing
    changes::C
    spins::Vector{Tuple{Int,Float64}}        # the parameter and the change of the logarithm of the strength with it
    kernels::K
end

"""
A parameter that sets constants of the magnet: the magnets at both sides θ ± δ, which are `width` apart; the `constants` of the magnet and its `table` with the derivatives that
follow from these; the derivatives of its optical `weights`; and the derivative of the objective in each cell so far, `sum`.
"""
struct MagnetChange{M<:FourTemperatureLLB,G<:NamedTuple,H,T,V}
    p::Int
    width::Float64
    terms::NTuple{2,M}
    weights::NTuple{2,Float64}
    constants::G
    host_table::H
    table::T
    sum::V
end

function MagnetChange(p, width, terms, term, backend, sum)
    magnets = map(t -> t.magnet, (term, terms...))
    table = sloped(map(equilibrium_table, magnets)..., width)
    w⁺, w⁻ = map(t -> optical_weights(t.magnet), terms)
    return MagnetChange(p, width, terms, (w⁺ .- w⁻) ./ width, sloped(magnets..., width), table, to_device(backend, table), sum)
end

function MagnetBack(ws, state::FourTemperatureLLBState, sides)
    (; backend) = ws
    n = length(state.cells)
    zeros_(size...) = device_zeros(backend, Float64, size...)
    term(model, T) = only(t for t in all_terms(model) if t isa T)
    changes, spins = MagnetChange[], Tuple{Int,Float64}[]
    for side in sides
        two = map(m -> term(m, FourTemperatureLLB), side.models)
        if two[1].magnet != two[2].magnet
            foreach(t -> check_ferrimagnet(t.magnet), two)
            push!(changes, MagnetChange(side.p, side.width, two, state.term, backend, zeros_(n)))
        end
        state.optical === nothing && continue
        β, β⁺, β⁻ = map(m -> term(m, InverseFaradayTorque).strength, (ws.model, side.models...))
        β⁺ == β⁻ && continue
        iszero(β) && throw(ArgumentError("design_gradient cannot take the strength of an InverseFaradayTorque as a parameter at zero"))
        push!(spins, (side.p, (β⁺ - β⁻) / (side.width * β)))
    end
    λ = to_device(backend, fill(NO_SLOPES, n))
    kernel(k) = k(backend, cell_group(backend))
    kernels = (; energy! = window_energy!(backend), window! = kernel(window_back!), slopes! = take_slopes!(backend), constants! = kernel(follow_constants!),
               weights! = add_weight_slopes!(backend),
               turn! = add_optical_slopes!(backend), trace! = add_trace_slopes!(backend), spin! = add_field_products!(backend))
    return MagnetBack(state, λ, zeros_(14, n), zeros_(n), zeros_(n), zeros_(3, n), isempty(spins) ? nothing : zeros_(n), Tuple(changes), spins, kernels)
end

@kernel function window_energy!(energy, @Const(before), @Const(after))
    c = @index(Global)
    @inbounds energy[c] = after[c].absorbed - before[c].absorbed
end

@kernel function add_weight_slopes!(sum, @Const(by_m), @Const(cells), weights, axis)
    c = @index(Global)
    @inbounds sum[c] += dot3(along_easy_axis((by_m[1, c], by_m[2, c], by_m[3, c]), axis), optical_magnetization(weights, cells[c].m))
end

# A record of a MagnetTrace holds the means Σ share x over the cells.
@kernel function add_trace_slopes!(λ, @Const(share), s)
    c = @index(Global)
    @inbounds begin
        l, w = λ[c], share[c]
        λ[c] = (l[1] + w * s[1], l[2] + w * s[2], l[3] + w * s[3], l[4] + w * s[4], l[5] + w * s[5], l[6], l[7], l[8] + w * s[6], l[9], l[10], l[11] + w * s[7], l[12] + w * s[8])
    end
end

@kernel function add_field_products!(sum, @Const(by_field), @Const(field))
    c = @index(Global)
    @inbounds sum[c] += by_field[1, c] * field[1, c] + by_field[2, c] * field[2, c] + by_field[3, c] * field[3, c]
end

"""
    window_back!(way, before, after, optical, a, b, dt)

Take λ back through the window of the magnet between the steps a and b of the light, of length dt (s), in which its cells went from `before` to `after` in the
field `optical` of the inverse Faraday effect.
"""
function window_back!(way::MagnetBack, before, after, optical, a, b, dt)
    (; state, λ, slopes, energy, kernels) = way
    t, n, v = state.term, length(λ), portion(KernelAbstractions.get_backend(λ), Val(14))
    steps, all_steps = ceil(Int, (b - a) * dt / t.step - 1e-9), ceil(Int, t.every * dt / t.step - 1e-9)
    done, whole, short = a ÷ t.every * all_steps, t.every / (b - a), (b - a) * dt / steps
    kernels.energy!(energy, before, after; ndrange = n)
    for c in way.changes
        kernels.constants!(c.sum, λ, before, energy, optical, state.volume, state.number, c.table, c.constants, t.easy_axis, whole, short, steps, done, t.seed, state.noise,
                           state.smooth; ndrange = n)
    end
    kernels.window!(slopes, λ, before, energy, optical, state.volume, state.number, state.table, t.magnet, t.easy_axis, whole, short, steps, done, t.seed, state.noise,
                    state.smooth, v; ndrange = n * (14 ÷ value_of(v)))
    kernels.slopes!(λ, way.by_energy, way.by_field, slopes; ndrange = n)
    way.field_product === nothing || kernels.spin!(way.field_product, way.by_field, optical; ndrange = n)
    return nothing
end

"Add to λ what comes from the derivatives by the magnetization that turned the light."
add_turn!(way::MagnetBack, ::Nothing, cells) = nothing
function add_turn!(way::MagnetBack, by_m, cells)
    (; state, λ, kernels) = way
    kernels.turn!(λ, by_m, state.weights, state.term.easy_axis; ndrange = length(λ))
    foreach(c -> kernels.weights!(c.sum, by_m, cells, c.weights, state.term.easy_axis; ndrange = length(λ)), way.changes)
    return nothing
end

"Add to λ, at step n of the light, what comes from the records of the magnet's state there. `traces` are pairs of the state of a [`MagnetTrace`](@ref) and the slopes of its results."
function add_traces!(way::MagnetBack, traces, n, nsteps)
    (; every) = way.state.term
    for (trace, slopes) in traces
        # The record at step k holds the state after the last window before it.
        for k in cld(n, trace.every)*trace.every:trace.every:min(n + every - 1, nsteps)
            s = ntuple(i -> slopes[i][k ÷ trace.every + 1], Val(length(TRACE_NAMES)))
            all(iszero, s) || way.kernels.trace!(way.λ, trace.share, s; ndrange = length(way.λ))
        end
    end
    return nothing
end

"Add to λ, at the end of the run, what comes from a [`MagnetSnapshot`](@ref) of the `state` there, and to `gradient` what the constants of the magnet change after the run."
function add_snapshot!(way::MagnetBack, gradient, state::MagneticState, s::MagnetSnapshotState, slopes, backend)
    (; term) = way.state
    cells = magnet_after(state, state.cells, state.magnet, term, s.after, s.step, backend)
    later = snapshot_slopes(slopes, state)
    for c in way.changes
        x = magnet_after(state, map(unseeded_cell, state.cells), c.constants, term, s.after, s.step, backend, c.host_table)
        gradient[c.p] += sum(only(product_of_slopes(λ, y)) for (λ, y) in zip(later, x))
        # The magnetization that turns the light depends on the magnet by itself.
        gradient[c.p] += sum(dot3(along_easy_axis(Tuple(view(slopes.m, :, i)), term.easy_axis), optical_magnetization(c.weights, cells[i].m)) for i in eachindex(cells))
    end
    λ = slopes_before(later, state, term, s.after, s.step, backend)
    copyto!(way.λ, map((x, y) -> x .+ y, Array(way.λ), λ))
    return nothing
end

"Add to `gradient` the derivatives by the parameters of the magnet, once λ belongs to its start."
function add_magnet_changes!(gradient, way::MagnetBack, ws)
    (; state) = way
    λ, N = Array(way.λ), dimension(ws)
    for c in way.changes
        two = map(t -> first_cells(t, state.grid, state.heat.number, equilibrium_table(t.magnet), N), c.terms)
        gradient[c.p] += sum(Array(c.sum)) + sum(sum(l .* (cell_numbers(x) .- cell_numbers(y))) for (l, x, y) in zip(λ, two...)) / c.width
    end
    for (p, change) in way.spins
        gradient[p] += change * sum(Array(way.field_product))
    end
    return nothing
end
