# What the parameters of the sources change in a run.
#
# A source adds s(θ) to the fields in each step. With μ, the light that goes back (design/light_back.jl), an objective changes with θ by the sum over the steps
#
#     df/dθ = Σ_n Σ_sites W μ ∂s/∂θ,        W = ε∞V for E and −V for H,
#
# and ∂s/∂θ is the centred difference of the source's own values, in Float64.

"The sites at which a source changes one of the fields: what a parameter changes there in this step, the weights W, and the sum of the products so far."
struct DrivenSites{I,V,A}
    site::I
    values::V
    weight::A
    sum::A
end

function DrivenSites((sites, weights), ::Type{F}, backend) where {F}
    n = length(sites)
    return DrivenSites(to_device(backend, Int32.(sites)), device_zeros(backend, F, n), to_device(backend, Float64.(weights)), device_zeros(backend, Float64, n))
end

"One source beside the parameter number `p`: its states `sides` for θ + δ and θ − δ, 2δ apart."
struct SourceChange{S,L<:DrivenSites}
    p::Int
    width::Float64
    sides::S
    H::L
    E::L
end

"""
    driven_sites(s, field, grid) -> (sites, W)

The sites of E or H (`field` = `:E` or `:H`) that the state s of a source changes on a Yee grid, and their volumes, for E times ε∞.
"""
driven_sites(s::HuygensYeeState, field, grid) = (x = field === :E ? s.E : s.H; (x.host_site, x.weight))
driven_sites(s::ModeSourceYeeState, field, grid) = driven_sites(s.surface, field, grid)
driven_sites(s::TotalFieldBoxState, field, grid) = (x = field === :E ? s.E : s.H; (x.host_site, x.volume))
driven_sites(s::PointDipoleState, field, grid) = field === :E ? ([s.site], [s.volume / s.inv_eps]) : (Int[], Float64[])
function driven_sites(s::PlaneWavePulseState, field, grid)
    linear, n, periodic = LinearIndices((array_size(grid)..., 3)), ncells(grid), periodic_axes(grid)
    c, i = field === :E ? (s.e, s.i0) : (s.h, s.i0 - 1)
    places = [place(s.axis, i, u, w) for (u, w) in Iterators.product(axes(s.H_prev)...)]
    active = filter(I -> field === :E ? is_active_E(c, I, n, periodic) : is_active_H(c, I, n), vec(places))
    return [linear[I..., c] for I in active], [site_volume(grid, field, c, I) for I in active]
end

"""
    add_change!(values, sides, phase, info)

Add what both `sides` of a source put into the fields in the `phase` of a step, the first minus the second one.
"""
function add_change!(values, sides::Tuple, phase, info)
    add_light!(values, sides[1], phase, info, 1.0)
    add_light!(values, sides[2], phase, info, -1.0)
    return nothing
end

add_light!(values, s::PlaneWavePulseState, phase, info, sign) = (values .+= sign * (phase isa HStep ? H_correction(s, info) : E_correction(s, info)); nothing)
add_light!(values, s::PointDipoleState, ::HStep, info, sign) = nothing
add_light!(values, s::PointDipoleState, ::EStep, info, sign) =
    (values .-= sign * info.dt * s.inv_eps * dipole_drive(eltype(values), s, info.t + info.dt / 2); nothing)
add_light!(values, s::ModeSourceYeeState, phase, info, sign) = add_light!(values, s.surface, phase, info, sign)
function add_light!(values, s::HuygensYeeState, phase, info, sign)
    is_present(s, info.t) || return nothing
    x, t = phase isa HStep ? (s.H, info.t) : (s.E, info.t + info.dt / 2)
    wave_values!(KernelAbstractions.get_backend(values))(values, x.delay, x.b, wave_phase(s.pulse, t, Float64)..., sign; ndrange = length(values))
    return nothing
end

@kernel function wave_values!(values, @Const(delay), @Const(b), x, carrier, sign)
    k = @index(Global)
    @inbounds values[k] += sign * field_value(eltype(values), wave_sum(b, k, x - delay[k], carrier, Val(1))[1])
end

# The incident line of a total-field box has a memory. It is short, so its whole history fits on the host.
"The difference of the incident lines on both sides of a parameter: E and H on their nodes and cells, places × steps on the host."
struct LineChange{L,F}
    u::Matrix{Float64}
    v::Matrix{Float64}
    line::L                          # those of one step on the device
    H::F                             # the places of the line for each site, and the coefficients there
    E::F
end

function LineChange(sides::NTuple{2,TotalFieldBoxState}, steps, dt, backend)
    line = sides[1].line
    u, v = zeros(length(line.u), steps), zeros(length(line.v), steps)
    for (s, sign) in zip(sides, (1, -1)), n in 1:steps
        info = StepInfo(n - 1, (n - 1) * dt, dt)
        u[:, n] .+= sign .* s.line.u
        advance_line!(s, HStep(), info)
        KernelAbstractions.synchronize(CPU())
        v[:, n] .+= sign .* s.line.v
        advance_line!(s, EStep(), info)
        KernelAbstractions.synchronize(CPU())
    end
    faces(f) = (; source = to_device(backend, Array(f.source)), coef = to_device(backend, Array(f.coef)))
    return LineChange(u, v, device_zeros(backend, Float64, length(line.u)), faces(sides[1].H), faces(sides[1].E))
end

function add_change!(values, c::LineChange, phase, info)
    history, faces = phase isa HStep ? (c.u, c.H) : (c.v, c.E)
    n = size(history, 1)
    copyto!(c.line, 1, history, info.n * n + 1, n)
    line_values!(KernelAbstractions.get_backend(values))(values, faces.source, faces.coef, c.line; ndrange = length(values))
    return nothing
end

@kernel function line_values!(values, @Const(source), @Const(coef), @Const(line))
    k = @index(Global)
    @inbounds values[k] += coef[k] * line[source[k]]
end

"""
    source_changes(run, sides, steps) -> Vector{SourceChange}

The sources of a workspace `run` that a parameter changes. `sides` has, for each parameter, its number `p`, the distance `width` = 2δ of its values and the
`models` there.
"""
function source_changes(run::YeeWorkspace, sides, steps)
    (; grid, backend, units) = run
    F = field_number(run.model, Float64Precision())
    found = SourceChange[]
    for side in sides, i in eachindex(run.model.sources)
        two = map(m -> m.sources[i], side.models)
        same(two[1], two[2]) && continue
        box = two[1] isa PlaneWavePulse && two[1].box !== nothing
        states = map(zip(two, side.models)) do (source, model)
            ctx = (; grid, run.raster, run.material, units, precision = Float64Precision(), backend = box ? CPU() : backend, model, terms = AbstractTerm[source], states = Any[],
                   coupling = Dict{Symbol,Any}(), providers = Dict{Symbol,Any}())
            instantiate_term(source, grid, ctx)
        end
        where_(field) = driven_sites(states[1], field, grid)
        all(field -> where_(field)[1] == driven_sites(states[2], field, grid)[1], (:E, :H)) ||
            throw(ArgumentError("the $(nameof(typeof(two[1]))) reaches other places of the grid with the parameter number $(side.p): keep its surface where it is"))
        change = box ? LineChange(Tuple(states), steps, grid.dt, backend) : Tuple(states)
        push!(found, SourceChange(side.p, side.width, change, DrivenSites(where_(:H), F, backend), DrivenSites(where_(:E), F, backend)))
    end
    return found
end

@kernel function sum_products!(sum, values, @Const(μ), @Const(site), @Const(weight), sign)
    k = @index(Global)
    @inbounds begin
        sum[k] += sign * weight[k] * real(μ[site[k]] * values[k])
        values[k] = zero(eltype(values))
    end
end

"Add the products of the light μ that goes back with what a parameter changes in the `phase` of a step."
function add_products!(c::SourceChange, ws, phase, info)
    x, μ, sign = phase isa HStep ? (c.H, ws.H, -1.0) : (c.E, ws.E, 1.0)
    isempty(x.site) && return nothing
    add_change!(x.values, c.sides, phase, info)
    sum_products!(KernelAbstractions.get_backend(μ))(x.sum, x.values, μ, x.site, x.weight, sign; ndrange = length(x.site))
    return nothing
end

"The derivative of the objective by the parameter, from all steps so far."
total_change(c::SourceChange) = (sum(Array(c.H.sum); init = 0.0) + sum(Array(c.E.sum); init = 0.0)) / c.width
