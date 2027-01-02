# Local time steps on a fixed mesh (`ADER_LTS`).
#
# Every element takes steps near its own stability limit. The steps are Δt, Δt/2, Δt/4, …, those of neighbours differ by at
# most a factor of two, and all elements meet again after the longest one, Δt. One step of an element has two halves
# (the scheme of Dumbser, Käser and Toro 2007, Geophys. J. Int. 171, 695, with another first half):
#
#   1. the element for itself: the rate g at which its neighbours change it now (dgtd/exchange_rate.jl), and with it the Taylor series of
#      its fields over the step and their integral U = ∫u dt (dgtd/element_series.jl);
#   2. q⁺ = q + A + C U + F(U, U′): the right-hand side of `LinearMaxwell` for the time integrals U of the element and U′ of
#      its neighbours over the same time.
#
# With U′ over the same time on both sides of a face, what leaves one element enters the other, also between steps of different
# length. A neighbour with half the step gives U′ as the sum over its two steps, one with twice the step the integral over
# the half in question. These stand in columns of their own behind those of the elements in the array U, and
# `exterior` points there, so the second half of a step runs the kernels of `LinearMaxwell` as they are. For the rate g a neighbour with twice the
# step gives its fields at the start or in the middle of its step, in columns behind those of the elements in the array of the fields.
#
# What monitors see. For fields that change slowly the scheme solves ∂ₜq = (C + F) s with s = q − ½Δt (1 − P) F q, P being the projection in g: the
# exchange acts on s, whose jumps between the elements are larger than those of q by a part of the highest degree. Most of a field is not in its jumps,
# but the energy that flows through a face and what the flux takes away depend on them. The monitors therefore see `sampled_fields`,
# s = q − ½ (1 − P) F(U, U′) with the U of the last step of each element.

"""
    face_rates(m::AbstractDGMesh, elements = 1:nelements(m)) -> μ

The rate at which each of the elements loses its own values at the faces through the upwind fluxes, in inverse length: the largest
eigenvalue of Mₖ⁻¹ ∮ φᵢ φⱼ dS. With the speed c = 1/√ε∞ a step of [`ADER_LTS`](@ref) is stable up to [`step_factor`](@ref) times 2/(c μ), for
all shapes of elements.

The series of a curved element takes 1/J at its nodes (dgtd/element_series.jl). Where the element is nearly folded, as between an arc and an edge that leaves it at
less than 1°, that is much larger at the corner than the integrals here see. Then μ is the rate of a straight element with the steepest slope sJ/J at the nodes of
each face, divided by 1.5: the longest stable step of such triangles was at least 1.57 times the one for that rate, for all degrees and angles down to 0.05°.
"""
function face_rates(m::AbstractDGMesh{D}, elements = 1:nelements(m)) where {D}
    ref, Nfp, Np = m.ref, nface_nodes(m.ref), nnodes(m)
    R = cholesky(Symmetric(ref.mass)).U
    faces = map(1:D+1) do f
        S = zeros(Np, Np)
        S[:, ref.face_nodes[:, f]] = ref.lift[:, (f - 1) * Nfp + 1:f * Nfp]
        R * S / R                                        # symmetric for polynomials of unit norm
    end
    largest(slope) = eigmax(Symmetric(sum(slope[f] .* faces[f] for f in 1:D+1)))
    curved = [k for k in elements if m.curved_id[k] > 0]
    at_nodes = reshape(face_normals(m, node_metrics(m, curved))[D+1, :, :], Nfp, D + 1, :)
    number, μ = cumsum([m.curved_id[k] > 0 for k in elements]), zeros(length(elements))
    Threads.@threads for i in eachindex(elements)
        k = elements[i]
        c = m.curved_id[k]
        if c == 0
            μ[i] = largest(view(m.fscale, :, k))
        else
            μ[i] = eigmax(Symmetric(curved_face_rate(m, k, c)))
            gentlest, steepest = (vec(e(view(at_nodes, :, :, number[i]); dims = 1)) for e in (minimum, maximum))
            any(steepest .> 1.5 .* gentlest) && (μ[i] = max(μ[i], largest(steepest) / 1.5))
        end
    end
    return μ
end

function curved_face_rate(m::AbstractDGMesh{D}, k, c) where {D}
    ref, Nfq = m.ref, size(m.ref.Vf, 1)
    at_points = zeros((D + 1) * Nfq, nnodes(m))
    for f in 1:D+1
        at_points[(f - 1) * Nfq + 1:f * Nfq, ref.face_nodes[:, f]] = ref.Vf
    end
    S = ref.mass * ref.liftq * (view(m.sJq, :, c) .* at_points)
    L = cholesky(Symmetric(mass_matrix(m, k))).L
    return L \ ((S + S') / 2) / L'
end

"σ + α of the absorbing layers in each of the elements, in internal units: where layers overlap, the sum of the two strongest."
function layer_rates(model, m::AbstractDGMesh, units, elements = 1:nelements(m))
    rates = zeros(length(elements))
    for t in all_terms(model)
        σ = layer_profile(t, model, m, units)
        σ === nothing && continue
        for (i, k) in enumerate(elements)
            peak = maximum(n -> σ(n, k), 1:nnodes(m))
            peak > 0 && (rates[i] = max(rates[i], peak + internal(units, t.alpha, Rate())))
        end
    end
    return rates
end

layer_profile(t, model, m, units) = nothing
function layer_profile(t::CPML, model, m::AbstractDGMesh, units)
    L, x = map(l -> internal(units, l, Length()), model.scene.size), coordinates(m)
    layers, index = covered_axes(t, m), layer_index(t, m, L, units)
    at(a, n, k) = a in layers ? pml_sigma(t, x[a][n, k], L[a], index[a], units) : 0.0
    return function (n, k)
        σ = ntuple(a -> a ≤ length(x) ? at(a, n, k) : 0.0, 3)
        return sum(σ) - minimum(σ)
    end
end
function layer_profile(t::SphericalPML, model, m::DGMesh3D, units)
    x, index = coordinates(m), layer_index(t, m, units)
    return (n, k) -> spherical_pml_profile(t, x[1][n, k], x[2][n, k], x[3][n, k], index, units)[4]
end

"The [`face_rates`](@ref) and [`layer_rates`](@ref) of a list of elements."
struct ElementRates
    faces::Vector{Float64}
    layers::Vector{Float64}
end
element_rates(model, m, units, elements = 1:nelements(m)) = ElementRates(face_rates(m, elements), layer_rates(model, m, units, elements))

"""
    element_steps(model, m, units, courant, rates) -> steps

The step of each element for [`ADER_LTS`](@ref) (internal units): `courant` times its limit from the fluxes and from its material
or layer, as in `dg_step_limits` for the Runge–Kutta methods.
"""
function element_steps(model, m::AbstractDGMesh{D}, units, courant, rates::ElementRates) where {D}
    M = largest_magnetization(model, m, units)
    speed, rate = [1 / sqrt(md.eps_inf) for md in m.media], [material_rate(md, units, M) for md in m.media]
    μ, σ, factor = rates.faces, rates.layers, step_factor(m.ref.N, D)
    steps = map(1:nelements(m)) do k
        md = m.medium[k]
        return courant * min(2factor / (speed[md] * μ[k] + rate[md]), 0.4 / rate[md], 0.75 / σ[k])
    end
    all(s -> isfinite(s) && s > 0, steps) || throw(ArgumentError("invalid time steps for the elements of the mesh"))
    return steps
end

"""
    StepLevels

Which steps the elements of a mesh take: 2^`level[k]` steps of `dt`/2^`level[k]` for element k in each longest step
`dt`; `steps[k]` is the longest one that it may take, times the Courant factor.
"""
struct StepLevels
    steps::Vector{Float64}
    dt::Float64
    level::Vector{Int}
end

"The updates of elements in a unit of time, and those with the shortest step for all."
element_updates(p::StepLevels) = (sum(l -> exp2(l), p.level) / p.dt, length(p.level) * exp2(maximum(p.level)) / p.dt)

"""
    step_levels(steps, m, s::ADER_LTS; longest = Inf) -> StepLevels

The longest step, up to `longest`, and the levels that take the least time, with a step of a level counted as `s.overhead` updates of elements more.
Steps of neighbours differ by at most a factor of two, and are the same across the end of a Bloch-periodic axis.
"""
function step_levels(steps, m::AbstractDGMesh, s::ADER_LTS; longest = Inf)
    K, (beside, same) = nelements(m), level_links(m)
    shortest, top = extrema(steps)
    best = (Inf, shortest, zeros(Int, K))
    for x in range(0, s.levels - 1; step = 1 / 8)
        dt = min(shortest * exp2(x), longest)
        level = levels_of(steps, dt, beside, same)
        cost = (sum(exp2, level) + s.overhead * (exp2(maximum(level) + 1) - 1)) / dt
        cost < best[1] && (best = (cost, dt, level))
        dt ≥ min(top, longest) && break
    end
    return StepLevels(steps, best[2], best[3])
end

"The elements across the faces of each element, and whether the levels of the two have to be the same."
function level_links(m::AbstractDGMesh{D}) where {D}
    K = nelements(m)
    return [neighbour(m, k, f) for f in 1:D+1, k in 1:K],
           m.bloch === nothing ? falses(D + 1, K) : BitMatrix([is_bloch_face(m, k, f) for f in 1:D+1, k in 1:K])
end
"The levels of elements with these longest `steps` if the longest one of all is dt."
levels_of(steps, dt, beside, same) = smooth_levels!([max(0, ceil(Int, log2(dt / step) - 1e-9)) for step in steps], beside, same)

is_bloch_face(m, k, f) = (row = (f - 1) * nface_nodes(m.ref) + 1; m.bloch.exterior[row, k] != m.exterior[row, k])

"Raise levels until those of neighbours differ by at most one, or not at all at the faces marked `same`."
function smooth_levels!(level, beside, same)
    changed = true
    while changed
        changed = false
        for k in axes(beside, 2), f in axes(beside, 1)
            n = beside[f, k]
            n > 0 || continue
            least = level[n] - (same[f, k] ? 0 : 1)
            level[k] < least && (level[k] = least; changed = true)
        end
    end
    return level
end

"The mesh with its longest step as time step, and its shortest one as limit, and with its curved elements as [`sorted_curves`](@ref) puts them."
with_levels(m, p::StepLevels) = with_time_step(sorted_curves(m, p.level), minimum(p.steps), p.dt)

"The mesh with its curved elements in the order of their levels, so that those of one level stand together in all arrays."
function sorted_curves(m::AbstractDGMesh, level)
    order = sortperm(level[m.curved])
    curved, curved_id = m.curved[order], copy(m.curved_id)
    curved_id[curved] = eachindex(curved)
    return remade(m; curved, curved_id, map(A -> copy(selectdim(A, ndims(A), order)), curved_arrays(m))...)
end
curved_arrays(m::DGMesh) = (; m.Gq, m.Wk, m.nq, m.sJq)
curved_arrays(m::DGMesh3D) = (; m.invJq, m.nq, m.sJq)

"What is not available with `ADER_LTS`."
function check_local_steps(model, m)
    m.film === nothing || throw(ArgumentError(
        "ADER_LTS does not take SheetFilmGSTC: fill the film with elements, film = VolumetricFilm(), whose short steps then cost little, or use stepper = RungeKutta()"))
    return nothing
end

"""
The levels of a model on its mesh for the settings of a [`NodalDGTD`](@ref), or nothing with [`RungeKutta`](@ref). `dt` sets the longest step; by default it is
the one that costs the least time.
"""
plan_steps(::RungeKutta, model, m, units, courant) = nothing
function plan_steps(s::ADER_LTS, model, m, units, courant; rates = element_rates(model, m, units), dt = nothing)
    check_local_steps(model, m)
    steps = element_steps(model, m, units, courant, rates)
    held = [first(found) for t in all_terms(model) if t isa PointDipole
            for found in (locate(m, [internal(units, x, Length()) for x in t.position]),) if found !== nothing]
    steps[around(m, held)] ./= 4                               # the fields near a point source are not smooth
    dt === nothing || return StepLevels(steps, dt, levels_of(steps, dt, level_links(m)...))
    ω = maximum((pulse_top_frequency(t, units) for t in all_terms(model)); init = 0.0)
    return step_levels(steps, m, s; longest = courant * 0.3 / ω)
end

"The given elements and those up to two faces away, in all copies of the mesh."
function around(m::AbstractDGMesh{D}, elements) where {D}
    near = [k + c for k in elements for c in (0:ncopies(m)-1) .* (nelements(m) ÷ ncopies(m)) if k + c ≤ nelements(m)]
    for _ in 1:2
        append!(near, [n for k in near for f in 1:D+1 for n in (neighbour(m, k, f),) if n > 0])
    end
    return sort!(unique!(near))
end

# ---------------------------------------------------------------------------------------
# The parts of a step.

"""
    StepPhase

One half of the steps of one level: its elements for themselves, or with `correct` the exchange with their neighbours. The step
starts `start` longest steps after the present time and is the `second` one, or not, of the two that make one step of the level before.
"""
struct StepPhase
    correct::Bool
    level::Int
    start::Float64
    second::Bool
end

"The phases of one longest step in their order: a level finishes its step after the next one has taken its two."
function add_phases!(phases, level, top, start = 0.0, second = false)
    push!(phases, StepPhase(false, level, start, second))
    if level < top
        add_phases!(phases, level + 1, top, start, false)
        add_phases!(phases, level + 1, top, start + exp2(-(level + 1)), true)
    end
    push!(phases, StepPhase(true, level, start, second))
    return phases
end

"The elements with the same curl and memory, listed for each level."
struct SeriesPart{C,M,I,K}
    curl::C
    memory::M
    lists::Vector{I}
    kernel!::K
end

"""
    LocalSteps

The run-time part of [`ADER_LTS`](@ref); the array U = ∫u dt is the `res` of the workspace.

- `phases`: the parts of one longest step in their order;
- `series`: the elements of each kind and level for the first half of a step, and `faces` their faces for the rate it begins with;
- `exterior`: as in the mesh, for the array U: neighbours with another step stand in the columns behind the elements;
- `now`: the same for the fields, where only neighbours with twice the step have such columns;
- `half`: where the integrals of each element for neighbours with half its step stand: the one that they read, and behind it
  that over the second half of the step; 0 for an element without such a neighbour. Its fields at the start and in the middle of its step stand
  in the same columns of the fields;
- `whole`: the same for the sum over two steps that a neighbour with twice the step reads;
- `halves`: the columns `half` of the elements of each level;
- `elements`: those of each level for the kernels of `LinearMaxwell`;
- `source_views`, `source_elements`: the incident waves on faces, and the elements of each level that they touch;
- `source_rule`: the points and weights in time for the integral of an incident wave over a step;
- `start`, `rest`: the transposes of the projections P and 1 − P, for the incident waves; those of `faces` are in their lifts;
- `dipoles`: see [`DipoleSeries`](@ref);
- `sample`: the [`sampled_fields`](@ref), `fresh`: whether they belong to the present fields, and `reached`: the time at the end of the last
  step, NaN before the first.
"""
struct LocalSteps{S<:Tuple,Fa<:Tuple,IM,I,E,V<:Tuple,R<:Tuple,P,Di<:Tuple,A,Z<:Tuple,K<:NamedTuple}
    levels::StepLevels
    phases::Vector{StepPhase}
    series::S
    faces::Fa
    exterior::IM
    now::IM
    half::I
    whole::I
    halves::Vector{I}
    elements::Vector{E}
    source_views::V
    source_elements::Vector{I}
    source_rule::R
    start::P
    rest::P
    dipoles::Di
    sample::A
    fresh::Base.RefValue{Bool}
    reached::Base.RefValue{Float64}
    sizes::Z
    kernels::K
end

"""
    group_of(l, layout)

The elements in one work-group of the kernels that take one work-item for each element of level l - 1: on the CPU at least two, and another number for each level.
Two properties of KernelAbstractions 0.10 ask for that:

- With one element in a group, PoCL built a kernel for the series that ran twice for each element, silently, at degrees 6 and 7 in 2D and 4 in 3D.
- A launch of up to 8192 work-items runs on one thread until the time of a launch with as many groups is known, and for each size of the
  groups only the last two such times are. Levels with groups of the same size would push each other out.
"""
group_of(l, ::ElementKernels) = l + 1
group_of(l, ::NodeKernels) = 64

"The points and weights of the Gauss rule with `count` points for ∫₀¹."
function unit_rule(count)
    x, w = gauss_jacobi(count, 0, 0)
    return Tuple((x .+ 1) ./ 2), Tuple(w ./ 2)
end

"""
    neighbour_columns(m, level) -> (; exterior, now, half, whole, fields, integrals)

The parts of [`LocalSteps`](@ref) with these names, and the numbers of columns in the arrays of the fields and of their time integrals. `level` lists the levels of
all elements here, those of other ranks too.
"""
function neighbour_columns(m::AbstractDGMesh{D}, level) where {D}
    K, Nfp, stride, columns = nelements(m), nface_nodes(m.ref), ncomponents(m) * m.npad, nelements(m) + nghosts(m)
    pairs = [(k, f, n) for k in 1:K for f in 1:D+1 for n in (neighbour(m, k, f),) if n > 0 && level[n] != level[k]]
    # Both sides of each face: beyond that of an own element there may be a ghost, and another rank reads the columns of the own one.
    both = [[(k, n) for (k, _, n) in pairs]; [(n, k) for (k, _, n) in pairs]]
    longer = unique!(sort!([n for (k, n) in both if level[n] < level[k]]))
    shorter = unique!(sort!([n for (k, n) in both if level[n] > level[k]]))
    fields = columns + 2length(longer)
    half, whole = zeros(Int, held_elements(m)), zeros(Int, held_elements(m))
    half[longer] = columns + 1:2:fields
    whole[shorter] = fields .+ eachindex(shorter)
    exterior, now = copy(exterior_nodes(m)), copy(exterior_nodes(m))
    for (k, f, n) in pairs
        rows = (f - 1) * Nfp + 1:f * Nfp
        exterior[rows, k] = m.exterior[rows, k] .+ stride * (max(half[n] * (level[n] < level[k]), whole[n] * (level[n] > level[k])) - n)
        level[n] < level[k] && (now[rows, k] = exterior[rows, k])
    end
    return (; exterior, now, half, whole, fields, integrals = fields + length(shorter))
end

"`all_kinds` keeps a place for kinds of elements that this mesh does not have, so that the type is that of the next mesh too."
function LocalSteps(levels::StepLevels, m::AbstractDGMesh{D}, states, layout, backend, T, places, sample; all_kinds = false) where {D}
    level = levels_here(m, levels.level)[1:nelements(m)]
    maxwell, top, K, N = first(states), maximum(levels.level), nelements(m), m.ref.N
    index(x) = to_device(backend, Int32.(x))
    by_level(f) = [index(f(l)) for l in 0:top]
    (; exterior, now, half) = places

    # The kinds of elements: without memory or with that of a term, straight or curved.
    owner = zeros(Int, K)
    memories = Any[NoMemory()]
    overlap = false
    for s in states, (memory, elements) in series_memories(s)
        overlap |= any(k -> owner[k] != 0, elements)
        push!(memories, memory)
        owner[elements] .= length(memories) - 1
    end
    # Only the owner sees a conflict. All ranks must reject the model before
    # a peer can enter the next exchange. Reduce both flags once at setup.
    blocked = any(s -> s isa PointDipoleDGState && s.element != 0 && owner[s.element] != 0, states)
    overlap, blocked = any_rank(ranks_of(m), [overlap, blocked])
    overlap && error("two terms keep variables in the same element")
    blocked && throw(ArgumentError("with ADER_LTS a PointDipole must lie outside dispersive media"))
    C, NP, NN, NF = Val(ncomponents(m)), Val(m.npad), Val(nnodes(m)), Val(nface_nodes(m.ref))
    batch(curved) = curved ? curved_batch_size(N, T) : straight_batch_size(N, T)
    by_element = layout isa ElementKernels
    metric = node_metrics(m)
    curls = curl_operators(maxwell, metric, backend, T)        # inside straight and curved elements
    series = Any[]
    for (i, memory) in enumerate(memories), curved in (false, true)
        chosen = [k for k in 1:K if owner[k] == i - 1 && (m.curved_id[k] > 0) == curved]
        isempty(chosen) && !all_kinds && continue
        push!(series, SeriesPart(curls[1 + curved], memory, by_level(l -> filter(k -> level[k] == l, chosen)),
                                 by_element ? series_elements!(backend) : series_block!(backend, m.npad * batch(curved))))
    end
    sources = Tuple(s for s in states if s isa Union{PlaneWavePulseDGState,PlaneWavePulseDG3DState,HuygensDGState,ModeSourceDGState})
    touched = sort!(unique(reduce(vcat, (Int.(Array(s.elements)) for s in sources); init = Int[])))
    P = start_projection(m.ref)
    start, rest = map(x -> to_device(backend, T.(padded(Matrix(x'), m.npad, m.npad))), (P, I - P))
    lifts = map(x -> to_device(backend, T.(padded(x * m.ref.lift, m.npad))), (I, P, I - P))
    rough = falses(K)
    rough[own_elements(m, around(whole(m), [s.whole_element for s in states if s isa PointDipoleDGState]))] .= true
    rough[touched] .= false
    faces = Any[]
    for (curved, operator) in zip((false, true), face_operators(maxwell, to_device(backend, T.(face_normals(m, metric))))), near in (false, true)
        chosen = findall(k -> (m.curved_id[k] > 0) == curved && rough[k] == near, 1:K)
        isempty(chosen) && !all_kinds && continue
        push!(faces, FacePart(operator, near ? lifts[1] : lifts[2], near ? nothing : lifts[3], by_level(l -> filter(k -> level[k] == l, chosen)),
                              by_element ? rate_elements!(backend) : rate_block!(backend, m.npad * batch(curved))))
    end

    dipoles = Tuple(DipoleSeries(s, m, level, places, backend, T) for s in states if s isa PointDipoleDGState)
    kernels = (; second! = second_half!(backend), sources! = source_elements!(backend),
               listed! = by_element ? listed_kernel(maxwell, backend) : nothing)
    prepare_corrector!(maxwell)
    return LocalSteps(levels, add_phases!(StepPhase[], 0, top), Tuple(series), Tuple(faces), index(exterior), index(now), index(half), index(places.whole),
                      by_level(l -> [half[k] for k in 1:K if level[k] == l && half[k] > 0]),
                      [level_elements(maxwell, m, findall(==(l), level), index) for l in 0:top], Tuple(incident_view(s) for s in sources),
                      by_level(l -> filter(k -> level[k] == l, touched)), unit_rule(max(4, N + 1)), start, rest, dipoles, sample, Ref(false), Ref(NaN),
                      (C, NP, NN, Val(N), NF, Val(batch(false)), Val(batch(true))), kernels)
end

function advance!(ws, s::LocalSteps)
    s.fresh[], s.reached[] = false, ws.t + ws.mesh.dt
    for p in s.phases
        p.correct ? exchange!(ws, s, p) : predict!(ws, s, p)
    end
    fill_after_steps!(ws)
    return nothing
end

# The first half: the elements of the level for themselves, from the rate at which their neighbours change them now. In the second step of two a
# neighbour with twice the step gives the fields in its middle, and later the integral over its second half.
function predict!(ws, s::LocalSteps, p::StepPhase)
    l, T = p.level + 1, eltype(ws.q)
    t, dt = ws.t + p.start * ws.mesh.dt, ws.mesh.dt * exp2(-p.level)
    if p.second
        columns = s.halves[l - 1]
        isempty(columns) || s.kernels.second!(ws.q, ws.res, columns; ndrange = (size(ws.q, 1), size(ws.q, 2), length(columns)))
    end
    fill_level!(ws, ws.q, l, :predict)
    exchange_rates!(ws.res, ws.q, s.now, ws, s, l, Val(:start), one(T), Val(false), t, 1.0, ((0.0,), (1.0,)))
    run_series!(s.series, ws, s, l, p.second, T(dt))
    add_dipoles!(s.dipoles, ws, t, dt, p)
    return nothing
end

# Walk the tuple as in run_series! so the predictor needs no closure
# capturing the workspace, even on levels with no active dipole.
@inline add_dipoles!(::Tuple{}, ws, t, dt, p) = nothing
@inline function add_dipoles!(dipoles::Tuple, ws, t, dt, p)
    d = first(dipoles)
    d.level == p.level && add_dipole!(d, ws, t, dt, p.second)
    return add_dipoles!(Base.tail(dipoles), ws, t, dt, p)
end

@inline run_series!(::Tuple{}, ws, s, l, second, dt) = nothing
@inline function run_series!(parts::Tuple, ws, s, l, second, dt)
    part = first(parts)
    isempty(part.lists[l]) || run_part!(part, ws, s, l, second, dt, ws.layout)
    return run_series!(Base.tail(parts), ws, s, l, second, dt)
end

function run_part!(part::SeriesPart, ws, s, l, second, dt, layout::ElementKernels)
    C, NP, NN, N, _ = s.sizes
    list = part.lists[l]
    part.kernel!(ws.res, ws.q, list, s.half, s.whole, second, part.curl, part.memory, dt, C, NP, NN, N; ndrange = length(list), workgroupsize = group_of(l, layout))
    return nothing
end
function run_part!(part::SeriesPart, ws, s, l, second, dt, ::NodeKernels)
    C, NP, _, N, _ = s.sizes
    list = part.lists[l]
    NB, count = batch_of(s, part.curl isa CurvedCurl), length(list)
    part.kernel!(ws.res, ws.q, list, s.half, s.whole, second, part.curl, part.memory, dt, count, C, NP, NB, N, nshared(part.memory);
                 ndrange = _val_int(NP) * _val_int(NB) * cld(count, _val_int(NB)))
    return nothing
end
batch_of(s::LocalSteps, curved) = s.sizes[curved ? 7 : 6]

"""
    exchange_rates!(f, q, exterior, ws, s, l, part, w, Val(added), t, dt, rule)

f ← w P F(q, q′) in the elements of level l - 1, or that added to f, with the matrices of `part` (`s.start` or `s.rest`) for P; the incident waves on faces count with
the times and weights of `rule` in the step of length `dt` from the time t.
"""
function exchange_rates!(f, q, exterior, ws, s, l, part, w, added, t, dt, rule)
    run_rates!(s.faces, f, q, exterior, ws, s, l, part, w, added)
    drive_elements!(f, ws, s, l, part isa Val{:start} ? s.start : s.rest, t, dt, rule)
    return nothing
end

@inline run_rates!(::Tuple{}, f, q, exterior, ws, s, l, which, w, added) = nothing
@inline function run_rates!(parts::Tuple, f, q, exterior, ws, s, l, which, w, added)
    part, lift = first(parts), lift_of(first(parts), which)
    isempty(part.lists[l]) || lift === nothing || run_part!(part, f, q, exterior, ws, s, l, lift, w, added, ws.layout)
    return run_rates!(Base.tail(parts), f, q, exterior, ws, s, l, which, w, added)
end
function run_part!(part::FacePart, f, q, exterior, ws, s, l, lift, w, added, layout::ElementKernels)
    C, NP, _, _, NF = s.sizes
    list = part.lists[l]
    part.kernel!(f, q, list, part.faces, first(ws.states).face_nodes, exterior, lift, w, added, C, NP, NF; ndrange = length(list), workgroupsize = group_of(l, layout))
    return nothing
end
function run_part!(part::FacePart, f, q, exterior, ws, s, l, lift, w, added, ::NodeKernels)
    C, NP, _, _, NF = s.sizes
    list = part.lists[l]
    NB, count = batch_of(s, part.faces isa CurvedFaces), length(list)
    part.kernel!(f, q, list, part.faces, first(ws.states).face_nodes, exterior, lift, w, count, added, C, NP, NF, NB;
                 ndrange = _val_int(NP) * _val_int(NB) * cld(count, _val_int(NB)))
    return nothing
end

"""
What the incident waves add to f in the elements of level l - 1, by a `rule` for the step of length dt from the time t, times the matrix with
this transpose unless it is `nothing`.
"""
function drive_elements!(f, ws, s::LocalSteps, l, transposed, t, dt, rule)
    list = s.source_elements[l]
    isempty(list) || s.kernels.sources!(f, list, s.source_views, first(ws.states).inv_eps, transposed, t, dt, rule, s.sizes[1], s.sizes[2];
                                        ndrange = length(list), workgroupsize = group_of(l, ws.layout))
    return nothing
end

# The second half: the elements of the level with their neighbours, q ← q + C U + F(U, U′).
function exchange!(ws, s::LocalSteps, p::StepPhase)
    l, T = p.level + 1, eltype(ws.q)
    fill_level!(ws, ws.res, l, :correct)
    exchange_elements!(first(ws.states), ws.q, ws.res, s, l, one(T))
    drive_elements!(ws.q, ws, s, l, nothing, ws.t + p.start * ws.mesh.dt, ws.mesh.dt * exp2(-p.level), s.source_rule)
    return nothing
end

"Whether a monitor looks at the [`sampled_fields`](@ref); one at a point takes the values of the fields as they are."
samples_fields(::Any) = true
samples_fields(::Union{FieldTraceState,PointTraceState,FieldSpectrumState,MagnetTraceState}) = false

"""
    sampled_fields(ws) -> array

The fields that the monitors see at the end of a step, laid out like `ws.q`: the fields themselves with [`RungeKutta`](@ref); with [`ADER_LTS`](@ref)
the part of the last exchange that its first half did not know is halved (see the head of `dgtd/local_steps.jl`).
"""
sampled_fields(ws) = sampled_fields(ws, ws.steps)
sampled_fields(ws, ::Nothing) = ws.q
function sampled_fields(ws, s::LocalSteps)
    isempty(s.sample) && return ws.q
    s.fresh[] && return s.sample
    copyto!(s.sample, 1, ws.q, 1, length(s.sample))
    if !isnan(s.reached[])
        points, weights = s.source_rule
        for l in eachindex(s.elements)
            dt = ws.mesh.dt * exp2(1 - l)
            exchange_rates!(s.sample, ws.res, s.exterior, ws, s, l, Val(:rest), eltype(ws.q)(-0.5), Val(true), s.reached[] - dt, dt, (points, -0.5 .* weights))
        end
        fill_halo!(ws, s.sample)
    end
    s.fresh[] = true
    return s.sample
end

"The fields have changed since the `sampled_fields` were taken."
forget_sample!(ws) = forget_sample!(ws, ws.steps)
forget_sample!(ws, ::Nothing) = nothing
forget_sample!(ws, s::LocalSteps) = (s.fresh[] = false; nothing)

"The fields in the middle of a step in the place of those at its start, and the integrals over its second half in that of those over the first."
@kernel function second_half!(q, u, @Const(columns))
    i, c, e = @index(Global, NTuple)
    @inbounds begin
        h = Int(columns[e])
        q[i, c, h], u[i, c, h] = q[i, c, h + 1], u[i, c, h + 1]
    end
end

# ---------------------------------------------------------------------------------------
# Sources. An incident wave on faces adds ∫ F(±U_inc) dt over the step, by a rule in time, and P F(±U_inc) to the rate at its start.

"The rates of all sources in element k at the time t, added to the work arrays f."
@inline drive!(::Tuple{}, f::Tuple, k, ie, t, vp) = nothing
@inline function drive!(views::Tuple{Any,Vararg}, f::Tuple, k, ie, t, vp)
    drive_one!(first(views), f, k, ie, t, vp)
    return drive!(Base.tail(views), f, k, ie, t, vp)
end
@inline drive_one!(v, (fx, fy, fH)::NTuple{3,Any}, k, ie, t, vp) =
    local_rates!(v, fx, fy, fH, nothing, k, ie, zero(ie), zero(ie), zero(ie), t, vp)
@inline drive_one!(v, (f1, f2, f3, f4, f5, f6)::NTuple{6,Any}, k, ie, t, vp) =
    local_rates_3d!(v, f1, f2, f3, f4, f5, f6, nothing, k, ie, zero(ie), zero(ie), zero(ie), t, vp)

@inline add_rates!(q, ::Tuple{}, c, k, w, ::Val{NP}) where {NP} = nothing
@inline function add_rates!(q, f::Tuple, c, k, w, vp::Val{NP}) where {NP}
    fc = first(f)
    @inbounds @simd ivdep for i in 1:NP
        q[i, c, k] = muladd(w, fc[i], q[i, c, k])
    end
    return add_rates!(q, Base.tail(f), c + 1, k, w, vp)
end
@inline add_products!(q, transposed, ::Tuple{}, c, k, w, ::Val{NP}) where {NP} = nothing
@inline function add_products!(q, transposed, f::Tuple, c, k, w, vp::Val{NP}) where {NP}
    fc = first(f)
    @inbounds for i in 1:NP
        r = zero(w)
        @simd for j in 1:NP
            r = muladd(transposed[j, i], fc[j], r)
        end
        q[i, c, k] = muladd(w, r, q[i, c, k])
    end
    return add_products!(q, transposed, Base.tail(f), c + 1, k, w, vp)
end

@kernel function source_elements!(q, @Const(list), views, @Const(inv_eps), transposed, t, dt, rule, ::Val{C}, vp::Val{NP}) where {C,NP}
    k = Int(@inbounds list[@index(Global)])
    ie = @inbounds inv_eps[k]
    points, weights = rule
    for g in eachindex(points)
        f = ntuple(_ -> zero_work(typeof(ie), Val(NP)), Val(C))
        drive!(views, f, k, ie, t + dt * @inbounds(points[g]), vp)
        w = typeof(ie)(dt * @inbounds(weights[g]))
        transposed === nothing ? add_rates!(q, f, 1, k, w, vp) : add_products!(q, transposed, f, 1, k, w, vp)
    end
end

"""
    DipoleSeries

A [`PointDipole`](@ref) with [`ADER_LTS`](@ref). Its current J(t) drives the element that holds it within the step, ∂ₜu = C u − r J. Up to
the time τ of the step this makes the fields and their integral larger by

    −Σₘ Cᵐ r Jₘ(τ)    and    −Σₘ Cᵐ r Jₘ₊₁(τ),    Jₘ(τ) = ∫₀^τ J(t + s) (τ − s)ᵐ/m! ds.

The integrals, up to m = N - 1, go to U, and −r J₀(Δt) to q, to which the curl of U adds the rest. `response` holds the −Cᵐ r for m ≤ N,
nodes × components × (N + 1).
"""
struct DipoleSeries{S,A,Q,K}
    state::S
    level::Int
    places::Vector{NTuple{3,Int}}      # the element, once for each copy of the mesh, and its columns `half` and `whole`
    response::A
    points::Q
    weights::Q
    add!::K
end

function DipoleSeries(s::PointDipoleDGState, m::AbstractDGMesh, level, places, backend, T)
    all_of_it, k, N, Np = whole(m), s.whole_element, m.ref.N, nnodes(m)
    response = zeros(m.npad, ncomponents(m), N + 1)
    response[:, s.component, 1] = -Array(s.rate)
    D = element_derivatives(all_of_it, k)
    for n in 2:N+1
        response[1:Np, :, n] = curl_of(D, view(response, 1:Np, :, n - 1), 1 / m.media[all_of_it.medium[k]].eps_inf)
    end
    return DipoleSeries(s, s.element == 0 ? -1 : level[s.element], NTuple{3,Int}[(Int(e), places.half[e], places.whole[e]) for e in s.elements_host], to_device(backend, T.(response)),
                        unit_rule(max(4, N + 1))..., add_response!(backend))
end

"The curl of fields at the nodes of an element from its matrices ∂ₐ, nodes × components, on the host."
function curl_of(D::NTuple{2}, u, ie)
    Dx, Dy = D
    return hcat(ie .* (Dy * u[:, 3]), -ie .* (Dx * u[:, 3]), Dy * u[:, 1] - Dx * u[:, 2])
end
function curl_of(D::NTuple{3}, u, ie)
    curl(c, v) = D[mod1(c + 1, 3)] * view(v, :, mod1(c + 2, 3)) - D[mod1(c + 2, 3)] * view(v, :, mod1(c + 1, 3))
    return hcat((ie .* curl(c, view(u, :, 4:6)) for c in 1:3)..., (-curl(c, view(u, :, 1:3)) for c in 1:3)...)
end

@kernel function add_response!(u, @Const(response), k, g::NTuple{N}) where {N}
    i, c = @index(Global, NTuple)
    @inbounds begin
        total = u[i, c, k]
        for n in 1:N
            total = muladd(response[i, c, n], g[n], total)
        end
        u[i, c, k] = total
    end
end

"The J₀(τ), …, J_N(τ) of a dipole for the real (`part` = 1) or the imaginary part of the fields."
function dipole_moments(d::DipoleSeries, part, t, τ, ::Val{N}) where {N}
    return ntuple(Val(N + 1)) do j
        total = 0.0
        for (x, w) in zip(d.points, d.weights)
            total += w * τ * dipole_parts(d.state, t + x * τ)[part] * (τ * (1 - x))^(j - 1) / factorial(j - 1)
        end
        total
    end
end

function add_dipole!(d::DipoleSeries, ws, t, dt, second)
    T, N = eltype(ws.q), ws.steps.sizes[4]
    add(array, k, g) = d.add!(array, d.response, k, T.(g); ndrange = (size(ws.q, 1), size(ws.q, 2)))
    for (part, (k, h, s)) in enumerate(d.places)
        whole = dipole_moments(d, part, t, dt, N)
        U = Base.tail(whole)
        add(ws.q, k, (first(whole),))
        add(ws.res, k, U)
        s > 0 && add(ws.res, s, U)
        if h > 0
            half = dipole_moments(d, part, t, dt / 2, N)
            H = Base.tail(half)
            add(ws.q, h + 1, half)
            add(ws.res, h, H)
            add(ws.res, h + 1, U .- H)
        end
    end
    return nothing
end
