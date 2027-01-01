# Meshes that follow the fields (`RefinementPolicy`).
#
# An element of degree N holds its field as Σₘ aₘ ψₘ with orthonormal polynomials ψₘ. The part of the highest degree,
#
#     η² = Σ_c Σ_{deg m = N} a²_{cm},    a mean square over the element of all components c of the field,
#
# is about the error that an element of degree N - 1 would make, and a cheap warning: it falls as h^N with the size h of the element, so every halving of an
# element of D dimensions divides it by 2^(N/D). It is compared with the field itself, √(A² + mean square of the field in the element), where A is the amplitude of
# the incident wave: in a hot spot the relative error counts, and in the dark nothing is refined.
#
# An element larger than the front of a pulse sees it too late, and reflects and disperses it. So where light arrives, that is where η of an element has
# more than doubled since the last half period, the elements beside it get ready for the same field: in one that is s times as long η would be s^N times as large.
# Only the part of the field that can travel counts, √(W₁/W₂) with the smaller and the larger one of the electric and the magnetic energy: they are equal in a
# wave on its way, and most of a near field stays where it is.
#
# Elements where it is too large are split as often as that takes. Elements are joined where the larger one would still have half the allowed value, judged by the
# largest value in the last half period of the light at least, since all of a near field passes through zero twice in a period. The change happens between two of
# the longest steps, where all elements are at the same time, and at step numbers that depend on nothing but the model and the policy.

"The largest amplitude of the waves that the sources of a model send in (V/m), or 0."
wave_amplitude(model) = maximum(source_amplitude, all_terms(model); init = 0.0)
source_amplitude(t) = 0.0
source_amplitude(t::PlaneWavePulse) = abs(t.amplitude)
source_amplitude(t::HuygensSurfaceSource) = abs(t.wave.amplitude)

"The central wavelength of a source (internal units), or 0."
source_wavelength(t, units) = 0.0
source_wavelength(t::Union{PlaneWavePulse,PointDipole}, units) = internal(units, t.wavelength, Length())
source_wavelength(t::HuygensSurfaceSource, units) = internal(units, t.wave.wavelength, Length())

"""
    supports_refinement(term_or_monitor) -> Bool

Whether a term or a monitor can follow a mesh that changes. A term without variables of its own needs nothing but a method here; one with variables also
needs a method of `carry_over!`.
"""
supports_refinement(x) = false
supports_refinement(::Union{LinearMaxwell,DispersivePoles,VoigtGyrotropy,PlaneWavePulse,HuygensSurfaceSource,PointDipole,CPML,SphericalPML,Periodic,BlochPeriodic}) = true
supports_refinement(::LiveGyrotropy) = false                      # its magnet has cells of its own
supports_refinement(::Union{FieldTrace,FluxSpectrum,NearToFarMonitor,EnergyLedger}) = true

"Throw an `ArgumentError` if a [`RefinementPolicy`](@ref) cannot serve the model."
function check_refinement(model, settings)
    count = length(simplices(settings.mesh))
    most = something(settings.refinement.max_elements, typemax(Int))
    count ≤ most || throw(ArgumentError(
        "the first mesh has $count elements, more than max_elements = $most of the RefinementPolicy"))
    settings.stepper isa ADER_LTS || throw(ArgumentError("a RefinementPolicy needs stepper = ADER_LTS(): with one step for all, a few small elements would slow down the rest"))
    settings.film === nothing || throw(ArgumentError("a RefinementPolicy does not take film = $(settings.film) yet: give the film elements of its own with the mesher"))
    for x in (all_terms(model)..., model.monitors...)
        supports_refinement(x) || throw(ArgumentError("$(nameof(typeof(x))) cannot follow a mesh that changes yet: leave out the refinement"))
    end
    settings.refinement.amplitude === nothing && any(t -> t isa PointDipole, all_terms(model)) && throw(ArgumentError(
        "the field of a PointDipole has no largest value: give RefinementPolicy the amplitude (V/m) that its tolerance refers to"))
    return nothing
end

"The points of a mesh under one number for all that coincide across the periodic axes."
function joined_points(mesh, size, periodic::NTuple{D,Bool}) where {D}
    same = collect(1:length(mesh.points))
    find(v) = (while same[v] != v; v = same[v]; end; v)
    any(periodic) || return same
    for (low, high, a) in periodic_faces(mesh.points, face_owners(mesh), size, periodic), v in low
        apart(w) = sum(b == a ? 0.0 : abs2(mesh.points[v][b] - mesh.points[w][b]) for b in 1:D)
        r, s = minmax(find(v), find(argmin(apart, high)))
        same[s] = r
    end
    return map(find, same)
end

"What a [`Refinement`](@ref) did at step `n` (time `t` in s): the numbers of `elements` before and after."
struct MeshRecord
    n::Int
    t::Float64
    before::Int
    elements::Int
end

"""
    Refinement

The run-time part of a [`RefinementPolicy`](@ref).

- `tree` and `halving`: the halves of the elements and their matrices, see `dgtd/element_tree.jl` and `dgtd/tree_mesh.jl`;
- `first_mesh`: the mesh whose elements are the roots; `mesh`: the present one, whose elements are the `leaves`; both without the copy for complex fields;
- `rates`: of its elements, from [`element_rates`](@ref);
- `volumes`: of the roots, up to a common factor;
- `dt`: the longest step, that of the first mesh for all times;
- `amplitude`: the field that the tolerance refers to (internal units);
- `slack`: a factor on the tolerance, above 1 while the mesh needs more elements than it may have;
- `bytes`: the memory that each leaf of a root takes, and `memory`: what the old and the new mesh may take together during a change;
- `recorded`: the faces of the roots that belong to a surface with spectra, faces × roots. They are never joined;
- `modes`: the matrix from nodal values to the coefficients of the highest degree, transposed, and `squares`: the sum of their squares and those of the nodal
  values of E and of H in each element;
- `own` and `peaks`: the largest estimate of each element without and with what its neighbours expect of it, in the present window of `window` looks at the fields
  and in the one before, and `looks`: how many looks there were;
- `history`: the changes so far.
"""
mutable struct Refinement{M<:AbstractDGMesh,T<:ElementTree,S,A,V,K}
    const policy::RefinementPolicy
    const settings::S
    const tree::T
    const halving::Vector{Matrix{Float64}}
    const first_mesh::M
    const dt::Float64
    const modes::A
    const sum_squares!::K
    const recorded::Matrix{Bool}
    const history::Vector{MeshRecord}
    const window::Int
    looks::Int
    own::Matrix{Float64}
    peaks::Matrix{Float64}
    amplitude::Float64
    slack::Float64
    bytes::Vector{Float64}
    memory::Float64
    const volumes::Vector{Float64}
    leaves::Vector{Int}
    mesh::M
    rates::ElementRates
    squares::V
end

function Refinement(model, settings, tree, first_mesh::AbstractDGMesh{D}, rates, dt, units, T, backend, own_elements) where {D}
    policy, K = settings.refinement, nelements(first_mesh)
    amplitude = internal(units, something(policy.amplitude, wave_amplitude(model)), ElectricField())
    period = maximum(t -> source_wavelength(t, units), all_terms(model); init = 0.0)            # c = 1
    window = max(4, ceil(Int, period / 2 / (policy.every * dt)))
    modes, squares = to_device(backend, T.(padded(highest_modes(first_mesh.ref), first_mesh.npad))), device_zeros(backend, T, 3, own_elements)
    kernel, volumes = sum_of_squares!(backend, element_group(backend)), [simplex_volume(node.places) for node in view(tree.nodes, 1:tree.roots)]
    return Refinement{typeof(first_mesh),typeof(tree),typeof(settings),typeof(modes),typeof(squares),typeof(kernel)}(
        policy, settings, tree, halving_matrices(first_mesh.ref, Val(D)), first_mesh, dt, modes, kernel, zeros(Bool, D + 1, K), MeshRecord[],
        window, 0, zeros(2, K), zeros(2, K), amplitude, 1.0, Float64[], Inf, volumes, present_leaves(tree), first_mesh, rates, squares)
end

@kernel function sum_of_squares!(squares, @Const(q), @Const(modes), ::Val{C}, ::Val{NP}) where {C,NP}
    k = @index(Global)
    @inbounds begin
        high, electric, magnetic = zero(eltype(squares)), zero(eltype(squares)), zero(eltype(squares))
        for c in 1:C
            for m in axes(modes, 2)
                a = zero(high)
                for i in 1:NP
                    a = muladd(modes[i, m], q[i, c, k], a)
                end
                high += a^2
            end
            sum = zero(high)
            for i in 1:NP
                sum += q[i, c, k]^2
            end
            2c ≤ C + 1 ? (electric += sum) : (magnetic += sum)
        end
        squares[1, k], squares[2, k], squares[3, k] = high, electric, magnetic
    end
end

"""
    estimates(ws, r) -> (η, travels)

The estimate of each element over the size of the field there, and the part of the field that can travel. Absorbing layers have η = 0: nobody asks for the
waves in them.
"""
function estimates(ws, r::Refinement)
    K, Np, (; medium, media) = length(r.leaves), nnodes(ws.mesh), r.mesh
    r.sum_squares!(r.squares, ws.q, r.modes, Val(size(ws.q, 2)), Val(size(ws.q, 1)); ndrange = size(r.squares, 2))
    squares = of_all_elements(host64(r.squares), ws.mesh)
    both(row, k) = squares[row, k] + (size(squares, 2) > K ? squares[row, k + K] : 0.0)        # the two parts of complex fields
    η, travels = zeros(K), zeros(K)
    for k in 1:K
        high, electric, magnetic = both(1, k), both(2, k), both(3, k)
        (high == 0 || r.rates.layers[k] > 0) && continue
        η[k] = sqrt(high / (r.amplitude^2 + (electric + magnetic) / Np))
        smaller, larger = minmax(media[medium[k]].eps_inf * electric, magnetic)
        travels[k] = sqrt(smaller / larger)
    end
    return η, travels
end

"One column for each element of the whole mesh from the columns of the elements that each rank has."
function of_all_elements(own::Matrix, m::AbstractDGMesh)
    m.part === nothing && return own
    all_of_them = zeros(eltype(own), size(own, 1), nelements(whole(m)))
    all_of_them[:, view(m.part.elements, 1:nelements(m))] = own
    return all_sum(ranks_of(m), all_of_them)
end

"The volume of a simplex with these corners, times D!."
simplex_volume(p::Tuple{NTuple{D,Float64},Vararg{NTuple{D,Float64}}}) where {D} = abs(det([p[i + 1][a] - p[1][a] for a in 1:D, i in 1:D]))

"""
    expected(r, η, travels) -> (estimates, own, peaks)

Estimate what arrives from neighbours and prepare the next two windows. Keep the previous ones intact until the mesh change succeeds.
"""
function expected(r::Refinement, η, travels)
    (; mesh, tree, rates, volumes) = r
    own, peaks = similar(r.own), similar(r.peaks)
    reset = r.looks % r.window == 0
    previous = reset ? 1 : 2
    @views own[2, :] .= r.own[previous, :]
    @views peaks[2, :] .= r.peaks[previous, :]
    order = mesh.ref.N / dimension(mesh)
    volume = [exp2(-n.splits) * volumes[n.root] for n in view(tree.nodes, r.leaves)]
    arrives(k, n) = n > 0 && rates.layers[k] == 0 && η[n] > 2own[2, n]
    from(k, n) = arrives(k, n) ? travels[n] * η[n] * (volume[k] / volume[n])^order : 0.0
    all = [max(η[k], maximum(f -> from(k, neighbour(mesh, k, f)), 1:dimension(mesh)+1)) for k in eachindex(η)]
    @views own[1, :] .= reset ? η : max.(r.own[1, :], η)
    @views peaks[1, :] .= reset ? all : max.(r.peaks[1, :], all)
    return all, own, peaks
end

"The `own` estimates or the `peaks` of the elements after a change, as far as those of the elements before it tell."
function carried(r::Refinement, values, moves, now)
    splits(e) = r.tree.nodes[e].splits
    order = r.mesh.ref.N / dimension(r.mesh)
    return [maximum(values[w, moves.source[i]] * exp2(order * (splits(r.leaves[moves.source[i]]) - splits(e))) for i in moves.first[k]:moves.first[k+1]-1)
            for w in 1:2, (k, e) in enumerate(now)]
end

"""
    adaptive_workspace(model, settings, …)

The workspace of a [`NodalDGTD`](@ref) with a [`RefinementPolicy`](@ref) on its first mesh, see [`discretize`](@ref).
"""
function adaptive_workspace(model, settings, units, backend, precision, verbose, free, periodic, ranks)
    check_refinement(model, settings)
    same = joined_points(settings.mesh, model.scene.size, periodic)
    settings = with_mesh(settings, turned(settings.mesh, same))
    tree = ElementTree(settings.mesh; same)
    first_mesh = first_dg_mesh(model.scene, settings, units, backend, periodic)
    set_outer_boundary!(first_mesh, model, settings, units)
    mesh = bloch_mesh(first_mesh, model, units)
    check_mesh_ranks(ranks, model, mesh)
    check_dg_model(model, mesh)
    rates, copies = element_rates(model, first_mesh, units), ncopies(mesh)
    levels = plan_steps(settings.stepper::ADER_LTS, model, mesh, units, settings.courant; rates = all_copies(rates, copies))
    mesh = rank_mesh(with_levels(mesh, levels), model, units, ranks; levels)
    refinement = Refinement(model, settings, tree, first_mesh, rates, levels.dt, units, field_type(precision), backend, nelements(mesh))
    return _build_dg_workspace(model, mesh, settings, backend, precision, units, verbose, free;
                               levels, refinement, place = (; tree, first_mesh, refinement.leaves))
end
first_dg_mesh(scene::Scene{2}, settings, units, backend, periodic) = dg_mesh(scene, settings, units; periodic)
first_dg_mesh(scene::Scene{3}, settings, units, backend, periodic) =
    dg_mesh(scene, settings, units; pad = dg_layout(backend) isa ElementKernels, periodic)

all_copies(r::ElementRates, copies) = copies == 1 ? r : ElementRates([r.faces; r.faces], [r.layers; r.layers])

"The rates of the elements after a change: those of the `fresh` elements are new, the others keep theirs."
function ElementRates(old::ElementRates, new::ElementRates, moves::FieldMoves, fresh)
    from = moves.source[moves.first[1:end-1]]
    faces, layers = old.faces[from], old.layers[from]
    faces[fresh], layers[fresh] = new.faces, new.layers
    return ElementRates(faces, layers)
end

"What a [`Refinement`](@ref) has to know of the first workspace: the faces with recorded spectra, and how much of the `free` memory its elements take."
prepare_refinement!(::Nothing, ws, free) = nothing
function prepare_refinement!(r::Refinement, ws, free)
    for monitor in Tuple(ws.monitors), (k, f) in recorded_faces(monitor, ws.mesh)
        k ≤ length(r.leaves) && (r.recorded[f, k] = true)
    end
    ranks = ranks_of(ws)
    r.recorded .= any_rank(ranks, r.recorded)
    # Every rank takes about the same part of the elements, so all can use as much memory as the one with the least.
    r.bytes, r.memory = element_bytes(ws, length(r.leaves)), free === nothing ? Inf : 0.9 * least(ranks, free) * (ranks === nothing ? 1 : rank_count(ranks))
    return nothing
end

"""
    element_bytes(ws, K) -> Vector

The memory (bytes) that goes with each of the K elements of a workspace, on all ranks: its share of what all elements have, its own operators if it is curved, and the
variables of the terms that act on it. Every part of an element that is split takes as much.
"""
function element_bytes(ws, K)
    bytes, own = zeros(K), 1:nelements(ws.mesh)
    share!(total, list) = foreach(k -> bytes[mod1(whole_element(ws.mesh, k), K)] += total / length(list), list)       # from K + 1 on they are copies
    share!(held_bytes((ws.q, ws.res, ws.steps, Tuple(ws.monitors))), own)
    for s in ws.states
        operators = own_operators(s)
        share!(held_bytes(operators), ws.mesh.curved)
        share!(held_bytes(s) - held_bytes(operators), hasproperty(s, :elements_host) ? s.elements_host : hasproperty(s, :elements) ? Array(s.elements) : own)
    end
    return all_sum(ranks_of(ws), bytes)
end
own_operators(state) = ()
own_operators(s::LinearMaxwellDGState) = (s.Gq, s.Wk, s.nq, s.sJq, s.vol, s.fluxq, s.rhsJ)
own_operators(s::LinearMaxwellDG3DState) = (s.D_c, s.invJq, s.nq, s.sJq)

"Whether the leaves `now` may be the next mesh: not too many of them, and with memory for both meshes."
function fits(r::Refinement, now, copies = _ -> 1)
    limit = something(r.policy.max_elements, typemax(Int))
    isinf(r.memory) && limit == typemax(Int) && return true
    bytes(e) = r.bytes[r.tree.nodes[e].root]
    count, used = 0, isinf(r.memory) ? 0.0 : sum(bytes, r.leaves)
    for i in eachindex(now)
        n = copies(i)
        count += n
        count ≤ limit || return false
        if isfinite(r.memory)
            used += n * bytes(now[i])
            used ≤ r.memory || return false
        end
    end
    return true
end

recorded_faces(monitor, m) = ()
recorded_faces(s::NearToFarState, m) = recorded_faces(s.near, m)
recorded_faces(s::FluxSpectrumDGState, m) = listed_faces(first(s.surfaces), m)

"Refine the mesh for the initial field in the workspace; whether it changed."
refine_start!(ws, ::Nothing) = false
function refine_start!(ws, r::Refinement)
    known = something(r.policy.amplitude, wave_amplitude(ws.model)) > 0
    previous = r.amplitude
    known || (r.amplitude = -least(ranks_of(ws), -maximum(abs, view(host64(ws.q), 1:nnodes(ws.mesh), :, 1:nelements(ws.mesh)))))       # of E and Z₀H
    try
        return refine!(ws, r; start = true)
    catch
        r.amplitude = previous
        rethrow()
    end
end

"""
    refine!(ws, r; start = false) -> Bool

Look at the fields and change the mesh of the workspace if that is worth it. `start` allows it before the first step, and then without joining elements.
"""
refine!(ws, ::Nothing; start = false) = false
function refine!(ws, r::Refinement; start = false)
    start || (ws.n > 0 && ws.n % r.policy.every == 0) || return false
    η, own, peaks = expected(r, estimates(ws, r)...)
    before, slack, snapshot = r.leaves, r.slack, tree_snapshot(r.tree)
    try
        now = next_leaves!(r, η, vec(maximum(peaks; dims = 1)), dimension(ws), ws.mesh.ref.N, !start)
        if now === nothing
            r.own, r.peaks = own, peaks
        else
            change_mesh!(ws, r, now; own, peaks)
        end
        r.looks += 1
        return now !== nothing
    catch
        if r.leaves === before
            r.slack = slack
            restore_tree!(r.tree, before, snapshot)
        end
        rethrow()
    end
end

"Check the minimum number of descendants before growing the tree. Conformity may require more."
function try_splits!(r::Refinement, counts, joining)
    # Newly split leaves cannot rejoin on this pass. Unmarked ones may merge.
    required(i) = joining && counts[i] == 0 ? 0 : 1 << counts[i]
    fits(r, r.leaves, required) || return false
    split_leaves!(r.tree, r.leaves, counts)
    return true
end

"""
    next_leaves!(r, η, peaks, D, N, joining) -> Vector or nothing

The leaves for the next mesh, with the tree changed to them, or nothing if the present mesh will do: from the estimates η and their recent `peaks`.
"""
function next_leaves!(r::Refinement, η, peaks, D, N, joining)
    (; tree, leaves, policy) = r
    growth, room = exp2(N / D), [D * policy.halvings - tree.nodes[e].splits for e in leaves]
    all(isfinite, η) && all(isfinite, peaks) || throw(ArgumentError("nonfinite refinement estimates, check the fields and time step"))
    r.slack > 1 && fits(r, leaves, _ -> 2) && (r.slack /= 2)
    snapshot = tree_snapshot(tree)
    while true
        tolerance = r.slack * policy.tolerance
        aim = tolerance / 2
        split = any(i -> η[i] > tolerance && room[i] > 0, eachindex(η))
        split || joining || return nothing

        times(i) = η[i] ≤ aim || room[i] ≤ 0 ? 0 : ceil(Int, min(room[i], log(η[i] / aim) / log(growth)))
        if !split || try_splits!(r, map(times, eachindex(η)), joining)
            joining && join_leaves!(tree, leaves, peaks, growth, aim, e -> merges_recorded(r, e))
            now = present_leaves(tree)
            now == leaves && return nothing
            worthwhile = split || length(now) ≤ 0.9 * length(leaves)
            possible = fits(r, now)
            worthwhile && possible && return now
            restore_tree!(tree, leaves, snapshot)
            worthwhile || return nothing
        end
        if !split
            @warn "The estimated memory for both meshes exceeds the budget. Keeping the current mesh." maxlog = 1
            return nothing
        end
        @warn "The mesh cannot have as many elements as the tolerance $(policy.tolerance) asks for. Relaxing it until there is room again." maxlog = 1
        isfinite(2r.slack) || return nothing
        r.slack *= 2
    end
end

"Whether the element e would join two parts of a face with recorded spectra: those that hold the edge where it was halved."
function merges_recorded(r::Refinement, e)
    (; sides, root) = r.tree.nodes[e]
    return any(f -> sides[f] > 0 && r.recorded[sides[f], root], cut_faces(Val(length(sides) - 1)))
end
cut_faces(::Val{2}) = (1,)
cut_faces(::Val{3}) = (3, 4)

"Put the mesh of the leaves `now` in the place of the present one, with all fields and variables. The workspace keeps its old arrays until the new ones are complete."
function change_mesh!(ws, r::Refinement, now; own = r.own, peaks = r.peaks)
    (; model, units, backend, precision) = ws
    before = r.leaves
    (; mesh, moves, fresh) = leaf_mesh(r.mesh, r.first_mesh, r.tree, before, now, r.halving, units)
    rates = ElementRates(r.rates, element_rates(model, mesh, units, fresh), moves, fresh)
    all_of_it = bloch_mesh(mesh, model, units)
    levels = plan_steps(r.settings.stepper::ADER_LTS, model, all_of_it, units, r.settings.courant; rates = all_copies(rates, ncopies(all_of_it)), r.dt)
    here = rank_mesh(with_levels(all_of_it, levels), model, units, ranks_of(ws); levels)
    new = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do          # the terms have said what they had to say about the first mesh
        _build_dg_workspace(model, here, r.settings, backend, precision, units, false, nothing;
                            report = false, levels, refinement = r, place = (; r.tree, r.first_mesh, leaves = now))
    end
    change = MeshChange(r.tree, before, now, r.halving, moves, here, ws.mesh, eltype(ws.q), backend)
    carry_columns!(field_columns(new), field_columns(ws), change)
    fill_halo!(new)
    foreach((a, b) -> carry_over!(a, b, new, ws, change), new.states, ws.states)
    new.n, new.t = ws.n, ws.t
    foreach((a, b) -> carry_over!(a, b, new, ws, change), Tuple(new.monitors), Tuple(ws.monitors))
    squares, own, peaks = similar(r.squares, 3, nelements(here)), carried(r, own, moves, now), carried(r, peaks, moves, now)
    KernelAbstractions.synchronize(backend)

    old = map(f -> getfield(ws, f), REPLACED)
    # Publish the rebuilt workspace only after all transfers have succeeded.
    push!(r.history, MeshRecord(ws.n, si(units, ws.t, Time()), length(before), length(now)))
    r.leaves, r.mesh, r.rates, r.squares, r.own, r.peaks = now, mesh, rates, squares, own, peaks
    foreach(f -> setfield!(ws, f, getfield(new, f)), REPLACED)
    free_arrays!(old, new)
    return nothing
end

"The fields of a workspace that belong to its mesh."
const REPLACED = (:mesh, :q, :res, :local_elements, :states, :schedule, :ends, :locals, :monitors, :coupling, :ghosts, :steps)

"Give back the memory of the device arrays in `old` that `new` does not hold too, without waiting for the garbage collection."
function free_arrays!(old, new)
    kept = Base.IdSet{Any}()
    each_array(a -> push!(kept, a), map(f -> getfield(new, f), REPLACED))
    each_array(a -> a in kept || KernelAbstractions.unsafe_free!(a), old)
    return nothing
end
"Bytes in the arrays of a structure, each counted once."
function held_bytes(x)
    seen = Base.IdSet{Any}()
    each_array(a -> push!(seen, a), x)
    return sum(sizeof, seen; init = 0)
end

"Call f with every array of numbers in a structure."
each_array(f, x::AbstractArray) = isbitstype(eltype(x)) ? f(x) : foreach(y -> each_array(f, y), x)
each_array(f, x::Union{PermutedDimsArray,Base.ReshapedArray}) = each_array(f, parent(x))
each_array(f, x::Union{Tuple,NamedTuple}) = foreach(y -> each_array(f, y), x)
each_array(f, x::Union{AbstractDGMesh,AbstractString,Symbol,Number,Function,Nothing,Val,AbstractMonitor,AbstractTerm,Ranks}) = nothing
each_array(f, h::SiteHalo) = each_array(f, (h.out, h.into, h.sent, h.got))
each_array(f, x) = foreach(name -> isdefined(x, name) && each_array(f, getfield(x, name)), fieldnames(typeof(x)))
