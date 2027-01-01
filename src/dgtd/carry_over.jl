# What goes along when the elements of a mesh change (dgtd/tree_mesh.jl): the fields, the variables of poles and absorbing layers, and what the
# monitors have recorded so far.

"""
    MeshChange

A change of the mesh of a workspace: the leaves of the `tree` that were its elements `before` and are `now`, the matrices of the halves (`halving`),
and the [`FieldMoves`](@ref) between them, those of one copy of the mesh on the host (`moves`) and those of all copies `on_device`. On several ranks the latter
are for the new elements of this rank, and their sources are the columns that `fetch` gets, see [`ColumnFetch`](@ref).
"""
struct MeshChange{T<:ElementTree,H<:FieldMoves,M<:FieldMoves,F,K<:NamedTuple}
    tree::T
    before::Vector{Int}
    now::Vector{Int}
    halving::Vector{Matrix{Float64}}
    moves::H
    on_device::M
    fetch::F
    kernels::K
end
Adapt.@adapt_structure FieldMoves

"The change from the mesh `old` to the mesh `m`."
function MeshChange(tree, before, now, halving, moves, m::AbstractDGMesh, old::AbstractDGMesh, T, backend)
    all_copies = ncopies(m) == 1 ? moves :
                 FieldMoves([moves.first; moves.first[2:end] .+ length(moves.source)], [moves.source; moves.source .+ length(before)],
                            [moves.matrix; moves.matrix], moves.matrices)
    all_copies, fetch = own_moves(all_copies, m.part, old.part)
    transposed = zeros(T, m.npad, m.npad, length(moves.matrices))
    for (i, A) in enumerate(moves.matrices)
        transposed[axes(A, 2), axes(A, 1), i] = A'
    end
    index(x) = to_device(backend, Int32.(x))
    on_device = FieldMoves(index(all_copies.first), index(all_copies.source), index(all_copies.matrix), to_device(backend, transposed))
    return MeshChange(tree, before, now, halving, moves, on_device, fetch, (; columns! = move_columns!(backend), spectra! = move_spectra!(backend)))
end

"""
    ColumnFetch

What a rank tells the others about its old elements in a change of the mesh: the columns that it `keeps` itself and those that it `gives` to and `takes` from
each other rank. They are pairs of a column here and its place among the `count` old elements that make up the new ones of a rank.
"""
struct ColumnFetch{R<:Ranks}
    ranks::R
    count::Int
    keeps::Vector{NTuple{2,Int}}
    gives::Vector{Pair{Int,Vector{Int}}}
    takes::Vector{Pair{Int,Vector{Int}}}
end

"The moves for the new elements of this rank from the old columns that a [`ColumnFetch`](@ref) gets, and the latter."
own_moves(moves, ::Nothing, ::Nothing) = moves, nothing
function own_moves(moves, new::MeshPart, old::MeshPart)
    ranks = new.ranks
    entries(k) = moves.first[k]:moves.first[k+1]-1
    needed(r) = sort!(unique(moves.source[i] for k in findall(==(r), new.owners) for i in entries(k)))
    me, mine = rank_index(ranks), needed(rank_index(ranks))
    others = filter(!=(me), 1:rank_count(ranks))
    gives = [r => [old.number[s] for s in needed(r) if old.owners[s] == me] for r in others]
    takes = [r => findall(s -> old.owners[s] == r, mine) for r in others]
    keeps = [(old.number[s], i) for (i, s) in enumerate(mine) if old.owners[s] == me]
    here = [i for k in view(new.elements, 1:new.owned) for i in entries(k)]
    first = cumsum([1; [length(entries(k)) for k in view(new.elements, 1:new.owned)]])
    filled(list) = filter(((_, columns),) -> !isempty(columns), list)
    return FieldMoves(first, [searchsortedfirst(mine, s) for s in moves.source[here]], moves.matrix[here], moves.matrices),
           ColumnFetch(ranks, length(mine), keeps, filled(gives), filled(takes))
end

# ---------------------------------------------------------------------------------------
# Variables at the nodes of elements.

"""
    ElementColumns(A, axis)

An array of nodal values, nodes along its first axis and elements along the given one, second or last: its number of `variables` and `elements`,
and how far apart in memory (`step`) two variables of an element and the same variable of two elements are.
"""
struct ElementColumns{A}
    data::A
    variables::Int
    elements::Int
    step::NTuple{2,Int}
end
function ElementColumns(A, axis)
    rows, elements = size(A, 1), size(A, axis)
    variables = prod(size(A, d) for d in 2:ndims(A) if d != axis; init = 1)
    return ElementColumns(A, variables, elements, axis == ndims(A) ? (rows, rows * variables) : (rows * elements, rows))
end
ElementColumns(A::PermutedDimsArray, axis) = ElementColumns(parent(A), ndims(A))       # packed by element in memory

field_columns(ws) = ElementColumns(ws.q, size(ws.q, 2), nelements(ws.mesh), (size(ws.q, 1), size(ws.q, 1) * size(ws.q, 2)))

"The number of a variable's column for the entry i of a list; without a list the entries are the columns."
@inline column_of(::Nothing, i) = i
@inline column_of(list, i) = @inbounds Int(list[i])

@kernel function move_columns!(new, @Const(old), step, old_step, moves, elements, slot, ::Val{NP}) where {NP}
    v, e = @index(Global, NTuple)
    @inbounds begin
        k = column_of(elements, e)
        to = (v - 1) * step[1] + (e - 1) * step[2]
        for i in 1:NP
            total = zero(eltype(new))
            for part in Int(moves.first[k]):Int(moves.first[k+1])-1
                s, id = column_of(slot, Int(moves.source[part])), Int(moves.matrix[part])
                s == 0 && continue                                # the old element had no such variable
                from = (v - 1) * old_step[1] + (s - 1) * old_step[2]
                if id == 0
                    total += old[from + i]
                else
                    for j in 1:NP
                        total = muladd(moves.matrices[j, i, id], old[from + j], total)
                    end
                end
            end
            new[to + i] = total
        end
    end
end

"The columns `new` of the listed elements from the columns `old`, where element k has its place `slot[k]`, or none if that is 0."
function carry_columns!(new::ElementColumns, old::ElementColumns, change, elements = nothing, slot = nothing)
    old, slot = fetched(old, slot, change.fetch)
    new.variables * new.elements == 0 && return nothing
    change.kernels.columns!(new.data, old.data, new.step, old.step, change.on_device, elements, slot, Val(size(new.data, 1));
                            ndrange = (new.variables, new.elements))
    return nothing
end

"The columns of all old elements that make up the new ones of this rank, zero where an element had no such variable, and their list of places."
fetched(old::ElementColumns, slot, ::Nothing) = old, slot
function fetched(old::ElementColumns, slot, f::ColumnFetch)
    data, rows, places = Array(old.data), size(old.data, 1), slot === nothing ? nothing : Array(slot)
    memory(n) = zeros(eltype(data), rows, old.variables, n)
    function copy_column!(to, e, k)
        s = column_of(places, k)
        s == 0 || foreach(v -> copyto!(to, 1 + rows * (v - 1 + old.variables * (e - 1)), data, 1 + (v - 1) * old.step[1] + (s - 1) * old.step[2], rows), 1:old.variables)
    end
    all_of_them, sent, got = memory(f.count), Dict{Int,Array{eltype(data),3}}(), Dict{Int,Array{eltype(data),3}}()
    for (r, columns) in f.gives
        sent[r] = memory(length(columns))
        foreach(((e, k),) -> copy_column!(sent[r], e, k), enumerate(columns))
    end
    foreach(((r, columns),) -> got[r] = memory(length(columns)), f.takes)
    peers = sort!(collect(union(keys(sent), keys(got))))
    exchange!(f.ranks, [Message(r, 1, 1, get(() -> memory(0), sent, r), get(() -> memory(0), got, r)) for r in peers])
    foreach(((k, e),) -> copy_column!(all_of_them, e, k), f.keeps)
    foreach(((r, columns),) -> all_of_them[:, :, columns] = got[r], f.takes)
    on_device = to_device(KernelAbstractions.get_backend(old.data), all_of_them)
    return ElementColumns(on_device, 3), nothing
end

"""
    carry_over!(new, old, ws, old_ws, change::MeshChange)

Give the state `new` of a term or monitor in the workspace `ws` what the state `old` in `old_ws` holds, across the [`MeshChange`](@ref) between them.
Nothing to do for a state without variables, the default.
"""
carry_over!(new, old, ws, old_ws, change) = nothing
carry_over!(new::S, old::S, ws, old_ws, change) where {S<:DispersivePolesDGState} = carry_memories!((new.P, new.J), (old.P, old.J), 4, new, old, change)
carry_over!(new::S, old::S, ws, old_ws, change) where {S<:DispersivePolesDG3DState} = carry_memories!((new.P, new.J), (old.P, old.J), 2, new, old, change)
carry_over!(new::S, old::S, ws, old_ws, change) where {S<:CPMLDGState} = carry_memories!((new.aux,), (old.aux,), 3, new, old, change)
carry_over!(new::S, old::S, ws, old_ws, change) where {S<:Union{CPMLDG3DState,SphericalPMLDGState}} =
    carry_memories!((new.aux,), (old.aux,), 2, new, old, change)
carry_memories!(new, old, axis, state, old_state, change) =
    foreach((a, b) -> carry_columns!(ElementColumns(a, axis), ElementColumns(b, axis), change, state.elements, old_state.slot), new, old)

# ---------------------------------------------------------------------------------------
# Spectra on the faces of a surface. A face is only ever split, so its new nodes take values of the polynomials that the old ones hold.

"The face of the node `upper` of a tree on which face f of the node `lower` below it lies, or 0."
function face_above(tree::ElementTree, lower, f, upper)
    while lower != upper && f > 0
        f = tree.side_of_half[f, tree.nodes[lower].half]
        lower = tree.nodes[lower].parent
    end
    return f
end

"""
    old_face(change, e, f, old, nodes) -> (face, matrix)

The face of the leaf `old` that holds face f of the leaf `e`, 0 if there is none, and the matrix from the values at its nodes to those at the nodes of
face f. `nodes` are the nodes on each face of the reference element.
"""
function old_face(change::MeshChange, e, f, old, nodes)
    (; tree, halving) = change
    down(way) = foldl((T, h) -> halving[h] * T, way; init = Matrix(1.0I, size(first(halving))))
    if tree.nodes[e].splits ≥ tree.nodes[old].splits             # the old element stayed or was split
        g = face_above(tree, e, f, old)
        return g, g == 0 ? zeros(0, 0) : down(way_down(tree, old, e))[nodes[:, f], nodes[:, g]]
    end
    g = findfirst(g -> face_above(tree, old, g, e) == f, axes(nodes, 2))
    g === nothing && return 0, zeros(0, 0)
    return g, down(way_down(tree, e, old))[nodes[:, g], nodes[:, f]]'       # the same face with its nodes in another order
end

# The components (E·t₁, H·t₂, E·t₂, H·t₁) turn with the tangents: t₁′ = c t₁ + s t₂ and t₂′ = c t₂ − s t₁.
@kernel function move_spectra!(new, @Const(old), @Const(source), @Const(matrices), @Const(turn), faces, old_faces, ::Val{NF}, ::Val{D}) where {NF,D}
    w, i, j, a = @index(Global, NTuple)
    @inbounds begin
        total, other = zero(eltype(new)), zero(eltype(new))
        from = NF * (Int(source[j]) - 1)
        b = a > 2 ? a - 2 : a + 2                                 # the same field along the other tangent
        for l in 1:NF
            total += matrices[l, i, j] * old[w, from + l + NF * old_faces * (a - 1)]
            D == 3 && (other += matrices[l, i, j] * old[w, from + l + NF * old_faces * (b - 1)])
        end
        s = a == 1 || a == 4 ? turn[2, j] : -turn[2, j]
        new[w, i + NF * (j - 1 + faces * (a - 1))] = turn[1, j] * total + s * other
    end
end

carry_over!(new::S, old::S, ws, old_ws, change) where {S<:NearToFarState} = carry_over!(new.near, old.near, ws, old_ws, change)
function carry_over!(new::S, old::S, ws, old_ws, change) where {S<:FluxSpectrumDGState}
    foreach((a, b) -> carry_spectra!(a, b, ws.mesh, old_ws.mesh, ws.backend, change), new.surfaces, old.surfaces)
    return nothing
end

"The faces (element, face) of a surface, with the numbers of the elements in the whole mesh."
listed_faces(s::FluxSurface, m) = listed_faces(s.faces, m)
listed_faces(faces::FaceSet, m) = [(whole_element(m, k), Int(f)) for (k, f) in zip(Array(faces.element), Array(faces.face))]

"The faces of a surface of all ranks, their spectra and their frames."
surface_of_all(s::FluxSurface, m, ::Nothing) = listed_faces(s, m), s.dft, Array(s.faces.frame)
function surface_of_all(s::FluxSurface, m, ranks::Ranks)
    NF, components = size(s.u, 1), size(s.u, 3)
    parts = share_objects(ranks, (listed_faces(s, m), reshape(Array(s.dft), size(s.dft, 1), NF, :, components), Array(s.faces.frame)))
    dft, frame = cat((p[2] for p in parts)...; dims = 3), cat((p[3] for p in parts)...; dims = 3)
    return reduce(vcat, first.(parts)), to_device(KernelAbstractions.get_backend(s.dft), reshape(dft, size(dft, 1), :)), frame
end

function carry_spectra!(new::FluxSurface, old::FluxSurface, m::AbstractDGMesh, old_mesh, backend, change)
    faces, (old_faces, old_dft, old_frame), nodes = listed_faces(new, m), surface_of_all(old, old_mesh, ranks_of(m)), m.ref.face_nodes
    isempty(faces) && return nothing
    number = Dict(face => j for (j, face) in enumerate(old_faces))
    K, K_old, moves = length(change.now), length(change.before), change.moves
    T = real(eltype(new.dft))
    source, matrices, turn = zeros(Int32, length(faces)), zeros(T, size(nodes, 1), size(nodes, 1), length(faces)), zeros(T, 2, length(faces))
    frame = Array(new.faces.frame)
    for (j, (k, f)) in enumerate(faces)
        part, i = divrem(k - 1, K) .+ (0, 1)                      # the copy of the mesh and the element in it
        for entry in moves.first[i]:moves.first[i+1]-1
            from = moves.source[entry]
            g, B = old_face(change, change.now[i], f, change.before[from], nodes)
            n = get(number, (from + part * K_old, g), 0)
            n == 0 && continue
            source[j], matrices[:, :, j] = n, B'
            t(F, c, n) = (F[1, c, n], F[2, c, n], F[3, c, n])
            turn[:, j] .= dot3(t(frame, 2, j), t(old_frame, 2, n)), dot3(t(frame, 2, j), t(old_frame, 3, n))
        end
        source[j] > 0 || error("a face of a monitored surface was lost in a change of the mesh")
    end
    change.kernels.spectra!(new.dft, old_dft, to_device(backend, source), to_device(backend, matrices), to_device(backend, turn),
                            length(faces), length(old_faces), Val(size(nodes, 1)), new.dim;
                            ndrange = (size(new.dft, 1), size(nodes, 1), length(faces), size(new.u, 3)))
    return nothing
end

# ---------------------------------------------------------------------------------------
# The other monitors.

function carry_over!(new::S, old::S, ws, old_ws, change) where {S<:PointTraceState}
    copyto!(new.values, old.values)
    return nothing
end

function carry_over!(new::S, old::S, ws, old_ws, change) where {S<:EnergyLedgerDGState}
    append!(new.t, old.t)
    append!(new.stored, old.stored)
    append!(new.dissipated, old.dissipated)
    append!(new.outflow, old.outflow)
    foreach((a, b) -> carry_meter!(a, b, ws, old_ws), new.meters, old.meters)
    return nothing
end

"""
    carry_meter!(new, old, ws, old_ws)

The sums over all items of the old meter, on all ranks, go to one item of the new one. What the change of the mesh takes from the stored energy counts as dissipated.
"""
carry_meter!(::TermMeter, ::TermMeter, ws, old_ws) = nothing
carry_meter!(new::Union{PulseMeter,DipoleMeter}, old, ws, old_ws) = carry_sums!(new.injected, old.injected, ranks_of(ws))
carry_meter!(new::PoleMeter, old, ws, old_ws) = carry_sums!(new.loss, old.loss, ranks_of(ws); more = energy_lost(new, old, ws, old_ws))
function carry_meter!(new::FieldMeter, old, ws, old_ws)
    carry_sums!(new.loss, old.loss, ranks_of(ws); more = energy_lost(new, old, ws, old_ws))
    carry_sums!(new.outflow, old.outflow, ranks_of(ws); item = findfirst(any, eachcol(Array(new.leaves))))
    return nothing
end
# Compare the step endpoints without invalidating a pending dense sample on the old workspace.
energy_lost(new::FieldMeter, old, ws, old_ws) = energetics(old, old_ws, old_ws.q).stored - energetics(new, ws, ws.q).stored
energy_lost(new, old, ws, old_ws) = energetics(old, old_ws).stored - energetics(new, ws).stored

# `item` has to be one of those that count, or nothing for the first of them all.
function carry_sums!(new::PowerIntegral, old::PowerIntegral, ranks; item = isempty(new.work) ? nothing : 1, more = 0.0)
    sums, total = all_sum(ranks, sum(Array(old.samples); dims = 1)), all_sum(ranks, total_work(old) + more)
    samples, work = zeros(eltype(new.samples), size(new.samples)), zeros(eltype(new.work), size(new.work))
    any_rank(ranks, item !== nothing) || (item = isempty(work) ? nothing : 1)
    rank = ranks === nothing ? 1 : rank_index(ranks)
    keeper = least(ranks, item === nothing ? typemax(Int) : rank)
    if item !== nothing && keeper == rank
        samples[item, :] = sums
        work[item] = total
    end
    copyto!(new.samples, samples)
    copyto!(new.work, work)
    return nothing
end
