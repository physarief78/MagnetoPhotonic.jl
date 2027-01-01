# The part of a DG mesh that a rank holds. The elements follow each other along a Hilbert curve through the scene, and every rank takes a piece of the
# curve with its share of the work, so its elements lie close together.
#
# Every rank builds and checks the whole mesh in the memory of the host, and all numbers that belong to the whole run (media at a surface, time steps, modes
# of a port) come from it. The mesh of the workspace, and so the arrays on the device, hold the own elements and behind them the ghosts: elements of other
# ranks across a face. Of a ghost only the fields at the nodes of the shared faces are up to date, see `fill_halo!`.

"""
    MeshPart

What a mesh knows about the larger one that several ranks share (`DGMesh.part`): the `whole` mesh, the `owners` of its elements, the numbers there of the
`elements` here, of which the first `owned` belong to this rank and the others are ghosts, and the other way round the `number` here of each element there, or 0.
"""
struct MeshPart
    whole::AbstractDGMesh
    ranks::Ranks
    owners::Vector{Int}
    elements::Vector{Int}
    owned::Int
    number::Vector{Int}
end

"The whole mesh of which `m` is a part, or `m` itself."
whole(m::M) where {M<:AbstractDGMesh} = m.part === nothing ? m : m.part.whole::M
ranks_of(m::AbstractDGMesh) = m.part === nothing ? nothing : m.part.ranks

"The elements of which a mesh has the geometry and the medium: its own, then the ghosts of other ranks."
held_elements(m::AbstractDGMesh) = size(m.centre, 2)
nelements(m::AbstractDGMesh) = m.part === nothing ? held_elements(m) : m.part.owned

"The number of element k of the whole mesh here, or 0 if another rank owns it; and the other way round."
function own_element(m::AbstractDGMesh, k)
    m.part === nothing && return Int(k)
    n = m.part.number[k]
    return n ≤ m.part.owned ? n : 0
end
whole_element(m::AbstractDGMesh, k) = m.part === nothing ? Int(k) : m.part.elements[k]

"Of faces (element, face) of the whole mesh those that this rank owns, with its numbers of the elements, and their positions in the list."
own_faces(m::AbstractDGMesh, faces) = [(own_element(m, k), f) for (k, f) in faces if own_element(m, k) > 0]
own_places(m::AbstractDGMesh, faces) = [j for (j, x) in enumerate(faces) if own_element(m, first(x)) > 0]
"The same for a list of elements."
own_elements(m::AbstractDGMesh, elements) = [own_element(m, k) for k in elements if own_element(m, k) > 0]

# ---------------------------------------------------------------------------------------
# Who gets which elements.

"""
    hilbert_key(X, bits) -> key

The position on the Hilbert curve of a point with the integer coordinates X < 2^bits (Skilling 2004, AIP Conf. Proc. 707, 381). Points
that follow each other along it are neighbours.
"""
function hilbert_key(X::NTuple{D,Int}, bits) where {D}
    x, top = collect(UInt64, X), UInt64(1) << (bits - 1)
    q = top
    while q > 1                                                   # undo the turns and mirrors, from the largest cube to the smallest
        p = q - 1
        for i in 1:D
            if x[i] & q != 0
                x[1] ⊻= p
            else
                t = (x[1] ⊻ x[i]) & p
                x[1] ⊻= t
                x[i] ⊻= t
            end
        end
        q >>= 1
    end
    for i in 2:D
        x[i] ⊻= x[i-1]
    end
    t, q = UInt64(0), top
    while q > 1
        x[D] & q != 0 && (t ⊻= q - 1)
        q >>= 1
    end
    key = UInt64(0)
    for bit in bits-1:-1:0, i in 1:D
        key = key << 1 | ((x[i] ⊻ t) >> bit & 1)
    end
    return key
end

"The elements of a mesh, or of its first copy, in the order of a Hilbert curve through their centres."
function curve_order(m::AbstractDGMesh{D}) where {D}
    K = nelements(m) ÷ ncopies(m)
    lo = [minimum(@view m.centre[a, 1:K]) for a in 1:D]
    side = maximum(maximum(@view m.centre[a, 1:K]) - lo[a] for a in 1:D)
    bits = 63 ÷ D
    cell(k) = ntuple(a -> min(floor(Int, (m.centre[a, k] - lo[a]) / max(side, eps()) * 2.0^bits), 1 << bits - 1), D)
    return sortperm([hilbert_key(cell(k), bits) for k in 1:K])
end

"""
    element_costs(model, m, units, level) -> costs

The work that each element takes in a step, up to a common factor: more for a curved one, for every pole of its medium and in an absorbing layer, and twice
as much with every halving of its step.
"""
function element_costs(model, m::AbstractDGMesh, units, level)
    layers = layer_rates(model, m, units)
    return [(1 + 0.5 * (m.curved_id[k] > 0) + 0.25 * length(m.media[m.medium[k]].poles) + 0.25 * (layers[k] > 0)) * exp2(level === nothing ? 0 : level[k])
            for k in 1:nelements(m)]
end

"""
    element_owners(m, costs, count) -> owners

The rank of each element: `count` pieces of the curve with about the same costs. The two copies of an element for complex fields stay together.
"""
function element_owners(m::AbstractDGMesh, costs, count)
    order, owners = curve_order(m), zeros(Int, nelements(m))
    K = length(order)
    count ≤ K || throw(ArgumentError("the mesh of $K elements cannot be cut into $count parts: use fewer ranks"))
    before, total = 0.0, sum(view(costs, 1:K))
    for (i, k) in enumerate(order)
        rank = 1 + floor(Int, (before + costs[k] / 2) / total * count)
        previous = i == 1 ? 0 : owners[order[i-1]]
        # One after the other, and every rank gets an element.
        owners[k] = clamp(rank, max(previous, count - (K - i), 1), min(previous + 1, count))
        before += costs[k]
    end
    ncopies(m) == 2 && (owners[K+1:2K] = owners[1:K])
    return owners
end

# ---------------------------------------------------------------------------------------
# The part of a mesh.

"""
    mesh_part(m, owners, ranks) -> mesh

The elements of the mesh `m` that belong to this rank and their ghosts. With two copies for complex fields both groups hold first the elements of the
real part and then those of the imaginary part. A ghost has no curved faces of its own here: its `curved_id` is −1.
"""
function mesh_part(m::AbstractDGMesh{D}, owners, ranks::Ranks) where {D}
    me, stride, Nfp = rank_index(ranks), ncomponents(m) * m.npad, nface_nodes(m.ref)
    own = findall(==(me), owners)
    ghosts = sort!(unique!([n for k in own for f in 1:D+1 for n in (neighbour(m, k, f),) if n > 0 && owners[n] != me]))
    elements, number = [own; ghosts], zeros(Int, nelements(m))
    number[elements] = eachindex(elements)
    part = MeshPart(m, ranks, owners, elements, length(own), number)
    here(site) = site ≤ 0 ? site : own_site(part, site, stride)

    exterior = here.(m.exterior[:, elements])
    exterior[:, length(own)+1:end] .= map(e -> e > stride * length(own) ? 0 : e, view(exterior, :, length(own)+1:length(elements)))
    chosen = [c for (c, k) in enumerate(m.curved) if owners[k] == me]
    curved, curved_id = number[m.curved[chosen]], zeros(Int, length(elements))
    curved_id[length(own)+1:end] .= [m.curved_id[k] == 0 ? 0 : -1 for k in ghosts]
    curved_id[curved] = eachindex(curved)
    pick(arrays, list) = map(A -> copy(selectdim(A, ndims(A), list)), arrays)
    return remade(m; pick((; element_arrays(m)..., m.medium, m.centre), elements)..., exterior, curved, curved_id, pick(curved_arrays(m), chosen)...,
                  bloch = part_halo(m.bloch, m, part, exterior), part)
end

"A site of the field array of the whole mesh in that of the part, or 0 if its element is not here."
function own_site(p::MeshPart, site, stride)
    e, n = divrem(site - 1, stride)
    return p.number[e+1] == 0 ? 0 : stride * (p.number[e+1] - 1) + n + 1
end

"""
    rank_mesh(mesh, model, units, ranks; levels = nothing) -> mesh

The part of the whole `mesh` for this rank, or the mesh itself without ranks. The first rank decides who gets which elements.
"""
rank_mesh(mesh, model, units, ::Nothing; levels = nothing) = mesh
function rank_mesh(mesh, model, units, ranks::Ranks; levels = nothing)
    level = levels === nothing ? nothing : levels.level
    owners = from_first(() -> element_owners(mesh, element_costs(model, mesh, units, level), rank_count(ranks)), ranks)
    return mesh_part(mesh, owners, ranks)
end

"The levels of the elements here, own ones and ghosts."
levels_here(m::AbstractDGMesh, level) = m.part === nothing ? level : level[m.part.elements]

"The mesh m for fields with `npad` nodes per element."
function with_padding(m::AbstractDGMesh, npad)
    npad == m.npad && return m
    C = ncomponents(m)
    function moved(site)
        site > 0 || return site
        (column, i), n = divrem(site - 1, C * m.npad), m.npad
        return C * npad * column + npad * (i ÷ n) + i % n + 1
    end
    b = m.bloch
    bloch = b === nothing ? nothing : BlochHalo(moved.(b.exterior), moved.(b.source), b.twin .÷ (C * m.npad) .* (C * npad), b.factor)
    return remade(m; npad, exterior = moved.(m.exterior), bloch)
end
