# The part of a Yee grid that a rank holds.
#
# Along each axis that is cut, a rank owns the cells lo, …, hi with the nodes lo, …, hi, and the last one of a bounded axis also the wall. It holds
# one ghost cell more below them, and above them the node hi + 1, or that and one more cell. So the part is a small grid of its own whose end
# nodes lie one cell outside: there E is not updated, as on a wall, and comes from the neighbours. All ranks advance H in all of their cells. With E right
# everywhere this gives the same H on both sides of a cut, so one exchange of E per step is enough:
#
#     cells      │ lo − 1 ║ lo │  …  │ hi ║ hi + 1 │
#     E along the cut from below ↑     ↑ own      ↑ from above
#
# Everything a term does to H it has to do in the ghost cells too. What it does to E there is replaced by the values of the neighbour.

"The whole grid that the grid of a rank is a part of."
whole(g::YeeGrid{N}) where {N} = g.part === nothing ? g : YeeGrid{N}(g.part.axes, g.dt)

"The ranks that share a grid, or nothing."
ranks_of(g::YeeGrid) = g.part === nothing ? nothing : g.part.ranks
ranks_of(grid) = nothing

"The length (internal units) of axis a of the whole grid."
axis_length(g::YeeGrid, a) = (g.part === nothing ? g.axes : g.part.axes)[a].nodes[end]

offset_of(g::YeeGrid) = g.part === nothing ? (0, 0, 0) : g.part.offset
owned_cells(g::YeeGrid) = g.part === nothing ? map(n -> 1:n, ncells(g)) : g.part.cells
owned_nodes(g::YeeGrid) = g.part === nothing ? map(n -> 1:n, array_size(g)) : g.part.nodes

"Whether this rank owns the site of component c of `field` at the index I of its grid."
function owns(g::YeeGrid, field::Symbol, c, I)
    g.part === nothing && return true
    return all(a -> I[a] in ((field === :E) == (a == c) ? g.part.cells : g.part.nodes)[a], 1:3)
end

"The index in the whole grid of the index i along axis a, and the factor of the fields there over those in the whole grid: the Bloch phase beyond an end."
function whole_index(g::YeeGrid, a::Int, i)
    g.part === nothing && return i, complex(1.0)
    ax, j = g.part.axes[a], i + g.part.offset[a]
    ax.periodic || return j, complex(1.0)
    n = ncells(ax)
    return mod1(j, n), ax.wrap^fld(j - 1, n)
end
function whole_index(g::YeeGrid, I::NTuple{3,Int})
    found = ntuple(a -> whole_index(g, a, I[a]), 3)
    return map(first, found), prod(map(last, found))
end

"The index along axis a of the grid of this rank for the index j of the whole grid, or 0 where the rank does not hold it."
function part_index(g::YeeGrid, a, j)
    g.part === nothing && return j
    ax, i, size = g.part.axes[a], j - g.part.offset[a], nsites(g.axes[a])
    1 ≤ i ≤ size && return i
    ax.periodic || return 0
    for k in (i - ncells(ax), i + ncells(ax))
        1 ≤ k ≤ size && return k
    end
    return 0
end
part_index(g::YeeGrid, J::NTuple{3,Int}) = ntuple(a -> part_index(g, a, J[a]), 3)

"""
    relocated(sites, from, to) -> (kept, sites, factor)

The linear indices of `sites` of the grid `from` in the arrays of the grid `to`, both parts of the same whole grid: for those that `to` holds, their
places in the list, their new indices and the factors of the fields in `to` over those in the whole grid.
"""
function relocated(sites, from::YeeGrid, to::YeeGrid)
    from === to && return collect(eachindex(sites)), collect(Int, sites), ones(ComplexF64, length(sites))
    place, linear = CartesianIndices((array_size(from)..., 3)), LinearIndices((array_size(to)..., 3))
    kept, new, factor = Int[], Int[], ComplexF64[]
    for (k, s) in enumerate(sites)
        J = Tuple(place[s])
        I = part_index(to, first(whole_index(from, J[1:3])))
        all(>(0), I) || continue
        push!(kept, k)
        push!(new, linear[I..., J[4]])
        push!(factor, last(whole_index(to, I)))
    end
    return kept, new, factor
end

"The linear index in the whole grid of each of the `sites` of a grid, and the factor of the fields there."
function whole_sites(g::YeeGrid, sites)
    place, linear = CartesianIndices((array_size(g)..., 3)), LinearIndices((array_size(whole(g))..., 3))
    found = [(I = Tuple(place[s]); (I[4], whole_index(g, I[1:3])...)) for s in sites]
    return Int[linear[J..., c] for (c, J, _) in found], ComplexF64[f for (_, _, f) in found]
end
owned_sites(g::YeeGrid, field, sites) = (place = CartesianIndices((array_size(g)..., 3)); [(I = Tuple(place[s]); owns(g, field, I[4], I[1:3])) for s in sites])

"The axis of a grid with the cells r of another one, which may run beyond the ends of a periodic axis."
function part_axis(ax::YeeAxis, r)
    n = ncells(ax)
    r == 1:n && return ax
    nodes = first(r):last(r)+1
    return YeeAxis([ax.widths[mod1(i, n)] for i in r], [node_at(ax, ax.nodes, i) for i in nodes], [node_at(ax, ax.nodes_si, i) for i in nodes], false)
end
"The coordinate of node i, in the list x of the nodes, which may lie beyond the ends of a periodic axis."
node_at(ax::YeeAxis, x, i) = ax.periodic ? x[mod1(i, ncells(ax))] + fld(i - 1, ncells(ax)) * x[end] : x[i]

"The grid of the cells `cells` (indices of the whole grid) with a rank that owns `cells_owned` and `nodes_owned` of them."
function grid_part(g::YeeGrid{N}, cells, cells_owned, nodes_owned, above, ranks, settings, model, dims = (1, 1, 1), place = (1, 1, 1)) where {N}
    offset = map(r -> first(r) - 1, cells)
    part = GridPart(g.axes, offset, map((r, o) -> r .- o, cells_owned, offset), map((r, o) -> r .- o, nodes_owned, offset), above, ranks, dims, place, settings, model)
    return YeeGrid{N}(map(part_axis, g.axes, cells), g.dt, part)
end

"""
    rank_grid(grid, ranks, split, above, settings, model) -> YeeGrid

The part of the whole `grid` for this rank. `split` gives the number of parts along each axis of the scene, or `nothing` to choose them; `above` is
the number of ghost cells above the own ones, 0 or 1.
"""
function rank_grid(g::YeeGrid{N}, ranks::Ranks, split, above, settings, model) where {N}
    n, count = ncells(g), rank_count(ranks)
    split === nothing || (1 ≤ length(split) ≤ 3 && all(x -> x isa Integer && x > 0, split)) ||
        throw(ArgumentError("split must contain one to three positive integer counts"))
    dims = split === nothing ? split_counts(n, count, ntuple(≤(N), 3)) : ntuple(a -> a ≤ length(split) ? Int(split[a]) : 1, 3)
    prod(dims) == count || throw(ArgumentError("split = $split makes $(prod(dims)) parts for $count ranks"))
    all(a -> dims[a] == 1 || a ≤ N && n[a] ÷ dims[a] ≥ MIN_PART, 1:3) || throw(ArgumentError(
        "split = $split leaves fewer than $MIN_PART cells to a rank along an axis of the grid of $(join(n[1:N], " × ")) cells"))
    place = Tuple(CartesianIndices(dims)[rank_index(ranks)])
    owned = ntuple(a -> part_cells(n[a], dims[a], place[a]), 3)
    ends(a) = dims[a] > 1 && g.axes[a].periodic                      # the parts at the ends have neighbours there
    cells = ntuple(3) do a
        r = owned[a]
        dims[a] == 1 && return r
        first(r) - (first(r) > 1 || ends(a) ? 1 : 0):last(r) + (last(r) < n[a] || ends(a) ? above : 0)
    end
    nodes = ntuple(a -> !g.axes[a].periodic && last(owned[a]) == n[a] ? (first(owned[a]):n[a] + 1) : owned[a], 3)
    return grid_part(g, cells, owned, nodes, above, ranks, settings, model, dims, place)
end

"The rank at `place`, or 0 beyond the end of an axis that is not periodic."
function rank_at(p::GridPart, place)
    around = ntuple(a -> p.axes[a].periodic ? mod1(place[a], p.dims[a]) : place[a], 3)
    return all(a -> 1 ≤ around[a] ≤ p.dims[a], 1:3) ? LinearIndices(p.dims)[around...] : 0
end

"The rank that owns a site of the whole grid: component c of `field` at the index J."
function owner_of(p::GridPart, J)
    return LinearIndices(p.dims)[ntuple(a -> (n = ncells(p.axes[a]); findfirst(i -> min(J[a], n) in part_cells(n, p.dims[a], i), 1:p.dims[a])), 3)...]
end

"The ranges of the nodes that this rank owns, as indices of the whole grid."
owned_nodes_whole(g::YeeGrid) = map((r, o) -> r .+ o, owned_nodes(g), offset_of(g))

"The error for a term or monitor that cannot run on several ranks yet."
function check_ranks(model)
    for x in (all_terms(model)..., model.monitors...)
        supports_ranks(x) || throw(ArgumentError("$(nameof(typeof(x))) does not run on several ranks yet"))
    end
    return nothing
end

refuse_ranks(::Nothing, settings) = nothing
refuse_ranks(ranks, settings) = throw(ArgumentError("$(nameof(typeof(settings))) does not run on several ranks yet: use YeeFDTD or NodalDGTD"))

"""
    supports_ranks(x) -> Bool

Whether the term, source, boundary or monitor `x` works when several processes share a run. The default is `false`, in which case
[`discretize`](@ref) rejects it in combination with `ranks`. A state has access only to its part of the grid or mesh, which is
surrounded by ghost cells.
"""
supports_ranks(x) = false

"The layer of cells around the node g along axis a of the whole grid, whole along the other axes, for work that every rank does by itself."
function layer_grid(g::YeeGrid, a, node; cells = 4)
    n = ncells(whole(g))
    r = ntuple(t -> t == a ? (max(node - cells, 1):min(node + cells, n[t])) : (1:n[t]), 3)
    return grid_part(whole(g), r, r, r, 0, nothing, g.part.settings, g.part.model)
end
