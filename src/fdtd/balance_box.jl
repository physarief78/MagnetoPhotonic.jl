# The region that an energy ledger balances: a box of whole cells on the Yee grid.

"""
    BalanceBox

A box of whole cells on a Yee grid: the nodes `lo[a]` to `hi[a]` along each axis a, or
the whole axis when `spans[a]` (a periodic axis covered whole, or an absent one). A face
at the end node of a bounded axis is a wall (`walls[a]` for the low and the high face).

Each site counts with the weight [`box_weight`](@ref): 1 inside the box, 0 outside, and
on a face that is not a wall ½ (¼ on an edge where two faces meet). With these weights
the Yee energy in the box changes, apart from what its terms do, only by the flux of
Ē × H̄ through the faces that are not walls. Ē is the mean of E at the start and end of
the step, and H̄ the mean of the two H values on either side of the face.
"""
struct BalanceBox{O}
    lo::NTuple{3,Int}
    hi::NTuple{3,Int}
    spans::NTuple{3,Bool}
    walls::NTuple{3,NTuple{2,Bool}}
    owned::O                       # nothing: all sites count; (; cells, nodes): only those that this rank owns
end
BalanceBox(lo, hi, spans, walls) = BalanceBox(lo, hi, spans, walls, nothing)

"A box of the whole grid in the indices of the part of a rank, where only the sites count that the rank owns."
function part_box(b::BalanceBox, g::YeeGrid)
    p = g.part
    p === nothing && return b
    return BalanceBox(b.lo .- p.offset, b.hi .- p.offset, b.spans, b.walls, (; p.cells, p.nodes))
end

"The same box with every site counting."
all_sites(b::BalanceBox) = BalanceBox(b.lo, b.hi, b.spans, b.walls)

"The box covering the whole grid: every site counts with weight 1."
function whole_grid(g::YeeGrid)
    g.part === nothing || return part_box(whole_grid(whole(g)), g)
    return BalanceBox(ntuple(_ -> 1, 3), map(nsites, g.axes), periodic_axes(g),
                      ntuple(a -> (!g.axes[a].periodic, !g.axes[a].periodic), 3))
end

"""
    balance_box(grid, from, to) -> BalanceBox

The box between the corners `from` and `to` (m, one coordinate per axis of the scene),
moved to the nearest nodes. Along an axis that `from` and `to` cover whole, the box
spans it.
"""
function balance_box(g::YeeGrid{N}, from, to) where {N}
    g.part === nothing || return part_box(balance_box(whole(g), from, to), g)
    length(from) == N && length(to) == N || throw(ArgumentError(
        "the corners of a balance box in a $(N)D scene need $N coordinates each"))
    lo, hi, spans, walls = ones(Int, 3), collect(map(nsites, g.axes)), collect(periodic_axes(g)), fill((false, false), 3)
    for a in 1:N
        ax = g.axes[a]
        L = ax.nodes_si[end]
        x₀, x₁ = from[a], to[a]
        x₀ < x₁ || throw(ArgumentError("the balance box needs from < to along $(AXIS_NAMES[a])"))
        if x₀ ≤ 0 && x₁ ≥ L                          # the whole axis
            spans[a] = ax.periodic
            walls[a] = ax.periodic ? (false, false) : (true, true)
            continue
        end
        spans[a] = false
        lo[a], hi[a] = nearest_node(ax, max(x₀, 0.0)), x₁ ≥ L && !ax.periodic ? nsites(ax) : nearest_node(ax, x₁)
        lo[a] < hi[a] || throw(ArgumentError(
            "the balance box along $(AXIS_NAMES[a]) is thinner than one cell, or wraps around a periodic axis"))
        walls[a] = ax.periodic ? (false, false) : (lo[a] == 1, hi[a] == nsites(ax))
    end
    return BalanceBox(Tuple(lo), Tuple(hi), Tuple(spans), Tuple(walls))
end

"Weight along axis a of a site at the index i, at a half node (i + ½) or at a node."
@inline function axis_weight(b::BalanceBox, a, i, at_half)
    b.owned === nothing || i in (at_half ? b.owned.cells : b.owned.nodes)[a] || return 0.0
    b.spans[a] && return 1.0
    lo, hi = b.lo[a], b.hi[a]
    at_half && return lo ≤ i < hi ? 1.0 : 0.0
    lo < i < hi && return 1.0
    i == lo && return b.walls[a][1] ? 1.0 : 0.5
    i == hi && return b.walls[a][2] ? 1.0 : 0.5
    return 0.0
end

"""
    box_weight(box, field, c, I)

The weight in `box` of component `c` of `field` (`:E` or `:H`) at the array index
`I = (i, j, k)`: 1 inside, ½ per face that is not a wall, 0 outside. Terms multiply the
energy of each site by it in [`term_energetics`](@ref).
"""
function box_weight(b::BalanceBox, field::Symbol, c, I)
    w = 1.0
    for a in 1:3
        w *= axis_weight(b, a, I[a], (field === :E) == (a == c))
    end
    return w
end

"The faces of a box through which energy can leave: (axis, node, outward sign)."
function flux_faces(b::BalanceBox)
    faces = Tuple{Int,Int,Float64}[]
    for a in 1:3
        b.spans[a] && continue
        b.walls[a][1] || push!(faces, (a, b.lo[a], -1.0))
        b.walls[a][2] || push!(faces, (a, b.hi[a], +1.0))
    end
    return faces
end
