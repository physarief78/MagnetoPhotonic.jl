# The cells of a magnet. They are boxes fixed in space, so that the heat and the magnetization
# live on the same cells whatever grid or mesh carries the light.

"""
    MagneticCells

Equal boxes that divide the box around all shapes of one medium: `count[a]` cells of the size
`width[a]` (m) along axis a, from the corner `lo` on. Along an axis that the scene lacks there is
one cell, whose width is the extent of the cells there. On a periodic axis of length `period[a]`
a shape may cross the end of the scene; otherwise `period[a]` is infinite.
"""
struct MagneticCells
    lo::NTuple{3,Float64}
    width::NTuple{3,Float64}
    count::NTuple{3,Int}
    period::NTuple{3,Float64}
end

"""
    MagneticCells(scene, medium, width, periodic)

The cells of the shapes of `medium` in a scene, about `width` (three lengths, m) wide: a whole
number of them fits into the box around the shapes along each axis.
"""
function MagneticCells(scene::Scene{N}, medium::Medium, width::NTuple{3,Float64}, periodic) where {N}
    all(w -> isfinite(w) && w > 0, width) || throw(ArgumentError("the size of a magnetic cell must be positive; got $width"))
    shapes = [bounds(s, Val(N)) for s in scene.shapes if s.medium == medium]
    everywhere = scene.background == medium
    isempty(shapes) && !everywhere && throw(ArgumentError("the scene has no shape of the magnet $medium"))
    box = ntuple(3) do a
        a > N && return (0.0, width[a])
        L = scene.size[a]
        lo, hi = everywhere ? (0.0, L) : (minimum(s -> s[1][a], shapes), maximum(s -> s[2][a], shapes))
        periodic[a] && hi - lo < L ? (lo, hi) : (max(lo, 0.0), min(hi, L))
    end
    all(b -> b[1] < b[2], box) || throw(ArgumentError("the shapes of the magnet $medium lie outside the scene"))
    count = ntuple(a -> max(1, round(Int, (box[a][2] - box[a][1]) / width[a])), 3)
    return MagneticCells(first.(box), ntuple(a -> (box[a][2] - box[a][1]) / count[a], 3), count,
                         ntuple(a -> a ≤ N && periodic[a] ? scene.size[a] : Inf, 3))
end

Base.length(c::MagneticCells) = prod(c.count)

"The coordinate x (m) along axis a, moved by whole periods to the side of the magnet."
function near_magnet(c::MagneticCells, a, x)
    isfinite(c.period[a]) || return x
    middle = c.lo[a] + c.count[a] * c.width[a] / 2
    return x + c.period[a] * round((middle - x) / c.period[a])
end

"The index along axis a of the cell at the coordinate x (m). Points beyond the first or the last cell belong to it."
cell_index(c::MagneticCells, a, x) = clamp(floor(Int, (near_magnet(c, a, x) - c.lo[a]) / c.width[a]) + 1, 1, c.count[a])

"The number of the cell with the indices I."
cell_number(c::MagneticCells, I) = I[1] + c.count[1] * (I[2] - 1 + c.count[2] * (I[3] - 1))

"The number of the cell at the point r (m, one coordinate for each axis of the scene)."
cell_at(c::MagneticCells, r) = cell_number(c, ntuple(a -> a ≤ length(r) ? cell_index(c, a, r[a]) : 1, 3))

"The centre (m) of the cell with the given number."
function cell_centre(c::MagneticCells, number)
    I = Tuple(CartesianIndices(c.count)[number])
    return ntuple(a -> c.lo[a] + (I[a] - 0.5) * c.width[a], 3)
end

"The cells along axis a that the interval [x₀, x₁] (m) covers, as pairs (index, share of the interval)."
function cells_along(c::MagneticCells, a, x₀, x₁)
    shift = near_magnet(c, a, (x₀ + x₁) / 2) - (x₀ + x₁) / 2
    x₀, x₁ = x₀ + shift, x₁ + shift
    edge(i) = i ≤ 0 ? -Inf : i ≥ c.count[a] ? Inf : c.lo[a] + i * c.width[a]          # the outer cells have no end
    parts = Tuple{Int,Float64}[]
    for i in 1:c.count[a]
        share = overlap(x₀, x₁, edge(i - 1), edge(i)) / (x₁ - x₀)
        share > 1e-9 && push!(parts, (i, share))
    end
    total = sum(last, parts)
    return [(i, share / total) for (i, share) in parts]
end

"The cells that the box [lo, hi] (m, one coordinate for each axis of the scene) covers, as pairs (number, share of the box)."
function cells_in_box(c::MagneticCells, lo::NTuple{N}, hi::NTuple{N}) where {N}
    along = ntuple(a -> a ≤ N ? cells_along(c, a, lo[a], hi[a]) : [(1, 1.0)], 3)
    return vec([(cell_number(c, map(first, parts)), prod(last, parts)) for parts in Iterators.product(along...)])
end

# ---------------------------------------------------------------------------------------
# Sparse maps between the cells and the sites or elements of a grid or mesh.

"""
    SparseRows(first, col, weight)

The rows of a sparse matrix: row r has the entries `first[r]:first[r + 1] - 1`, each with its
column and its weight.
"""
struct SparseRows{I,W}
    first::I
    col::I
    weight::W
end
Adapt.@adapt_structure SparseRows

"The rows from lists of (column, weight) pairs, in their order."
function SparseRows(rows::Vector{Vector{Tuple{Int,W}}}) where {W}
    first = cumsum([1; length.(rows)])
    return SparseRows(first, [c for row in rows for (c, _) in row], [w for row in rows for (_, w) in row])
end

on_device(s::SparseRows, backend, ::Type{T}) where {T} =
    SparseRows(to_device(backend, Int32.(s.first)), to_device(backend, Int32.(s.col)), to_device(backend, T.(s.weight)))

nrows(s::SparseRows) = length(s.first) - 1

"The transposed matrix, with `n` rows."
function transposed(s::SparseRows, n)
    rows = [Tuple{Int,eltype(s.weight)}[] for _ in 1:n]
    for r in 1:nrows(s), k in s.first[r]:s.first[r + 1]-1
        push!(rows[s.col[k]], (r, s.weight[k]))
    end
    return SparseRows(rows)
end

"The matrix with its rows divided by their sums."
function normalized_rows(s::SparseRows)
    weight = copy(s.weight)
    for r in 1:nrows(s)
        entries = s.first[r]:s.first[r + 1]-1
        weight[entries] ./= sum(@view s.weight[entries])
    end
    return SparseRows(s.first, s.col, weight)
end

"Merge the pairs of a list that share their first item, a number: add up the second ones."
function merged(list::Vector{Tuple{Int,W}}) where {W}
    sort!(list; by = first)
    out = Tuple{Int,W}[]
    for (c, w) in list
        !isempty(out) && out[end][1] == c ? (out[end] = (c, out[end][2] .+ w)) : push!(out, (c, w))
    end
    return out
end
