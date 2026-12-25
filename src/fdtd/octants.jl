# The octants of the Yee cells. A site of E averages the media over a box of its own, and the
# boxes of the three components do not coincide. Half cells along every axis are the largest
# pieces that belong to one box of each component. A sum over them can join the components of a
# vector at one place, each with the same volume.
#
# An octant is given by its cell (i, j, k) and by its half of the cell along each axis, 0 or 1.
# An axis that the scene lacks is not halved: its only cell counts as the half 0.

"The octants in the box of the E site of component c at the index J, as (cell, half) pairs."
function site_octants(grid::YeeGrid{N}, c, J) where {N}
    along = ntuple(3) do a
        n, i = ncells(grid.axes[a]), J[a]
        a > N && return ((1, 0),)
        a == c && return i ≤ n ? ((i, 0), (i, 1)) : ()
        below = i > 1 ? ((i - 1, 1),) : grid.axes[a].periodic ? ((n, 1),) : ()
        i ≤ n ? (below..., (i, 0)) : below
    end
    return vec([(map(first, p), map(last, p)) for p in Iterators.product(along...)])
end

"""
    octant_site(grid, c, cell, half) -> (J, phase)

The index J of the E site of component c whose box holds the octant, and the factor of the field
in the octant over that of the site: the Bloch phase for a site beyond the end of a periodic axis.
"""
function octant_site(grid::YeeGrid, c, cell, half)
    J = ntuple(a -> a == c ? cell[a] : cell[a] + half[a], 3)
    beyond = ntuple(a -> grid.axes[a].periodic && J[a] > ncells(grid.axes[a]), 3)
    return ifelse.(beyond, 1, J), prod(ntuple(a -> beyond[a] ? complex(grid.axes[a].wrap) : complex(1.0), 3))
end

"The corners lo and hi (m) of an octant, one coordinate for each axis of the scene."
function octant_box(grid::YeeGrid{N}, cell, half) where {N}
    ends = ntuple(N) do a
        x = grid.axes[a].nodes_si
        x₀, x₁ = x[cell[a]], x[cell[a] + 1]
        half[a] == 0 ? (x₀, (x₀ + x₁) / 2) : ((x₀ + x₁) / 2, x₁)
    end
    return first.(ends), last.(ends)
end

"The volume of an octant (internal units)."
octant_volume(grid::YeeGrid{N}, cell) where {N} = prod(ntuple(a -> grid.axes[a].widths[cell[a]] / (a ≤ N ? 2 : 1), 3))

"""
    OctantMedia(scene, grid, raster)

The media in the octants of a grid. `octant_fraction(m, id, cell, half)` is the fraction of an
octant that the medium `id` of the raster fills.
"""
struct OctantMedia{G,N}
    grid::G
    raster::Raster
    painted::Vector{Shape}                 # the shapes with their periodic images, in painting order
    bounds::Vector{NTuple{2,NTuple{N,Float64}}}
    id::Dict{String,UInt8}
    base::UInt8
    known::Dict{NTuple{6,Int},Vector{Tuple{UInt8,Float64}}}        # the octants that no pure site covers
end

function OctantMedia(scene::Scene{N}, grid::YeeGrid{N}, r::Raster) where {N}
    painted = painted_shapes(scene, grid)
    id = Dict(m.name => UInt8(i) for (i, m) in enumerate(r.media))
    return OctantMedia(grid, r, painted, NTuple{2,NTuple{N,Float64}}[bounds(s, Val(N)) for s in painted], id, id[scene.background.name],
                       Dict{NTuple{6,Int},Vector{Tuple{UInt8,Float64}}}())
end

function octant_fraction(m::OctantMedia, id, cell, half)
    for c in 1:3
        J, _ = octant_site(m.grid, c, cell, half)
        pure = m.raster.pure[J..., c]
        pure == 0 || return pure == id ? 1.0 : 0.0
    end
    fills = get!(m.known, (cell..., half...)) do
        lo, hi = octant_box(m.grid, cell, half)
        here = [k for (k, (slo, shi)) in enumerate(m.bounds) if all(overlap.(slo, shi, lo, hi) .> 0)]
        isempty(here) ? [(m.base, 1.0)] : box_mixture(m.painted[here], m.base, m.id, lo, hi)
    end
    return fraction_of(id, fills)
end

"The octants in the box of the E site of component c at J that hold the medium `id`, as (cell, half, volume of the medium)."
function medium_octants(m::OctantMedia, id, c, J)
    found = [(cell, half, octant_fraction(m, id, cell, half) * octant_volume(m.grid, cell)) for (cell, half) in site_octants(m.grid, c, J)]
    return filter!(o -> o[3] > 0, found)
end

"""
    PoleEntries(poles, grid, raster, ids)

The entries of the pole currents that belong to the media `ids`, on the host: for each its number,
its medium, the index (i, j, k, component) of its site, the volume of the medium that the currents
count with, and `at`, the position in this list of the entry (linear index of a site, medium).
"""
struct PoleEntries
    entry::Vector{Int}
    medium::Vector{Int}
    place::Vector{NTuple{4,Int}}
    volume::Vector{Float64}
    at::Dict{Tuple{Int,Int},Int}
end

function PoleEntries(poles, r::Raster, ids)
    sites, first, medium, fill = Array(poles.site_index), Array(poles.entry_first), Array(poles.entry_medium), host64(poles.entry_fill)
    place = CartesianIndices(r.pure)
    list = [(e, s) for s in eachindex(sites) for e in Int(first[s]):Int(first[s + 1])-1 if medium[e] in ids]
    return PoleEntries([e for (e, _) in list], [Int(medium[e]) for (e, _) in list], [Tuple(place[sites[s]]) for (_, s) in list],
                       [fill[e] * poles.site_volume[s] for (e, s) in list],
                       Dict((Int(sites[s]), Int(medium[e])) => i for (i, (e, s)) in enumerate(list)))
end
