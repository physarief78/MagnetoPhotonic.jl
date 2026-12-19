"""
    Raster

The scene painted onto the E sites of a Yee grid. Every site averages the media over its
box: along the axis of its component the cell [xᵢ, xᵢ₊₁], along the other axes the dual
cell [xⱼ₋½, xⱼ₊½]. A pure site holds one medium. A mixed site, where an interface crosses
its box, holds several media with their volume fractions: exact for slabs and boxes,
sampled for curved shapes. Media are numbered in the order of their names, so the raster
does not depend on the order in which disjoint shapes were added.

Sites are linear indices into the E arrays of size `(Nx, Ny, Nz, 3)`.
"""
struct Raster
    media::Vector{Medium}         # id → medium, ordered by name
    pure::Array{UInt8,4}          # medium id of each site, 0 for a mixed site
    mixed_site::Vector{Int}       # the mixed sites, increasing
    mixed_first::Vector{Int}      # fractions of mixed site m: mixed_first[m]:mixed_first[m+1]-1
    mixed_id::Vector{UInt8}
    mixed_fill::Vector{Float64}
end

"Fractions below this are rounding slivers where an interface meets a cell boundary."
const SLIVER = 1e-12

"""
    site_fills(raster, s) -> Vector{Tuple{UInt8,Float64}}

The media of site `s` as (medium id, volume fraction) pairs, ordered by id.
"""
function site_fills(r::Raster, s::Integer)
    id = r.pure[s]
    id != 0 && return [(id, 1.0)]
    m = searchsortedfirst(r.mixed_site, s)
    return [(r.mixed_id[e], r.mixed_fill[e]) for e in r.mixed_first[m]:r.mixed_first[m + 1]-1]
end

"Fraction-weighted ε∞ of site `s`: exact for E along an interface, first order across it."
site_eps_inf(r::Raster, s::Integer) = sum(f * r.media[id].eps_inf for (id, f) in site_fills(r, s))

"Bounds (m) of the averaging intervals of the sites along one axis."
function site_intervals(ax::YeeAxis, at_half::Bool)
    x, n = ax.nodes_si, ncells(ax)
    mid(i) = (x[i] + x[i + 1]) / 2
    if at_half                                 # cells; the padding entry repeats the last one
        lo = [x[min(i, n)] for i in 1:nsites(ax)]
        hi = [x[min(i, n) + 1] for i in 1:nsites(ax)]
    else                                       # dual cells; half cells at the walls
        lo = [j > 1 ? mid(j - 1) : (ax.periodic ? mid(n) - x[end] : x[1]) for j in 1:nsites(ax)]
        hi = [j ≤ n ? mid(j) : x[end] for j in 1:nsites(ax)]
    end
    return lo, hi
end

"The indices along each axis whose intervals overlap the shape's bounding box."
function shape_ranges(shape, intervals::NTuple{N}) where {N}
    slo, shi = bounds(shape, Val(N))
    return ntuple(N) do a
        lo, hi = intervals[a]
        first = findfirst(>(slo[a]), hi)
        last = findlast(<(shi[a]), lo)
        first === nothing || last === nothing ? (1:0) : (first:last)
    end
end

full_index(J::CartesianIndex{N}) where {N} = (Tuple(J)..., ntuple(_ -> 1, 3 - N)...)

"""
    rasterize(scene, grid) -> Raster

Paint the scene onto the E sites, shape by shape in the order they were added. A shape
that fully covers a site's box replaces what was there; one that covers part of it is
kept in a list, and the fractions of those sites are worked out at the end.
"""
function rasterize(scene::Scene{N}, grid::YeeGrid{N}) where {N}
    sizes = ntuple(a -> scene.size[a], N)
    margin = maximum(maximum(ax.nodes_si[2:end] .- ax.nodes_si[1:end-1]) for ax in grid.axes[1:N])
    painted = reduce(vcat, (images(s, sizes, periodic_axes(grid)[1:N], margin) for s in scene.shapes); init = Shape[])
    media = media_by_name(scene)
    length(media) ≤ typemax(UInt8) || throw(ArgumentError("a scene can hold at most 255 media"))
    id = Dict(m.name => UInt8(i) for (i, m) in enumerate(media))

    pure = fill(id[scene.background.name], array_size(grid)..., 3)
    partial = Dict{Int,Vector{Tuple{Int,Float64}}}()
    listed = falses(size(pure))
    sites = LinearIndices(pure)
    for c in 1:3
        intervals = ntuple(a -> site_intervals(grid.axes[a], a == c), N)
        for (k, shape) in enumerate(painted)
            ranges = shape_ranges(shape, intervals)
            for J in CartesianIndices(ranges)
                lo = ntuple(a -> intervals[a][1][J[a]], N)
                hi = ntuple(a -> intervals[a][2][J[a]], N)
                f = coverage(shape, lo, hi)
                f ≤ SLIVER && continue
                s = sites[full_index(J)..., c]
                if f ≥ 1 - SLIVER                     # covered: earlier shapes no longer matter
                    pure[s] = id[shape.medium.name]
                    listed[s] && (delete!(partial, s); listed[s] = false)
                else
                    push!(get!(Vector{Tuple{Int,Float64}}, partial, s), (k, f))
                    listed[s] = true
                end
            end
        end
    end

    mixed_site, mixed_first, mixed_id, mixed_fill = Int[], Int[1], UInt8[], Float64[]
    for s in sort!(collect(keys(partial)))
        fills = site_mixture(partial[s], pure[s], painted, id, grid, s, Val(N))
        if length(fills) == 1
            pure[s] = first(fills)[1]
        else
            pure[s] = 0
            push!(mixed_site, s)
            for (m, f) in fills
                push!(mixed_id, m)
                push!(mixed_fill, f)
            end
            push!(mixed_first, length(mixed_id) + 1)
        end
    end
    return Raster(media, pure, mixed_site, mixed_first, mixed_id, mixed_fill)
end

"All media of the scene ordered by name; two different media with one name are an error."
function media_by_name(scene::Scene)
    by_name = Dict{String,Medium}()
    for m in (scene.background, (s.medium for s in scene.shapes)...)
        known = get!(by_name, m.name, m)
        known == m || throw(ArgumentError("two different media are both named \"$(m.name)\""))
    end
    return [by_name[name] for name in sort!(collect(keys(by_name)))]
end

"""
    site_mixture(list, base, shapes, id, grid, s, Val(N)) -> fills

The (medium id, fraction) pairs of a site that the shapes in `list` cover in part, over a
base medium that fills the rest. One shape: its fraction is exact. Several: the box is cut
at the faces of slabs and boxes (exact), or sampled when a curved shape is among them.
"""
function site_mixture(list, base, shapes, id, grid, s, ::Val{N}) where {N}
    fills = Dict{UInt8,Float64}()
    add!(m, f) = (fills[m] = get(fills, m, 0.0) + f)
    if length(list) == 1
        k, f = only(list)
        add!(base, 1 - f)
        add!(id[shapes[k].medium.name], f)
    else
        I = CartesianIndices((array_size(grid)..., 3))[s]
        c = I[4]
        lo = ntuple(a -> site_intervals(grid.axes[a], a == c)[1][I[a]], N)
        hi = ntuple(a -> site_intervals(grid.axes[a], a == c)[2][I[a]], N)
        here = [shapes[k] for (k, _) in list]
        top(p) = (j = findlast(sh -> is_inside(sh, p), here); j === nothing ? base : id[here[j].medium.name])
        volume = prod(hi .- lo)
        if all(is_boxlike, here)
            cuts = ntuple(N) do a
                faces = [x for sh in here for x in (bounds(sh, Val(N))[1][a], bounds(sh, Val(N))[2][a]) if lo[a] < x < hi[a]]
                sort!(unique!([lo[a]; faces; hi[a]]))
            end
            for J in CartesianIndices(ntuple(a -> length(cuts[a]) - 1, N))
                a0 = ntuple(a -> cuts[a][J[a]], N)
                a1 = ntuple(a -> cuts[a][J[a] + 1], N)
                add!(top((a0 .+ a1) ./ 2), prod(a1 .- a0) / volume)
            end
        else
            n = COVERAGE_SAMPLES
            for J in CartesianIndices(ntuple(_ -> n, N))
                add!(top(ntuple(a -> lo[a] + (J[a] - 0.5) / n * (hi[a] - lo[a]), N)), 1 / n^N)
            end
        end
    end
    kept = sort!([(m, f) for (m, f) in fills if f > SLIVER])
    total = sum(last, kept)
    return [(m, f / total) for (m, f) in kept]
end

"""
    YeeMaterial

The instantaneous permittivity on the grid, as the workspace holds it: the ε∞ class of
every E site on the device, and 1/ε∞ of every class (field type, on the device) and ε∞
(Float64, on the host). Classes 1 to the number of media are the pure media; the others
are the distinct averages of mixed sites.
"""
struct YeeMaterial{C,A}
    class::C
    inv_eps::A
    eps_inf::Vector{Float64}
end

function YeeMaterial(r::Raster, backend, ::Type{T}) where {T}
    eps = [m.eps_inf for m in r.media]
    index = Dict{Float64,Int}()
    mixed_class = map(eachindex(r.mixed_site)) do m
        ε = sum(r.mixed_fill[e] * r.media[r.mixed_id[e]].eps_inf for e in r.mixed_first[m]:r.mixed_first[m + 1]-1)
        get!(index, ε) do
            push!(eps, ε)
            length(eps)
        end
    end
    C = length(eps) ≤ typemax(UInt16) ? UInt16 : UInt32
    class = C.(r.pure)
    for (m, s) in enumerate(r.mixed_site)
        class[s] = mixed_class[m]
    end
    return YeeMaterial(to_device(backend, class), to_device(backend, T.(1 ./ eps)), eps)
end
