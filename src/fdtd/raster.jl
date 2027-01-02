"""
    Raster

The scene painted onto the E sites of a Yee grid. Every site averages the media over its
box: along the axis of its component the cell [xᵢ, xᵢ₊₁], along the other axes the dual
cell [xⱼ₋½, xⱼ₊½]. A pure site holds one medium. A mixed site, where an interface crosses
its box, holds several media with their volume fractions: exact for shapes with flat faces,
sampled for curved ones. Media are numbered in the order of their names, so the raster
does not depend on the order in which disjoint shapes were added.

For the anisotropic smoothing a mixed site of two media also holds the normal of the
interface and the fraction of the first medium (by id) on its side ([`interface_plane`](@ref));
the normal is zero where the box holds more media or the interface has no clear direction,
and where a [`DesignRegion`](@ref) mixes them.

Sites are linear indices into the E arrays of size `(Nx, Ny, Nz, 3)`.
"""
struct Raster
    media::Vector{Medium}         # id → medium, ordered by name
    pure::Array{UInt8,4}          # medium id of each site, 0 for a mixed site
    mixed_site::Vector{Int}       # the mixed sites, increasing
    mixed_first::Vector{Int}      # fractions of mixed site m: mixed_first[m]:mixed_first[m+1]-1
    mixed_id::Vector{UInt8}
    mixed_fill::Vector{Float64}
    mixed_normal::Vector{NTuple{3,Float64}}   # interface normal of each mixed site (if asked)
    mixed_plane_fill::Vector{Float64}         # fraction of its first medium (if asked)
    design_site::Vector{Int}      # the sites that a DesignRegion reaches, increasing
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

"The averaging intervals of the sites of each component along the axes of the scene."
site_boxes(grid::YeeGrid{N}) where {N} = [ntuple(a -> site_intervals(grid, a, a == c), N) for c in 1:3]

"The same for a grid. The box of a node at the end of the part of a rank reaches into the next cell, which the rank does not hold."
function site_intervals(grid::YeeGrid, a, at_half::Bool)
    ax, p = grid.axes[a], grid.part
    lo, hi = site_intervals(ax, at_half)
    (at_half || p === nothing || ax === p.axes[a]) && return lo, hi
    whole_ax, x, first, last = p.axes[a], ax.nodes_si, p.offset[a] + 1, p.offset[a] + nsites(ax)
    (whole_ax.periodic || first > 1) && (lo[1] = (node_at(whole_ax, whole_ax.nodes_si, first - 1) + x[1]) / 2)
    (whole_ax.periodic || last ≤ ncells(whole_ax)) && (hi[end] = (x[end] + node_at(whole_ax, whole_ax.nodes_si, last + 1)) / 2)
    return lo, hi
end

"The corners (m) of the box of the site with the array index I = (i, j, k, component)."
site_box(boxes::Vector{<:NTuple{N,Any}}, I) where {N} = ntuple(a -> boxes[I[4]][a][1][I[a]], N), ntuple(a -> boxes[I[4]][a][2][I[a]], N)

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

"The shapes of a scene with their periodic images near the grid, in painting order."
function painted_shapes(scene::Scene{N}, grid::YeeGrid{N}) where {N}
    margin = maximum(maximum(diff(ax.nodes_si)) for ax in whole(grid).axes[1:N])
    grid.part === nothing || (margin *= 3)                      # the ghost cells of a part
    return reduce(vcat, (images(s, scene.size, periodic_axes(whole(grid))[1:N], margin) for s in scene.shapes); init = Shape[])
end

"""
    rasterize(scene, grid; normals = false) -> Raster

Paint the scene onto the E sites, shape by shape in the order they were added. A shape
that fully covers a site's box replaces what was there; one that covers part of it, or lets
it show through, is kept in a list, and the fractions of those sites are worked out at the end,
with the interface normals when `normals` is true.
"""
function rasterize(scene::Scene{N}, grid::YeeGrid{N}; normals::Bool = false) where {N}
    painted = painted_shapes(scene, grid)
    media = media_by_name(scene)
    length(media) ≤ typemax(UInt8) || throw(ArgumentError("a scene can hold at most 255 media"))
    id = Dict(m.name => UInt8(i) for (i, m) in enumerate(media))

    pure = fill(id[scene.background.name], array_size(grid)..., 3)
    partial = Dict{Int,Vector{Tuple{Int,Float64}}}()
    listed = falses(size(pure))
    sites = LinearIndices(pure)
    boxes = site_boxes(grid)
    for c in 1:3
        intervals = boxes[c]
        for (k, shape) in enumerate(painted)
            ranges = shape_ranges(shape, intervals)
            for J in CartesianIndices(ranges)
                lo = ntuple(a -> intervals[a][1][J[a]], N)
                hi = ntuple(a -> intervals[a][2][J[a]], N)
                f = coverage(shape, lo, hi; plane = normals)
                f ≤ SLIVER && continue
                s = sites[full_index(J)..., c]
                if f ≥ 1 - SLIVER && is_opaque(shape) # covered: earlier shapes no longer matter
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
    mixed_normal, mixed_plane_fill = NTuple{3,Float64}[], Float64[]
    design_site = Int[]
    place = CartesianIndices(pure)
    for s in sort!(collect(keys(partial)))
        lo, hi = site_box(boxes, place[s])
        list = partial[s]
        all(((k, _),) -> is_opaque(painted[k]), list) || push!(design_site, s)
        fills = site_mixture(list, pure[s], painted, id, lo, hi)
        if length(fills) == 1
            pure[s] = first(fills)[1]
        else
            if normals
                n, f = interface_plane(list, pure[s], painted, id, fills, lo, hi)
                push!(mixed_normal, n)
                push!(mixed_plane_fill, f)
            end
            pure[s] = 0
            push!(mixed_site, s)
            for (m, f) in fills
                push!(mixed_id, m)
                push!(mixed_fill, f)
            end
            push!(mixed_first, length(mixed_id) + 1)
        end
    end
    return Raster(media, pure, mixed_site, mixed_first, mixed_id, mixed_fill, mixed_normal, mixed_plane_fill, design_site)
end

"""
    shapes_over(shapes, background, lo, hi; plane) -> (base, list)

What [`rasterize`](@ref) finds in the box [lo, hi]: the medium of the last shape that covers it whole, and the later shapes as
(number, covered fraction).
"""
function shapes_over(shapes, background, lo, hi; plane)
    base, list = background, Tuple{Int,Float64}[]
    for (k, shape) in enumerate(shapes)
        f = coverage(shape, lo, hi; plane)
        if f ≥ 1 - SLIVER && is_opaque(shape)
            base = shape.medium
            empty!(list)
        elseif f > SLIVER
            push!(list, (k, f))
        end
    end
    return base, list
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
    site_mixture(list, base, shapes, id, lo, hi) -> fills

The (medium id, fraction) pairs of the site box [lo, hi] that the shapes in `list`, as
(shape, covered fraction) pairs, cover in part, over a base medium that fills the rest.
One shape: its fraction is exact. Several: see [`box_mixture`](@ref).
"""
function site_mixture(list, base, shapes, id, lo, hi)
    length(list) == 1 || return box_mixture([shapes[k] for (k, _) in list], base, id, lo, hi)
    k, covered = only(list)
    f = covered * opacity(shapes[k], lo, hi)
    fills = [(UInt8(base), 1 - f), (id[shapes[k].medium.name], f)]
    return normalized_fills(fills)
end

"""
    box_mixture(here, base, id, lo, hi) -> fills

The (medium id, fraction) pairs of the box [lo, hi] where the shapes `here`, in painting
order, cover parts of a base medium. The box is cut at the flat faces of the shapes (exact),
or sampled when a curved shape or polygons along different axes are among them.
"""
function box_mixture(here, base, id, lo::NTuple{N}, hi::NTuple{N}) where {N}
    fills = Tuple{UInt8,Float64}[]
    function add_part!(p, rest)                            # from the top shape at the point p down
        for s in Iterators.reverse(here)
            is_inside(s, p) || continue
            share = rest * opacity(s, lo, hi)
            push!(fills, (id[s.medium.name], share))
            rest -= share
            rest > 0 || return nothing
        end
        push!(fills, (UInt8(base), rest))
        return nothing
    end
    volume = prod(hi .- lo)
    axis = prism_axis(here, lo, hi)
    if all(s -> is_boxlike(s, lo, hi), here)
        for (a₀, a₁) in box_parts(here, lo, hi)
            add_part!((a₀ .+ a₁) ./ 2, prod(a₁ .- a₀) / volume)
        end
    elseif axis !== nothing
        for (p, part) in prism_parts(here, axis, lo, hi)
            add_part!(p, rounded(part / volume))
        end
    else
        n = COVERAGE_SAMPLES
        for J in CartesianIndices(ntuple(_ -> n, N))
            add_part!(ntuple(a -> lo[a] + (J[a] - 0.5) / n * (hi[a] - lo[a]), N), 1 / n^N)
        end
    end
    return normalized_fills(fills)
end

"Merge (id, fraction) pairs by id, drop slivers, order by id and make the fractions sum to 1."
function normalized_fills(pairs)
    merged = Dict{UInt8,Float64}()
    for (m, f) in pairs
        merged[m] = get(merged, m, 0.0) + f
    end
    kept = sort!([(m, f) for (m, f) in merged if f > SLIVER])
    total = sum(last, kept)
    return [(m, f / total) for (m, f) in kept]
end

fraction_of(m, fills) = sum((f for (id, f) in fills if id == m); init = 0.0)
pad3(v::NTuple{N}) where {N} = ntuple(k -> k ≤ N ? Float64(v[k]) : 0.0, 3)

"""
    interface_plane(list, base, shapes, id, fills, lo, hi) -> (normal, fraction)

For a site box [lo, hi] that holds two media, the unit normal of the interface between
them and the fraction of the first medium (by id). When one shape cuts the box, the normal
comes from its distance function at the centre of the box, and the fraction is the one
painted (exact for flat faces, from the tangent plane for curved ones, see
[`coverage`](@ref)). When several shapes cut the box, the normal follows the change of the
first medium's fraction across the box. The normal is zero when the box holds more than
two media, when a [`DesignRegion`](@ref) mixes them, or when that change vanishes.
"""
function interface_plane(list, base, shapes, id, fills, lo::NTuple{N}, hi::NTuple{N}) where {N}
    none = ((0.0, 0.0, 0.0), 0.0)
    length(fills) == 2 && all(((k, _),) -> is_opaque(shapes[k]), list) || return none
    m₁ = fills[1][1]
    centre = (lo .+ hi) ./ 2
    if length(list) == 1                         # f is exact, or a tangent-plane fraction
        k, f = only(list)
        shape = shapes[k]
        _, n = surface_normal(shape, centre)
        return pad3(n), id[shape.medium.name] == m₁ ? f : 1 - f
    end
    here = [shapes[k] for (k, _) in list]
    g = ntuple(N) do a
        lower = box_mixture(here, base, id, lo, Base.setindex(hi, centre[a], a))
        upper = box_mixture(here, base, id, Base.setindex(lo, centre[a], a), hi)
        fraction_of(m₁, upper) - fraction_of(m₁, lower)
    end
    size = sqrt(sum(abs2, g))
    size > 1e-9 || return none
    return pad3(g ./ size), fills[1][2]
end

"""
    YeeMaterial

The instantaneous permittivity on the grid, as the workspace holds it: the ε∞ class of
every E site on the device, and 1/ε∞ of every class (field type, on the device) and ε∞
(Float64, on the host). Classes 1 to the number of media are the pure media; the others
are the distinct averages of mixed sites. With [`AnisotropicSubpixel`](@ref), `tensor` is
the [`SubpixelTensor`](@ref) of the sites where ε̃∞⁻¹ couples components; otherwise `nothing`.
"""
struct YeeMaterial{C,A,Te}
    class::C
    inv_eps::A
    eps_inf::Vector{Float64}
    tensor::Te
end

"The volume average ⟨ε∞⟩ at every site: [`VolumeAverage`](@ref)."
function YeeMaterial(r::Raster, grid::YeeGrid, backend, ::Type{T}, ::VolumeAverage) where {T}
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
    return YeeMaterial(to_device(backend, class), to_device(backend, T.(1 ./ eps)), eps, nothing)
end

"ε∞ that the curl update uses at the E site `s` (its class, read from the device)."
site_class_eps(m::YeeMaterial, s::Integer) = m.eps_inf[Int(only(Array(view(m.class, s:s))))]
