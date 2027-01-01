# Curved metals from whole cells of a Yee grid, `YeeFDTD(whole_cell_metals = true)`.
#
# A cell that the surface of a metal cuts would hold a mean of ε that is near zero at some wavelength
# (see `VolumeAverage`). Here every cell is metal or not: the shape gets the cells whose centres lie in
# it. It takes the place of the curved one in the scene, so that all parts of the simulation see it.

"""
    WholeCells

A shape made of cells of a grid: those that are `filled`, between the planes `nodes[a]` (m) along each axis a.
"""
struct WholeCells{N} <: Shape
    medium::Medium
    nodes::NTuple{N,Vector{Float64}}
    filled::Array{Bool,N}
end

shape_dimension(::WholeCells{N}) where {N} = N
is_boxlike(::WholeCells) = true
bounds(s::WholeCells{N}, ::Val{N}) where {N} = map(first, s.nodes), map(last, s.nodes)
faces_between(s::WholeCells, a, lo::NTuple{N}, hi::NTuple{N}) where {N} = s.nodes[a][searchsortedlast(s.nodes[a], lo[a])+1:searchsortedfirst(s.nodes[a], hi[a])-1]
shifted(s::WholeCells{N}, a, d) where {N} = WholeCells{N}(s.medium, Base.setindex(s.nodes, s.nodes[a] .+ d, a), s.filled)

function is_inside(s::WholeCells{N}, p) where {N}
    cell = ntuple(a -> searchsortedlast(s.nodes[a], p[a]), N)
    return checkbounds(Bool, s.filled, cell...) && s.filled[cell...]
end

function coverage(s::WholeCells{N}, lo, hi; plane = false) where {N}
    cells = ntuple(a -> max(1, searchsortedlast(s.nodes[a], lo[a])):min(size(s.filled, a), searchsortedfirst(s.nodes[a], hi[a]) - 1), N)
    share(a, i) = overlap(s.nodes[a][i], s.nodes[a][i+1], lo[a], hi[a]) / (hi[a] - lo[a])
    return sum(prod(ntuple(a -> share(a, I[a]), N)) for I in CartesianIndices(cells) if s.filled[I]; init = 0.0)
end

# Its faces follow the axes of the grid: no site there needs a normal.
surface_normal(::WholeCells, ::NTuple{N}) where {N} = 0.0, ntuple(_ -> 0.0, N)

is_metal(m::Medium) = any(p -> p isa Drude, m.poles)

"The planes (m) between the cells along one axis that the interval [lo, hi] touches. A periodic axis goes on beyond its ends."
function planes_around(ax::YeeAxis, lo, hi)
    x, n = ax.nodes_si, ncells(ax)
    plane(i) = x[mod1(i, n)] + fld(i - 1, n) * x[end]
    # A shape without end needs no images.
    cells = ax.periodic && isfinite(lo) && isfinite(hi) ? (1-n:2n) : (1:n)
    inside = filter(i -> overlap(plane(i), i == n ? x[end] : plane(i + 1), lo, hi) > 0, cells)
    isempty(inside) && return Float64[]
    return [i == n + 1 ? x[end] : plane(i) for i in first(inside):last(inside)+1]
end

"The cells of a grid whose centres lie in a shape."
function WholeCells(shape::Shape, grid::YeeGrid{N}) where {N}
    lo, hi = bounds(shape, Val(N))
    nodes = ntuple(a -> planes_around(grid.axes[a], lo[a], hi[a]), N)
    centre(I) = ntuple(a -> (nodes[a][I[a]] + nodes[a][I[a]+1]) / 2, N)
    return WholeCells{N}(shape.medium, nodes, [is_inside(shape, centre(I)) for I in CartesianIndices(map(x -> max(length(x) - 1, 0), nodes))])
end

"The centres (m) of the cells of a shape, moved into the scene along the periodic axes."
function cell_centres(s::WholeCells{N}, grid::YeeGrid{N}) where {N}
    place(a, x) = grid.axes[a].periodic ? mod(x, grid.axes[a].nodes_si[end]) : x
    return (ntuple(a -> place(a, (s.nodes[a][I[a]] + s.nodes[a][I[a]+1]) / 2), N) for I in CartesianIndices(s.filled) if s.filled[I])
end

"""
    curved_metals(scene, grid) -> Vector

For each shape of the scene, its [`WholeCells`](@ref) and the name of the metal if a curved or slanted surface of it borders
one: the shape is of a metal itself, or cuts into a metal added before it. `nothing` for the other shapes.
"""
function curved_metals(scene::Scene{N}, grid::YeeGrid{N}) where {N}
    before = Shape[]                                           # the metals so far, with their periodic images
    return map(scene.shapes) do shape
        found = nothing
        if !is_boxlike(shape)
            cells = WholeCells(shape, grid)
            if is_metal(shape.medium)
                found = (cells, shape.medium.name)
            elseif is_metal(scene.background)
                found = (cells, scene.background.name)
            elseif !isempty(before)
                for p in cell_centres(cells, grid)
                    k = findfirst(metal -> is_inside(metal, p), before)
                    k === nothing || (found = (cells, before[k].medium.name); break)
                end
            end
        end
        is_metal(shape.medium) && append!(before, images(shape, scene.size, periodic_axes(grid)[1:N], 0.0))
        found
    end
end

"The scene with whole cells in place of the shapes that `curved_metals` finds."
function whole_cell_scene(scene::Scene{N}, grid::YeeGrid{N}) where {N}
    shapes = map(scene.shapes, curved_metals(scene, grid)) do shape, found
        found === nothing && return shape
        cells, metal = found
        isempty(cells.filled) || any(cells.filled) || throw(ArgumentError(
            "whole_cell_metals: no cell has its centre in the $(nameof(typeof(shape))) of $(shape.medium.name); use smaller cells"))
        return cells
    end
    return Scene{N}(scene.size, scene.background, Shape[s for s in shapes if !(s isa WholeCells && isempty(s.filled))])
end

"Warn when a curved or slanted surface of a metal crosses the cells: see [`VolumeAverage`](@ref)."
function warn_curved_metal(scene, grid)
    metals = unique(last(found) for found in curved_metals(scene, grid) if found !== nothing)
    isempty(metals) || @warn "A curved or slanted surface of $(join(metals, ", ")) crosses Yee cells, which then mix metal with its " *
                             "surroundings and absorb too much, up to several times for a metal with low loss. Use NodalDGTD or " *
                             "HybridFDTD_DGTD, or YeeFDTD(whole_cell_metals = true) with small cells; see VolumeAverage."
    return nothing
end
