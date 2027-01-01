"""
    VolumeAverage()

Assigns to each E site the volume average ⟨ε∞⟩ of the media in its box. The average is exact
for E along a flat interface and of first order for E across an interface and at curved
ones. This is the default.

Curved metal surfaces are not represented well by either method of averaging. If a cell at the surface mixes metal and vacuum
across the field, its mean ε approaches zero at a certain wavelength, and the cell absorbs too much light there, particularly if
the loss of the metal is low. On cells of 2 nm, a gold rod of radius 50 nm absorbs 1.4 to 5 times the exact power, depending on
the wavelength between 600 and 800 nm, whereas a rod with ε = −1.4 + 26i, close to GdFeCo, absorbs 1.07 times the exact power.
[`NodalDGTD`](@ref) or [`HybridFDTD_DGTD`](@ref) with a mesh that follows the surface is therefore recommended. On a Yee grid,
`whole_cell_metals = true` constructs the shape from the cells whose centres lie in it. For the gold rod, this leaves an error
of 5 to 9 % at 2 nm, which decreases roughly in proportion to the cell size. In 3D, the staircase surface also shifts the
resonances, and the result for a gold sphere of radius 60 nm deviates by 40 % on cells of 5 nm.
"""
struct VolumeAverage end

"""
    AnisotropicSubpixel()

Anisotropic subpixel smoothing (Farjadpour et al. 2006, Kottke et al. 2008). Where an
interface between two non-dispersive media crosses the box of an E site, ε∞⁻¹ is replaced by
the tensor ⟨ε⁻¹⟩ n nᵀ + ⟨ε⟩⁻¹ (I − n nᵀ), with n the normal of the interface. The component
across the interface thus experiences the harmonic mean, and the components along it the
arithmetic mean. The off-diagonal parts couple each component to the four nearest sites of
the others, in a symmetric form that conserves the exact energy of the Yee scheme. Sites
that contain a dispersive medium retain the volume average, as in Meep.

For a row of rods with ε = 12, E along the rods (TM) converges as dx² and E in their plane (TE) as
dx^1.5, with errors 13 to 120 times smaller than with [`VolumeAverage`](@ref). Along a straight
slanted wall, the errors of the sites do not cancel on average. In that case, E in the plane
converges as dx, with about a tenth of the error of `VolumeAverage`. At a flat face along the grid
the tensor is diagonal, so no components are coupled. This method is recommended for dielectric
waveguides and resonators. `VolumeAverage` remains the default, since a change would alter the
results of existing scripts.
"""
struct AnisotropicSubpixel end

"""
    YeeFDTD(; dx, courant = 0.99, subpixel = VolumeAverage(), whole_cell_metals = false)

Finite differences on a Yee grid. `dx` determines the cells (m): one spacing for every axis,
a tuple with one spacing per axis or, for a graded axis, a vector of node positions from 0
to the scene size in place of its spacing, as in `dx = (2e-9, 2e-9, z_nodes)`. The time step
is

    Δt = courant / (c₀ √(Σₐ 1/Δₐ²)),    Δₐ the smallest cell along axis a,

so that `courant = 1` is the stability limit in vacuum. In 1D, this value also makes the
propagation in vacuum exact. Media with ε∞ < 1 require courant ≤ √(min ε∞). `subpixel`
determines how ε∞ is averaged where interfaces cross cells: [`VolumeAverage`](@ref) or
[`AnisotropicSubpixel`](@ref).

Neither method is suitable for a curved or slanted surface of a metal. With
`whole_cell_metals = true`, a metal shape (a medium with a [`Drude`](@ref) pole) with such a surface
is represented by the cells whose centres lie in it. The same applies to a shape that cuts into a
metal added before it, such as a hole. Slabs, boxes and polygons whose edges all lie along the axes
retain their exact faces.
"""
struct YeeFDTD{D,S}
    dx::D
    courant::Float64
    subpixel::S
    whole_cell_metals::Bool
    function YeeFDTD(dx::D, courant::Real, subpixel::S, whole_cell_metals::Bool = false) where {D,S}
        new{D,S}(dx, checked_courant(courant), subpixel, whole_cell_metals)
    end
end

function checked_courant(courant)
    c = Float64(courant)
    isfinite(c) && c > 0 || throw(ArgumentError("courant must be positive and finite"))
    return c
end
YeeFDTD(; dx, courant = 0.99, subpixel::Union{VolumeAverage,AnisotropicSubpixel} = VolumeAverage(), whole_cell_metals::Bool = false) =
    YeeFDTD(spacing_si(dx), Float64(courant), subpixel, whole_cell_metals)

spacing_si(dx::Tuple) = map(spacing_si, dx)
spacing_si(nodes::AbstractVector) = Float64[to_si(x, Length()) for x in nodes]
spacing_si(dx) = to_si(dx, Length())

"""
    YeeAxis

One axis of a Yee grid with n cells of widths Δᵢ (internal units). E components along the
axis and H components across it sit at the half nodes xᵢ₊½, i = 1, …, n; the others at the
nodes xⱼ. A bounded axis has n + 1 nodes and ends on perfect conductors; a periodic axis
has n nodes, node n + 1 being node 1 again, with the fields multiplied by `wrap` if they are
complex ([`BlochPeriodic`](@ref)). An axis the scene does not have is periodic with a single
cell of width 1.
"""
struct YeeAxis
    widths::Vector{Float64}       # Δᵢ, internal units
    nodes::Vector{Float64}        # xᵢ, i = 1, …, n + 1, internal units
    nodes_si::Vector{Float64}     # the same in m, for painting the scene
    periodic::Bool
    wrap::ComplexF64              # e^{ikL}
end
YeeAxis(widths, nodes, nodes_si, periodic) = YeeAxis(widths, nodes, nodes_si, periodic, 1.0)

"The axis for fields with the Bloch wavevector k along it (internal units)."
with_phase(ax::YeeAxis, k) = YeeAxis(ax.widths, ax.nodes, ax.nodes_si, ax.periodic, cis(k * ax.nodes[end]))

ncells(a::YeeAxis) = length(a.widths)

"Number of array entries along the axis: n + 1 for a bounded axis, n for a periodic one."
nsites(a::YeeAxis) = a.periodic ? ncells(a) : ncells(a) + 1

half_node(a::YeeAxis, i) = (a.nodes[i] + a.nodes[i + 1]) / 2

"""
    dual_width(axis, j)

Width of the dual cell around node j, from half node j − 1 to half node j. At the walls of
a bounded axis it is the half cell inside the domain.
"""
function dual_width(a::YeeAxis, j)
    n = ncells(a)
    left = j > 1 ? a.widths[j - 1] : (a.periodic ? a.widths[n] : 0.0)
    right = j ≤ n ? a.widths[j] : 0.0
    return (left + right) / 2
end

"""
    GridPart

Where a [`YeeGrid`](@ref) of one rank lies in the whole grid: the `axes` of the whole grid; the `offset` of its indices, those of the whole
grid minus its own; the cells and nodes that the rank owns, in its own indices; the number of ghost cells `above` them; the `ranks`, the number
of parts along each axis (`dims`) and the `place` of this one among them; the `settings` and the `model` of the run. See parallel/grid_part.jl.
"""
struct GridPart
    axes::NTuple{3,YeeAxis}
    offset::NTuple{3,Int}
    cells::NTuple{3,UnitRange{Int}}
    nodes::NTuple{3,UnitRange{Int}}
    above::Int
    ranks::Union{Nothing,Ranks}
    dims::NTuple{3,Int}
    place::NTuple{3,Int}
    settings::Any
    model::Any
end

"""
    YeeGrid{N}

A Yee grid for an N-dimensional scene: three axes, the ones beyond N being absent, and
the time step, all in internal units. `part` is `nothing`, or says which part of a larger grid
this is when several ranks share a run. Every field array has the size [`array_size`](@ref)
`(Nx, Ny, Nz)` with one entry per site, plus unused padding at the far end of bounded
axes for the components that sit at half nodes.
"""
struct YeeGrid{N}
    axes::NTuple{3,YeeAxis}
    dt::Float64
    part::Union{Nothing,GridPart}
end
YeeGrid{N}(axes, dt) where {N} = YeeGrid{N}(axes, dt, nothing)

dimension(::YeeGrid{N}) where {N} = N
array_size(g::YeeGrid) = map(nsites, g.axes)
ncells(g::YeeGrid) = map(ncells, g.axes)
periodic_axes(g::YeeGrid) = map(a -> a.periodic, g.axes)

function yee_grid(scene::Scene{N}, settings::YeeFDTD, units::OpticalUnits, periodic::NTuple{N,Bool}, bloch = (0.0, 0.0, 0.0)) where {N}
    spec = settings.dx
    specs = spec isa Tuple ? spec : ntuple(_ -> spec, N)
    length(specs) == N || throw(ArgumentError("dx has $(length(specs)) entries for a $(N)D scene"))
    axes = ntuple(a -> a ≤ N ? yee_axis(specs[a], scene.size[a], periodic[a], units, AXIS_NAMES[a]) :
                                absent_axis(units), 3)
    Δ = [minimum(axes[a].widths) for a in 1:N]
    Δ_ref = minimum(Δ)
    dt = settings.courant * Δ_ref / sqrt(sum(abs2(Δ_ref / d) for d in Δ))     # = courant Δ in 1D
    return YeeGrid{N}(map(with_phase, axes, bloch), dt)
end

function yee_axis(dx::Float64, L::Float64, periodic::Bool, units, name)
    n = round(Int, L / dx)
    n ≥ 1 && abs(n * dx - L) ≤ 1e-9 * L || throw(ArgumentError(
        "the scene size $L m along $name must be a whole number of cells of $dx m"))
    Δ = internal(units, L / n, Length())
    nodes_si = [(i - 1) * (L / n) for i in 1:n+1]
    nodes_si[end] = L
    return YeeAxis(fill(Δ, n), [(i - 1) * Δ for i in 1:n+1], nodes_si, periodic)
end

function yee_axis(nodes::Vector{Float64}, L::Float64, periodic::Bool, units, name)
    length(nodes) ≥ 2 && issorted(nodes; lt = ≤) || throw(ArgumentError(
        "the nodes along $name must increase strictly"))
    abs(nodes[1]) ≤ 1e-9 * L && abs(nodes[end] - L) ≤ 1e-9 * L || throw(ArgumentError(
        "the nodes along $name must run from 0 to the scene size $L m"))
    x = copy(nodes)
    x[1], x[end] = 0.0, L
    return YeeAxis([internal(units, d, Length()) for d in diff(x)], [internal(units, v, Length()) for v in x], x, periodic)
end

absent_axis(units) = YeeAxis([1.0], [0.0, 1.0], [0.0, unit_scale(units, Length())], true)

# ---------------------------------------------------------------------------------------
# Sites. Component c of E sits at the half node along axis c and at nodes along the other
# axes; component c of H at the node along axis c and at half nodes along the others.

"""
    is_active_E(c, I, ncells, periodic)

Whether the curl updates component `c` of E at the array index `I = (i, j, k)`: a half
node along axis c (index ≤ n), and along the other axes a node that is not on a wall.
"""
@inline function is_active_E(c, I, n, periodic)
    @inbounds for a in 1:3
        if a == c
            I[a] ≤ n[a] || return false
        else
            (periodic[a] || 1 < I[a] ≤ n[a]) || return false
        end
    end
    return true
end

"""
    is_active_H(c, I, ncells)

Whether component `c` of H at `I` is a real site and not padding: a half node (index ≤ n)
along both axes other than c.
"""
@inline function is_active_H(c, I, n)
    @inbounds for a in 1:3
        a == c || I[a] ≤ n[a] || return false
    end
    return true
end

"Position (internal units) of component `c` of E (`field = :E`) or H at the index `I`."
function site_position(g::YeeGrid, field::Symbol, c, I)
    return ntuple(3) do a
        ax = g.axes[a]
        at_half = (field === :E) == (a == c)
        at_half ? half_node(ax, I[a]) : ax.nodes[I[a]]
    end
end

"""
    site_volume(grid, field, c, I)

The volume (internal units) represented by a site in sums over the grid: the cell width
along the directions in which the site lies at a half node, and the dual width along those
in which it lies at a node. Absent axes count as 1.
"""
function site_volume(g::YeeGrid, field::Symbol, c, I)
    v = 1.0
    for a in 1:3
        ax = g.axes[a]
        at_half = (field === :E) == (a == c)
        v *= at_half ? (I[a] ≤ ncells(ax) ? ax.widths[I[a]] : 0.0) : dual_width(ax, I[a])
    end
    return v
end

"Whether the array entry of component c at I is unused: beyond the last half node of a bounded axis."
is_padding(g::YeeGrid, field::Symbol, c, I) = any(a -> (field === :E) == (a == c) && I[a] > ncells(g.axes[a]), 1:3)

"The array index with `g` along `axis` and (u, v) along the other two axes, in order."
@inline place(axis, g, u, v) = axis == 1 ? (g, u, v) : axis == 2 ? (u, g, v) : (u, v, g)

"The array index of the node nearest to the coordinate `x` (m) on an axis."
nearest_node(ax::YeeAxis, x) = argmin(abs.(view(ax.nodes_si, 1:nsites(ax)) .- x))

"The array index of the half node nearest to the coordinate `x` (m) on an axis."
nearest_half_node(ax::YeeAxis, x) = argmin([abs((ax.nodes_si[i] + ax.nodes_si[i + 1]) / 2 - x) for i in 1:ncells(ax)])
