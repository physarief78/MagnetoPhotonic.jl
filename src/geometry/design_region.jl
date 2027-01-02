@doc raw"""
    DesignRegion(medium; from, to, density, radius = 0, steepness = 0)

A box between the corners `from` and `to` (m) that is partially filled by a `medium`. At each point the medium occupies the
fraction ρ, and the shapes added before the region occupy the remainder:

```math
ε(\mathbf r, ω) = ρ(\mathbf r)\, ε_\mathrm{medium}(ω) + [1 - ρ(\mathbf r)]\, ε_\mathrm{below}(\mathbf r, ω) .
```

`density` is an array with one dimension for each axis of the scene and values from 0 to 1. It divides the box into equal cells.
The values refer to the centres of these cells, and ρ is interpolated linearly between them. If there is only one value along an
axis, the pattern is uniform along it, as if etched through a layer: `density = zeros(40, 60, 1)`.

[`design_gradient`](@ref) returns the derivatives of a result with respect to all values of `density`, which a search for
the best pattern requires. Two operations between `density` and ρ keep such a pattern simple:

- `radius` (m): each value is replaced by the mean x of its neighbours, with weights that decrease linearly to zero at this
  distance. Details much smaller than the radius disappear.
- `steepness` β: the means are driven towards 0 and 1, ``ρ = \tfrac12 + \tanh[β(x - \tfrac12)] / [2 \tanh(β/2)]``. β should be
  increased in the course of a search, for example from 4 to 64, until almost every point contains a single medium.

A mixture of a metal and a dielectric can absorb more than either of them. For a metal pattern, β should therefore
be increased early.

The field `fraction` contains ρ at the centres of the cells. Shapes added after the region cover it. The region requires
[`YeeFDTD`](@ref), where each site uses ρ at the centre of its box and the corresponding mean of ε, with
[`AnisotropicSubpixel`](@ref) as well.
"""
struct DesignRegion{N} <: Shape
    medium::Medium
    box::Box{N}
    density::Array{Float64,N}
    fraction::Array{Float64,N}
    radius::Float64
    steepness::Float64
end

function DesignRegion(medium::Medium; from, to, density::AbstractArray, radius = 0.0, steepness = 0.0)
    box = Box(medium; from, to)
    N, R, β = length(box.lo), to_si(radius, Length()), Float64(steepness)
    ndims(density) == N && !isempty(density) || throw(ArgumentError(
        "the density of a DesignRegion between corners with $N coordinates needs $N dimensions; got an array of size $(size(density))"))
    all(x -> 0 ≤ x ≤ 1, density) || throw(ArgumentError("the density of a DesignRegion must lie between 0 and 1"))
    0 ≤ R < Inf && 0 ≤ β < Inf || throw(ArgumentError("the radius and the steepness of a DesignRegion must be finite and not negative"))
    values = Array{Float64,N}(density)
    return DesignRegion{N}(medium, box, values, steepened.(smoothed(values, box, R), β), R, β)
end

Base.show(io::IO, d::DesignRegion) = print(io, "DesignRegion of $(join(size(d.density), " × ")) densities of $(d.medium.name)")

shape_dimension(::DesignRegion{N}) where {N} = N
is_boxlike(::DesignRegion) = true
bounds(d::DesignRegion{N}, v::Val{N}) where {N} = bounds(d.box, v)
is_inside(d::DesignRegion, p) = is_inside(d.box, p)
coverage(d::DesignRegion, lo, hi; plane = false) = coverage(d.box, lo, hi)
shifted(d::DesignRegion{N}, a, by) where {N} = DesignRegion{N}(d.medium, shifted(d.box, a, by), d.density, d.fraction, d.radius, d.steepness)

"Whether nothing below a shape shows through it."
is_opaque(::Shape) = true
is_opaque(::DesignRegion) = false

"The elements of a mesh hold one medium each."
refuse_design_region(scene) = all(is_opaque, scene.shapes) || throw(ArgumentError(
    "a DesignRegion mixes two media, but each element of a NodalDGTD mesh holds one: use YeeFDTD"))

"The fraction that the medium of a shape takes of what the shape covers in the box [lo, hi]."
opacity(::Shape, lo, hi) = 1.0
opacity(d::DesignRegion, lo, hi) = sum(share * d.fraction[cell] for (cell, share) in cells_around(d, (lo .+ hi) ./ 2))

"The cells of a region whose values ρ(p) is interpolated from, as (index, share) pairs. Beyond the outer centres ρ stays the same."
function cells_around(d::DesignRegion{N}, p) where {N}
    (; lo, hi) = d.box
    pairs = ntuple(N) do a
        n = size(d.density, a)
        x = clamp((p[a] - lo[a]) / (hi[a] - lo[a]) * n + 0.5, 1, n)             # the centres are at 1, …, n
        i = clamp(floor(Int, x), 1, max(n - 1, 1))
        ((i, 1 - (x - i)), (min(i + 1, n), x - i))
    end
    return ((CartesianIndex(map(first, c)), prod(map(last, c))) for c in Iterators.product(pairs...))
end

"""
    each_neighbour(f, count, box, radius)

Calls `f(I, J, weight)` for each cell I of a box divided into `count` cells and all cells J within the `radius` of it. The weights fall
linearly with the distance and add up to 1 for each I.
"""
function each_neighbour(f, count::NTuple{N,Int}, box::Box{N}, radius) where {N}
    width, cells = (box.hi .- box.lo) ./ count, CartesianIndices(count)
    reach = min.(floor.(Int, radius ./ width), count)
    cone = [(o, 1 - sqrt(sum(abs2, Tuple(o) .* width)) / radius) for o in vec(CartesianIndices(map(r -> -r:r, reach)))]
    filter!(o -> o[2] > 0, cone)
    for I in cells
        total = sum(w for (o, w) in cone if I + o in cells)
        for (o, w) in cone
            I + o in cells && f(I, I + o, w / total)
        end
    end
    return nothing
end

"The means of the values x around each cell of a box."
function smoothed(x, box::Box, radius)
    iszero(radius) && return copy(x)
    y = zero(x)
    each_neighbour((I, J, w) -> y[I] += w * x[J], size(x), box, radius)
    return y
end

"A value between 0 and 1, pushed towards these ends by the steepness β."
steepened(x, β) = iszero(β) ? x : 1 / 2 + tanh(β * (x - 1 / 2)) / (2 * tanh(β / 2))
steepened_slope(x, β) = iszero(β) ? one(x) : β * (1 - tanh(β * (x - 1 / 2))^2) / (2 * tanh(β / 2))

"The derivatives by the `density` of a region, from those by its `fraction`."
function density_slopes(d::DesignRegion, slopes)
    g = slopes .* steepened_slope.(smoothed(d.density, d.box, d.radius), d.steepness)
    iszero(d.radius) && return g
    out = zero(g)
    each_neighbour((I, J, w) -> out[J] += w * g[I], size(g), d.box, d.radius)
    return out
end
