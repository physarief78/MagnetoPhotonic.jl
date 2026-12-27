@doc raw"""
    DesignRegion(medium; from, to, density, radius = 0, steepness = 0)

The box between the corners `from` and `to` (m), which a `medium` fills in part. At each point it takes the fraction ρ, and the
shapes added before the region keep the rest:

```math
ε(\mathbf r, ω) = ρ(\mathbf r)\, ε_\mathrm{medium}(ω) + [1 - ρ(\mathbf r)]\, ε_\mathrm{below}(\mathbf r, ω) .
```

`density` is an array with one dimension for each axis of the scene and values from 0 to 1. It divides the box into equal cells.
Its values belong to their centres, and ρ is interpolated linearly between them. With one value along an axis the pattern goes on
unchanged along it, like one etched through a layer: `density = zeros(40, 60, 1)`.

[`design_gradient`](@ref) gives the derivatives of a result by all values of `density`, for a method that looks for the best
pattern. Two steps between `density` and ρ keep such a pattern simple:

- `radius` (m): each value becomes the mean x of its neighbours, with weights that fall linearly to zero at this distance. Details
  much smaller than that disappear.
- `steepness` β: the means are pushed towards 0 and 1,
  ``ρ = \tfrac12 + \tanh[β(x - \tfrac12)] / [2 \tanh(β/2)]``. Raise β in the course of a search, for example from 4 to 64, until
  nearly every point holds one medium alone.

A mixture of a metal and a dielectric can absorb more than either of them, so raise β early for a pattern of metal.

The field `fraction` holds ρ at the centres of the cells. Shapes added after the region cover it. The region needs [`YeeFDTD`](@ref),
where each site takes ρ at the centre of its box and the mean of ε over it, with [`AnisotropicSubpixel`](@ref) too.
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
