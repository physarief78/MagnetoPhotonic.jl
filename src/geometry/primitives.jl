# Shapes fill regions of a scene with a medium. Coordinates are in m. Each shape answers
# three questions for the rasterizer: its bounding box, whether it contains a point, and
# what fraction of an axis-aligned box it covers.

"""
    Shape

A region of a [`Scene`](@ref) filled with one medium: [`Slab`](@ref), [`Box`](@ref),
[`Sphere`](@ref), [`Cylinder`](@ref) or [`Polygon`](@ref), of which [`Strip`](@ref) makes guides. A
[`DesignRegion`](@ref) fills a box in part.
"""
abstract type Shape end

const AXIS_NAMES = (:x, :y, :z)

"The index 1, 2 or 3 of the axis `:x`, `:y` or `:z`."
function axis_index(a::Symbol)
    i = findfirst(==(a), AXIS_NAMES)
    i === nothing && throw(ArgumentError("an axis is :x, :y or :z; got :$a"))
    return i
end

"""
    Slab(medium; from, to, axis = :x)

The layer `from ≤ x ≤ to` (m) along `axis`, unbounded along the other axes.
"""
struct Slab <: Shape
    medium::Medium
    axis::Int
    from::Float64
    to::Float64
    function Slab(medium::Medium, axis::Int, from::Float64, to::Float64)
        from < to || throw(ArgumentError("a Slab needs from < to; got from = $from m, to = $to m"))
        return new(medium, axis, from, to)
    end
end
Slab(medium::Medium; from, to, axis::Symbol = :x) =
    Slab(medium, axis_index(axis), to_si(from, Length()), to_si(to, Length()))

"""
    Box(medium; from, to)

The box between the corners `from` and `to` (m), with one coordinate per dimension of the
scene: `Box(gold; from = (0, 0, 1e-6), to = (2e-6, 2e-6, 1.1e-6))`.
"""
struct Box{N} <: Shape
    medium::Medium
    lo::NTuple{N,Float64}
    hi::NTuple{N,Float64}
end
function Box(medium::Medium; from, to)
    length(from) == length(to) || throw(ArgumentError("a Box needs as many coordinates in `from` as in `to`"))
    lo = Tuple(to_si(v, Length()) for v in from)
    hi = Tuple(to_si(v, Length()) for v in to)
    all(lo .< hi) || throw(ArgumentError("a Box needs from < to along every axis; got $from and $to"))
    return Box{length(lo)}(medium, lo, hi)
end

"""
    Sphere(medium; center, radius)

The ball |r − center| ≤ `radius` (m): a sphere in 3D, a disk in 2D.
"""
struct Sphere{N} <: Shape
    medium::Medium
    center::NTuple{N,Float64}
    radius::Float64
end
function Sphere(medium::Medium; center, radius)
    r = to_si(radius, Length())
    r > 0 || throw(ArgumentError("a Sphere needs a positive radius"))
    c = Tuple(to_si(v, Length()) for v in center)
    return Sphere{length(c)}(medium, c, r)
end

"""
    Cylinder(medium; center, radius, axis = :z, height = Inf)

A circular cylinder in 3D along `axis`, centered at `center` (m), of the given `height` (m).
"""
struct Cylinder <: Shape
    medium::Medium
    center::NTuple{3,Float64}
    radius::Float64
    axis::Int
    height::Float64
end
function Cylinder(medium::Medium; center, radius, axis::Symbol = :z, height = Inf)
    length(center) == 3 || throw(ArgumentError("a Cylinder is 3D: give center = (x, y, z)"))
    r, h = to_si(radius, Length()), height == Inf ? Inf : to_si(height, Length())
    r > 0 && h > 0 || throw(ArgumentError("a Cylinder needs a positive radius and height"))
    return Cylinder(medium, Tuple(to_si(v, Length()) for v in center), r, axis_index(axis), h)
end

"The number of dimensions a shape needs, or 0 if it fits any scene."
shape_dimension(::Slab) = 0
shape_dimension(::Box{N}) where {N} = N
shape_dimension(::Sphere{N}) where {N} = N
shape_dimension(::Cylinder) = 3

# ---------------------------------------------------------------------------------------
# Geometry in N dimensions. A box is a pair of NTuples (lo, hi).

"Length of the overlap of the intervals [a₀, a₁] and [b₀, b₁]."
overlap(a₀, a₁, b₀, b₁) = max(0.0, min(a₁, b₁) - max(a₀, b₀))

"Bounding box of a shape in an N-dimensional scene (±Inf where it is unbounded)."
function bounds(s::Slab, ::Val{N}) where {N}
    lo = ntuple(a -> a == s.axis ? s.from : -Inf, N)
    hi = ntuple(a -> a == s.axis ? s.to : Inf, N)
    return lo, hi
end
bounds(b::Box{N}, ::Val{N}) where {N} = b.lo, b.hi
bounds(s::Sphere{N}, ::Val{N}) where {N} = s.center .- s.radius, s.center .+ s.radius
function bounds(c::Cylinder, ::Val{3})
    half = ntuple(a -> a == c.axis ? c.height / 2 : c.radius, 3)
    return c.center .- half, c.center .+ half
end

"Whether the point `p` (an NTuple, m) lies in the shape."
is_inside(s::Slab, p) = s.from ≤ p[s.axis] ≤ s.to
is_inside(b::Box, p) = all(b.lo .≤ p .≤ b.hi)
is_inside(s::Sphere, p) = sum(abs2, p .- s.center) ≤ s.radius^2
function is_inside(c::Cylinder, p)
    d = p .- c.center
    return abs(d[c.axis]) ≤ c.height / 2 && sum(abs2(d[a]) for a in 1:3 if a != c.axis) ≤ c.radius^2
end

"""
    is_boxlike(shape)
    is_boxlike(shape, lo, hi)

Whether all faces of the shape follow the axes, or those in the box [lo, hi] do.
"""
is_boxlike(::Shape) = false
is_boxlike(::Union{Slab,Box}) = true
is_boxlike(s::Shape, lo, hi) = is_boxlike(s)

"The places along axis a, inside the box [lo, hi], where a face of a boxlike shape cuts it."
function faces_between(s::Shape, a, lo::NTuple{N}, hi::NTuple{N}) where {N}
    from, to = bounds(s, Val(N))
    return [x for x in (from[a], to[a]) if lo[a] < x < hi[a]]
end

"""
    coverage(shape, lo, hi; plane = false) -> fraction

The fraction of the box [lo, hi] inside the shape: exact for shapes with flat faces, and for
spheres and cylinders exact when the box is fully inside or outside, otherwise sampled on
a grid of `COVERAGE_SAMPLES` points per axis, or with `plane = true` cut off by the tangent
plane at the surface point nearest to the centre of the box ([`plane_fraction`](@ref)),
which is second-order accurate in the size of the box.
"""
coverage(s::Slab, lo, hi; plane = false) = overlap(s.from, s.to, lo[s.axis], hi[s.axis]) / (hi[s.axis] - lo[s.axis])
coverage(b::Box, lo, hi; plane = false) = prod(overlap(b.lo[a], b.hi[a], lo[a], hi[a]) / (hi[a] - lo[a]) for a in eachindex(lo))

function coverage(s::Sphere, lo, hi; plane = false)
    c, R² = s.center, s.radius^2
    nearest = sum(abs2(max(lo[a] - c[a], 0.0, c[a] - hi[a])) for a in eachindex(c))
    nearest ≥ R² && return 0.0
    farthest = sum(max(abs2(lo[a] - c[a]), abs2(hi[a] - c[a])) for a in eachindex(c))
    farthest ≤ R² && return 1.0
    length(c) == 1 && return overlap(c[1] - s.radius, c[1] + s.radius, lo[1], hi[1]) / (hi[1] - lo[1])
    plane || return sampled_fraction(p -> is_inside(s, p), lo, hi)
    d, n = surface_normal(s, (lo .+ hi) ./ 2)
    return plane_fraction(n, -d, (hi .- lo) ./ 2)
end

function coverage(c::Cylinder, lo, hi; plane = false)
    a = c.axis
    along = overlap(c.center[a] - c.height / 2, c.center[a] + c.height / 2, lo[a], hi[a]) / (hi[a] - lo[a])
    along == 0 && return 0.0
    disk = Sphere{2}(c.medium, Tuple(c.center[b] for b in 1:3 if b != a), c.radius)
    lo2, hi2 = Tuple(lo[b] for b in 1:3 if b != a), Tuple(hi[b] for b in 1:3 if b != a)
    return along * coverage(disk, lo2, hi2; plane)
end

"Points per axis when a fraction is sampled."
const COVERAGE_SAMPLES = 8

"The fraction of the box [lo, hi] where `inside(p)` holds, at the midpoints of a grid."
function sampled_fraction(inside, lo::NTuple{N}, hi::NTuple{N}; samples = COVERAGE_SAMPLES) where {N}
    count = 0
    for I in CartesianIndices(ntuple(_ -> samples, N))
        p = ntuple(a -> lo[a] + (I[a] - 0.5) / samples * (hi[a] - lo[a]), N)
        count += inside(p)
    end
    return count / samples^N
end

# ---------------------------------------------------------------------------------------
# Distance to the surface and the fraction cut off by a plane, for the anisotropic subpixel
# smoothing (`AnisotropicSubpixel`).

"""
    surface_normal(shape, p) -> (d, n)

The signed distance `d` (m) from the point `p` (an N-tuple) to the surface of the shape,
negative inside, and the outward unit normal `n` (an N-tuple) at the nearest point of the
surface.
"""
function surface_normal(s::Slab, p::NTuple{N}) where {N}
    a = s.axis
    mid, half = (s.from + s.to) / 2, (s.to - s.from) / 2
    side = p[a] ≥ mid ? 1.0 : -1.0
    return abs(p[a] - mid) - half, ntuple(b -> b == a ? side : 0.0, N)
end

function surface_normal(b::Box{N}, p::NTuple{N}) where {N}
    c, h = (b.lo .+ b.hi) ./ 2, (b.hi .- b.lo) ./ 2
    side = map(x -> x ≥ 0 ? 1.0 : -1.0, p .- c)
    q = abs.(p .- c) .- h
    if any(>(0), q)                                # outside: towards the nearest point
        v = max.(q, 0.0)
        d = sqrt(sum(abs2, v))
        return d, side .* v ./ d
    end
    a = argmax(q)                                  # inside: the nearest face
    return q[a], ntuple(k -> k == a ? side[k] : 0.0, N)
end

function surface_normal(s::Sphere{N}, p::NTuple{N}) where {N}
    r = p .- s.center
    ρ = sqrt(sum(abs2, r))
    ρ == 0 && return -s.radius, ntuple(k -> k == 1 ? 1.0 : 0.0, N)
    return ρ - s.radius, r ./ ρ
end

function surface_normal(c::Cylinder, p::NTuple{3})
    a = c.axis
    r = ntuple(k -> k == a ? 0.0 : p[k] - c.center[k], 3)
    ρ = sqrt(sum(abs2, r))
    radial = ρ > 0 ? r ./ ρ : ntuple(k -> k == mod1(a + 1, 3) ? 1.0 : 0.0, 3)
    along = ntuple(k -> k == a ? (p[a] ≥ c.center[a] ? 1.0 : -1.0) : 0.0, 3)
    return rim_normal(ρ - c.radius, radial, abs(p[a] - c.center[a]) - c.height / 2, along)
end

"Distance and normal from those to the side of a prism and to its nearer end, each negative inside."
function rim_normal(qr, radial, qz, along)
    if qr > 0 || qz > 0
        vr, vz = max(qr, 0.0), max(qz, 0.0)
        d = hypot(vr, vz)
        return d, (vr .* radial .+ vz .* along) ./ d
    end
    return qr ≥ qz ? (qr, radial) : (qz, along)
end

"""
    plane_fraction(n, s, h) -> fraction

The fraction of the box with half widths `h`, centred at the origin, on the side n·x ≤ s of
a plane. With wₐ = |nₐ hₐ| it is the distribution function of Σ wₐ Uₐ for Uₐ uniform on
[−1, 1]: the sum over the 2ᴹ sign choices σ of (Π σₐ) max(s + Σ σₐ wₐ, 0)ᴹ / (M! 2ᴹ Π wₐ).
Components with wₐ below 10⁻⁵ of the largest barely tilt the plane and are left out.
"""
function plane_fraction(n::NTuple{N}, s, h::NTuple{N}) where {N}
    w = map((nₐ, hₐ) -> abs(nₐ * hₐ), n, h)
    big = maximum(w)
    big == 0 && return s ≥ 0 ? 1.0 : 0.0
    used = [x for x in w if x > 1e-5 * big]
    M = length(used)
    total = 0.0
    for bits in 0:(2^M - 1)
        sign, shift = 1.0, Float64(s)
        for (k, wₖ) in enumerate(used)
            σ = isodd(bits >> (k - 1)) ? -1.0 : 1.0
            sign *= σ
            shift += σ * wₖ
        end
        total += sign * max(shift, 0.0)^M
    end
    return clamp(total / (factorial(M) * 2^M * prod(used)), 0.0, 1.0)
end

# ---------------------------------------------------------------------------------------
# Periodic images: on a periodic axis, a shape near one end also appears near the other.

shifted(s::Slab, a, d) = a == s.axis ? Slab(s.medium, a, s.from + d, s.to + d) : s
shifted(b::Box{N}, a, d) where {N} = Box{N}(b.medium, Base.setindex(b.lo, b.lo[a] + d, a), Base.setindex(b.hi, b.hi[a] + d, a))
shifted(s::Sphere{N}, a, d) where {N} = Sphere{N}(s.medium, Base.setindex(s.center, s.center[a] + d, a), s.radius)
shifted(c::Cylinder, a, d) = Cylinder(c.medium, Base.setindex(c.center, c.center[a] + d, a), c.radius, c.axis, c.height)

"""
    images(shape, size, periodic, margin) -> Vector{Shape}

The shape and its copies shifted by ± the scene size along each periodic axis on which
it is bounded, keeping only copies that reach within `margin` (m) of the scene.
"""
function images(shape::Shape, size::NTuple{N}, periodic::NTuple{N,Bool}, margin) where {N}
    found = Shape[shape]
    for a in 1:N
        periodic[a] || continue
        lo, hi = bounds(shape, Val(N))
        isfinite(lo[a]) && isfinite(hi[a]) || continue
        for s in copy(found), d in (-size[a], size[a])
            image = shifted(s, a, d)
            ilo, ihi = bounds(image, Val(N))
            ilo[a] < size[a] + margin && ihi[a] > -margin && push!(found, image)
        end
    end
    return found
end
