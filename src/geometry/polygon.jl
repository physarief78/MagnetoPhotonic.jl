# Polygons, and the prisms above them in 3D: the bends, tapers and branches of a guide.
#
# Their faces are flat, so the part of a box that they cover is exact. The first coordinates u of the
# corners cut a polygon into strips in which no edge begins or ends. There the edges lie one above the
# other, and the polygon is what lies between the first and the second, the third and the fourth, ….

"""
    Polygon(medium; points, axis = :z, from = -Inf, to = Inf)

The area enclosed by the closed line through `points` (m), given in either sense of rotation. In a 3D
scene it is the cross-section of a prism along `axis`, between `from` and `to` (m), and each point
contains the coordinates along the two other axes, in the order x, y, z:

    Polygon(glass; points = [(0, 0), (2e-6, 0), (1e-6, 1e-6)], from = 0, to = 0.2e-6)

[`Strip`](@ref) derives the points of a guide from its path and its width.
"""
struct Polygon <: Shape
    medium::Medium
    points::Vector{NTuple{2,Float64}}     # counter-clockwise
    axis::Int
    from::Float64
    to::Float64
    u::Vector{Float64}                    # strip k lies between u[k] and u[k + 1]
    edges::Vector{Vector{Int}}            # the edges across each strip, upwards. Edge e goes from point e to the next one
end

function Polygon(medium::Medium; points, axis::Symbol = :z, from = -Inf, to = Inf)
    line, a, b = plane_points(points), to_si(from, Length()), to_si(to, Length())
    a < b || throw(ArgumentError("a Polygon needs from < to; got $from and $to"))
    kept = separate_points(line)
    length(kept) > 1 && close_together(line, first(kept), last(kept)) && pop!(kept)          # the line may be given closed
    corners = aligned(line[kept])
    area = enclosed_area(corners)
    area == 0 && throw(ArgumentError("the points of a Polygon must enclose an area"))
    area < 0 && reverse!(corners)
    u = sort!(unique(first.(corners)))
    p = Polygon(medium, corners, axis_index(axis), a, b, u, [Int[] for _ in 2:length(u)])
    for e in eachindex(corners)
        x₀, x₁ = minmax(first.(edge(p, e))...)
        foreach(k -> push!(p.edges[k], e), searchsortedfirst(u, x₀):searchsortedfirst(u, x₁)-1)
    end
    foreach(k -> sort!(p.edges[k]; by = e -> height_at(p, e, (u[k] + u[k+1]) / 2)), eachindex(p.edges))
    check_outline(p, abs(area))
    return p
end

"Points of a plane in m, from pairs of numbers or quantities."
function plane_points(points)
    all(p -> length(p) == 2, points) || throw(ArgumentError("a point of a Polygon has two coordinates, those across its axis"))
    list = NTuple{2,Float64}[(to_si(p[1], Length()), to_si(p[2], Length())) for p in points]
    all(p -> all(isfinite, p), list) || throw(ArgumentError("the points of a Polygon must be finite"))
    return list
end

# Pieces of a line share their end points, up to rounding.
close_together(line, i, j) = hypot((line[i] .- line[j])...) ≤ 1e-9 * maximum(p -> hypot((p .- line[1])...), line)
separate_points(line) = [i for i in eachindex(line) if i == 1 || !close_together(line, i, i - 1)]

"The corners, with equal first coordinates where those differ by rounding: a strip that thin has no order of its edges."
function aligned(corners)
    line, x, tol = copy(corners), -Inf, 1e-14 * maximum(p -> abs(p[1]), corners)
    for i in sortperm(line)
        line[i][1] - x ≤ tol ? (line[i] = (x, line[i][2])) : (x = line[i][1])
    end
    return line
end

"The area inside a line, positive if it turns counter-clockwise."
function enclosed_area(points)
    area = 0.0
    for i in 2:length(points)-1
        a, b = points[i] .- points[1], points[i+1] .- points[1]
        area += (a[1] * b[2] - a[2] * b[1]) / 2
    end
    return area
end

edge(p::Polygon, e) = p.points[e], p.points[mod1(e + 1, length(p.points))]

"The second coordinate of edge e at the first coordinate x."
function height_at(p::Polygon, e, x)
    (u₀, v₀), (u₁, v₁) = edge(p, e)
    return v₀ + (v₁ - v₀) * ((x - u₀) / (u₁ - u₀))
end

# In a strip each edge stays above the one below it, and the strips add up to the area that the line encloses.
function check_outline(p::Polygon, area)
    lowest, highest = extrema(last, p.points)
    total = 0.0
    for (k, list) in enumerate(p.edges), i in 2:length(list)
        gaps = map(x -> height_at(p, list[i], x) - height_at(p, list[i-1], x), (p.u[k], p.u[k+1]))
        all(>(-1e-9 * (highest - lowest)), gaps) || throw(ArgumentError("the line around a Polygon crosses itself between $(p.u[k]) and $(p.u[k+1]) m"))
        iseven(i) && (total += (p.u[k+1] - p.u[k]) * sum(gaps) / 2)
    end
    isapprox(total, area; rtol = 1e-6) || throw(ArgumentError("the line around a Polygon crosses itself"))
    return nothing
end

"The two axes across an axis, in the order x, y, z."
across(axis) = axis == 1 ? (2, 3) : axis == 2 ? (1, 3) : (1, 2)

shape_dimension(::Polygon) = 0            # a flat one fits 2D and 3D

function bounds(p::Polygon, ::Val{N}) where {N}
    b, c = across(p.axis)
    along_c = extrema(last, p.points)
    ends(a) = a == b ? (p.u[1], p.u[end]) : a == c ? along_c : (p.from, p.to)
    return ntuple(a -> ends(a)[1], N), ntuple(a -> ends(a)[2], N)
end

function shifted(p::Polygon, a, d)
    a == p.axis && return Polygon(p.medium, p.points, a, p.from + d, p.to + d, p.u, p.edges)
    first_axis = a == across(p.axis)[1]
    return Polygon(p.medium, [first_axis ? (x + d, y) : (x, y + d) for (x, y) in p.points], p.axis, p.from, p.to,
                   first_axis ? p.u .+ d : p.u, p.edges)
end

is_inside(p::Polygon, x::NTuple{2}) = in_outline(p, x)
function is_inside(p::Polygon, x::NTuple{3})
    b, c = across(p.axis)
    return p.from ≤ x[p.axis] ≤ p.to && in_outline(p, (x[b], x[c]))
end

function in_outline(p::Polygon, (x, y))
    k = searchsortedlast(p.u, x)
    for s in (k, k - 1)                                        # a point between two strips belongs to both
        1 ≤ s ≤ length(p.edges) && (s == k || p.u[k] == x) || continue
        list = p.edges[s]
        for i in 1:2:length(list)-1
            height_at(p, list[i], x) ≤ y ≤ height_at(p, list[i+1], x) && return true
        end
    end
    return false
end

"The strips of a polygon that the interval [u₀, u₁] meets."
strips(p::Polygon, u₀, u₁) = max(1, searchsortedlast(p.u, u₀)):min(length(p.edges), searchsortedfirst(p.u, u₁) - 1)

function coverage(p::Polygon, lo::NTuple{N}, hi::NTuple{N}; plane = false) where {N}
    b, c = across(p.axis)
    along = N == 2 ? 1.0 : overlap(p.from, p.to, lo[p.axis], hi[p.axis]) / (hi[p.axis] - lo[p.axis])
    along == 0 && return 0.0
    return rounded(along * outline_coverage(p, (lo[b], lo[c]), (hi[b], hi[c])))
end

"A fraction without its last digits, so that equal sites along a guide get equal media."
rounded(f) = round(f * 2.0^40) / 2.0^40

"The fraction of a rectangle inside the line around a polygon: ∮ v du along the line, with v held within the rectangle."
function outline_coverage(p::Polygon, lo, hi)
    width, height = hi .- lo
    area = 0.0
    for k in strips(p, lo[1], hi[1])
        a, b = max(p.u[k], lo[1]), min(p.u[k+1], hi[1])
        du = min(p.u[k+1] - lo[1], width) - max(p.u[k] - lo[1], 0.0)          # these add up to `width` without rounding
        du > 0 || continue
        for (i, e) in enumerate(p.edges[k])
            v = mean_within(height_at(p, e, a) - lo[2], height_at(p, e, b) - lo[2], height)
            area += isodd(i) ? -v * du : v * du
        end
    end
    return area / (width * height)
end

"The mean of a quantity that goes evenly from p to q and is held within 0 and h."
function mean_within(p, q, h)
    p′, q′ = clamp(p, 0.0, h), clamp(q, 0.0, h)
    p′ == q′ && return p′
    return (abs(p′ - p) * p′ + abs(q′ - p′) * (p′ + q′) / 2 + abs(q - q′) * q′) / abs(q - p)
end

# Where its edges follow the axes, a polygon is like a set of boxes.
is_boxlike(p::Polygon) = all(e -> any(edge(p, e)[1] .== edge(p, e)[2]), eachindex(p.points))
function is_boxlike(p::Polygon, lo, hi)
    b, c = across(p.axis)
    for k in strips(p, lo[b], hi[b]), e in p.edges[k]
        v₀, v₁ = minmax(height_at(p, e, max(p.u[k], lo[b])), height_at(p, e, min(p.u[k+1], hi[b])))
        v₀ == v₁ || v₁ ≤ lo[c] || v₀ ≥ hi[c] || return false
    end
    return true
end

function faces_between(p::Polygon, a, lo::NTuple{N}, hi::NTuple{N}) where {N}
    b, c = across(p.axis)
    places = a == p.axis ? [p.from, p.to] : a == b ? p.u :
             [height_at(p, e, p.u[k]) for k in strips(p, lo[b], hi[b]) for e in p.edges[k]]
    return filter(x -> lo[a] < x < hi[a], places)
end

"The intervals in which the plane x_a = x across a polygon lies inside of it, along the other axis of its points."
function section(p::Polygon, a, x)
    i = a == across(p.axis)[1] ? 1 : 2
    places = Float64[]
    for e in eachindex(p.points)
        q, r = edge(p, e)
        (q[i] ≤ x) == (r[i] ≤ x) || push!(places, q[3-i] + (r[3-i] - q[3-i]) * ((x - q[i]) / (r[i] - q[i])))
    end
    sort!(places)
    return [(places[k], places[k+1]) for k in 1:2:length(places)-1]
end

function surface_normal(p::Polygon, x::NTuple{N}) where {N}
    b, c = across(p.axis)
    d, n = outline_normal(p, (x[b], x[c]))
    N == 2 && return d, n
    below, above = p.from - x[p.axis], x[p.axis] - p.to
    return rim_normal(d, ntuple(k -> k == b ? n[1] : k == c ? n[2] : 0.0, 3),
                      max(below, above), ntuple(k -> k == p.axis ? (above ≥ below ? 1.0 : -1.0) : 0.0, 3))
end

"The distance (m) of a point in the plane from the line around a polygon, negative inside, and the outward normal there."
function outline_normal(p::Polygon, x)
    best, n = Inf, (1.0, 0.0)
    side = in_outline(p, x) ? -1.0 : 1.0
    for e in eachindex(p.points)
        a, b = edge(p, e)
        t = b .- a
        s = clamp(sum((x .- a) .* t) / sum(abs2, t), 0.0, 1.0)
        r = x .- a .- s .* t
        d = hypot(r...)
        d < best || continue
        best = d
        n = 0 < s < 1 || d == 0 ? (t[2], -t[1]) ./ hypot(t...) : side .* r ./ d          # nearest to a side, or to a corner
    end
    return side * best, n
end

# ---------------------------------------------------------------------------------------
# Guides along a path

"""
    Strip(medium; path, width, axis = :z, from = -Inf, to = Inf)

A guide of the given `width` (m) along `path`, which lists the points (m) of its centre line. The result
is a [`Polygon`](@ref) whose sides keep their distance even where the path bends. If one width is given
for each point of the path, the guide narrows or widens between them. [`cosine_bend`](@ref) and
[`circular_bend`](@ref) supply the points of bends. Two guides that join in a Y-branch and continue as
one are defined as follows:

    guide(path, width) = Strip(nitride; path, width, from = 1e-6, to = 1.4e-6)
    for (y, join) in ((1.25e-6, 1.8e-6), (2.75e-6, 2.2e-6))
        add!(scene, guide([(0, y); cosine_bend((5e-6, y), (25e-6, join))], 0.4e-6))
    end
    add!(scene, guide([(25e-6, 2e-6), (30e-6, 2e-6), (60e-6, 2e-6)], [0.8e-6, 0.4e-6, 0.4e-6]))

The gap between these arms closes to a sharp tip, where the elements of a mesh would become extremely
small. For a mesh, the gap should therefore be filled with a [`Box`](@ref) of the same medium where it
is narrower than in a fabricated device.
"""
function Strip(medium::Medium; path, width, axis::Symbol = :z, from = -Inf, to = Inf)
    given = plane_points(path)
    widths = width isa Union{Tuple,AbstractVector} ? [to_si(w, Length()) for w in width] : fill(to_si(width, Length()), length(given))
    length(widths) == length(given) || throw(ArgumentError("give a Strip one width, or one for each of the $(length(given)) points of its path"))
    all(w -> isfinite(w) && w > 0, widths) || throw(ArgumentError("a Strip needs a positive width"))
    kept = separate_points(given)
    length(kept) ≥ 2 || throw(ArgumentError("the path of a Strip needs at least two points"))
    line = given[kept]
    # The normals of the pieces before and after a point give the way to the side of the guide.
    normals = [(a[2] - b[2], b[1] - a[1]) ./ hypot((b .- a)...) for (a, b) in zip(line, line[2:end])]
    ways = map(eachindex(line)) do i
        n₁, n₂ = normals[max(i - 1, 1)], normals[min(i, end)]
        turn = 1 + sum(n₁ .* n₂)
        turn > 0.1 || throw(ArgumentError("the path of a Strip turns back at $(line[i]) m"))
        widths[kept[i]] / 2 .* (n₁ .+ n₂) ./ turn
    end
    left, right = map((p, w) -> p .+ w, line, ways), map((p, w) -> p .- w, line, ways)
    return Polygon(medium; points = [left; reverse(right)], axis, from, to)
end

"""
    cosine_bend(from, to; segments = 60) -> points

The points (m) of an S-bend from the point `from` to the point `to`, for the path of a [`Strip`](@ref):
with t from 0 to 1, x = x₀ + (x₁ − x₀) t and y = y₀ + (y₁ − y₀) (1 − cos πt)/2. Its pieces have the slope
of the curve at `segments` + 1 equal steps of t. The first and the last lie along the first coordinate, so
the bend continues straight guides without a kink.
"""
function cosine_bend(from, to; segments::Integer = 60)
    segments ≥ 2 || throw(ArgumentError("a bend needs at least two segments"))
    a, b = plane_points((from, to))
    way(t) = (t, (1 - cospi(t) / cospi(1 / 2segments)) / 2)
    return [[a]; [a .+ (b .- a) .* way((i - 0.5) / segments) for i in 1:segments]; [b]]
end

"""
    circular_bend(center, radius, from, to; segments) -> points

The points (m) of an arc of the given `radius` about `center`, from the angle `from` to the angle `to`
(rad), for the path of a [`Strip`](@ref). Its pieces touch the arc at `segments` + 1 equal steps of the
angle, by default of at most 0.05 rad, so it continues straight guides without a kink.
"""
function circular_bend(center, radius, from, to; segments::Integer = max(1, ceil(Int, abs(to - from) / 0.05)))
    segments ≥ 1 || throw(ArgumentError("a bend needs at least one segment"))
    c, R = only(plane_points((center,))), to_si(radius, Length())
    step = (to - from) / segments
    point(r, θ) = c .+ r .* (cos(θ), sin(θ))
    return [[point(R, from)]; [point(R / cos(step / 2), from + (i - 0.5) * step) for i in 1:segments]; [point(R, to)]]
end
