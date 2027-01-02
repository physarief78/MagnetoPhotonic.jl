# Cut a box along the faces of shapes, so that each part lies inside or outside of every shape.

"The parts of the box [lo, hi] between the faces of shapes that are boxlike there, as pairs of corners."
function box_parts(shapes, lo::NTuple{N}, hi::NTuple{N}) where {N}
    cuts = ntuple(a -> face_cuts(shapes, a, lo, hi), N)
    return ((ntuple(a -> cuts[a][J[a]], N), ntuple(a -> cuts[a][J[a]+1], N)) for J in CartesianIndices(ntuple(a -> length(cuts[a]) - 1, N)))
end

face_cuts(shapes, a, lo, hi) = sort!(unique!([lo[a]; Float64[x for s in shapes for x in faces_between(s, a, lo, hi)]; hi[a]]))

"""
    prism_axis(shapes, lo, hi)

The axis of the polygons whose slanted edges cut the box [lo, hi], if they share one and all other shapes are boxlike
there; otherwise `nothing`.
"""
function prism_axis(shapes, lo, hi)
    axis = nothing
    for s in shapes
        is_boxlike(s, lo, hi) && continue
        s isa Polygon && (axis === nothing || axis == s.axis) || return nothing
        axis = s.axis
    end
    return axis
end

"""
    prism_parts(shapes, axis, lo, hi) -> Vector{(point, volume)}

The parts of the box [lo, hi] between the faces of polygons along `axis` and of shapes that are boxlike there: a point
inside each and its volume. Across the axis they are trapezoids, cut also where edges of different shapes cross.
"""
function prism_parts(shapes, axis, lo::NTuple{N}, hi::NTuple{N}) where {N}
    b, c = across(axis)
    levels = N == 2 ? [0.0, 1.0] : face_cuts(shapes, axis, lo, hi)
    parts = Tuple{NTuple{N,Float64},Float64}[]
    columns = face_cuts(shapes, b, lo, hi)
    for (x₀, x₁) in zip(columns, columns[2:end])
        lines = [(lo[c], lo[c]), (hi[c], hi[c])]                  # their heights at x₀ and x₁
        foreach(s -> append!(lines, edges_over(s, axis, x₀, x₁, lo, hi)), shapes)
        crossings = [0.0, 1.0]
        for i in eachindex(lines), j in 1:i-1
            d₀, d₁ = lines[i] .- lines[j]
            d₀ * d₁ < 0 && push!(crossings, d₀ / (d₀ - d₁))
        end
        sort!(crossings)
        for (t₀, t₁) in zip(crossings, crossings[2:end])
            t = (t₀ + t₁) / 2
            heights = sort!([clamp(y₀ + t * (y₁ - y₀), lo[c], hi[c]) for (y₀, y₁) in lines])
            for (y₀, y₁) in zip(heights, heights[2:end]), (z₀, z₁) in zip(levels, levels[2:end])
                volume = (t₁ - t₀) * (x₁ - x₀) * (y₁ - y₀) * (z₁ - z₀)
                volume > 0 || continue
                middle = (x₀ + t * (x₁ - x₀), (y₀ + y₁) / 2, (z₀ + z₁) / 2)
                push!(parts, (ntuple(a -> a == b ? middle[1] : a == c ? middle[2] : middle[3], N), volume))
            end
        end
    end
    return parts
end

"The edges of a shape over the interval [x₀, x₁], which holds no corner: their heights at both of its ends."
edges_over(s::Shape, axis, x₀, x₁, lo, hi) = [(y, y) for y in faces_between(s, across(axis)[2], lo, hi)]
function edges_over(p::Polygon, axis, x₀, x₁, lo, hi)
    p.axis == axis || return invoke(edges_over, Tuple{Shape,Any,Any,Any,Any,Any}, p, axis, x₀, x₁, lo, hi)
    k = searchsortedlast(p.u, (x₀ + x₁) / 2)
    1 ≤ k ≤ length(p.edges) || return NTuple{2,Float64}[]
    return [(height_at(p, e, x₀), height_at(p, e, x₁)) for e in p.edges[k]]
end
