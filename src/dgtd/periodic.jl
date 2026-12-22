# Periodic axes of a DG mesh: shapes that cross an end of the scene, and the outer faces that
# meet across it.

"The scene with the periodic images of its shapes, each right after the shape itself."
function with_images(scene::Scene{N}, periodic::NTuple{N,Bool}) where {N}
    any(periodic) || return scene
    shapes = reduce(vcat, (images(s, scene.size, periodic, 0.0) for s in scene.shapes); init = Shape[])
    return Scene{N}(scene.size, scene.background, shapes)
end

"""
    periodic_faces(points, owners, size, periodic) -> Vector{(low, high, axis)}

The outer faces at the two ends of each periodic axis, in pairs that a shift by the size of
the scene maps onto each other. Throws an `ArgumentError` unless both ends carry the same
mesh.
"""
function periodic_faces(points, owners::Dict{NTuple{N,Int}}, size::NTuple{N}, periodic::NTuple{N,Bool}) where {N}
    pairs = Tuple{NTuple{N,Int},NTuple{N,Int},Int}[]
    tol = 1e-9 * maximum(size)
    for a in 1:N
        periodic[a] || continue
        name = AXIS_NAMES[a]
        at(x) = [face for (face, inc) in owners if length(inc) == 1 && all(v -> abs(points[v][a] - x) ≤ tol, face)]
        low, high = at(0.0), at(size[a])
        isempty(low) && throw(ArgumentError("the mesh does not reach the ends of the periodic axis :$name"))
        # The vertices at the high end, sorted along another axis to find the opposite of a point.
        b = mod1(a + 1, N)
        others = sort!(unique!([v for face in high for v in face]); by = v -> points[v][b])
        along = [points[v][b] for v in others]
        function opposite(v)
            p = points[v]
            for i in searchsortedfirst(along, p[b] - tol):searchsortedlast(along, p[b] + tol)
                q = points[others[i]]
                all(c -> c == a || abs(q[c] - p[c]) ≤ tol, 1:N) && return others[i]
            end
            return 0
        end
        partners = Set(high)
        for face in low
            partner = face_key(map(opposite, face))
            partner in partners || throw(ArgumentError(
                "the mesh differs at the two ends of the periodic axis :$name: the face of points $face has no partner"))
            push!(pairs, (face, partner, a))
        end
        length(low) == length(high) || throw(ArgumentError(
            "the mesh differs at the two ends of the periodic axis :$name: $(length(low)) and $(length(high)) faces"))
    end
    return pairs
end
