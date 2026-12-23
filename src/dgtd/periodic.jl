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
    for a in 1:N
        periodic[a] || continue
        ends = paired_faces(points, owners, a, 0.0, size[a], 1e-9 * maximum(size), "the two ends of the periodic axis :$(AXIS_NAMES[a])")
        append!(pairs, ((low, high, a) for (low, high) in ends))
    end
    return pairs
end

"""
    paired_faces(points, owners, a, from, to, tol, place) -> Vector{(low, high)}

The faces of a single element on the planes x_a = `from` and x_a = `to` (within `tol`), in
pairs that a shift along the axis maps onto each other. Throws an `ArgumentError` that names
the `place` unless both planes carry the same faces.
"""
function paired_faces(points, owners::Dict{NTuple{N,Int}}, a, from, to, tol, place) where {N}
    at(x) = [face for (face, inc) in owners if length(inc) == 1 && all(v -> abs(points[v][a] - x) ≤ tol, face)]
    low, high = at(from), at(to)
    isempty(low) && throw(ArgumentError("the mesh does not reach $place"))
    # The vertices at the high plane, sorted along another axis to find the opposite of a point.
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
    pairs = map(low) do face
        partner = face_key(map(opposite, face))
        partner in partners || throw(ArgumentError(
            "the mesh differs at $place: the face of points $face has no partner"))
        (face, partner)
    end
    length(low) == length(high) || throw(ArgumentError(
        "the mesh differs at $place: $(length(low)) and $(length(high)) faces"))
    return pairs
end
