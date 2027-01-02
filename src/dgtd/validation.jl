# Orientation is measured against one ordering of the shared face. Both adjacent
# elements must have positive volume on opposite sides, regardless of vertex IDs.
orientation(a, b, c) = signed_area(a, b, c)
orientation(a, b, c, d) = signed_volume6(a, b, c, d)

function check_face_sides(points, cells, owners)
    for (face, pair) in owners
        length(pair) == 2 || continue
        i, j = pair[1][1], pair[2][1]
        a = only(v for v in cells[i] if v ∉ face)
        b = only(v for v in cells[j] if v ∉ face)
        a == b && throw(ArgumentError("elements $i and $j are duplicates"))
        f = map(v -> points[v], face)
        u, v = orientation(f..., points[a]), orientation(f..., points[b])
        # Different scales on either side are legal, including nanometre cells.
        # Compare signs separately to avoid underflow in the product.
        (u < 0 < v || v < 0 < u) || throw(ArgumentError(
            "elements $i and $j overlap or collapse at shared face $face"))
    end
    return nothing
end

# Barycentric numerators on a positively oriented simplex, including its faces.
function contains_point(vertices, p)
    tol = 64eps(Float64) * orientation(vertices...)
    return all(i -> orientation(Base.setindex(vertices, p, i)...) ≥ -tol, eachindex(vertices))
end

"""
    element_media(scene, points, cells)

Resolve material precedence at element centroids. A small inclusion can fall between
every quadrature point. For each shape with no assigned centroid, look for interior
points in its overlap with individual simplices. Check the actual scene there, so
overwritten shapes, same-material overlaps and regions outside the mesh are legal.
This additional sampling check does not certify arbitrary clipped interfaces.
"""
function element_media(scene::Scene{N}, points, cells, tags = nothing) where {N}
    seen = falses(length(scene.shapes))
    media = Vector{Medium}(undef, length(cells))
    for (k, cell) in enumerate(cells)
        p = ntuple(a -> sum(points[v][a] for v in cell) / (N + 1), N)
        id = findlast(s -> is_inside(s, p), scene.shapes)
        if isnothing(id)
            media[k] = scene.background
        else
            seen[id] = true
            media[k] = scene.shapes[id].medium
        end
    end
    if tags !== nothing
        length(tags.regions) == length(cells) || throw(ArgumentError("missing mesh region IDs"))
        for (k, id) in enumerate(tags.regions)
            name = tags.names[id]
            name == media[k].name || throw(ArgumentError(
                "physical region $id ($name) disagrees with the scene in element $k ($(media[k].name))"))
        end
    end
    for id in findall(!, seen)
        check_unresolved_region(scene, scene.shapes[id], id, points, cells, media)
    end
    return media
end

function check_unresolved_region(scene::Scene{N}, shape, id, points, cells, media) where {N}
    lo, hi = bounds(shape, Val(N))
    for (k, cell) in enumerate(cells)
        media[k] == shape.medium && continue
        vertices = map(i -> points[i], cell)
        left = ntuple(a -> max(lo[a], minimum(p -> p[a], vertices)), N)
        right = ntuple(a -> min(hi[a], maximum(p -> p[a], vertices)), N)
        all(left .< right) || continue
        mid, half = (left .+ right) ./ 2, (right .- left) ./ 2
        for offset in CartesianIndices(ntuple(_ -> -1:1, N))
            p = mid .+ (0.75 .* half) .* Tuple(offset)
            is_inside(shape, p) && contains_point(vertices, p) || continue
            # Move off any shared face into this cell before testing precedence.
            center = ntuple(a -> sum(v[a] for v in vertices) / (N + 1), N)
            q = p .+ 1e-9 .* (center .- p)
            is_inside(shape, q) && medium_at(scene, q) == shape.medium || continue
            throw(ArgumentError("shape $id ($(shape.medium.name), bounds $lo to $hi m) " *
                "is unresolved in element $k near $q m. Mesh the material interface."))
        end
    end
    return nothing
end

"The sorted vertices of a face, its key in the tables of faces."
face_key(v::NTuple{2,Int}) = minmax(v...)
face_key(v::NTuple{3,Int}) = sorted3(v...)

# Check the incidence of imported facets before trusting labels. Other names
# are user-defined and can denote either internal or external faces.
function check_facet_tags(tags::MeshTags, owners)
    for (name, facets) in tags.facets
        for vertices in facets
            key = face_key(vertices)
            inc = get(owners, key, nothing)
            isnothing(inc) && throw(ArgumentError("facet $key in $name has no adjacent element"))
            if name == "outer"
                length(inc) == 1 || throw(ArgumentError("outer facet $key is internal"))
            elseif startswith(name, "interface/")
                length(inc) == 2 || throw(ArgumentError("interface $key has only one side"))
                a, b = minmax(tags.regions[inc[1][1]], tags.regions[inc[2][1]])
                name == "interface/$a/$b" && a != b || throw(ArgumentError(
                    "facet $key tagged $name separates physical regions $a and $b"))
            elseif any(kind -> startswith(name, kind), ("source/", "monitor/", "port/", "pml/"))
                length(inc) == 2 || throw(ArgumentError("cut $name lies on an exterior face"))
            end
        end
    end
end
