function groups(assigned, cuts, films, D)
    media = sort!(unique(collect(values(assigned))); by = m -> m.name)
    length(unique(m.name for m in media)) == length(media) ||
        throw(ArgumentError("different media have the same name"))
    id = Dict(m => i for (i, m) in enumerate(media))
    for (i, m) in enumerate(media)
        tags = sort!([tag for (tag, md) in assigned if md == m])
        gmsh.model.addPhysicalGroup(D, tags, i, m.name)
    end
    facets = Dict{String,Vector{Int}}()
    mark(name, tag) = push!(get!(facets, name, Int[]), tag)
    for (_, tag) in gmsh.model.getEntities(D - 1)
        up, _ = gmsh.model.getAdjacencies(D - 1, tag)
        adjacent = filter(t -> haskey(assigned, t), up)
        if length(adjacent) == 1
            mark(get(films, tag, "outer"), tag)
        elseif length(adjacent) == 2
            a, b = adjacent
            i, j = minmax(id[assigned[a]], id[assigned[b]])
            i == j || mark("interface/$i/$j", tag)
            for (name, inside) in cuts
                (a in inside) != (b in inside) && mark(name, tag)
            end
        end
    end
    for (i, name) in enumerate(sort!(collect(keys(facets))))
        gmsh.model.addPhysicalGroup(D - 1, facets[name], i, name)
    end
end

function simplices(dim, entity, node)
    types, _, blocks = grid.getElements(dim, entity)
    expected = (1, 2, 4)[dim] # 2-node line, 3-node triangle, 4-node tetrahedron
    all(==(expected), types) || throw(ArgumentError(
        "entity $entity must contain first-order simplices only, got element types $types"))
    n = dim + 1
    return [ntuple(j -> node[block[i + j]], n) for block in blocks for i in 0:n:length(block)-1]
end

function extract(::Val{D}, scale, overrides) where {D}
    tags, xyz, _ = grid.getNodes()
    node = Dict(tag => i for (i, tag) in enumerate(tags))
    all(isfinite, xyz) || throw(ArgumentError("nonfinite mesh coordinate"))
    D == 2 && any(!iszero, @view xyz[3:3:end]) &&
        throw(ArgumentError("2D meshes must lie in the z = 0 plane"))
    points = [ntuple(a -> scale * xyz[3i - 3 + a], D) for i in eachindex(tags)]
    cells = NTuple{D + 1,Int}[]
    regions = Int[]
    names = Dict{Int,String}()
    for (_, entity) in gmsh.model.getEntities(D)
        block = simplices(D, entity, node)
        isempty(block) && continue
        ids = gmsh.model.getPhysicalGroupsForEntity(D, entity)
        length(ids) == 1 || throw(ArgumentError("entity $entity needs exactly one physical region"))
        id = Int(only(ids))
        name = get(overrides, id, gmsh.model.getPhysicalName(D, id))
        isempty(name) && throw(ArgumentError("provide a medium name for physical region $id"))
        names[id] = name
        append!(cells, block)
        append!(regions, fill(id, length(block)))
    end
    facet_ids = Dict{String,Int}()
    facets = Dict{String,Vector{NTuple{D,Int}}}()
    for (_, id) in gmsh.model.getPhysicalGroups(D - 1)
        name = gmsh.model.getPhysicalName(D - 1, id)
        isempty(name) && (name = string(id))
        haskey(facet_ids, name) && throw(ArgumentError("duplicate facet group name $name"))
        facet_ids[name] = id
        group = get!(facets, name, NTuple{D,Int}[])
        for entity in gmsh.model.getEntitiesForPhysicalGroup(D - 1, id)
            append!(group, simplices(D - 1, entity, node))
        end
    end
    data = MP.MeshTags{D}(regions, names, facet_ids, facets)
    return D == 2 ? TriangleMesh(points, cells; tags = data) :
                    TetrahedronMesh(points, cells; tags = data)
end

function mismatched_region(scene::Scene{D}, mesh) where {D}
    cells = mesh isa TriangleMesh ? mesh.triangles : mesh.tetrahedra
    for (k, cell) in enumerate(cells)
        p = ntuple(a -> sum(mesh.points[v][a] for v in cell) / (D + 1), D)
        MP.medium_at(scene, p).name == mesh.tags.names[mesh.tags.regions[k]] || return k
    end
    return nothing
end
