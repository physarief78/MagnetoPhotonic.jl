box(lo::NTuple{2}, hi) = cad.addRectangle(lo..., 0.0, (hi .- lo)...)
box(lo::NTuple{3}, hi) = cad.addBox(lo..., (hi .- lo)...)
ball(c::NTuple{2}, r) = cad.addDisk(c..., 0.0, r, r)
ball(c::NTuple{3}, r) = cad.addSphere(c..., r)

function primitive(shape::Union{Slab,Box}, L, scale)
    a, b = MP.bounds(shape, Val(length(L)))
    lo, hi = max.(0.0, a ./ scale), min.(L, b ./ scale)
    return all(lo .< hi) ? box(lo, hi) : nothing
end

primitive(s::Sphere, L, scale) = ball(s.center ./ scale, s.radius / scale)

function primitive(s::Cylinder, L, scale)
    a = s.axis
    lo = max(0.0, (s.center[a] - s.height / 2) / scale)
    hi = min(L[a], (s.center[a] + s.height / 2) / scale)
    lo < hi || return nothing
    start = Base.setindex(s.center ./ scale, lo, a)
    delta = Base.setindex((0.0, 0.0, 0.0), hi - lo, a)
    return cad.addCylinder(start..., delta..., s.radius / scale)
end

# Each tool's descendants give its exact membership after all intersections.
# Apply materials in insertion order, independently of source and layer cuts.
function geometry(model, scale, h_max, options, degree)
    scene = model.scene
    D, L = MP.dimension(scene), scene.size ./ scale
    terms = MP.all_terms(model)
    shells = filter(t -> t isa SphericalPML, terms)
    origin = ntuple(_ -> 0.0, D)
    if isempty(shells)
        domain = box(origin, L)
    else
        D == 3 && length(shells) == 1 && !any(t -> t isa CPML, terms) ||
            throw(ArgumentError("use one spherical layer in 3D without Cartesian layers"))
        shell = only(shells)
        c, r = shell.center ./ scale, shell.outer_radius / scale
        all(c .≥ r) && all(c .+ r .≤ L .+ 1e-12) ||
            throw(ArgumentError("the spherical domain must fit in the scene"))
        domain = ball(c, r)
    end
    tools = Tuple{Int,Int}[]
    materials = Dict{Int,Medium}()
    cuts = Dict{Int,String}()
    layers = Dict{Int,Tuple{Float64,Bool}}()
    curved = Dict{Int,MP.Shape}()
    for shape in scene.shapes
        tag = primitive(shape, L, scale)
        isnothing(tag) && continue
        push!(tools, (D, tag))
        materials[length(tools)] = shape.medium
        shape isa Union{Sphere,Cylinder} && (curved[length(tools)] = shape)
    end
    for (i, t) in enumerate(terms)
        if t isa PlaneWavePulse
            tag = if t.box !== nothing
                lo, hi = (Tuple(v) ./ scale for v in t.box)
                length(lo) == length(hi) == D && all(lo .< hi) ||
                    throw(ArgumentError("invalid total-field box"))
                box(lo, hi)
            elseif D == 3 && t.sphere !== nothing
                ball(t.sphere[1] ./ scale, t.sphere[2] / scale)
            else
                throw(ArgumentError("DG plane waves require a box or 3D sphere"))
            end
            push!(tools, (D, tag))
            cuts[length(tools)] = "source/$i"
        elseif t isa CPML
            d = t.thickness / scale
            for a in (isempty(t.axes) ? (1:D) : t.axes)
                a ≤ D && 2d < L[a] || throw(ArgumentError("invalid CPML axis or thickness"))
                for side in (:low, :high)
                    lo = side == :low ? origin : Base.setindex(origin, L[a] - d, a)
                    hi = side == :low ? Base.setindex(L, d, a) : L
                    push!(tools, (D, box(lo, hi)))
                    cuts[length(tools)] = "pml/$a/$side"
                    layers[length(tools)] = (layer_size(t, degree, d), false)
                end
            end
        elseif t isa SphericalPML
            push!(tools, (D, ball(t.center ./ scale, t.inner_radius / scale)))
            cuts[length(tools)] = "pml/radial"
            d = (t.outer_radius - t.inner_radius) / scale
            layers[length(tools)] = (layer_size(t, degree, d), true)
        end
    end
    for m in model.monitors
        m isa FieldTrace || continue
        p = m.position ./ scale
        length(p) == D && all(0 .≤ p .≤ collect(L)) || throw(ArgumentError("invalid trace position"))
        if !isempty(shells)
            shell = only(shells)
            sum(abs2, Tuple(p) .- shell.center ./ scale) ≤ (shell.outer_radius / scale)^2 ||
                throw(ArgumentError("trace lies outside the spherical domain"))
        end
        push!(tools, (0, cad.addPoint(p[1], p[2], D == 3 ? p[3] : 0.0)))
    end
    descendants = if isempty(tools)
        [[(D, domain)]]
    else
        out, mapping = cad.fragment([(D, domain)], tools)
        outside = setdiff(filter(x -> first(x) == D, out), mapping[1])
        isempty(outside) || cad.remove(outside, true)
        mapping
    end
    cad.synchronize()
    cells(i) = Set(Int(t) for (dim, t) in descendants[i + 1] if dim == D)
    interior = cells(0)
    assigned = Dict(id => scene.background for id in interior)
    for i in sort!(collect(keys(materials))), id in intersect(interior, cells(i))
        assigned[id] = materials[i]
    end
    groups(assigned, Dict(name => intersect(interior, cells(i)) for (i, name) in cuts), D)
    walls = Dict{Int,Float64}()
    grading = something(options.curvature_grading, D == 2 ? 64 : 48)
    if grading > 0
        # One field per surface size: many equal particles share a distance field.
        entities = Dict{Float64,Vector{Int}}()
        for i in sort!(collect(keys(curved)))
            found = curved_walls(curved[i], intersect(interior, cells(i)), assigned, D)
            h = clamp(2π * curved[i].radius / scale / grading, options.h_min / scale, h_max)
            isempty(found) || append!(get!(entities, h, Int[]), found)
        end
        for h in sort!(collect(keys(entities)))
            f = wall_field(unique!(entities[h]), grading, D)
            set_wall_size(f, h, h_max, options.growth)
            walls[f] = h
        end
    end
    fields = Dict{Int,Float64}()
    if options.refine_pml
        for (i, (h, invert)) in layers
            ids = invert ? setdiff(interior, cells(i)) : intersect(interior, cells(i))
            isempty(ids) && throw(ArgumentError("empty PML region"))
            options.h_min ≤ scale * h || throw(ArgumentError("reduce h_min to resolve the PML"))
            f = grid.field.add("Constant")
            grid.field.setNumbers(f, D == 2 ? "SurfacesList" : "VolumesList", collect(ids))
            grid.field.setNumber(f, "IncludeBoundary", 1)
            grid.field.setNumber(f, "VIn", h)
            fields[f] = h
        end
    end
    if !isempty(walls) || !isempty(fields)
        f = grid.field.add("Min")
        grid.field.setNumbers(f, "FieldsList", sort!([collect(keys(walls)); collect(keys(fields))]))
        grid.field.setAsBackgroundMesh(f)
    end
    return fields, walls
end

# The part of a circle, sphere or cylinder side that separates two media. Leave out
# flat end caps, masked parts and cuts between cells of one medium.
function curved_walls(shape, inside, assigned, D)
    isempty(inside) && return Int[]
    faces = gmsh.model.getBoundary([(D, t) for t in inside], true, false)
    return [Int(t) for (dim, t) in faces if begin
        up, _ = gmsh.model.getAdjacencies(dim, t)
        media = unique(assigned[a] for a in up if haskey(assigned, a))
        length(media) == 2 && !is_cap(shape, dim, t)
    end]
end

is_cap(shape, dim, tag) = false
function is_cap(s::Cylinder, dim, tag)
    b = gmsh.model.getBoundingBox(dim, tag)
    return b[s.axis + 3] - b[s.axis] < 1e-5         # the box includes a CAD tolerance
end

# Target size h on the walls, growing linearly with the distance up to h_max.
function wall_field(entities, n, D)
    d = grid.field.add("Distance")
    grid.field.setNumbers(d, D == 2 ? "CurvesList" : "SurfacesList", entities)
    grid.field.setNumber(d, "Sampling", max(100, 4n))
    f = grid.field.add("Threshold")
    grid.field.setNumber(f, "InField", d)
    return Int(f)
end

function set_wall_size(f, h, h_max, growth)
    grid.field.setNumber(f, "DistMin", 0)
    grid.field.setNumber(f, "DistMax", max((h_max - h) / growth, 1e-9))
    grid.field.setNumber(f, "SizeMin", h)
    grid.field.setNumber(f, "SizeMax", h_max)
end

# Gmsh sizes are targets. Leave room for edge length variation and still check
# the projected widths of the actual elements in the DG workspace.
layer_size(t, degree, d) = 0.6 * degree * d / max(8, 2 * (t.order + 1))

# Ratio of the widest active projected edge to the empirical target. Use
# vertex radii for radial layers and recheck Cartesian DG nodes at assembly.
function layer_ratio(model, mesh, degree)
    cells = mesh isa TriangleMesh ? mesh.triangles : mesh.tetrahedra
    L = model.scene.size
    ratio = 0.0
    for t in MP.all_terms(model)
        if t isa CPML
            d = t.thickness
            for a in (isempty(t.axes) ? eachindex(L) : t.axes), cell in cells
                lo, hi = extrema(i -> mesh.points[i][a], cell)
                if lo < d - 1e-9 * d || hi > L[a] - d + 1e-9 * d
                    ratio = max(ratio, (hi - lo) * max(8, 2 * (t.order + 1)) / (degree * d))
                end
            end
        elseif t isa SphericalPML
            d = t.outer_radius - t.inner_radius
            for cell in cells
                lo, hi = extrema(i -> sqrt(sum(abs2, mesh.points[i] .- t.center)), cell)
                hi > t.inner_radius + 1e-9 * d || continue
                ratio = max(ratio, (hi - lo) * max(8, 2 * (t.order + 1)) / (degree * d))
            end
        end
    end
    return ratio
end
