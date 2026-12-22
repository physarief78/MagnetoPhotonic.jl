box(lo::NTuple{2}, hi) = cad.addRectangle(lo..., 0.0, (hi .- lo)...)
box(lo::NTuple{3}, hi) = cad.addBox(lo..., (hi .- lo)...)
ball(c::NTuple{2}, r) = cad.addDisk(c..., 0.0, r, r)
ball(c::NTuple{3}, r) = cad.addSphere(c..., r)

# Shapes end at the edge of the scene. Past a periodic end they may go on: the part outside is
# removed, but where a shape touches an end the mesh needs its outline there.
limits(L, periodic) = map((l, p) -> p ? -l : 0.0, L, periodic), map((l, p) -> p ? 2l : l, L, periodic)

function primitive(shape::Union{Slab,Box}, L, periodic, scale)
    a, b = MP.bounds(shape, Val(length(L)))
    from, to = limits(L, periodic)
    lo, hi = max.(from, a ./ scale), min.(to, b ./ scale)
    return all(lo .< hi) ? box(lo, hi) : nothing
end

primitive(s::Sphere, L, periodic, scale) = ball(s.center ./ scale, s.radius / scale)

function primitive(s::Cylinder, L, periodic, scale)
    a = s.axis
    from, to = limits(L, periodic)
    lo = max(from[a], (s.center[a] - s.height / 2) / scale)
    hi = min(to[a], (s.center[a] + s.height / 2) / scale)
    lo < hi || return nothing
    start = Base.setindex(s.center ./ scale, lo, a)
    delta = Base.setindex((0.0, 0.0, 0.0), hi - lo, a)
    return cad.addCylinder(start..., delta..., s.radius / scale)
end

primitive(s::MP.Shape, L, periodic, scale) = throw(ArgumentError(
    "GmshMesher cannot draw a $(nameof(typeof(s))). Give NodalDGTD a TriangleMesh or TetrahedronMesh that follows it."))

# The solid whose surface the mesh follows for a source or a monitor: its box or sphere, or
# the part of the scene before its plane. Nothing for a ledger of the whole scene.
function cut_solid(t, L, scale)
    if t.box !== nothing
        lo, hi = (Tuple(v) ./ scale for v in t.box)
        length(lo) == length(hi) == length(L) && all(lo .< hi) ||
            throw(ArgumentError("invalid box of the $(nameof(typeof(t)))"))
        return box(lo, hi)
    elseif t.sphere !== nothing
        length(t.sphere[1]) == length(L) || throw(ArgumentError("invalid sphere of the $(nameof(typeof(t)))"))
        return ball(Tuple(t.sphere[1]) ./ scale, t.sphere[2] / scale)
    end
    t isa EnergyLedger && return nothing
    x, a = t.position / scale, t.axis
    return a ≤ length(L) && 0 < x < L[a] ? box(map(zero, L), Base.setindex(L, x, a)) : nothing
end

# Each tool's descendants give its exact membership after all intersections.
# Apply materials in insertion order, independently of source and layer cuts.
function geometry(model, scale, h_max, options, degree)
    scene = model.scene
    D, L = MP.dimension(scene), scene.size ./ scale
    periodic = MP.periodic_axes(model, Val(D))
    terms = MP.all_terms(model)
    shells = filter(t -> t isa SphericalPML, terms)
    origin = ntuple(_ -> 0.0, D)
    if isempty(shells)
        domain = box(origin, L)
    else
        D == 3 && length(shells) == 1 && !any(t -> t isa CPML, terms) && !any(periodic) ||
            throw(ArgumentError("use one spherical layer in 3D without Cartesian layers or periodic axes"))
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
    margin = any(periodic) ? 1e-9 * scale : 0.0         # with periodic images that touch an end
    for shape in Iterators.flatten(MP.images(s, scene.size, periodic, margin) for s in scene.shapes)
        tag = primitive(shape, L, periodic, scale)
        isnothing(tag) && continue
        push!(tools, (D, tag))
        materials[length(tools)] = shape.medium
        shape isa Union{Sphere,Cylinder} && (curved[length(tools)] = shape)
    end
    for (i, t) in enumerate(terms)
        if t isa PlaneWavePulse
            tag = cut_solid(t, L, scale)
            isnothing(tag) && throw(ArgumentError("the PlaneWavePulse must enter inside the scene"))
            push!(tools, (D, tag))
            cuts[length(tools)] = "source/$i"
        elseif t isa CPML
            d = t.thickness / scale
            for a in MP.covered_axes(t, periodic)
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
    for (name, m) in pairs(model.monitors)
        if m isa Union{FluxSpectrum,EnergyLedger}
            tag = cut_solid(m, L, scale)
            isnothing(tag) && continue
            push!(tools, (D, tag))
            cuts[length(tools)] = "monitor/$name"
        end
        m isa FieldTrace || continue
        p = m.position ./ scale
        length(p) == D && all(0 .≤ p .≤ collect(L)) || throw(ArgumentError("invalid trace position"))
        if !isempty(shells)
            shell = only(shells)
            sum(abs2, Tuple(p) .- shell.center ./ scale) ≤ (shell.outer_radius / scale)^2 ||
                throw(ArgumentError("trace lies outside the spherical domain"))
        end
        # A point at one end of a periodic axis is also a point of the other end.
        for shift in Iterators.product(map(q -> q ? (-1, 0, 1) : (0,), periodic)...)
            q = Tuple(p) .+ shift .* L
            all(0 .≤ q .≤ L) && push!(tools, (0, cad.addPoint(q[1], q[2], D == 3 ? q[3] : 0.0)))
        end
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
    join_ends(L, periodic)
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

# Give the two ends of each periodic axis the same mesh.
function join_ends(L, periodic)
    D, tol = length(L), 1e-5
    any(periodic) || return nothing
    # A bounding box includes a CAD tolerance. Together with the size it tells faces apart.
    faces = map(gmsh.model.getEntities(D - 1)) do (_, tag)
        (; tag, box = gmsh.model.getBoundingBox(D - 1, tag), size = cad.getMass(D - 1, tag))
    end
    for a in 1:D
        periodic[a] || continue
        at(x) = filter(f -> abs(f.box[a] - x) < tol && abs(f.box[a + 3] - x) < tol, faces)
        low, high = at(0.0), at(L[a])
        shift = ntuple(i -> i == a ? L[a] : 0.0, 3)
        affine = [1.0, 0.0, 0.0, shift[1], 0.0, 1.0, 0.0, shift[2], 0.0, 0.0, 1.0, shift[3], 0.0, 0.0, 0.0, 1.0]
        for f in low
            k = findfirst(g -> all(abs.(g.box .- f.box .- (shift..., shift...)) .< tol) &&
                               isapprox(g.size, f.size; rtol = 1e-6), high)
            isnothing(k) && throw(ArgumentError(one_sided(a)))
            grid.setPeriodic(D - 1, [high[k].tag], [f.tag], affine)
            deleteat!(high, k)
        end
        isempty(high) || throw(ArgumentError(one_sided(a)))
    end
    return nothing
end
one_sided(a) = "the two ends of the periodic axis :$(MP.AXIS_NAMES[a]) differ: a source, monitor or layer touches only " *
               "one of them. Move it off the end, or let it span the axis."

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
    periodic = MP.periodic_axes(model, Val(length(L)))
    ratio = 0.0
    for t in MP.all_terms(model)
        if t isa CPML
            d = t.thickness
            for a in MP.covered_axes(t, periodic), cell in cells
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
