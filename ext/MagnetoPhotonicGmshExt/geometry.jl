box(lo::NTuple{2}, hi) = cad.addRectangle(lo..., 0.0, (hi .- lo)...)
box(lo::NTuple{3}, hi) = cad.addBox(lo..., (hi .- lo)...)
ball(c::NTuple{2}, r) = cad.addDisk(c..., 0.0, r, r)
ball(c::NTuple{3}, r) = cad.addSphere(c..., r)

# Shapes end at the edge of the scene. Past a periodic end they may go on: the part outside is
# removed, but where a shape touches an end the mesh needs its outline there.
limits(L, periodic) = map((l, p) -> p ? -l : 0.0, L, periodic), map((l, p) -> p ? 2l : l, L, periodic)

function primitive(shape::Union{Slab,Box}, L, periodic, scale)
    lo, hi = corners(shape, L, periodic, scale)
    return all(lo .< hi) ? box(lo, hi) : nothing
end

function corners(shape::Union{Slab,Box}, L, periodic, scale)
    a, b = MP.bounds(shape, Val(length(L)))
    from, to = limits(L, periodic)
    return max.(from, a ./ scale), min.(to, b ./ scale)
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

function primitive(s::Polygon, L, periodic, scale)
    length(L) == 2 && return prism(s, 2, scale)
    from, to = limits(L, periodic)
    lo, hi = max(from[s.axis], s.from / scale), min(to[s.axis], s.to / scale)
    return lo < hi ? prism(s, 3, scale, lo, hi) : nothing
end

# A polygon in 2D, or its prism between two planes in 3D.
function prism(s::Polygon, D, scale, from = 0.0, to = 0.0)
    b, c = MP.across(s.axis)
    corners = [cad.addPoint((a == b ? x / scale : a == c ? y / scale : from for a in 1:3)...) for (x, y) in s.points]
    lines = [cad.addLine(corners[i], corners[mod1(i + 1, end)]) for i in eachindex(corners)]
    face = cad.addPlaneSurface([cad.addCurveLoop(lines)])
    D == 2 && return face
    solid = cad.extrude([(2, face)], (a == s.axis ? to - from : 0.0 for a in 1:3)...)
    return only(tag for (dim, tag) in solid if dim == 3)
end

primitive(s::MP.Shape, L, periodic, scale) = throw(ArgumentError(
    "GmshMesher cannot draw a $(nameof(typeof(s))). Give NodalDGTD a TriangleMesh or TetrahedronMesh that follows it."))

# The mesh leaves the layers of thin films empty (see `SheetFilmGSTC`) and is the same on both
# sides of each. What reaches only one side marks the other side as well: this draws its
# outline through the layer. Nothing for what reaches both sides or neither.
struct Gap
    axis::Int
    lo::Float64
    hi::Float64
    tol::Float64
end
Gap(l::MP.FilmLayer, scale) = Gap(l.axis, l.lo / scale, l.hi / scale, min(1e-5, 0.1 * (l.hi - l.lo) / scale))

touches(g::Gap, x, lo, hi) = lo ≤ x + g.tol && hi ≥ x - g.tol
one_side(g::Gap, lo, hi) = touches(g, g.lo, lo, hi) != touches(g, g.hi, lo, hi)

function box_outline(g::Gap, lo, hi)
    all(lo .< hi) && one_side(g, lo[g.axis], hi[g.axis]) || return nothing
    return box(Base.setindex(lo, g.lo, g.axis), Base.setindex(hi, g.hi, g.axis))
end

outline(g::Gap, s::Union{Slab,Box}, L, periodic, scale) = box_outline(g, corners(s, L, periodic, scale)...)
function outline(g::Gap, s::MP.Shape, L, periodic, scale)
    lo, hi = (v[g.axis] / scale for v in MP.bounds(s, Val(length(L))))
    if s isa Cylinder && s.axis == g.axis
        one_side(g, lo, hi) || return nothing
        start = Base.setindex(s.center ./ scale, g.lo, g.axis)
        return cad.addCylinder(start..., Base.setindex((0.0, 0.0, 0.0), g.hi - g.lo, g.axis)..., s.radius / scale)
    end
    crossing(g, lo, hi, "the $(nameof(typeof(s))) of $(s.medium.name)")
    return nothing
end

# A polygon along the normal of the film can end at the layer. Across it, its walls can pass straight through or end there.
function outline(g::Gap, s::Polygon, L, periodic, scale)
    from, to = limits(L, periodic)
    if s.axis == g.axis
        one_side(g, max(from[g.axis], s.from / scale), min(to[g.axis], s.to / scale)) || return nothing
        return prism(s, 3, scale, g.lo, g.hi)
    end
    below, above = (MP.section(s, g.axis, x * scale) for x in (g.lo - g.tol, g.hi + g.tol))
    length(below) == length(above) && all(((p, q),) -> all(abs.(p .- q) .< 1e-9 * scale), zip(below, above)) && return nothing
    isempty(below) || isempty(above) || cut_differently(g, "the Polygon of $(s.medium.name)")
    c = only(a for a in MP.across(s.axis) if a != g.axis)
    return map(isempty(below) ? above : below) do ends
        interval(a) = a == g.axis ? (g.lo, g.hi) : a == c ? ends ./ scale : (s.from, s.to) ./ scale
        box(ntuple(a -> max(from[a], interval(a)[1]), length(L)), ntuple(a -> min(to[a], interval(a)[2]), length(L)))
    end
end

crossing(g::Gap, lo, hi, what) = lo < g.hi - g.tol && hi > g.lo + g.tol && cut_differently(g, what)
cut_differently(g::Gap, what) = throw(ArgumentError(
    "$what cuts the two sides of a film layer differently, which need the same mesh: only a Box, a Slab, a Cylinder " *
    "or Polygon along :$(MP.AXIS_NAMES[g.axis]), straight walls and planes can pass through or end in the layer"))

# Guides overlap where their pieces join. Groups of such shapes, flat ones of one medium that follow each other with a polygon
# among them, become one solid, and the mesh need not follow the faces inside. Every other shape is a group of its own.
function solid_groups(shapes)
    groups = Vector{MP.Shape}[]
    flat(s) = s isa Union{Slab,Box,Polygon}
    for s in shapes
        together = !isempty(groups) && flat(s) && flat(groups[end][1]) && s.medium == groups[end][1].medium
        together ? push!(groups[end], s) : push!(groups, [s])
    end
    return [part for g in groups for part in (any(s -> s isa Polygon, g) ? [g] : [MP.Shape[s] for s in g])]
end

# The solid whose surface the mesh follows for a source or a monitor: its box or sphere, or
# the part of the scene before its plane. Nothing for a ledger of the whole scene.
function cut_solid(t, size, scale, periodic)
    L = size ./ scale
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
    a = t.axis
    a ≤ length(L) || throw(ArgumentError("plane axis exceeds the dimension of the scene"))
    x = (t isa FluxSpectrum ? MP.flux_position(t, size[a], periodic[a]) : t.position) / scale
    return 1e-9 < x < L[a] - 1e-9 ? box(map(zero, L), Base.setindex(L, x, a)) : nothing    # the ends need no cut
end

# The outline of the same solid through a film layer.
function cut_outline(g::Gap, t, scale)
    t.box === nothing || return box_outline(g, (Tuple(v) ./ scale for v in t.box)...)
    t.sphere === nothing || crossing(g, ((t.sphere[1][g.axis] + s * t.sphere[2]) / scale for s in (-1, 1))...,
                                     "the sphere of the $(nameof(typeof(t)))")
    return nothing                                      # a plane spans the scene
end

# Each tool's descendants give its exact membership after all intersections.
# Apply materials in insertion order, independently of source and layer cuts.
function geometry(model, scale, h_max, options, degree, films)
    scene = model.scene
    D, L = MP.dimension(scene), scene.size ./ scale
    periodic = MP.periodic_axes(model, Val(D))
    terms = MP.all_terms(model)
    gaps = [Gap(l, scale) for l in films]
    shells = filter(t -> t isa SphericalPML, terms)
    origin = ntuple(_ -> 0.0, D)
    if isempty(shells)
        domain = box(origin, L)
    else
        D == 3 && length(shells) == 1 && !any(t -> t isa CPML, terms) && !any(periodic) ||
            throw(ArgumentError("use one spherical layer in 3D without Cartesian layers or periodic axes"))
        isempty(gaps) || throw(ArgumentError("thin films need a box-shaped domain: use CPML instead of SphericalPML"))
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
    for g in gaps                                       # the first tools
        push!(tools, (D, box(Base.setindex(origin, g.lo, g.axis), Base.setindex(L, g.hi, g.axis))))
    end
    draw_outlines(f) = for g in gaps, tag in something(f(g), ())       # one solid, several or none
        push!(tools, (D, tag))
    end
    margin = any(periodic) ? 1e-9 * scale : 0.0         # with periodic images that touch an end
    for group in solid_groups(Iterators.flatten(MP.images(s, scene.size, periodic, margin) for s in scene.shapes))
        solids = [(D, tag) for tag in (primitive(shape, L, periodic, scale) for shape in group) if !isnothing(tag)]
        isempty(solids) && continue
        length(solids) > 1 && (solids = first(cad.fuse(solids[1:1], solids[2:end])))
        for solid in solids
            push!(tools, solid)
            materials[length(tools)] = group[1].medium
        end
        group[1] isa Union{Sphere,Cylinder} && (curved[length(tools)] = group[1])
        for shape in group
            draw_outlines(g -> outline(g, shape, L, periodic, scale))
        end
    end
    for (i, t) in enumerate(terms)
        if t isa Union{PlaneWavePulse,HuygensSurfaceSource}
            tag = cut_solid(t, scene.size, scale, periodic)
            isnothing(tag) && throw(ArgumentError("the $(nameof(typeof(t))) must enter inside the scene"))
            push!(tools, (D, tag))
            cuts[length(tools)] = "source/$i"
            draw_outlines(g -> cut_outline(g, t, scale))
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
    # The planes of the ports, each once: the source and the monitor share them.
    for (i, (a, x)) in enumerate(unique((p.axis, p.position / scale) for p in MP.mode_ports(model)))
        a ≤ D && 1e-9 < x < L[a] - 1e-9 || throw(ArgumentError("a ModePort must lie inside the scene"))
        push!(tools, (D, box(origin, Base.setindex(L, x, a))))
        cuts[length(tools)] = "port/$i"
    end
    for (name, m) in pairs(model.monitors)
        m isa NearToFarMonitor && (m = m.near)
        if m isa Union{FluxSpectrum,EnergyLedger}
            tag = cut_solid(m, scene.size, scale, periodic)
            isnothing(tag) && continue
            push!(tools, (D, tag))
            cuts[length(tools)] = "monitor/$name"
            draw_outlines(g -> cut_outline(g, m, scale))
        end
        m isa FieldTrace || continue
        p = m.position ./ scale
        length(p) == D && all(0 .≤ p .≤ collect(L)) || throw(ArgumentError("invalid trace position"))
        if !isempty(shells)
            shell = only(shells)
            sum(abs2, Tuple(p) .- shell.center ./ scale) ≤ (shell.outer_radius / scale)^2 ||
                throw(ArgumentError("trace lies outside the spherical domain"))
        end
        # A point at one end of a periodic axis is also a point of the other end, and one on a
        # side of a film layer also a point of the other side.
        places = [Tuple(p)]
        for g in gaps
            x = p[g.axis]
            g.lo + g.tol < x < g.hi - g.tol && throw(ArgumentError("the FieldTrace $name lies in a film layer, where the mesh has no element"))
            one_side(g, x, x) && (places = [Base.setindex(places[1], y, g.axis) for y in (g.lo, g.hi)])
        end
        for place in places, shift in Iterators.product(map(q -> q ? (-1, 0, 1) : (0,), periodic)...)
            q = place .+ shift .* L
            all(0 .≤ q .≤ L) && push!(tools, (0, cad.addPoint(q[1], q[2], D == 3 ? q[3] : 0.0)))
        end
    end
    descendants = if isempty(tools)
        [[(D, domain)]]
    else
        out, mapping = cad.fragment([(D, domain)], tools)
        kept = setdiff(mapping[1], mapping[2:1+length(gaps)]...)
        outside = setdiff(filter(x -> first(x) == D, out), kept)
        isempty(outside) || cad.remove(outside, true)
        [[kept]; mapping[2:end]]
    end
    cad.synchronize()
    faces = all_faces(D)
    sides = join_sides(faces, gaps, D)
    join_ends(faces, L, periodic)
    cells(i) = Set(Int(t) for (dim, t) in descendants[i + 1] if dim == D)
    interior = cells(0)
    assigned = Dict(id => scene.background for id in interior)
    for i in sort!(collect(keys(materials))), id in intersect(interior, cells(i))
        assigned[id] = materials[i]
    end
    groups(assigned, Dict(name => intersect(interior, cells(i)) for (i, name) in cuts), sides, D)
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
    sized = Int[]
    for (medium, h) in options.h_media
        ids = sort!([id for (id, m) in assigned if m == medium])
        isempty(ids) && throw(ArgumentError("h_media names $medium, of which the mesh holds nothing"))
        append!(sized, medium_size(ids, h / scale, h_max, options.growth, D))
    end
    if !isempty(walls) || !isempty(fields) || !isempty(sized)
        f = grid.field.add("Min")
        grid.field.setNumbers(f, "FieldsList", sort!([collect(keys(walls)); collect(keys(fields)); sized]))
        grid.field.setAsBackgroundMesh(f)
    end
    return fields, walls
end

# The faces of the geometry. A bounding box includes a CAD tolerance. Together with the size it
# tells faces apart.
all_faces(D) = map(gmsh.model.getEntities(D - 1)) do (_, tag)
    (; tag, box = gmsh.model.getBoundingBox(D - 1, tag), size = cad.getMass(D - 1, tag))
end

# Give the faces on the plane x_a = to the mesh of those on x_a = from. Returns the tags of both,
# or nothing if they differ.
function same_mesh(faces, D, a, from, to, tol)
    at(x) = filter(f -> abs(f.box[a] - x) < tol && abs(f.box[a + 3] - x) < tol, faces)
    low, high = at(from), at(to)
    tags = [f.tag for f in low], [f.tag for f in high]
    shift = ntuple(i -> i == a ? to - from : 0.0, 3)
    affine = [1.0, 0.0, 0.0, shift[1], 0.0, 1.0, 0.0, shift[2], 0.0, 0.0, 1.0, shift[3], 0.0, 0.0, 0.0, 1.0]
    for f in low
        k = findfirst(g -> all(abs.(g.box .- f.box .- (shift..., shift...)) .< tol) &&
                           isapprox(g.size, f.size; rtol = 1e-6), high)
        isnothing(k) && return nothing
        grid.setPeriodic(D - 1, [high[k].tag], [f.tag], affine)
        deleteat!(high, k)
    end
    return isempty(high) ? tags : nothing
end

# The two ends of each periodic axis.
function join_ends(faces, L, periodic)
    for a in eachindex(L)
        periodic[a] || continue
        isnothing(same_mesh(faces, length(L), a, 0.0, L[a], 1e-5)) && throw(ArgumentError(
            "the two ends of the periodic axis :$(MP.AXIS_NAMES[a]) differ: a source, monitor or layer touches only " *
            "one of them. Move it off the end, or let it span the axis."))
    end
end

# The two sides of each film layer, and the names of their faces.
function join_sides(faces, gaps, D)
    names = Dict{Int,String}()
    for (i, g) in enumerate(gaps)
        tags = same_mesh(faces, D, g.axis, g.lo, g.hi, g.tol)
        isnothing(tags) && throw(ArgumentError(
            "the two sides of film layer $i differ: a shape, source or monitor ends too close to one of them"))
        for (side, list) in zip(("below", "above"), tags), tag in list
            names[tag] = "film/$i/$side"
        end
    end
    return names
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

# Target size h in some cells, growing outside of them with the distance up to h_max.
function medium_size(ids, h, h_max, growth, D)
    inside = grid.field.add("Constant")
    grid.field.setNumbers(inside, D == 2 ? "SurfacesList" : "VolumesList", ids)
    grid.field.setNumber(inside, "IncludeBoundary", 1)
    grid.field.setNumber(inside, "VIn", h)
    h < h_max || return [Int(inside)]
    faces = unique!([Int(t) for (_, t) in gmsh.model.getBoundary([(D, id) for id in ids], true, false)])
    around = wall_field(faces, 25, D)
    set_wall_size(around, h, h_max, growth)
    return [Int(inside), around]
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
