# A mesh that follows the shapes of a scene when they change: the same elements with their vertices at other places.
#
# A vertex on the surface of a shape that changes moves with it. One on several surfaces, as on the edge of a box or where two shapes
# meet, stays on all of them. The others follow their neighbours: their shifts u make Σ |uᵢ − uⱼ|²/lᵢⱼ² over the edges of the mesh,
# with the lengths lᵢⱼ, as small as possible, so the small elements at a surface keep their form. Nothing moves in absorbing layers, at
# sources, monitors, ports and films, and further from the shapes that change than these are large.

"""
A smooth part of the surface of a shape: the plane across `axis` at the lower (`number` 1) or upper end (2) of the shape, its round wall about
`axis` (0 for a sphere or a disk), or the wall over the edge `number` of a polygon.
"""
struct SurfacePart
    kind::Symbol             # :plane, :round or :edge
    axis::Int
    number::Int
end

planes(s, axes, N) = [SurfacePart(:plane, a, i) for a in axes for i in 1:2 if isfinite(bounds(s, Val(N))[i][a])]
surface_parts(s::Slab, N) = planes(s, s.axis, N)
surface_parts(s::Box, N) = planes(s, 1:N, N)
surface_parts(::Sphere, N) = [SurfacePart(:round, 0, 1)]
surface_parts(s::Cylinder, N) = [SurfacePart(:round, s.axis, 1); planes(s, s.axis, N)]
surface_parts(s::Polygon, N) = [[SurfacePart(:edge, s.axis, e) for e in eachindex(s.points)]; N == 2 ? SurfacePart[] : planes(s, s.axis, N)]

"The distance of the point x from a part of the surface of the shape s, which goes on beyond its ends, and its gradient."
function part_level(p::SurfacePart, s::Shape, x::NTuple{N}) where {N}
    p.kind === :plane && return x[p.axis] - bounds(s, Val(N))[p.number][p.axis], ntuple(a -> a == p.axis ? 1.0 : 0.0, Val(N))
    if p.kind === :round
        r = ntuple(a -> a == p.axis ? 0.0 : x[a] - s.center[a], Val(N))
        ρ = hypot(r...)
        return ρ - s.radius, r ./ ρ
    end
    (b, c), (from, to) = across(p.axis), edge(s, p.number)
    n = (to[2] - from[2], from[1] - to[1]) ./ hypot((to .- from)...)
    return (x[b] - from[1]) * n[1] + (x[c] - from[2]) * n[2], ntuple(a -> a == b ? n[1] : a == c ? n[2] : 0.0, Val(N))
end

"The place of x along an edge of a polygon, from 0 to 1 between its corners."
function along_edge(p::SurfacePart, s::Polygon, x)
    (b, c), (from, to) = across(p.axis), edge(s, p.number)
    way = to .- from
    return sum(((x[b], x[c]) .- from) .* way) / sum(abs2, way)
end

"Whether the point x lies on a part of the surface of the shape s, but for `tol` (m)."
function on_part(p::SurfacePart, s::Shape, x, tol)
    p.kind === :round && (tol = max(tol, 1e-7 * s.radius))           # as `curved_surfaces_3d`
    abs(first(part_level(p, s, x))) ≤ tol || return false
    if p.kind === :edge
        from, to = edge(s, p.number)
        margin = tol / hypot((to .- from)...)
        -margin ≤ along_edge(p, s, x) ≤ 1 + margin || return false
    end
    return first(surface_normal(s, x)) ≤ tol
end

"How far the coordinate x_a of a point of the shape s moves when s turns into t. Beyond the ends of the scene nothing counts."
function stretch(x, s, t, a, size::NTuple{N}) where {N}
    ends(s) = ((lo, hi) = bounds(s, Val(N)); (max(lo[a], 0.0), min(hi[a], size[a])))
    (lo, hi), (lo′, hi′) = ends(s), ends(t)
    u = clamp((x - lo) / (hi - lo), 0.0, 1.0)
    return (1 - u) * (lo′ - lo) + u * (hi′ - hi)
end

"""
    part_shift(p, s, t, x, size) -> NTuple

How far a point x on the part p of the surface of the shape s moves when s turns into t, in a scene of the given `size`. NaN along an axis says that the
point may move there as its neighbours do.
"""
part_shift(::SurfacePart, s::Union{Slab,Box}, t, x::NTuple{N}, size) where {N} = ntuple(a -> stretch(x[a], s, t, a, size), Val(N))
part_shift(::SurfacePart, s::Sphere, t, x, size) = (t.center .- s.center) .+ (x .- s.center) .* (t.radius / s.radius - 1)
part_shift(::SurfacePart, s::Cylinder, t, x, size) = ntuple(3) do a
    a == s.axis ? stretch(x[a], s, t, a, size) : t.center[a] - s.center[a] + (x[a] - s.center[a]) * (t.radius / s.radius - 1)
end
function part_shift(p::SurfacePart, s::Polygon, t, x::NTuple{N}, size) where {N}
    b, c = across(s.axis)
    flat = if p.kind === :edge
        u, (from, to), (from′, to′) = clamp(along_edge(p, s, x), 0.0, 1.0), edge(s, p.number), edge(t, p.number)
        (1 - u) .* (from′ .- from) .+ u .* (to′ .- to)
    else
        (NaN, NaN)
    end
    return ntuple(a -> a == b ? flat[1] : a == c ? flat[2] : stretch(x[a], s, t, a, size), Val(N))
end

"The same for a shape that stays: its points may slide where the surface follows the axis."
function still_shift(p::SurfacePart, s, x::NTuple{N}) where {N}
    p.kind === :round && return ntuple(a -> a == p.axis ? NaN : 0.0, Val(N))
    n = last(part_level(p, s, x))
    return ntuple(a -> n[a] == 0 ? NaN : 0.0, Val(N))
end

"The numbers (m) that give a shape its place and its form."
shape_numbers(s::Slab) = [s.from, s.to]
shape_numbers(s::Box) = [s.lo..., s.hi...]
shape_numbers(s::Sphere) = [s.center..., s.radius]
shape_numbers(s::Cylinder) = [s.center..., s.radius, s.height]
shape_numbers(s::Polygon) = [reinterpret(Float64, s.points); s.from; s.to]
"What two shapes have in common if one of them can turn into the other: all but these numbers."
shape_kind(s::Shape) = (typeof(s), s.medium, s isa Union{Slab,Cylinder,Polygon} ? s.axis : 0, s isa Polygon ? length(s.points) : 0)

"The largest change (m) of a number that gives a shape its place and form."
shape_change(s::Shape, t::Shape) = maximum(((x, y),) -> x == y ? 0.0 : abs(x - y), zip(shape_numbers(s), shape_numbers(t)))

"Whether two values hold the same all the way down. For arrays in a struct == asks for the same place in memory."
function same_content(a, b)
    a === b && return true
    typeof(a) == typeof(b) || return false
    a isa Union{AbstractString,Number} && return isequal(a, b)
    a isa AbstractArray && return size(a) == size(b) && all(i -> same_content(a[i], b[i]), eachindex(a))
    return nfields(a) > 0 && all(i -> same_content(getfield(a, i), getfield(b, i)), 1:nfields(a))
end

"""
    changed_shapes(from, to) -> Vector{Bool}

Which shapes of the model `from` are different in the model `to`. Throws an `ArgumentError` if anything else is.
"""
function changed_shapes(from::MaxwellModel, to::MaxwellModel)
    a, b = from.scene, to.scene
    refuse(what) = throw(ArgumentError("only the places and sizes of the shapes may differ between the two models of a mesh; $what"))
    a isa typeof(b) && a.size == b.size && same_content(a.background, b.background) || refuse("the scenes have other sizes or backgrounds")
    length(a.shapes) == length(b.shapes) || refuse("there are $(length(a.shapes)) shapes in one and $(length(b.shapes)) in the other")
    for (i, (s, t)) in enumerate(zip(a.shapes, b.shapes))
        same_content(shape_kind(s), shape_kind(t)) || refuse("shape $i is another one")
        isfinite(shape_change(s, t)) || refuse("shape $i ends in one and goes on for ever in the other")
    end
    for field in (:terms, :sources, :boundaries, :monitors)
        same_content(getfield(from, field), getfield(to, field)) || refuse("the $field do too")
    end
    return [shape_change(s, t) > 0 for (s, t) in zip(a.shapes, b.shapes)]
end

"""
    MeshMotion(m, model, changing, units)

How the vertices of the mesh of `m` follow the shapes of a `model` of which the ones marked `changing` move. Its [`moved_points`](@ref) are the vertices for
other shapes of the same kind.
"""
struct MeshMotion{N,M<:DGGeometryMesh,F}
    mesh::M
    size::NTuple{N,Float64}
    periodic::NTuple{N,Bool}
    shapes::Vector{Shape}                                   # with their periodic images
    changing::Vector{Bool}
    parts::Dict{Int,Vector{Tuple{Int,SurfacePart}}}         # the surfaces, (shape, part), on which a vertex lies
    wall::Matrix{Bool}                                      # N × vertices: whether a vertex keeps a coordinate because the scene or the mesh ends there
    still::Dict{Int,String}                                 # the vertices that do not move, and what is there
    twin::Vector{Int}                                       # the vertex whose shift each one takes: that at the other end of a periodic axis, or itself
    free::NTuple{N,Vector{Int}}                             # the vertices that follow their neighbours along each axis
    given::NTuple{N,Vector{Int}}                            # the others
    coupling::NTuple{N,SparseMatrixCSC{Float64,Int}}
    factor::NTuple{N,F}
end

with_all_images(shapes, size, periodic) = [images(s, size, periodic, 0.0) for s in shapes]

function MeshMotion(m::AbstractDGMesh{N}, model, changing, units) where {N}
    mesh, size, tol = m.mesh, model.scene.size, 1e-8 * maximum(model.scene.size)
    points, owners = mesh.points, face_owners(mesh)
    groups = with_all_images(model.scene.shapes, size, m.periodic)
    shapes, moves = reduce(vcat, groups; init = Shape[]), [c for (c, group) in zip(changing, groups) for _ in group]
    is_interface(inc) = length(inc) == 2 && m.medium[inc[1][1]] != m.medium[inc[2][1]]
    parts = Dict{Int,Vector{Tuple{Int,SurfacePart}}}()
    for v in unique!([v for (face, inc) in owners if length(inc) == 1 || is_interface(inc) for v in face])
        found = [(i, p) for (i, s) in enumerate(shapes) for p in surface_parts(s, N) if on_part(p, s, points[v], tol)]
        isempty(found) || (parts[v] = found)
    end
    wall = falses(N, length(points))
    for (face, inc) in owners
        on_surface = any(part -> all(v -> part in get(parts, v, ()), face), get(parts, first(face), ()))
        is_interface(inc) && !on_surface && throw(ArgumentError("the face of points $face is an interface but lies on no surface of a shape"))
        length(inc) == 1 || continue
        a = findfirst(a -> any(x -> all(v -> abs(points[v][a] - x) ≤ tol, face), (0.0, size[a])), 1:N)
        a === nothing ? on_surface || (wall[:, collect(face)] .= true) : (wall[a, collect(face)] .= true)
    end
    still = still_vertices(m, model, units)
    near = [(s, maximum(ntuple(a -> min(hi[a], size[a]) - max(lo[a], 0.0), N))) for (s, c) in zip(shapes, moves) if c for (lo, hi) in (bounds(s, Val(N)),)]
    for (v, p) in enumerate(points)
        any(((s, reach),) -> first(surface_normal(s, p)) ≤ reach, near) || get!(still, v, "far away")
    end

    # Of the vertices that a periodic axis joins, the one on the most surfaces speaks for all.
    joined = joined_vertices(points, periodic_faces(points, owners, size, m.periodic), size)
    count_parts(v) = length(get(parts, v, ()))
    speaker = Dict{Int,Int}()
    for v in eachindex(points)
        best = get(speaker, joined[v], v)
        speaker[joined[v]] = count_parts(v) > count_parts(best) ? v : best
    end
    twin = [speaker[r] for r in joined]
    for v in eachindex(points)
        wall[:, twin[v]] .|= wall[:, v]
        haskey(still, v) && get!(still, twin[v], still[v])
    end

    A = edge_springs(mesh, twin)
    list = [v for v in eachindex(points) if twin[v] == v]
    motion(free, given, coupling, factor) =
        MeshMotion(mesh, size, m.periodic, shapes, moves, parts, Matrix(wall), still, twin, free, given, coupling, factor)
    none = ntuple(_ -> Int[], N)
    open = motion(none, none, ntuple(_ -> spzeros(0, 0), N), ntuple(_ -> nothing, N))
    shifts = Dict(v => haskey(still, v) ? ntuple(_ -> 0.0, N) : surface_shift(open, v, shapes) for v in list)
    free = ntuple(a -> [v for v in list if isnan(shifts[v][a])], N)
    given = ntuple(a -> [v for v in list if !isnan(shifts[v][a])], N)
    factor = ntuple(a -> cholesky(Symmetric(A[free[a], free[a]])), N)
    return motion(free, given, ntuple(a -> A[free[a], given[a]], N), factor)
end

"For each vertex one that stands for all those that the pairs (low, high, axis) of faces join across a periodic axis."
function joined_vertices(points, pairs, size)
    root = collect(eachindex(points))
    find(v) = (while root[v] != v; v = root[v]; end; v)
    for (low, high, a) in pairs, v in low
        opposite = Base.setindex(points[v], points[v][a] + size[a], a)
        w = argmin(w -> sum(abs2, points[w] .- opposite), high)
        root[find(w)] = find(v)
    end
    return map(find, eachindex(points))
end

"The matrix of Σ |uᵢ − uⱼ|²/lᵢⱼ² over the edges of a mesh, where each vertex has the shift u of its `twin`."
function edge_springs(mesh, twin)
    points, I, J, V = mesh.points, Int[], Int[], Float64[]
    for (i, j) in unique!(sort!([minmax(cell[i], cell[j]) for cell in simplices(mesh) for i in eachindex(cell) for j in 1:i-1]))
        a, b, w = twin[i], twin[j], 1 / sum(abs2, points[i] .- points[j])
        append!(I, (a, b, a, b)); append!(J, (a, b, b, a)); append!(V, (w, w, -w, -w))
    end
    return sparse(I, J, V, length(points), length(points))
end

"The vertices of a mesh where a model needs the elements as they are, each with the place for the message of an error."
function still_vertices(m::AbstractDGMesh{D}, model, units) where {D}
    still, cells, ctx = Dict{Int,String}(), simplices(m.mesh), (; model, units)
    hold(vertices, place) = foreach(v -> get!(still, v, place), vertices)
    for k in eachindex(cells)
        inside_layer(model, m, k, units) && hold(cells[k], "in an absorbing layer")
    end
    foreach(s -> foreach(k -> hold(cells[k], "at the $(term_name(s))"), source_elements(s, m, ctx)), model.sources)
    for x in model.monitors, (k, f) in monitor_faces(x, m, ctx)
        hold(map(i -> cells[k][i], simplex_faces(m.mesh)[f]), "at the $(nameof(typeof(x)))")
    end
    m.film === nothing || foreach(k -> hold(cells[k], "at a film"), m.film.element)
    return still
end

"The elements in which a source acts, and the faces on which a monitor measures, for all that depend on the form of the elements there."
source_elements(source, m, ctx) = Int[]
function source_elements(p::Union{PlaneWavePulse,HuygensSurfaceSource}, m::AbstractDGMesh{D}, ctx) where {D}
    inside = total_field_elements(p, m, ctx.units)
    return [k for k in 1:nelements(m) if any(f -> (k2 = neighbour(m, k, f); k2 > 0 && inside[k2] != inside[k]), 1:D+1)]
end
source_elements(p::ModeSource, m::AbstractDGMesh, ctx) = [k for faces in port_faces(p.port, m, ctx.model, ctx.units) for (k, _) in faces]
source_elements(p::PointDipole, m::AbstractDGMesh, ctx) = something(locate(m, [internal(ctx.units, x, Length()) for x in p.position]), Int[])[1:1]
monitor_faces(monitor, m, ctx) = NTuple{2,Int}[]
monitor_faces(x::FluxSpectrum, m, ctx) = flux_faces(x, m, ctx)
monitor_faces(x::NearToFarMonitor, m, ctx) = flux_faces(x.near, m, ctx)
monitor_faces(x::SParameterMonitor, m, ctx) = [face for port in x.ports for face in first(port_faces(port, m, ctx.model, ctx.units))]

"""
    surface_shift(g::MeshMotion, v, after) -> NTuple

The shift of vertex v when the shapes, with their images, are those of `after`: it stays on all surfaces on which it lies. NaN stands for the axes along which it
follows its neighbours.
"""
function surface_shift(g::MeshMotion{N}, v, after) where {N}
    p = g.mesh.points[v]
    haskey(g.parts, v) || return ntuple(a -> g.wall[a, v] ? 0.0 : NaN, Val(N))
    parts, tol = g.parts[v], 1e-8 * maximum(g.size)
    shifts = [g.changing[i] ? part_shift(part, g.shapes[i], after[i], p, g.size) : still_shift(part, g.shapes[i], p) for (i, part) in parts]
    guess = ntuple(Val(N)) do a
        known = [s[a] for s in shifts if !isnan(s[a])]
        g.wall[a, v] ? 0.0 : isempty(known) ? NaN : sum(known) / length(known)
    end
    axis(a) = ntuple(b -> b == a ? 1.0 : 0.0, Val(N))
    levels(x) = [[part_level(part, after[i], x) for (i, part) in parts]; [(x[a] - p[a], axis(a)) for a in 1:N if g.wall[a, v]]]
    x = common_point(levels, p .+ map(s -> isnan(s) ? 0.0 : s, guess), 1e-16 * maximum(g.size))
    all(((i, part),) -> on_part(part, after[i], x, tol), parts) || throw(ArgumentError(
        "the point of the mesh at $p m lies on several surfaces, which part when the shapes change: make a new mesh"))
    return ntuple(a -> isnan(guess[a]) ? NaN : x[a] - p[a], Val(N))
end

"The point near x where all distances of `levels(x)`, given with their gradients, are zero: Newton's method with the shortest steps."
function common_point(levels, x, tol)
    for _ in 1:20
        now = levels(x)
        step = pinv(stack(last, now; dims = 1); rtol = 1e-8) * first.(now)
        x = x .- Tuple(step)
        maximum(abs, step) ≤ tol && break
    end
    return x
end

"The vertices of the mesh of a [`MeshMotion`](@ref) when its shapes have turned into the given ones."
function moved_points(g::MeshMotion{N}, shapes) where {N}
    points, groups = g.mesh.points, with_all_images(shapes, g.size, g.periodic)
    after = reduce(vcat, groups; init = Shape[])
    length(after) == length(g.shapes) || throw(ArgumentError("a shape reaches the end of a periodic axis in one of the two models only: make a new mesh"))
    u = zeros(N, length(points))
    for v in sort!(collect(keys(g.still)); by = v -> (g.still[v] != "in an absorbing layer", v))
        place = g.still[v]
        for (i, part) in get(g.parts, v, ())
            g.changing[i] || continue
            shift = part_shift(part, g.shapes[i], after[i], points[v], g.size)
            all(x -> isnan(x) || abs(x) ≤ 1e-6 * shape_change(g.shapes[i], after[i]), shift) || throw(ArgumentError(
                "the surface of a $(nameof(typeof(g.shapes[i]))) moves $place, near $(points[v]) m, where the mesh has to stay as it is: " *
                "leave room for two elements between them"))
        end
    end
    for v in unique(Iterators.flatten(g.given))
        haskey(g.still, v) && continue
        u[:, v] .= map(x -> isnan(x) ? 0.0 : x, surface_shift(g, v, after))
    end
    for a in 1:N
        isempty(g.free[a]) || (u[a, g.free[a]] = -(g.factor[a] \ (g.coupling[a] * u[a, g.given[a]])))
    end
    moved = [p .+ ntuple(a -> u[a, g.twin[v]], Val(N)) for (v, p) in enumerate(points)]
    for (k, cell) in enumerate(simplices(g.mesh))
        orientation(map(v -> moved[v], cell)...) > 0.05 * orientation(map(v -> points[v], cell)...) || throw(ArgumentError(
            "the shapes move too far for the mesh: its element $k would collapse. Make a new mesh"))
    end
    return moved
end

"The mesh with its vertices at other places."
with_points(mesh::DGGeometryMesh, points) = typeof(mesh)(points, simplices(mesh); mesh.tags)

"""
    moved_mesh(mesh, from, to; degree = 4, film = nothing) -> mesh

Return the `mesh` of the model `from`, moved to fit the model `to`, which contains the same shapes with different positions and sizes,
such as a radius, a gap or the points of a [`Polygon`](@ref). The elements remain the same, and their vertices follow the surfaces. The
results of a simulation therefore vary smoothly with the shapes, without the small discontinuities that a new mesh introduces:

    model(gap) = MaxwellModel(scene_with(gap); terms, sources, boundaries, monitors)
    mesh = generate_mesh(model(20e-9))
    wider = moved_mesh(mesh, model(20e-9), model(21e-9))

The models may not differ in any other respect. Surfaces may not move within absorbing layers or at sources, monitors, ports and films, where the
mesh remains unchanged. If the shapes move so far that an element would collapse, a new mesh is required. `degree` and `film` should be those of
[`NodalDGTD`](@ref). [`design_gradient`](@ref) moves the mesh in the same way.
"""
moved_mesh(mesh::DGGeometryMesh, from::MaxwellModel, to::MaxwellModel; degree::Integer = 4, film = nothing) =
    move_mesh(mesh, from, to, changed_shapes(from, to); degree, film)

"The mesh of the model `from` for the model `to`, with the elements around the shapes marked `changing` free to move."
function move_mesh(mesh, from, to, changing; degree, film)
    mesh isa GmshMesher && throw(ArgumentError("moved_mesh takes a mesh, as generate_mesh makes it"))
    film isa VolumetricFilm && throw(ArgumentError("moved_mesh does not take a VolumetricFilm yet"))
    any(changed_shapes(from, to)) || return mesh
    units = OpticalUnits()
    motion = MeshMotion(design_mesh(from, NodalDGTD(; mesh, degree, film), units), from, changing, units)
    return with_points(mesh, moved_points(motion, to.scene.shapes))
end

"The mesh of the settings with all its geometry, as `discretize` makes it for a model on the CPU."
function design_mesh(model::MaxwellModel{<:Scene{N}}, settings, units) where {N}
    periodic = periodic_axes(model, Val(N))
    m = N == 2 ? dg_mesh(model.scene, settings, units; periodic) : dg_mesh(model.scene, settings, units; pad = true, periodic)
    return set_outer_boundary!(m, model, settings, units)
end
