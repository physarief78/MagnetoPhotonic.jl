# Thin films without elements across their thickness. The mesh leaves the layer of a film
# empty: two planes, a film thickness apart, that carry the same faces. Each pair of faces
# bounds one film element, which holds the fields inside the film at the nodes of the face
# (terms/sheet_film.jl has the equations). This file finds the layers of a scene that hold
# films, pairs the faces, and gives the film elements their media, neighbours and geometry.

"""
    SheetFilmGSTC(; max_thickness = 20e-9)

Thin films as sheets, for `NodalDGTD(film = SheetFilmGSTC())`: every [`Box`](@ref) and
[`Slab`](@ref) of the scene at most `max_thickness` (m) thick along one axis. The mesh leaves
the layer of the film empty, and a film element joins each pair of opposite faces. It holds
the mean E and H of the film and its pole currents, and the fields of the elements on its two
sides set how the fields vary across it (a generalized sheet transition condition). The film
needs no element across its thickness, which therefore hardly limits the time step.

The error is that of a field that varies linearly across the film. On a fine mesh, light at
normal incidence on 8 nm of GdFeCo has its transmittance and reflectance right to 1e-5 and its
Faraday and Kerr angles to 2e-5 degrees at 800 and 532 nm; at 20 nm, to 2e-4 and 1e-3 degrees.
One layer of flat elements ([`VolumetricFilm`](@ref)) is as accurate. In 3D its time step is 1
to 3 times shorter at 8 nm and 3 to 11 times at 2 nm. The fields are singular where a metal
film ends, so both need small elements there for an error well below 1e-3.

All films of a scene share one normal, keep at least one element between each other, and are of
one medium across their thickness. A film of a dispersive medium must end before the absorbing
layers. [`GmshMesher`](@ref) leaves the layers of the films empty by itself. A
[`TriangleMesh`](@ref) or [`TetrahedronMesh`](@ref) of your own must do so over the whole
cross-section of the scene.

To divide by a run without the film, keep its shape and give it the medium around it. Both
runs then have the same mesh, and the errors of the mesh and of the source cancel.
"""
struct SheetFilmGSTC <: AbstractTerm
    max_thickness::Float64
    SheetFilmGSTC(; max_thickness = 20e-9) = new(checked_film_thickness(max_thickness))
end

"""
    VolumetricFilm(; layers = 1, max_thickness = 20e-9)

Thin films resolved by `layers` layers of flat elements across their thickness, for
`NodalDGTD(film = VolumetricFilm(layers = 2))`: the reference for [`SheetFilmGSTC`](@ref) on
the same mesh outside the films. The flat elements limit the time step.
"""
struct VolumetricFilm
    layers::Int
    max_thickness::Float64
    function VolumetricFilm(; layers::Integer = 1, max_thickness = 20e-9)
        layers ≥ 1 || throw(ArgumentError("a VolumetricFilm needs at least one layer of elements; got $layers"))
        return new(layers, checked_film_thickness(max_thickness))
    end
end

function checked_film_thickness(max_thickness)
    d = to_si(max_thickness, Length())
    isfinite(d) && d > 0 || throw(ArgumentError("max_thickness must be positive; got $max_thickness"))
    return d
end

"The layer lo ≤ x_a ≤ hi (m) of a scene that a thin film fills, at least in part."
struct FilmLayer
    axis::Int
    lo::Float64
    hi::Float64
end
Base.show(io::IO, l::FilmLayer) =
    print(io, "the film layer ", AXIS_NAMES[l.axis], " = ", format_length(l.lo), " to ", format_length(l.hi))

"""
    film_layers(scene, film) -> Vector{FilmLayer}

The layers of the scene that hold a film for the `film` setting of [`NodalDGTD`](@ref), in
the order of their position; none for `film = nothing`.
"""
film_layers(scene::Scene, ::Nothing) = FilmLayer[]
function film_layers(scene::Scene{N}, film::Union{SheetFilmGSTC,VolumetricFilm}) where {N}
    media_by_name(scene)  # include media found only in the gaps
    layers = FilmLayer[]
    for shape in scene.shapes
        shape isa Union{Slab,Box} || continue
        lo, hi = bounds(shape, Val(N))
        lo, hi = max.(lo, 0.0), min.(hi, scene.size)
        spans(a) = lo[a] == 0 && hi[a] == scene.size[a]           # the scene can be narrower than a film is thick
        thin = [a for a in 1:N if hi[a] - lo[a] ≤ film.max_thickness * (1 + 1e-9) && !spans(a)]
        all(lo .< hi) && !isempty(thin) || continue
        length(thin) == 1 || throw(ArgumentError(
            "the $(nameof(typeof(shape))) of $(shape.medium.name) is thinner than $(format_length(film.max_thickness)) " *
            "along $(join((AXIS_NAMES[a] for a in thin), " and ")): a film is thin along one axis"))
        push!(layers, FilmLayer(only(thin), lo[only(thin)], hi[only(thin)]))
    end
    isempty(layers) && throw(ArgumentError(
        "no Box or Slab of the scene is at most $(format_length(film.max_thickness)) thick: raise max_thickness of " *
        "$(nameof(typeof(film))) or leave out the film setting"))
    a = layers[1].axis
    all(l -> l.axis == a, layers) || throw(ArgumentError("the films of a scene must share one normal"))
    tol = 1e-9 * scene.size[a]
    sort!(layers; by = l -> (l.lo, l.hi))
    distinct = [layers[1]]
    for l in layers[2:end]
        previous = distinct[end]
        abs(l.lo - previous.lo) ≤ tol && abs(l.hi - previous.hi) ≤ tol && continue
        l.lo > previous.hi + tol || throw(ArgumentError(
            "$previous and $l touch or overlap: films need the same two faces, or at least one element between them"))
        push!(distinct, l)
    end
    distinct[1].lo > tol && distinct[end].hi < scene.size[a] - tol || throw(ArgumentError(
        "$(distinct[1].lo > tol ? distinct[end] : distinct[1]) reaches an end of the scene: a film needs elements on both sides"))
    return distinct
end

# A segment fills its bounding interval. In 3D, a rectangle inside the
# bounding box of a triangle can still lie outside one of its inclined edges.
intersects_footprint(vertices::NTuple{2}, axis, lo, hi, tol) = true
function intersects_footprint(vertices::NTuple{3}, axis, lo, hi, tol)
    b, c = mod1(axis + 1, 3), mod1(axis + 2, 3)
    for i in 1:3
        p, q, r = vertices[i], vertices[mod1(i + 1, 3)], vertices[mod1(i + 2, 3)]
        # Normal in the face plane, pointing into the triangle.
        x, y = p[c] - q[c], q[b] - p[b]
        if x * (r[b] - p[b]) + y * (r[c] - p[c]) < 0
            x, y = -x, -y
        end
        u, v = x > 0 ? hi[b] : lo[b], y > 0 ? hi[c] : lo[c]
        x * (u - p[b]) + y * (v - p[c]) > tol * hypot(x, y) || return false
    end
    return true
end

"""
    film_medium(scene, vertices, layer; resolved = false) -> Medium

Partition the prism at every box and slab boundary. On each open sub-box
the last covering shape is constant, even for a feature smaller than a
quadrature spacing. Only boxes meeting the footprint in positive area count.

The straight edges of a sheet film cannot follow a sphere or a cylinder. A `resolved` film
can: this skips the sub-boxes that one may reach, whose elements check their own medium. The
result is `nothing` if that skips all of them.
"""
function film_medium(scene::Scene{N}, vertices, layer; resolved = false) where {N}
    a = layer.axis
    lo = ntuple(i -> i == a ? layer.lo : minimum(p -> p[i], vertices), N)
    hi = ntuple(i -> i == a ? layer.hi : maximum(p -> p[i], vertices), N)
    tol = min(1e-10 * maximum(scene.size), 1e-6 * minimum(hi .- lo))
    cuts = ntuple(i -> [lo[i], hi[i]], N)
    for shape in scene.shapes
        left, right = bounds(shape, Val(N))
        all(min.(hi, right) .- max.(lo, left) .> tol) || continue
        for i in 1:N, x in (left[i], right[i])
            lo[i] + tol < x < hi[i] - tol && push!(cuts[i], x)
        end
    end
    foreach(sort!, cuts)
    medium = nothing
    for I in CartesianIndices(ntuple(i -> length(cuts[i]) - 1, N))
        left = ntuple(i -> cuts[i][I[i]], N)
        right = ntuple(i -> cuts[i][I[i] + 1], N)
        all(right .- left .> tol) || continue
        intersects_footprint(vertices, a, left, right, tol) || continue
        p = (left .+ right) ./ 2
        here = boxed_medium(scene, p)
        if here === nothing
            resolved && continue
            throw(ArgumentError("a curved shape may intersect $layer, where a sheet film has only straight edges. " *
                                "VolumetricFilm can take a Cylinder along :$(AXIS_NAMES[a])"))
        end
        medium === nothing || medium == here || throw(ArgumentError(
            "$layer holds $medium and $here above one face near $p m: the mesh must follow the edges of the film, " *
            "and the layer must hold one medium across its thickness"))
        medium = here
    end
    return medium
end

"The medium that the boxes and slabs of a scene give the point p, or nothing if a curved shape may cover it."
function boxed_medium(scene::Scene{N}, p) where {N}
    for shape in Iterators.reverse(scene.shapes)
        if is_boxlike(shape)
            is_inside(shape, p) && return shape.medium
        else
            lo, hi = bounds(shape, Val(N))
            all(lo .< p .< hi) && return nothing
        end
    end
    return scene.background
end

"""
    film_faces(points, cells, owners, layers, size, tags) -> Vector{(below, above, layer)}

The faces of the mesh on the two sides of each film layer, in pairs that a shift by the
thickness maps onto each other, with the index of the layer. Throws an `ArgumentError` if an
element lies in a layer or the two sides differ.
"""
function film_faces(points, cells, owners::Dict{NTuple{N,Int}}, layers, size::NTuple{N}, tags) where {N}
    # Check the original gap tags before a volumetric fill turns these
    # boundary faces into interior faces.
    groups = tags === nothing ? String[] : filter(n -> startswith(n, "film/"), collect(keys(tags.facets)))
    if !isempty(groups) && length(groups) != 2 * length(layers)
        throw(ArgumentError("the tagged film gaps do not match the film setting. " *
                            "Use SheetFilmGSTC or VolumetricFilm with the same max_thickness as generate_mesh"))
    end
    pairs = Tuple{NTuple{N,Int},NTuple{N,Int},Int}[]
    for (i, l) in enumerate(layers)
        for (k, cell) in enumerate(cells)
            c = sum(points[v][l.axis] for v in cell) / length(cell)
            l.lo < c < l.hi && throw(ArgumentError(
                "element $k lies in $l, which the mesh must leave empty for the film setting of NodalDGTD"))
        end
        sides = paired_faces(points, owners, l.axis, l.lo, l.hi, 1e-9 * maximum(size), "the two sides of $l")
        if !isempty(groups)
            for (side, pick) in (("below", first), ("above", last))
                name = "film/$i/$side"
                name in groups && length(tags.facets[name]) == length(sides) &&
                    Set(face_key.(tags.facets[name])) == Set(pick.(sides)) ||
                    throw(ArgumentError("the tagged faces of $name do not match $l"))
            end
        end
        sort!(sides; by = p -> only(owners[p[1]]))
        append!(pairs, ((low, high, i) for (low, high) in sides))
    end
    return pairs
end

"""
    fill_film_layers(mesh, scene, film::VolumetricFilm, periodic) -> mesh

The mesh with every film layer of the scene filled by `film.layers` layers of prisms between
the opposite faces, each prism cut into triangles or tetrahedra.
"""
function fill_film_layers(mesh::DGGeometryMesh, scene::Scene{N}, film::VolumetricFilm, periodic) where {N}
    layers, points, cells = film_layers(scene, film), copy(mesh.points), copy(simplices(mesh))
    owners = face_owners(mesh)
    order(v) = sum(points[v] .* (1.0, 0.7548776662466927, 0.5698402909980532)[1:N])
    columns = Dict{Int,Vector{Int}}()                 # the points above each vertex of the face below, through the layer
    scene = with_images(scene, periodic)
    for (low, high, l) in film_faces(points, cells, owners, layers, scene.size, mesh.tags)
        film_medium(scene, map(v -> points[v], low), layers[l]; resolved = true)
        a, from, to = layers[l].axis, layers[l].lo, layers[l].hi
        for v in low
            get!(columns, v) do
                top = argmin(w -> sum(abs2(points[w][b] - points[v][b]) for b in 1:N if b != a), high)
                between = map(1:film.layers-1) do j
                    push!(points, Base.setindex(points[v], from + (to - from) * j / film.layers, a))
                    length(points)
                end
                [v; between; top]
            end
        end
        # The diagonals of the prisms follow one order of the points along a skew direction, so
        # that neighbours agree, also across a periodic end.
        sorted = sort(collect(low); by = order)
        for j in 1:film.layers, i in 1:N
            push!(cells, ntuple(c -> c ≤ i ? columns[sorted[c]][j] : columns[sorted[c - 1]][j + 1], N + 1))
        end
    end
    tags = mesh.tags
    tags === nothing || (tags = filled_tags(tags, scene, points, cells))
    return typeof(mesh)(points, cells; tags)
end

"The tags of a mesh whose last cells, without a region yet, fill the film layers."
function filled_tags(tags::MeshTags{N}, scene, points, cells) where {N}
    regions, names = copy(tags.regions), copy(tags.names)
    for cell in cells[length(regions)+1:end]
        name = medium_at(scene, ntuple(a -> sum(points[v][a] for v in cell) / (N + 1), N)).name
        id = findfirst(==(name), names)
        if id === nothing
            id = maximum(keys(names)) + 1
            names[id] = name
        end
        push!(regions, id)
    end
    keep(group) = !startswith(first(group), "film/")
    return MeshTags{N}(regions, names, filter(keep, tags.facet_ids), filter(keep, tags.facets))
end

"""
    FilmReference(ref)

The face of the reference element `ref` as an element of the film, the same for every face:

- `D`: its derivative matrices, Nfp × Nfp × (D − 1), along the coordinates of the face;
- `edge_nodes`: the nodes on its edges, one edge after the other (in 2D its two end nodes);
- `lift`: M⁻¹ times the mass matrix `edge_mass` of each edge, for an edge of length 1, with
  M = `mass`, the mass matrix of the face;
- `R`, `λ`, `L` = R⁻¹: the part R Diagonal(λ) L of the element's own lift that acts from the
  nodes of the face on themselves.
"""
struct FilmReference
    D::Array{Float64,3}
    edge_nodes::Vector{Int}
    edge_mass::Matrix{Float64}
    lift::Matrix{Float64}
    mass::Matrix{Float64}
    R::Matrix{Float64}
    λ::Vector{Float64}
    L::Matrix{Float64}
end

function FilmReference(ref)
    Nfp, mass = nface_nodes(ref), face_mass(ref)
    D, edges, edge_mass = face_derivatives(ref)
    E = zeros(Nfp, length(edges))
    columns = reshape(1:length(edges), size(edge_mass, 1), :)
    for c in eachcol(columns)
        E[edges[c], c] = edge_mass
    end
    G = ref.lift[ref.face_nodes[:, 1], 1:Nfp]
    # With M = CᵀC, C G C⁻¹ is symmetric.
    C = cholesky(Symmetric(mass)).U
    A = C * G / C
    F = eigen(Symmetric((A + A') / 2))
    return FilmReference(D, edges, edge_mass, mass \ E, mass, C \ F.vectors, F.values, F.vectors' * C)
end

"Derivative matrices, edge nodes and edge mass matrix of the reference face of a triangle, the interval [−1, 1]."
function face_derivatives(ref::ReferenceTriangle)
    nodes = ref.face_nodes[:, 1]                      # along r on the face s = −1
    return reshape(ref.Dr[nodes, nodes], length(nodes), length(nodes), 1), [1, length(nodes)], ones(1, 1)
end

"The same for the reference face of a tetrahedron, the triangle with the coordinates of vertices 2 and 3 of the face."
function face_derivatives(ref::ReferenceTetrahedron)
    nodes = ref.face_nodes[:, 4]                      # on the face t = 0, whose coordinates are r and s
    along(i, j, k) = sort!(findall(<(1e-12), ref.L[nodes, k]); by = n -> ref.L[nodes[n], j])
    first_edge = along(1, 2, 3)
    s = 2 .* ref.L[nodes[first_edge], 2] .- 1
    V = [jacobi(x, 0, 0, j) for x in s, j in 0:ref.N]
    return cat(ref.Dr[nodes, nodes], ref.Ds[nodes, nodes]; dims = 3),
           [first_edge; along(2, 3, 1); along(3, 1, 2)], inv(V * V') ./ 2
end

"""
    FilmMesh

The film elements of a DG mesh in internal units, one for each pair of opposite faces on the
two sides (− below, + above) of a film layer. Components along the normal n and the tangents
t₁, t₂ of the film are numbered 1, 2, 3: the axes `axis`, `axis` + 1 and `axis` + 2, taken
cyclically. In 2D the tangent along z has no derivative.

- `ref`: the [`FilmReference`](@ref); the nodes are those of the face below, in its order;
- `element`, `face` (2 × F): the elements below and above, and their faces on the film;
- `node` (Nfp × 2 × F): position of each film node among the nodes of these faces;
- `thickness`, `medium`: of each film element, the medium as an index in `media`;
- `gradient` (2 × (D − 1) × F): ∂/∂t_b = Σ_a gradient[b, a] ∂/∂ξ_a; `area`: size of the
  face over that of the reference face;
- `edge_normal` (2 × D × F), `edge_scale` (D × F): normal of each edge in the plane, out of
  the element, and size of the edge over `area`;
- `exterior`: for each edge node, the linear index n + 6Nfp (e′ − 1) of the matching node of
  the neighbouring film element e′ in an (Nfp, 6, F) array; at the ends of the scene 0 for a
  conductor and −1 for an absorbing boundary.
"""
struct FilmMesh
    ref::FilmReference
    axis::Int
    element::Matrix{Int}
    face::Matrix{Int}
    node::Array{Int,3}
    thickness::Vector{Float64}
    medium::Vector{Int}
    media::Vector{Medium}
    gradient::Array{Float64,3}
    area::Vector{Float64}
    edge_normal::Array{Float64,3}
    edge_scale::Matrix{Float64}
    exterior::Matrix{Int}
end

Base.length(f::FilmMesh) = length(f.area)

"The media of a DG mesh: those of its elements and of its film elements."
mesh_media(m::AbstractDGMesh) = m.film === nothing ? m.media : unique([m.media; m.film.media])

"The vertices of face f of element k, in the order of its nodes."
face_vertices(m::AbstractDGMesh, k, f) = map(i -> simplices(m.mesh)[k][i], simplex_faces(m.mesh)[f])

"The edges of a face with vertices v, as sorted vertices, in the order of `FilmReference`. In 2D: its ends."
face_edges(v::NTuple{2,Int}) = ((v[1],), (v[2],))
face_edges(v::NTuple{3,Int}) = (minmax(v[1], v[2]), minmax(v[2], v[3]), minmax(v[3], v[1]))

"""
    film_mesh!(m, scene, layers, pairs, owners, units) -> FilmMesh

The film elements between the `pairs` of faces of the mesh `m` ([`film_faces`](@ref)), whose
`exterior` nodes become the nodes themselves: only the film acts there.
"""
function film_mesh!(m::AbstractDGMesh{D}, scene, layers, pairs, owners, units) where {D}
    ref, Nfp, x = m.ref, nface_nodes(m.ref), coordinates(m)
    axis, stride, L₀ = layers[1].axis, ncomponents(m) * m.npad, unit_scale(units, Length())
    tol = 1e-8 * maximum(scene.size) / L₀
    node(k, f, i) = ntuple(a -> x[a][ref.face_nodes[i, f], k], D)
    elements, faces, nodes, thickness, media = NTuple{2,Int}[], NTuple{2,Int}[], Matrix{Int}[], Float64[], Medium[]
    edges = Dict{NTuple{D - 1,Int},Vector{NTuple{2,Int}}}()                 # (film element, its edge)
    for (low, high, l) in pairs
        (k⁻, f⁻), (k⁺, f⁺) = only(owners[low]), only(owners[high])
        for k in (k⁻, k⁺)
            m.curved_id[k] == 0 || throw(ArgumentError(
                "element $k has a curved side and a face on $(layers[l]): a sheet film needs straight elements on both " *
                "sides, so a Sphere or a Cylinder cannot touch it yet. VolumetricFilm can take it"))
        end
        d = (layers[l].hi - layers[l].lo) / L₀
        across(ζ) = ntuple(a -> a == axis ? ζ * d : 0.0, D)
        match = map(1:Nfp) do i
            p = node(k⁻, f⁻, i) .+ across(1)
            δ, j = findmin(j -> maximum(abs, node(k⁺, f⁺, j) .- p), 1:Nfp)
            δ < tol || error("the nodes of elements $k⁻ and $k⁺ on the two sides of $(layers[l]) do not match")
            j
        end
        here = something(film_medium(scene, map(v -> m.mesh.points[v], low), layers[l]))
        for (k, f) in ((k⁻, f⁻), (k⁺, f⁺)), i in 1:Nfp
            m.exterior[(f - 1) * Nfp + i, k] = ref.face_nodes[i, f] + stride * (k - 1)
        end
        push!(elements, (k⁻, k⁺))
        push!(faces, (f⁻, f⁺))
        push!(nodes, [1:Nfp match])
        push!(thickness, d)
        push!(media, here)
        for (s, edge) in enumerate(face_edges(face_vertices(m, k⁻, f⁻)))
            push!(get!(() -> NTuple{2,Int}[], edges, edge), (length(elements), s))
        end
    end
    film = FilmReference(ref)
    geometry = map(eachindex(elements)) do e
        v = face_vertices(m, elements[e][1], faces[e][1])
        film_geometry(map(i -> ntuple(b -> (a = mod1(axis + b, 3); a ≤ D ? m.mesh.points[i][a] / L₀ : 0.0), 2), v))
    end
    table = sort!(unique(media); by = md -> md.name)
    return FilmMesh(film, axis, stack(elements), stack(faces), stack(nodes), thickness, [findfirst(==(md), table) for md in media], table,
                    stack(g.gradient for g in geometry), [g.area for g in geometry],
                    stack(g.normal for g in geometry), stack(g.scale for g in geometry),
                    film_exterior(m, scene, film, elements, faces, edges, L₀))
end

"""
    film_geometry(p) -> (; gradient, area, normal, scale)

The geometric factors of a film element whose face has the vertices `p`, each given by its
coordinates along t₁ and t₂.
"""
function film_geometry(p::NTuple{2})
    τ = collect(p[2] .- p[1]) ./ 2
    h = norm(τ)
    return (gradient = reshape(τ ./ h^2, 2, 1), area = h, normal = [-τ τ] ./ h, scale = [1 / h, 1 / h])
end
function film_geometry(p::NTuple{3})
    A = hcat(collect(p[2] .- p[1]), collect(p[3] .- p[1]))
    det = A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1]
    gradient = [A[2, 2] -A[2, 1]; -A[1, 2] A[1, 1]] ./ det
    normal, scale = zeros(2, 3), zeros(3)
    for (s, (i, j, k)) in enumerate(((1, 2, 3), (2, 3, 1), (3, 1, 2)))
        τ, inward = p[j] .- p[i], p[k] .- p[i]
        h = hypot(τ...)
        ν = (τ[2], -τ[1]) ./ h
        normal[:, s] .= ν[1] * inward[1] + ν[2] * inward[2] > 0 ? .-ν : ν
        scale[s] = h / abs(det)
    end
    return (; gradient, area = abs(det), normal, scale)
end

"The `exterior` nodes of a [`FilmMesh`](@ref), from the film elements at each edge, with conductors at the ends of the scene."
function film_exterior(m::AbstractDGMesh{D}, scene, film, elements, faces, edges, L₀) where {D}
    ref, x, Nfp = m.ref, coordinates(m), nface_nodes(m.ref)
    Ne = length(film.edge_nodes) ÷ D
    axis_size = scene.size ./ L₀
    tol = 1e-8 * maximum(axis_size)
    exterior = zeros(Int, length(film.edge_nodes), length(elements))
    nodes(s) = @view film.edge_nodes[(s - 1) * Ne + 1:s * Ne]
    position(e, n) = ntuple(a -> x[a][ref.face_nodes[n, faces[e][1]], elements[e][1]], D)
    centre(e, s) = ntuple(a -> sum(position(e, n)[a] for n in nodes(s)) / Ne, D)
    function connect!(e, s, e2, s2, shift)
        for (l, n) in enumerate(nodes(s))
            δ, j = findmin(n2 -> maximum(abs, position(e2, n2) .- position(e, n) .- shift), nodes(s2))
            δ < tol || error("the nodes on the edge shared by film elements $e and $e2 do not match")
            exterior[(s - 1) * Ne + l, e] = nodes(s2)[j] + 6Nfp * (e2 - 1)
        end
    end
    ends = NTuple{2,Int}[]
    for sides in values(edges)
        if length(sides) == 1
            push!(ends, only(sides))
            continue
        end
        (e, s), (e2, s2) = sides
        connect!(e, s, e2, s2, map(zero, axis_size))
        connect!(e2, s2, e, s, map(zero, axis_size))
    end
    # Edges at the two ends of a periodic axis.
    for (e, s) in ends
        c = centre(e, s)
        for a in 1:D, (from, to) in ((0.0, axis_size[a]), (axis_size[a], 0.0))
            m.periodic[a] && abs(c[a] - from) < tol || continue
            shift = ntuple(b -> b == a ? to - from : 0.0, D)
            i = findfirst(p -> maximum(abs, centre(p...) .- c .- shift) < tol, ends)
            isnothing(i) && error("film element $e has no partner across the periodic axis :$(AXIS_NAMES[a])")
            connect!(e, s, ends[i]..., shift)
        end
    end
    return exterior
end

"The number of nodes on an edge of a film element."
nedge_nodes(f::FilmMesh) = size(f.ref.edge_mass, 1)

"The film element across edge s of film element e, or the code of an end of the film layer: 0 for a conductor, −1 for an absorbing one."
function neighbour(f::FilmMesh, e, s)
    i = f.exterior[(s - 1) * nedge_nodes(f) + 1, e]
    return i ≤ 0 ? i : (i - 1) ÷ (6 * size(f.node, 1)) + 1
end

"""
    films_inside(m, inside, place) -> Vector{Bool}

Which film elements of a DG mesh belong to the region of the elements marked `inside`: those
between two elements of it. Throws an `ArgumentError`, which names the `place`, if one lies
between an element inside and one outside.
"""
function films_inside(m::AbstractDGMesh, inside, place)
    m.film === nothing && return Bool[]
    return map(eachcol(m.film.element)) do (k⁻, k⁺)
        inside[k⁻] == inside[k⁺] || throw(ArgumentError(
            "$place passes through a film from one side to the other: keep it at least one element away from the film, " *
            "or cross the film where the faces of the mesh on both sides follow it"))
        inside[k⁻]
    end
end

"The edges (film element, edge) through which energy can leave the film elements marked `inside`."
surface_edges(f::FilmMesh, inside) =
    [(e, s) for e in findall(inside) for s in axes(f.edge_scale, 1) if (e2 = neighbour(f, e, s); e2 < 0 || (e2 > 0 && !inside[e2]))]

"Throw if the point r (m) lies in a film layer of the mesh, where there is no element for the `what` there."
function check_film_gap(m::AbstractDGMesh, units, r, what)
    f = m.film
    f === nothing && return nothing
    x, mid = internal(units, r[f.axis], Length()), film_positions(m)[f.axis]
    any(e -> abs(x - mid[1, e]) < f.thickness[e] / 2 * (1 - 1e-6), 1:length(f)) && throw(ArgumentError(
        "$what at ($(join(format_length.(r), ", "))) lies in a film layer, where NodalDGTD with SheetFilmGSTC has no element; " *
        "move it beside the film"))
    return nothing
end

"The nodes of the film elements in the mid-plane of the film (internal units), an Nfp × F matrix for each axis."
function film_positions(m::AbstractDGMesh, f::FilmMesh = something(m.film))
    return map(enumerate(coordinates(m))) do (a, x)
        [x[m.ref.face_nodes[i, f.face[1, e]], f.element[1, e]] + (a == f.axis ? f.thickness[e] / 2 : 0.0)
         for i in 1:nface_nodes(m.ref), e in 1:length(f)]
    end
end
