# Ports: the planes where a ModeSource launches a guided mode and an SParameterMonitor
# measures the modes that arrive.
#
# A port is a set of element faces in one plane. Where a film of `SheetFilmGSTC` crosses the
# plane, the mesh has a gap, and edges of film elements close it. The modes are computed with
# the film resolved: the cross-section gets elements of its own in the gap. A film element
# holds the mean of a field over the thickness and its slope, so each film edge counts as two
# more items of the port, next to its faces.

"""
    ModePort(; position, axis = :x, direction = 1, modes = 1, window = nothing, index = nothing)

The cross-section of a waveguide in the plane `axis` = `position` (m), for a
[`ModeSource`](@ref) and an [`SParameterMonitor`](@ref). Both use the guided modes of the
materials the plane cuts, with the full permittivity tensor of a magnetized medium, so modes
that run in opposite directions may differ.

- `direction`: +1 if the device lies on the side of larger coordinates, −1 if it lies on the
  other side. A mode enters the device along `direction` and leaves it the other way.
- `modes`: how many modes to use, those whose effective index is closest to `index`. The
  default `index` is the largest refractive index of a transparent medium in the port, which
  puts the fundamental mode first.
- `window = (from, to)`: the part of the plane that belongs to the port, two opposite corners
  with one coordinate (m) for each axis across the guide, numbers in 2D. By default the port
  reaches across the scene, up to the absorbing layers.

The guide must go on unchanged on both sides of the port. A thin film along the guide may
cross the port, as a [`SheetFilmGSTC`](@ref) too. The port ends at a conductor, at a periodic
axis or, elsewhere, where the field is taken as zero: leave enough room for the mode to decay.
[`GmshMesher`](@ref) places element faces in the plane; a mesh of your own must have them
there. [`guided_modes`](@ref) returns the modes.
"""
struct ModePort
    position::Float64
    axis::Int
    direction::Int
    modes::Int
    window::Union{Nothing,NTuple{2,Vector{Float64}}}
    index::Union{Nothing,Float64}
end

function ModePort(; position, axis::Symbol = :x, direction = 1, modes = 1, window = nothing, index = nothing)
    direction in (1, -1) || throw(ArgumentError("the direction of a ModePort is +1 or -1; got $direction"))
    modes ≥ 1 || throw(ArgumentError("a ModePort needs at least one mode; got $modes"))
    index === nothing || index > 0 || throw(ArgumentError("the index of a ModePort must be positive; got $index"))
    corner(v) = v isa Tuple || v isa AbstractVector ? Float64[to_si(x, Length()) for x in v] : [to_si(v, Length())]
    w = window === nothing ? nothing : (corner(window[1]), corner(window[2]))
    w === nothing || length(w[1]) == length(w[2]) && all(w[1] .< w[2]) ||
        throw(ArgumentError("the window of a ModePort is (from, to) with from < to along each axis across the guide"))
    return ModePort(to_si(position, Length()), axis_index(axis), Int(direction), Int(modes), w, index)
end

Base.:(==)(a::ModePort, b::ModePort) = all(f -> getfield(a, f) == getfield(b, f), fieldnames(ModePort))
Base.hash(p::ModePort, h::UInt) = foldr(hash, ntuple(f -> getfield(p, f), Val(fieldcount(ModePort))); init = hash(ModePort, h))
Base.show(io::IO, p::ModePort) = print(io, "ModePort at $(AXIS_NAMES[p.axis]) = $(format_length(p.position))")

"""
    PortFilm

The film elements that a port cuts: an edge of each lies in its plane.

- `edges`, `inner`, `order`: as `faces`, `inner` and `order` of the [`PortSection`](@ref), for
  the pairs (film element, edge);
- `mean`, `slope`, `moment`: the fields at the nodes of such an edge from those at the nodes
  of the elements that resolve the film in the cross-section (Ne × nodes of one strip). A film
  element takes the slope of the components along the film from its two surfaces, and that of
  the component along its normal from the first moment (terms/sheet_film.jl);
- `axis`: the normal of the film.
"""
struct PortFilm
    edges::Vector{NTuple{2,Int}}
    inner::Vector{NTuple{2,Int}}
    order::Matrix{Int}
    mean::Matrix{Float64}
    slope::Matrix{Float64}
    moment::Matrix{Float64}
    axis::Int
end

"""
    PortSection

A port on a DG mesh. Its items are its faces, then the mean and then the slope of the fields
in each film edge.

- `faces`: (element, face) of the faces, seen from outside the device; `inner`: the same faces
  seen from the device; node l of `inner[j]` is node `order[l, j]` of `faces[j]`;
- `film`: the [`PortFilm`](@ref), or `nothing`;
- `mass`: the mass matrix of each item. A film edge has fewer nodes than a face: the rest of
  its rows are zero;
- `position`: of the nodes of the faces, along the axes across the guide (nodes × axes × faces);
- `section`: the [`CrossSection`](@ref) in which the modes are computed, with the `media`.
"""
struct PortSection
    port::ModePort
    faces::Vector{NTuple{2,Int}}
    inner::Vector{NTuple{2,Int}}
    order::Matrix{Int}
    film::Union{Nothing,PortFilm}
    mass::Vector{Matrix{Float64}}
    position::Array{Float64,3}
    section::CrossSection
    media::Vector{Medium}
    magnetization::NTuple{3,Float64}
    units::OpticalUnits
end

"The barycentric coordinates of the nodes of face f of the reference element, nodes × corners."
face_coordinates(ref::ReferenceTriangle, f) = (t = lobatto_points(ref.N); [(1 .- t) ./ 2 (1 .+ t) ./ 2])
face_coordinates(ref::ReferenceTetrahedron, f) = ref.L[ref.face_nodes[:, f], collect(TET_FACES[f])]

function PortSection(port::ModePort, m::AbstractDGMesh{D}, ctx) where {D}
    (; units, model) = ctx
    a, size, across = port.axis, model.scene.size, [t for t in 1:D if t != port.axis]
    check_port(port, model, m)
    faces, inner = port_faces(port, m, model, units)
    # All faces get the corners in the order of the first one, so that they share the basis.
    λ = face_coordinates(m.ref, 1)
    all(f -> face_coordinates(m.ref, f) ≈ λ, 1:D+1) || error("the faces of the reference element have different nodes")
    x = coordinates(m)
    positions = [reduce(hcat, (x[t][m.ref.face_nodes[:, f], k] for t in across)) for (k, f) in faces]
    mass = [port_face_mass(m, k, f) for (k, f) in faces]
    media, media_index = m.film === nothing ? (m.media, md -> md) : port_media(m)
    medium = [m.medium[k] for (k, _) in faces]
    film = port_film(port, m, model, units, λ)
    if film !== nothing
        f = something(m.film)
        for (e, s) in film.edges
            append!(positions, strip_elements(m, e, s, across, λ))
            append!(medium, fill(media_index(f.medium[e]), D - 1))
        end
        for part in 0:1, (e, s) in film.edges
            push!(mass, padded(edge_area(f, e, s, part) .* f.ref.edge_mass, nface_nodes(m.ref), nface_nodes(m.ref)))
        end
    end
    L = Tuple(internal(units, size[t], Length()) for t in across)
    section = CrossSection(a, D, positions, medium, λ, L, Tuple(m.periodic[t] for t in across),
                           [conducting_ends(m, t) for t in across]; degree = m.ref.N + 1)
    return PortSection(port, faces, inner, matching_nodes(m, faces, inner), film, mass, stack(positions[1:length(faces)]), section,
                       media, something(magnetization(all_terms(model)), (0.0, 0.0, 0.0)), units)
end

function check_port(port::ModePort, model, m::AbstractDGMesh{D}) where {D}
    a, x₀ = port.axis, port.position
    a ≤ D || throw(ArgumentError("a ModePort along :$(AXIS_NAMES[a]) needs a scene with that axis"))
    m.periodic[a] && throw(ArgumentError("the $port lies on a periodic axis; end the guide with a CPML"))
    0 < x₀ < model.scene.size[a] || throw(ArgumentError("the $port must lie inside the scene"))
    inside_cpml(model, m, a, x₀) && throw(ArgumentError("the $port lies inside a CPML layer; move it out"))
    port.window === nothing || length(port.window[1]) == D - 1 || throw(ArgumentError(
        "the window of a ModePort in a $(D)D scene needs $(D - 1) coordinate$(D == 2 ? "" : "s") at each corner"))
    return nothing
end

layer_message(port) = "the $port touches an absorbing layer: keep it at least one element away from a layer across the guide, " *
                      "and let the faces of the mesh follow a layer along it"

"Whether the point x (m, one coordinate for each axis of the scene) lies in the window of a port."
in_window(port::ModePort, x) = port.window === nothing ||
    all(((i, t),) -> port.window[1][i] < x[t] < port.window[2][i], enumerate(t for t in eachindex(x) if t != port.axis))

"The faces of a port as (element, face): seen from outside the device, and from the device."
function port_faces(port::ModePort, m::AbstractDGMesh{D}, model, units) where {D}
    a, x, L = port.axis, coordinates(m), model.scene.size
    x₀ = internal(units, port.position, Length())
    centre(k, f) = map(c -> si(units, sum(@view c[m.ref.face_nodes[:, f], k]) / nface_nodes(m.ref), Length()), x)
    before = filter(plane_faces(m, a, x₀, internal(units, L[a], Length()))) do (k, f)
        in_window(port, centre(k, f)) && !(inside_layer(model, m, k, units) && inside_layer(model, m, neighbour(m, k, f), units))
    end
    isempty(before) && throw(ArgumentError("the $port has no element faces; check its position and window"))
    tol = 1e-6 * internal(units, maximum(L), Length())
    for (k, f) in before
        all(n -> abs(x[a][n, k] - x₀) < tol, @view m.ref.face_nodes[:, f]) || throw(ArgumentError(
            "the mesh has no element faces in the plane of the $port: use GmshMesher, or put faces there"))
        k2 = neighbour(m, k, f)
        m.medium[k] == m.medium[k2] || throw(ArgumentError(
            "the guide changes at the $port: $(m.media[m.medium[k]].name) lies on one side and $(m.media[m.medium[k2]].name) on the other"))
        (inside_layer(model, m, k, units) || inside_layer(model, m, k2, units)) && throw(ArgumentError(layer_message(port)))
    end
    beyond = [across_face(m, k, f) for (k, f) in before]
    return port.direction > 0 ? (before, beyond) : (beyond, before)
end

"The media of the elements and films of a mesh, and the index among them of medium i of the films."
function port_media(m::AbstractDGMesh)
    media = mesh_media(m)
    return media, i -> findfirst(==(m.film.media[i]), media)
end

"The [`PortFilm`](@ref) of a port, or nothing if it crosses no film. λ: the nodes of a face."
function port_film(port::ModePort, m::AbstractDGMesh{D}, model, units, λ) where {D}
    f = m.film
    f === nothing && return nothing
    a, L = port.axis, model.scene.size
    in_layer, x, Ne = films_in_layer(model, m, units), film_positions(m), nedge_nodes(f)
    centre(e, s) = ntuple(t -> si(units, sum(x[t][n, e] for n in edge_nodes(f, s)) / Ne, Length()), D)
    before = filter(plane_edges(m, a, internal(units, port.position, Length()), internal(units, L[a], Length()), in_layer)) do (e, s)
        in_window(port, centre(e, s))
    end
    isempty(before) && return nothing
    for (e, s) in before
        e2 = neighbour(f, e, s)
        f.medium[e] == f.medium[e2] || throw(ArgumentError(
            "the film changes at the $port: $(f.media[f.medium[e]].name) lies on one side and $(f.media[f.medium[e2]].name) on the other"))
        (in_layer[e] || in_layer[e2]) && throw(ArgumentError(layer_message(port)))
    end
    beyond = map(((e, s),) -> across_edge(f, e, s), before)
    edges, inner = port.direction > 0 ? (before, beyond) : (beyond, before)
    order = zeros(Int, Ne, length(edges))
    for (j, ((e, s), (_, s2))) in enumerate(zip(edges, inner)), l in 1:Ne
        node = mod1(f.exterior[(s - 1) * Ne + l, e], 6 * size(f.node, 1))
        order[findfirst(==(node), edge_nodes(f, s2)), j] = l
    end
    return PortFilm(edges, inner, order, strip_projection(edge_parameters(f, film_positions(m)), λ)..., f.axis)
end

"The nodes of edge s of a film element."
edge_nodes(f::FilmMesh, s) = @view f.ref.edge_nodes[(s - 1) * nedge_nodes(f) + 1:s * nedge_nodes(f)]

"The (film element, edge) on the other side of edge s of film element e."
function across_edge(f::FilmMesh, e, s)
    Ne, n = nedge_nodes(f), 6 * size(f.node, 1)
    nodes = sort!([mod1(f.exterior[(s - 1) * Ne + l, e], n) for l in 1:Ne])
    return neighbour(f, e, s), only(g for g in axes(f.edge_scale, 1) if sort(edge_nodes(f, g)) == nodes)
end

"The place of the nodes of an edge of a film element along it, from 0 to 1. In 2D the edge is a point."
function edge_parameters(f::FilmMesh, positions)
    nodes = edge_nodes(f, 1)
    length(nodes) == 1 && return [0.0]
    distance(n) = sqrt(sum(x -> (x[n, 1] - x[first(nodes), 1])^2, positions))
    return [distance(n) / distance(last(nodes)) for n in nodes]
end

"""
    strip_elements(m, e, s, across, λ) -> positions

The strip between the two surfaces of a film, on edge s of film element e, as elements of a
cross-section with the axes `across`: one interval, or two triangles that share the diagonal
from its first corner. The positions of their nodes (nodes × axes), at the barycentric
coordinates λ.
"""
function strip_elements(m::AbstractDGMesh{D}, e, s, across, λ) where {D}
    f, x = m.film, film_positions(m)
    nodes, d = edge_nodes(f, s), f.thickness[e]
    corner(n, ζ) = [x[t][n, e] + (t == f.axis ? ζ * d : 0.0) for t in across]
    A⁻, A⁺, B⁻, B⁺ = corner(first(nodes), -0.5), corner(first(nodes), 0.5), corner(last(nodes), -0.5), corner(last(nodes), 0.5)
    parts = D == 2 ? [[A⁻, A⁺]] : [[A⁻, B⁻, B⁺], [A⁻, B⁺, A⁺]]
    return [λ * permutedims(stack(corners)) for corners in parts]
end

"""
    strip_projection(places, λ) -> (mean, slope, moment)

The matrices of a [`PortFilm`](@ref) for an edge with nodes at the `places` between its ends (0
to 1), from the values at the nodes λ of each of the [`strip_elements`](@ref).
"""
function strip_projection(places, λ)
    Nfp, corners = size(λ)
    N = simplex_degree(Nfp, corners)
    # The basis of the strip at the height h (0 to 1) above the lower surface, at the place s along it.
    function basis(s, h)
        corners == 2 && return vec(lagrange_basis(N, λ, [1-h h])[1])
        row = zeros(2Nfp)
        h ≤ s ? (row[1:Nfp] = lagrange_basis(N, λ, [1-s s-h h])[1]) : (row[Nfp+1:2Nfp] = lagrange_basis(N, λ, [1-h s h-s])[1])
        return row
    end
    t, w = gauss_jacobi(N + 2, 0, 0)
    mean, slope, moment = (zeros(length(places), (corners - 1) * Nfp) for _ in 1:3)
    for (l, s) in enumerate(places)
        for (from, to) in (corners == 2 ? ((0.0, 1.0),) : ((0.0, s), (s, 1.0))), q in eachindex(t)
            to > from || continue
            h, weight = from + (to - from) * (1 + t[q]) / 2, (to - from) * w[q] / 2
            φ = basis(s, h)
            mean[l, :] .+= weight .* φ
            moment[l, :] .+= 12 * weight * (h - 0.5) .* φ
        end
        slope[l, :] = basis(s, 1.0) - basis(s, 0.0)
    end
    return mean, slope, moment
end

"A field at the nodes of the elements of the cross-section (nodes × 3 × elements), on the items of the port."
function on_items(s::PortSection, X)
    film = s.film
    film === nothing && return X
    n, m, strips = length(s.faces), length(film.edges), length(s.section.across)
    Ne, Y = size(film.mean, 1), zeros(ComplexF64, size(X, 1), 3, n + 2length(film.edges))
    Y[:, :, 1:n] = @view X[:, :, 1:n]
    for j in 1:m, c in 1:3
        x = vec(X[:, c, n + strips * (j - 1) + 1:n + strips * j])
        Y[1:Ne, c, n + j] = film.mean * x
        Y[1:Ne, c, n + m + j] = (c == film.axis ? film.moment : film.slope) * x
    end
    return Y
end

"The (element, face) on the other side of face f of element k."
function across_face(m::AbstractDGMesh, k, f)
    Nfp, stride = nface_nodes(m.ref), ncomponents(m) * m.npad
    k2 = neighbour(m, k, f)
    nodes = sort!([mod1(Int(m.exterior[(f - 1) * Nfp + l, k]), stride) for l in 1:Nfp])
    return k2, only(g for g in axes(m.ref.face_nodes, 2) if sort(m.ref.face_nodes[:, g]) == nodes)
end

"For each node of the faces `inner`, which node of the matching face in `faces` it is."
function matching_nodes(m::AbstractDGMesh, faces, inner)
    Nfp, stride = nface_nodes(m.ref), ncomponents(m) * m.npad
    order = zeros(Int, Nfp, length(faces))
    for (j, ((k, f), (_, g))) in enumerate(zip(faces, inner)), l in 1:Nfp
        node = mod1(Int(m.exterior[(f - 1) * Nfp + l, k]), stride)
        order[findfirst(==(node), @view m.ref.face_nodes[:, g]), j] = l
    end
    return order
end

"Whether the scene ends at a conductor on the low and the high side of the axis t."
function conducting_ends(m::AbstractDGMesh{D}, t) where {D}
    x = coordinates(m)[t]
    lo, hi = extrema(x)
    at_end(k, f, X) = all(n -> abs(x[n, k] - X) < 1e-7 * (hi - lo), @view m.ref.face_nodes[:, f])
    codes(X) = [neighbour(m, k, f) for k in 1:nelements(m) for f in 1:D+1 if neighbour(m, k, f) ≤ 0 && at_end(k, f, X)]
    return all(==(0), codes(lo)), all(==(0), codes(hi))
end

"The mass matrix of face f of element k, whose edges may be curved."
function port_face_mass(m::AbstractDGMesh{D}, k, f) where {D}
    c, Nfq = m.curved_id[k], length(face_weights(m.ref))
    sJ = c == 0 ? fill(m.fscale[f, k] * m.J[k], Nfq) : m.sJq[(f - 1) * Nfq + 1:f * Nfq, c]
    return m.ref.Vf' * Diagonal(face_weights(m.ref) .* sJ) * m.ref.Vf
end

"The permittivity tensor of each medium at the frequency ω (internal units)."
function port_permittivity(s::PortSection, ω)
    ω_si = ω * unit_scale(s.units, Rate())
    return [permittivity(md, ω_si, s.magnetization) for md in s.media]
end

"The largest refractive index of the transparent media (Re ε > 0, loss tangent below 0.1) in a port."
function core_index(s::PortSection, ε)
    transparent = [real(e[1, 1]) for e in ε[unique(s.section.medium)] if real(e[1, 1]) > 0 && abs(imag(e[1, 1])) < 0.1 * real(e[1, 1])]
    isempty(transparent) && throw(ArgumentError("no medium in the $(s.port) is transparent: give it an `index` close to that of the mode"))
    return sqrt(maximum(transparent))
end

"""
    GuidedMode

A mode of a port at one frequency: β (internal units), its fields E and H and those of its
dual, E′ and H′, on the items of the port (nodes × 3 × items). ½ Re ∫ (E × H*) · â dA = ±1,
and ∫ (E × H′ − E′ × H) · â dA is 1 for the mode itself and 0 for the others.
"""
struct GuidedMode
    β::ComplexF64
    E::Array{ComplexF64,3}
    H::Array{ComplexF64,3}
    E′::Array{ComplexF64,3}
    H′::Array{ComplexF64,3}
end

"The mode times c: its dual, which measures it, gets the factor 1/c."
scaled(m::GuidedMode, c) = GuidedMode(m.β, c .* m.E, c .* m.H, m.E′ ./ c, m.H′ ./ c)

"Whether the modes of a port that run in opposite directions are mirror images, as they are without magnetization."
is_reciprocal(s::PortSection) = all(iszero, s.magnetization) || !any(i -> is_gyrotropic(s.media[i]), unique(s.section.medium))

"The mirror image of E times c across a plane normal to `axis`. That of H, an axial vector, is `mirrored(H, axis, -1)`."
mirrored(E, axis, c = 1) = (F = c .* E; F[:, axis, :] .*= -1; F)
mirrored(m::GuidedMode, axis) = GuidedMode(-m.β, mirrored(m.E, axis), mirrored(m.H, axis, -1), mirrored(m.E′, axis, -1), mirrored(m.H′, axis))

"The amplitude of a mode in the fields E, H on the items of its port."
amplitude(s::PortSection, m::GuidedMode, E, H) = reaction(E, H, m.E′, m.H′, s.port.axis, s.mass)

"""
    guided_modes(s::PortSection, ω, direction; count, near = nothing) -> Vector{GuidedMode}

The `count` modes of a port that run along ±`axis` for `direction` = ±1, at the frequency ω
(internal units), in the order of the distance of β from the target: the core index of the
port, or `near`.
"""
function guided_modes(s::PortSection, ω, direction; count, near = nothing)
    cs, ε = s.section, port_permittivity(s, ω)
    used = unique(cs.medium)
    η = [i in used ? inv(ε[i]) : zero(ε[i]) for i in eachindex(ε)]
    index = s.port.index === nothing ? core_index(s, ε) : s.port.index
    # A little beyond the target, where the matrix is regular even if the target is the β of a mode, as in an empty guide.
    σ = (1 + 1e-3) * (near === nothing ? direction * ω * index : near)
    # The solutions H = ∇φ lie at half the lowest index of a dielectric or below, away from the guided modes.
    dielectrics = [real(ε[i][1, 1]) for i in used if real(ε[i][1, 1]) > 0]
    weight = 4 / (isempty(dielectrics) ? 1.0 : minimum(dielectrics))
    (A₀, A₁, A₂), free = mode_matrices(cs, ω, η, weight)
    Q₀, Q₁ = lu(A₀ + im * σ * A₁ + σ^2 * A₂), im * A₁ + 2σ * A₂
    Q₁ᵀ, A₂ᵀ, ηᵀ = sparse(transpose(Q₁)), sparse(transpose(A₂)), [Matrix(transpose(x)) for x in η]
    # Solutions with ∇ · H = 0, as (β, E, H, energy of ∇ · H); `sign` = −1 for the duals, which vary as e^{−iβx}.
    function solutions(solve, Q₁, A₂, η, sign, wanted)
        δ, U = nearest_modes(solve, Q₁, A₂, wanted)
        list = Tuple{ComplexF64,Array{ComplexF64,3},Array{ComplexF64,3},Float64}[]
        for j in eachindex(δ)
            u = zeros(ComplexF64, length(cs.components) * cs.nodes)
            u[free] = U[:, j]
            E, H, div = face_fields(cs, u, sign * (σ + δ[j]), ω, η)
            squares(x, e) = real(dot(x, s.mass[e], x))
            gradient = weight * sum(squares(view(div, :, e), e) for e in eachindex(s.faces))
            total = ω^2 * sum(squares(view(H, :, c, e), e) for c in 1:3 for e in eachindex(s.faces))
            gradient < 0.1 * total && push!(list, (σ + δ[j], on_items(s, E), on_items(s, H), gradient / total))
        end
        return list
    end
    wanted = count + 2
    while true
        wanted = min(wanted, length(free))
        modes = solutions(x -> Q₀ \ x, Q₁, A₂, η, 1, wanted)
        duals = is_reciprocal(s) ? [(β, mirrored(E, s.port.axis), mirrored(H, s.port.axis, -1), e) for (β, E, H, e) in modes] :
                solutions(x -> transpose(Q₀) \ x, Q₁ᵀ, A₂ᵀ, ηᵀ, -1, wanted)
        if min(length(modes), length(duals)) > count
            found = paired(s, modes, duals)
            length(found) ≥ count && return [normalized(s, m) for m in found[1:count]]
        end
        wanted == length(free) && throw(ArgumentError("the $(s.port) has fewer than $count modes"))
        wanted *= 2
    end
end

"""
    paired(s, modes, duals) -> Vector{GuidedMode}

Give each mode the dual that sees only it. Degenerate modes are first combined so that each
has its electric field along one axis as far as possible, the first across axis first.

Modes count as degenerate if the mesh cannot tell them apart. The energy of ∇ · H, over that of
ω²|H|², is zero in an exact mode and falls with the error of the mesh: in round and square
guides it was 4 to 40 times the fraction by which the mesh split β of the two polarizations.
"""
function paired(s::PortSection, modes, duals)
    (; port, mass) = s
    found = 1:min(length(modes), length(duals))
    table(; pairs...) = [reaction(modes[j][2], modes[j][3], duals[i][2], duals[i][3], port.axis, mass; pairs...) for i in found, j in found]
    N = table()
    # The last solutions may be half of a degenerate pair, whose dual is missing.
    regular(n) = n == 1 || cond(N[1:n, 1:n] ./ maximum(abs, N[1:n, 1:n]; dims = 2)) < 1e8
    degenerate(a, b) = abs(b[1] - a[1]) < max(a[4], b[4], 1e-7) * abs(a[1])
    n = something(findlast(regular, found))
    V = Matrix{ComplexF64}(I, n, n)
    i = 1
    while i ≤ n
        j = i
        while j < n && degenerate(modes[i], modes[j+1])
            j += 1
        end
        if j > i
            # The part of the reaction from E along the first axis across: 1 or 0 for a polarized mode.
            T = table(pairs = (port.axis == 2 ? (2, 1, -1) : (1, 2, 1),))
            F = eigen(N[i:j, i:j] \ T[i:j, i:j])
            V[i:j, i:j] = F.vectors[:, sortperm(F.values; by = real, rev = true)]
        end
        i = j + 1
    end
    W, V⁻¹ = inv(N[1:n, 1:n] * V), inv(V)
    β(j) = sum(V⁻¹[j, k] * modes[k][1] * V[k, j] for k in 1:n)
    combine(list, part, c) = sum(c[k] .* list[k][part] for k in 1:n)
    return [GuidedMode(β(j), combine(modes, 2, V[:, j]), combine(modes, 3, V[:, j]), combine(duals, 2, W[j, :]), combine(duals, 3, W[j, :]))
            for j in 1:n]
end

"""
    normalized(s, m) -> GuidedMode

The mode with ½ |Re ∫ (E × H*) · â dA| = 1 and a fixed phase: at the point where E across the
guide is largest, its largest component is real and positive.
"""
function normalized(s::PortSection, m::GuidedMode)
    a, across = s.port.axis, s.section.across
    power = real(reaction(m.E, zero(m.H), zero(m.E), conj.(m.H), a, s.mass)) / 2
    m = scaled(m, 1 / sqrt(abs(power)))
    E = [m.E[l, t, e] for l in axes(m.E, 1), e in eachindex(s.faces), t in across]
    strength = dropdims(maximum(abs, E; dims = 3); dims = 3)
    # Of several points with the same field, take the first one along the axes across.
    peak = argmin(I -> node_position(s, I), findall(>(0.999 * maximum(strength)), strength))
    v = E[peak, argmax(abs.(E[peak, :]))]
    return scaled(m, abs(v) / v)
end

"Warn if a mode has not decayed where its port ends away from a conductor."
function warn_unconfined(s::PortSection, m::GuidedMode)
    cs = s.section
    strength(l, e) = norm(view(m.E, l, :, e))
    at_end = maximum((strength(l, e) for e in eachindex(s.faces) for (l, n) in cs.element.corners if cs.node[n, e] in cs.open); init = 0.0)
    part = at_end / maximum(strength(l, e) for l in axes(m.E, 1), e in eachindex(s.faces))
    part > 0.01 && @warn "The mode at the $(s.port) still has $(round(100part; sigdigits = 2)) % of its largest field where the port ends. " *
                         "Give it more room: a wider scene or window."
    return nothing
end

"The place of node l of face e across the guide, on a coarse grid that hides rounding errors."
function node_position(s::PortSection, I)
    (l, e) = Tuple(I)
    return Tuple(round.(s.position[l, :, e]; digits = 6))
end

"""
    ModeBand

Modes of a port along one direction at a few frequencies, as polynomials of ω between them.
`modes[k][m]` is mode m at the frequency `ω[k]`; its phase follows that at the middle one.
"""
struct ModeBand
    ω::Vector{Float64}
    modes::Vector{Vector{GuidedMode}}
end

"The frequencies of a band: those of the list if there are at most `n`, or n Chebyshev points over it."
function band_frequencies(ω, n)
    list = sort!(unique(collect(Float64, ω)))
    length(list) ≤ n && return list
    lo, hi = extrema(list)
    return [(lo + hi) / 2 - (hi - lo) / 2 * cos((2k - 1) * π / (2n)) for k in 1:n]
end

function ModeBand(s::PortSection, ω, direction)
    middle, count = cld(length(ω), 2), s.port.modes
    modes = Vector{Vector{GuidedMode}}(undef, length(ω))
    modes[middle] = guided_modes(s, ω[middle], direction; count)
    for (range, step) in ((middle+1:length(ω), -1), (middle-1:-1:1, 1)), k in range
        last = modes[k + step]
        modes[k] = [followed(s, m, ω[k], ω[k] / ω[k + step], direction) for m in last]
    end
    return ModeBand(ω, modes)
end

"The band of the modes that run the other way, against those of `band` along `direction`."
reversed(s::PortSection, band::ModeBand, direction) =
    is_reciprocal(s) ? ModeBand(band.ω, [map(m -> mirrored(m, s.port.axis), modes) for modes in band.modes]) : ModeBand(s, band.ω, -direction)

"The mode at the frequency ω that continues the mode `m` of a frequency nearby, with the same phase."
function followed(s::PortSection, m::GuidedMode, ω, ratio, direction)
    found = guided_modes(s, ω, direction; count = s.port.modes + 1, near = m.β * ratio)
    c = [amplitude(s, m, x.E, x.H) for x in found]
    best = argmax(abs.(c))
    return scaled(found[best], abs(c[best]) / c[best])
end

"Mode m of a band at the frequency ω."
function (b::ModeBand)(m, ω)
    w = [prod((ω - b.ω[j]) / (b.ω[k] - b.ω[j]) for j in eachindex(b.ω) if j != k; init = 1.0) for k in eachindex(b.ω)]
    mix(f) = sum(w[k] .* getfield(b.modes[k][m], f) for k in eachindex(w))
    return GuidedMode(mix(:β), mix(:E), mix(:H), mix(:E′), mix(:H′))
end

"All ports of the sources and monitors of a model."
mode_ports(model) = [(p.port for p in model.sources if p isa ModeSource)...;
                     (port for m in model.monitors if m isa SParameterMonitor for port in m.ports)...]

guided_modes(::YeeWorkspace, ::ModePort; kwargs...) = throw(ArgumentError("YeeFDTD does not compute guided modes yet; use NodalDGTD"))

"""
    guided_modes(ws, port; wavelength, direction = port.direction) -> Vector

The modes of a [`ModePort`](@ref) at one `wavelength` (m), for a workspace of
[`NodalDGTD`](@ref): `port.modes` of them, that run along +`axis` or −`axis` for `direction` = ±1.
Each is a NamedTuple with

- `index`: the effective index, n = `direction` β c₀/ω for fields ∝ e^{i(βx − ωt)}. Im n > 0 if the
  mode decays along its way;
- `E` (V/m) and `H` (A/m): its complex fields at the nodes of the port, nodes × 3 × faces, for a
  power of 1 W (in 2D 1 W/m). Where E across the guide is largest, its largest component is
  real and positive;
- `position` (m): of these nodes, nodes × axes of the scene × faces.
"""
function guided_modes(ws::DGWorkspace, port::ModePort; wavelength, direction = port.direction)
    direction in (1, -1) || throw(ArgumentError("the direction of a mode is +1 or -1; got $direction"))
    (; units, mesh) = ws
    s = PortSection(port, mesh, (; units, ws.model))
    ω, n, D = 2π / internal(units, to_si(wavelength, Length()), Length()), length(s.faces), dimension(mesh)
    power = unit_scale(units, ElectricField()) * unit_scale(units, MagneticField()) * unit_scale(units, Length())^(D - 1)
    scale_E, scale_H = (unit_scale(units, x()) / sqrt(power) for x in (ElectricField, MagneticField))
    position = stack([si(units, c[i, k], Length()) for i in mesh.ref.face_nodes[:, f], c in coordinates(mesh)] for (k, f) in s.faces)
    return map(guided_modes(s, ω, direction; count = port.modes)) do m
        warn_unconfined(s, m)
        (; index = direction * m.β / ω, E = scale_E .* m.E[:, :, 1:n], H = scale_H .* m.H[:, :, 1:n], position)
    end
end
