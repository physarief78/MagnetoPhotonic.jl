# Ports on a DG mesh (ports/guided_modes.jl).
#
# A port is a set of element faces in one plane. Where a film of `SheetFilmGSTC` crosses the
# plane, the mesh has a gap, and edges of film elements close it. The modes are computed with
# the film resolved: the cross-section gets elements of its own in the gap. A film element
# holds the mean of a field over the thickness and its slope, so each film edge counts as two
# more items of the port, next to its faces.

"""
    PortFilm

The film elements that a port cuts: an edge of each lies in its plane.

- `edges`, `inner`, `order`: as `faces`, `inner` and `order` of the [`DGPortSection`](@ref), for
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
    DGPortSection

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
struct DGPortSection <: PortSection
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

function DGPortSection(port::ModePort, m::AbstractDGMesh{D}, ctx) where {D}
    (; units, model) = ctx
    a, size, across = port.axis, model.scene.size, [t for t in 1:D if t != port.axis]
    check_port(port, model, m, m.periodic)
    faces, inner = port_faces(port, m, model, units)
    # All faces get the corners in the order of the first one, so that they share the basis.
    λ = face_coordinates(m.ref, 1)
    all(f -> face_coordinates(m.ref, f) ≈ λ, 1:D+1) || error("the faces of the reference element have different nodes")
    x = coordinates(m)
    positions = [stack(x[t][m.ref.face_nodes[:, f], k] for t in across) for (k, f) in faces]        # nodes × axes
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
    return DGPortSection(port, faces, inner, matching_nodes(m, faces, inner), film, mass, stack(positions[1:length(faces)]), section,
                       media, port_magnetization(model, media[unique(medium)], port), units)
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
function on_items(s::DGPortSection, X)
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

used_media(s::DGPortSection) = unique(s.section.medium)

reaction(s::DGPortSection, mode, dual; kwargs...) = reaction(mode[2], mode[3], dual[2], dual[3], s.port.axis, s.mass; kwargs...)
amplitude(s::DGPortSection, m::GuidedMode, E, H) = reaction(E, H, m.E′, m.H′, s.port.axis, s.mass)
overlap(s::DGPortSection, m::GuidedMode, x::GuidedMode) = amplitude(s, m, x.E, x.H)
mode_power(s::DGPortSection, m::GuidedMode, ω) = real(reaction(m.E, zero(m.H), zero(m.E), conj.(m.H), s.port.axis, s.mass)) / 2

port_area(s::DGPortSection) = sum(sum, s.mass)

"The permittivity tensor of each medium at the frequency ω (internal units)."
function port_permittivity(s::DGPortSection, ω)
    ω_si = ω * unit_scale(s.units, Rate())
    return [permittivity(md, ω_si, s.magnetization) for md in s.media]
end

function mode_solutions(s::DGPortSection, ω, direction, near)
    cs, ε, used = s.section, port_permittivity(s, ω), used_media(s)
    η = [i in used ? inv(ε[i]) : zero(ε[i]) for i in eachindex(ε)]
    index = s.port.index
    index === nothing && (index = core_index(s.port, [ε[i][1, 1] for i in used]))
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
    function both(wanted)
        modes = solutions(x -> Q₀ \ x, Q₁, A₂, η, 1, wanted)
        duals = is_reciprocal(s) ? [(β, mirrored(E, s.port.axis), mirrored(H, s.port.axis, -1), e) for (β, E, H, e) in modes] :
                solutions(x -> transpose(Q₀) \ x, Q₁ᵀ, A₂ᵀ, ηᵀ, -1, wanted)
        return modes, duals
    end
    return both, length(free)
end

function peak_value(s::DGPortSection, m::GuidedMode)
    E = [m.E[l, t, e] for l in axes(m.E, 1), e in eachindex(s.faces), t in s.section.across]
    strength = dropdims(maximum(abs, E; dims = 3); dims = 3)
    # Of several points with the same field, take the first one along the axes across.
    peak = argmin(I -> node_position(s, I), findall(>(0.999 * maximum(strength)), strength))
    return E[peak, argmax(abs.(E[peak, :]))]
end

"The place of node l of face e across the guide, on a coarse grid that hides rounding errors."
function node_position(s::DGPortSection, I)
    (l, e) = Tuple(I)
    return Tuple(round.(s.position[l, :, e]; digits = 6))
end

function edge_part(s::DGPortSection, m::GuidedMode)
    cs = s.section
    strength(l, e) = norm(view(m.E, l, :, e))
    at_end = maximum((strength(l, e) for e in eachindex(s.faces) for (l, n) in cs.element.corners if cs.node[n, e] in cs.open); init = 0.0)
    return at_end / maximum(strength(l, e) for l in axes(m.E, 1), e in eachindex(s.faces))
end

function port_modes(ws::DGWorkspace, port::ModePort, λ, direction)
    (; units, mesh) = ws
    s = DGPortSection(port, mesh, (; units, ws.model))
    ω, n = 2π / internal(units, λ, Length()), length(s.faces)
    scale_E, scale_H = mode_units(units, dimension(mesh))
    position = stack([si(units, c[i, k], Length()) for i in mesh.ref.face_nodes[:, f], c in coordinates(mesh)] for (k, f) in s.faces)
    return map(guided_modes(s, ω, direction; count = port.modes)) do m
        warn_unconfined(s, m)
        (; index = direction * m.β / ω, E = scale_E .* m.E[:, :, 1:n], H = scale_H .* m.H[:, :, 1:n], position)
    end
end
