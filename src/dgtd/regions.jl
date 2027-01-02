# Regions of a DG mesh: the elements whose centre lies in a box, in a sphere or beyond a
# plane, and the faces around them. The total-field region of a PlaneWavePulse, the surface
# of a FluxSpectrum and the box of an EnergyLedger are such regions.

coordinates(m::DGMesh) = (m.x, m.y)
coordinates(m::DGMesh3D) = (m.x, m.y, m.z)
periodic_axes(m::AbstractDGMesh) = m.periodic

"""
    element_centre(m, k)

The point that says on which side of a surface element k lies (internal units): the mean position of its nodes.
"""
element_centre(m::AbstractDGMesh{D}, k) where {D} = ntuple(a -> m.centre[a, k], Val(D))

"""
    neighbour(m, k, f) -> k′

The element across face f of element k, or the code of an outer face: 0 for a conductor and
−1 for an absorbing boundary.
"""
function neighbour(m::AbstractDGMesh, k, f)
    e = m.exterior[(f - 1) * nface_nodes(m.ref) + 1, k]
    return e ≤ 0 ? e : (e - 1) ÷ (ncomponents(m) * m.npad) + 1
end

"Which of the elements here, those of other ranks too, have their centre inside the box with the opposite corners `from` and `to` (m)."
function inside_box(m::AbstractDGMesh{D}, units, (from, to)) where {D}
    lo, hi = (ntuple(a -> internal(units, v[a], Length()), D) for v in (from, to))
    return [all(lo .< element_centre(m, k) .< hi) for k in 1:held_elements(m)]
end

"Which of them have their centre inside the sphere (a circle in 2D) of the given centre and radius (m)."
function inside_sphere(m::AbstractDGMesh{D}, units, (centre, radius)) where {D}
    c, R = ntuple(a -> internal(units, centre[a], Length()), D), internal(units, radius, Length())
    return [sum(abs2, element_centre(m, k) .- c) < R^2 for k in 1:held_elements(m)]
end

"""
    surface_faces(m, inside) -> Vector{(element, face)}

The faces through which energy can leave the elements marked `inside`: those shared with an
element outside, and absorbing outer faces. Nothing passes a conductor.
"""
function surface_faces(m::AbstractDGMesh{D}, inside) where {D}
    leaves(k, f) = (k2 = neighbour(m, k, f); k2 < 0 || (k2 > 0 && !inside[k2]))
    return [(k, f) for k in 1:nelements(m) if inside[k] for f in 1:D+1 if leaves(k, f)]
end

"""
    plane_faces(m, a, x₀, L) -> Vector{(element, face)}

The faces of the elements before the plane x_a = x₀ that they share with elements beyond it,
judged by the centres. L is the size of the scene along a: across a periodic end the
neighbour counts at its place in the next copy of the scene.
"""
function plane_faces(m::AbstractDGMesh{D}, a, x₀, L) where {D}
    x, Np = coordinates(m)[a], ncomponents(m) * m.npad
    copy(c) = m.periodic[a] ? floor(Int, (c - x₀) / L) : Int(c ≥ x₀)              # how many copies of the plane lie before c
    return filter([(k, f) for k in 1:nelements(m) for f in 1:D+1]) do (k, f)
        k2 = neighbour(m, k, f)
        k2 > 0 || return false
        shift = x[m.ref.face_nodes[1, f], k] - x[mod1(m.exterior[(f - 1) * nface_nodes(m.ref) + 1, k], Np), k2]
        return copy(element_centre(m, k2)[a] + shift) == copy(element_centre(m, k)[a]) + 1
    end
end

"""
    plane_edges(m, a, x₀, L, in_layer) -> Vector{(film element, edge)}

The edges of film elements in the same plane: of those before it, shared with one beyond it,
except between two film elements `in_layer`, inside an absorbing layer.
"""
function plane_edges(m::AbstractDGMesh, a, x₀, L, in_layer)
    f = m.film
    f === nothing && return NTuple{2,Int}[]
    x, Ne, Nfp = film_positions(m)[a], nedge_nodes(f), size(f.node, 1)
    copy(c) = m.periodic[a] ? floor(Int, (c - x₀) / L) : Int(c ≥ x₀)
    centre(e) = sum(@view x[:, e]) / Nfp
    foreach(findall(.!in_layer)) do e
        all(k -> copy(element_centre(m, k)[a]) == copy(centre(e)), f.element[:, e]) || throw(ArgumentError(
            "the plane passes through a film from one side to the other: keep it at least one element away from the film, " *
            "or cross the film where the faces of the mesh on both sides follow it"))
    end
    return filter([(e, s) for e in 1:length(f) for s in axes(f.edge_scale, 1)]) do (e, s)
        e2 = neighbour(f, e, s)
        e2 > 0 && !(in_layer[e] && in_layer[e2]) || return false
        i = (s - 1) * Ne + 1
        shift = x[f.ref.edge_nodes[i], e] - x[mod1(f.exterior[i, e], 6Nfp), e2]
        return copy(centre(e2) + shift) == copy(centre(e)) + 1
    end
end

"The centre of the reference element, whether a point ξ lies in it, and the nodal basis at ξ."
reference_centre(::ReferenceTriangle) = [-1 / 3, -1 / 3]
reference_centre(::ReferenceTetrahedron) = [1 / 4, 1 / 4, 1 / 4]
in_reference(::ReferenceTriangle, ξ, tol) = all(≥(-1 - tol), ξ) && sum(ξ) ≤ tol
in_reference(::ReferenceTetrahedron, ξ, tol) = all(≥(-tol), ξ) && sum(ξ) ≤ 1 + tol
nodal_basis(ref::ReferenceTriangle, ξ) = vec(interpolation_matrix(ref, ξ[1:1], ξ[2:2]))
nodal_basis(ref::ReferenceTetrahedron, ξ) = vec(tet_interpolation_matrix(ref, [1 - sum(ξ) ξ[1] ξ[2] ξ[3]]))
derivatives(ref::ReferenceTriangle) = (ref.Dr, ref.Ds)
derivatives(ref::ReferenceTetrahedron) = (ref.Dr, ref.Ds, ref.Dt)

"""
    locate(m, r) -> (k, φ) or nothing

The element that holds the point r (internal units) and the values φ of its nodal basis
there: a field with the nodal values u has the value φ · u at r. Newton's method inverts the
map of the element, in one step if it is straight.
"""
function locate(m::AbstractDGMesh{D}, r) where {D}
    all(isfinite, r) || return nothing
    x, ref, K = coordinates(m), m.ref, nelements(m) ÷ ncopies(m)
    centres = mean_positions(ref, x)
    distance = [sum(abs2, view(centres, :, k) .- r) for k in 1:K]
    # Try nearby centres first. A large element next to many small ones can be
    # farther down the list even when it contains the point.
    order = collect(1:K)
    partialsort!(order, 1:min(200, K); by = k -> (distance[k], k))
    rounding = 64eps(maximum(abs, r))
    for k in order
        tol = 1e-10 * m.size[k] + rounding
        # The nodal bounds enclose a straight simplex. A curved face can extend beyond them.
        if m.curved_id[k] == 0
            inside = all(1:D) do a
                lo, hi = extrema(view(x[a], :, k))
                lo - tol ≤ r[a] ≤ hi + tol
            end
            inside || continue
        end
        ξ, φ = element_basis(m, k, r)
        in_reference(ref, ξ, 1e-10) || continue
        # A failed Newton iteration can end inside the reference simplex.
        residual = 0.0
        for a in 1:D
            residual = max(residual, abs(dot(φ, view(x[a], :, k)) - r[a]))
        end
        residual ≤ tol && return k, φ
    end
    return nothing
end

"The place ξ of the point r (internal units) in the reference element of element k, and the values of the nodal basis there."
function element_basis(m::AbstractDGMesh{D}, k, r) where {D}
    x, ref = coordinates(m), m.ref
    ξ = reference_centre(ref)
    φ = nodal_basis(ref, ξ)
    for _ in 1:20
        F = [dot(φ, @view(x[a][:, k])) - r[a] for a in 1:D]
        step = [dot(φ, Dξ * @view(x[a][:, k])) for a in 1:D, Dξ in derivatives(ref)] \ F
        ξ -= step
        maximum(abs, ξ) < 10 || break                           # far outside this element
        φ = nodal_basis(ref, ξ)
        maximum(abs, step) < 1e-13 && break
    end
    return ξ, φ
end

"Whether the point r (m) of a DG model lies in an absorbing layer."
inside_layer(model, m::AbstractDGMesh{D}, r) where {D} =
    any(a -> inside_cpml(model, m, a, r[a]), 1:D) || (D == 3 && inside_spherical_pml(model, r...))

"Whether the centre of element k lies in an absorbing layer of the model."
inside_layer(model, m::AbstractDGMesh, k::Integer, units) =
    inside_layer(model, m, map(x -> si(units, x, Length()), element_centre(m, k)))

"Which film elements have their centre in an absorbing layer of the model."
function films_in_layer(model, m::AbstractDGMesh, units)
    positions = Tuple(film_positions(m))
    return [inside_layer(model, m, map(x -> si(units, sum(@view x[:, e]) / size(x, 1), Length()), positions)) for e in 1:length(m.film)]
end

"""
    straight_face(m, k, f) -> (normal, sJ) or nothing

The outward unit normal of face f of element k and the ratio of its size to that of the
reference face; `nothing` for a curved face.
"""
function straight_face(m::AbstractDGMesh{D}, k, f) where {D}
    c = m.curved_id[k]
    if c == 0
        n = D == 2 ? (m.nx[f, k], m.ny[f, k]) : ntuple(a -> m.face_n[a, f, k], 3)
        return n, m.fscale[f, k] * m.J[k]
    end
    Nfq = size(m.sJq, 1) ÷ (D + 1)
    points = (f - 1) * Nfq + 1:f * Nfq
    n, sJ = m.nq[:, points, c], m.sJq[points, c]
    all(p -> isapprox(sJ[p], sJ[1]; rtol = 1e-9) && isapprox(n[:, p], n[:, 1]; atol = 1e-9), 1:Nfq) || return nothing
    return ntuple(a -> n[a, 1], D), sJ[1]
end

"""
    flat_face(m, k, f) -> (normal, 1.0) or nothing

As [`straight_face`](@ref), for a face in a plane whose edges may be curved. It has no single
size, so whoever integrates over it needs its own mass matrix, and the size is 1.
"""
function flat_face(m::AbstractDGMesh{D}, k, f) where {D}
    c = m.curved_id[k]
    c == 0 && return first(straight_face(m, k, f)), 1.0
    Nfq = size(m.sJq, 1) ÷ (D + 1)
    n = m.nq[:, (f - 1) * Nfq + 1:f * Nfq, c]
    all(p -> isapprox(n[:, p], n[:, 1]; atol = 1e-9), 1:Nfq) || return nothing
    return ntuple(a -> n[a, 1], D), 1.0
end

"The mass matrix of the reference face, from the face rule of the element."
face_mass(ref) = ref.Vf' * Diagonal(face_weights(ref)) * ref.Vf
face_weights(ref::ReferenceTriangle) = ref.wf
face_weights(ref::ReferenceTetrahedron) = ref.wfq

"The weights 1/(Z⁻ + Z⁺), Z⁻ and Z⁺ of the upwind flux at face f of element k, Z = 1/√ε∞ on its two sides."
function face_impedance(m::AbstractDGMesh, k, f)
    Z(k) = 1 / sqrt(m.media[m.medium[k]].eps_inf)
    k2 = neighbour(m, k, f)
    Z⁻, Z⁺ = Z(k), k2 > 0 ? Z(k2) : Z(k)
    return (1 / (Z⁻ + Z⁺), Z⁻, Z⁺)
end

"""
    FaceSet(m, faces, T, backend; geometry = straight_face)

Straight faces of a DG mesh, given as (element, face), on the device, each seen from its
element: what the kernels of the monitors need to form the fields of the upwind flux on them.
`geometry` returns the normal and the size of a face.
"""
struct FaceSet{I,IM,A,M,V}
    element::I
    face::I
    node::IM         # nodes of the element on the face, Nfp × faces
    exterior::IM     # the matching nodes across the face, as in the mesh
    frame::A         # the outward normal n and tangents t₁, t₂ with t₁ × t₂ = n, 3 × 3 × faces
    impedance::M     # face_impedance, 3 × faces
    sJ::V            # size of the face over that of the reference face
end

function FaceSet(m::AbstractDGMesh, faces, T, backend; geometry = straight_face)
    ref, Nfp, across = m.ref, nface_nodes(m.ref), exterior_nodes(m)
    frame, impedance, sJ = zeros(3, 3, length(faces)), zeros(3, length(faces)), zeros(length(faces))
    node, exterior = zeros(Int32, Nfp, length(faces)), zeros(Int32, Nfp, length(faces))
    for (j, (k, f)) in enumerate(faces)
        n, sJ[j] = geometry(m, k, f)
        frame[:, :, j] = face_frame(n)
        impedance[:, j] .= face_impedance(m, k, f)
        node[:, j] = ref.face_nodes[:, f]
        exterior[:, j] = across[(f - 1) * Nfp + 1:f * Nfp, k]
    end
    return FaceSet(to_device(backend, Int32[k for (k, _) in faces]), to_device(backend, Int32[f for (_, f) in faces]),
                   to_device(backend, node), to_device(backend, exterior), to_device(backend, T.(frame)),
                   to_device(backend, T.(impedance)), to_device(backend, T.(sJ)))
end
Adapt.@adapt_structure FaceSet

"""
    FaceSet(f::FilmMesh, edges, T, backend)

The same for edges of film elements, given as (film element, edge), in the frame of the film
and for the fields of a `SheetFilmState`: first all edges for the mean across the film, then
all for the slope.
"""
function FaceSet(f::FilmMesh, edges, T, backend)
    Ne, items = nedge_nodes(f), [(e, s, part) for part in 0:1 for (e, s) in edges]
    frame, impedance, sJ = zeros(3, 3, length(items)), zeros(3, length(items)), zeros(length(items))
    node, exterior = zeros(Int32, Ne, length(items)), zeros(Int32, Ne, length(items))
    for (j, (e, s, part)) in enumerate(items)
        rows = (s - 1) * Ne + 1:s * Ne
        frame[:, :, j] = face_frame((0.0, f.edge_normal[1, s, e], f.edge_normal[2, s, e]))
        impedance[:, j] .= edge_impedance(f, e, s)
        node[:, j] = f.ref.edge_nodes[rows]
        exterior[:, j] = part_index.(f.exterior[rows, e], part * 6 * size(f.node, 1) * length(f))
        sJ[j] = edge_area(f, e, s, part)
    end
    return FaceSet(to_device(backend, Int32[e + part * length(f) for (e, _, part) in items]), to_device(backend, Int32[s for (_, s, _) in items]),
                   to_device(backend, node), to_device(backend, exterior), to_device(backend, T.(frame)),
                   to_device(backend, T.(impedance)), to_device(backend, T.(sJ)))
end

"The length of edge s of film element e (1 in 2D) times the weight of the mean (part 0) or the slope (1) across the film, d or d/12."
edge_area(f::FilmMesh, e, s, part) = f.thickness[e] / (part == 0 ? 1 : 12) * f.edge_scale[s, e] * f.area[e]

"[`face_impedance`](@ref) at edge s of film element e."
function edge_impedance(f::FilmMesh, e, s)
    Z(e) = 1 / sqrt(f.media[f.medium[e]].eps_inf)
    e2 = neighbour(f, e, s)
    Z⁻, Z⁺ = Z(e), e2 > 0 ? Z(e2) : Z(e)
    return (1 / (Z⁻ + Z⁺), Z⁻, Z⁺)
end

Base.length(s::FaceSet) = length(s.element)

"Columns n, t₁, t₂: an orthonormal frame with t₁ × t₂ = n. In 2D t₂ is along z."
function face_frame(n::NTuple{D}) where {D}
    v = D == 2 ? (n[1], n[2], 0.0) : n
    t₂ = D == 2 ? (0.0, 0.0, 1.0) : (a = argmin(abs.(v)); w = ntuple(b -> (b == a) - v[a] * v[b], 3); w ./ hypot(w...))
    return hcat(collect(v), collect(cross3(t₂, v)), collect(t₂))
end

@inline cross3(a, b) = (a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1])
@inline dot3(a, b) = a[1] * b[1] + a[2] * b[2] + a[3] * b[3]

# The kernels of the monitors treat 2D as 3D with Eᶻ = Hˣ = Hʸ = 0: one kernel serves both.

"(Eˣ, Eʸ, Eᶻ, Hˣ, Hʸ, Hᶻ) at node n of element k."
@inline node_fields(q, n, k, ::Val{3}) = @inbounds (q[n, 1, k], q[n, 2, k], q[n, 3, k], q[n, 4, k], q[n, 5, k], q[n, 6, k])
@inline node_fields(q, n, k, ::Val{2}) = (z = zero(eltype(q)); @inbounds (q[n, 1, k], q[n, 2, k], z, z, z, q[n, 3, k]))

"The jump of the six components at a face node whose exterior node has the index e."
@inline node_jumps(q, n, k, e, ::Val{3}) = face_jump_3d(q, n, k, e, size(q, 1))
@inline function node_jumps(q, n, k, e, ::Val{2})
    ΔEx, ΔEy, ΔHz = face_jump(q, n, k, e, size(q, 1))
    z = zero(ΔEx)
    return (ΔEx, ΔEy, z, z, z, ΔHz)
end

"""
    flux_fields(n, u, f) -> (E*, H*)

The fields of the upwind flux on a face with the outward normal n, from the six components u
of the element's own field and its corrections f = [`upwind_3d`](@ref)(…): E + n × f_H and
H − n × f_E. Only their components along the face have a meaning.
"""
@inline function flux_fields(n, u, f)
    δE, δH = cross3(n, (f[4], f[5], f[6])), cross3(n, (f[1], f[2], f[3]))
    return (u[1] + δE[1], u[2] + δE[2], u[3] + δE[3]), (u[4] - δH[1], u[5] - δH[2], u[6] - δH[3])
end

"Column c of the frame of face j."
@inline frame_vector(frame, c, j) = @inbounds (frame[1, c, j], frame[2, c, j], frame[3, c, j])

# The fields of the upwind flux along each face, at its nodes: u = (E·t₁, H·t₂) in 2D and
# (E·t₁, H·t₂, E·t₂, H·t₁) in 3D, so n · (E × H) = u₁u₂ − u₃u₄.
@kernel function dg_face_fields!(u, @Const(q), faces, vd::Val{D}) where {D}
    i, j = @index(Global, NTuple)
    @inbounds begin
        k, node = Int(faces.element[j]), Int(faces.node[i, j])
        n, t₁, t₂ = frame_vector(faces.frame, 1, j), frame_vector(faces.frame, 2, j), frame_vector(faces.frame, 3, j)
        Δ = node_jumps(q, node, k, Int(faces.exterior[i, j]), vd)
        E, H = flux_fields(n, node_fields(q, node, k, vd), upwind_3d(n..., frame_vector(faces.impedance, j)..., Δ...))
        u[i, j, 1], u[i, j, 2] = dot3(E, t₁), dot3(H, t₂)
        if D == 3
            u[i, j, 3], u[i, j, 4] = dot3(E, t₂), dot3(H, t₁)
        end
    end
end
@inline frame_vector(a, j) = @inbounds (a[1, j], a[2, j], a[3, j])

"The products (a, b, sign) of two components of u that make up n · (E × H)."
poynting_products(::Val{2}) = ((1, 2, 1.0),)
poynting_products(::Val{3}) = ((1, 2, 1.0), (3, 4, -1.0))
