# 3D tetrahedral meshes and geometric operators for NodalDGTD.

function signed_volume6(a, b, c, d)
    ux, uy, uz = b[1] - a[1], b[2] - a[2], b[3] - a[3]
    vx, vy, vz = c[1] - a[1], c[2] - a[2], c[3] - a[3]
    wx, wy, wz = d[1] - a[1], d[2] - a[2], d[3] - a[3]
    return ux * (vy * wz - vz * wy) - uy * (vx * wz - vz * wx) + uz * (vx * wy - vy * wx)
end

"""
    TetrahedronMesh(points, tetrahedra)

A 3D mesh of tetrahedra, where `points` are the vertices (x, y, z) in m and `tetrahedra` the
four vertex indices of each tetrahedron, in either orientation (reoriented to positive
volume). The mesh has to follow the interfaces of the scene, so that no tetrahedron contains
two media. Faces on the outer boundary of the mesh are perfect electric conductors, or
absorbing behind an absorbing layer (see the `boundary` setting of [`NodalDGTD`](@ref)).
Material interfaces and outer faces on a sphere or the side of a cylinder are elevated to
the requested degree by projecting nodes onto the analytic surface.
"""
struct TetrahedronMesh <: DGGeometryMesh
    points::Vector{NTuple{3,Float64}}
    tetrahedra::Vector{NTuple{4,Int}}
    tags::Union{Nothing,MeshTags{3}}
    function TetrahedronMesh(points::AbstractVector, tetrahedra::AbstractVector; tags = nothing)
        p = [(to_si(q[1], Length()), to_si(q[2], Length()), to_si(q[3], Length())) for q in points]
        t = NTuple{4,Int}[]
        sizehint!(t, length(tetrahedra))
        for (k, v) in enumerate(tetrahedra)
            length(v) == 4 || throw(ArgumentError("tetrahedron $k has $(length(v)) vertices"))
            a, b, c, d = Int(v[1]), Int(v[2]), Int(v[3]), Int(v[4])
            all(i -> 1 ≤ i ≤ length(p), (a, b, c, d)) ||
                throw(ArgumentError("tetrahedron $k refers to a point that does not exist"))
            vol6 = signed_volume6(p[a], p[b], p[c], p[d])
            vol6 == 0 && throw(ArgumentError("tetrahedron $k has no volume"))
            push!(t, vol6 > 0 ? (a, b, c, d) : (a, b, d, c))
        end
        isempty(t) && throw(ArgumentError("a mesh needs at least one tetrahedron"))
        return new(p, t, tags)
    end
end

simplices(m::TetrahedronMesh) = m.tetrahedra
simplex_faces(::TetrahedronMesh) = TET_FACES

Base.show(io::IO, m::TetrahedronMesh) =
    print(io, "TetrahedronMesh(", length(m.points), " points, ", length(m.tetrahedra), " tetrahedra)")

"""
    DGMesh3D

The 3D tetrahedral mesh of a [`NodalDGTD`](@ref) workspace in internal units:

- `x`, `y`, `z`: node positions, Np × K; on the CPU arrays are padded to `npad`, on the GPU
  `npad == Np` to keep memory traffic minimal;
- `medium`: index of each tetrahedron's medium in `media` (sorted by name);
- `exterior`: for each face node (4Nfp × K), the linear index n + 6 npad (k′ − 1) of the
  matching Ex node of the neighbour k′ in a (npad, 6, K) field array; on the outer boundary
  0 for a conductor and −1 for an absorbing boundary;
- `vol` (10 × K): columns dx/dr, dx/ds, dx/dt and 1/J for straight elements;
- `J` (K): volume Jacobian det(A) of each straight element;
- `face_n` (3 × 4 × K) and `fscale` (4 × K): outward unit normal and sJ/J of straight faces;
- `curved` (Kc) and `curved_id` (K): curved tetrahedra and their index among curved ones;
- `invJq` (Nq × Kc): 1/J at volume quadrature points (for WADG mass inverse Wₖ);
- `nq` (3 × 4Nfq × Kc) and `sJq` (4Nfq × Kc): outward unit normals and surface Jacobians
  at the S₃-symmetric face quadrature points;
- `size` (K): inscribed radius (for curved elements, min_q J_q / Σ_f max_q sJ_{f,q});
- `centre` (3 × K): the mean position of the nodes of each element, as in [`DGMesh`](@ref);
- `dt_limit`: the estimated Maxwell time step on this mesh, which
  [`discretize`](@ref) measures ([`stable_time_step`](@ref)); `dt`, the time step used.
  [`dg_mesh`](@ref) leaves both at 0;
- `periodic`: the periodic axes, whose two ends `exterior` joins;
- `film`, `bloch`, `part`: the film elements, the halo of Bloch-periodic axes and the part of a rank, as in [`DGMesh`](@ref).
"""
struct DGMesh3D <: AbstractDGMesh{3}
    ref::ReferenceTetrahedron
    mesh::TetrahedronMesh
    npad::Int
    x::Matrix{Float64}
    y::Matrix{Float64}
    z::Matrix{Float64}
    medium::Vector{Int}
    media::Vector{Medium}
    exterior::Matrix{Int}
    vol::Matrix{Float64}
    J::Vector{Float64}
    face_n::Array{Float64,3}
    fscale::Matrix{Float64}
    curved::Vector{Int}
    curved_id::Vector{Int}
    invJq::Matrix{Float64}
    nq::Array{Float64,3}
    sJq::Matrix{Float64}
    size::Vector{Float64}
    centre::Matrix{Float64}
    dt_limit::Float64
    dt::Float64
    periodic::NTuple{3,Bool}
    film::Union{Nothing,FilmMesh}
    bloch::Union{Nothing,BlochHalo}
    part::Union{Nothing,MeshPart}
end

nnodes(m::DGMesh3D) = size(m.x, 1)
ncomponents(::DGMesh3D) = 6

@inline function sorted3(a::Int, b::Int, c::Int)
    a > b && ((a, b) = (b, a))
    b > c && ((b, c) = (c, b))
    a > b && ((a, b) = (b, a))
    return (a, b, c)
end

"Cofactor matrix columns (g_r, g_s, g_t) and det(A) of a 3×3 Jacobian matrix A = [a_r a_s a_t]."
@inline function jacobian_cofactors(arx, ary, arz, asx, asy, asz, atx, aty, atz)
    grx, gry, grz = asy * atz - asz * aty, asz * atx - asx * atz, asx * aty - asy * atx
    gsx, gsy, gsz = aty * arz - atz * ary, atz * arx - atx * arz, atx * ary - aty * arx
    gtx, gty, gtz = ary * asz - arz * asy, arz * asx - arx * asz, arx * asy - ary * asx
    J = arx * grx + ary * gry + arz * grz
    return (grx, gry, grz, gsx, gsy, gsz, gtx, gty, gtz), J
end

"Outward unit normal and surface Jacobian sJ of face f from cofactor columns (gr, gs, gt)."
@inline function tet_face_geometry(f::Int, grx, gry, grz, gsx, gsy, gsz, gtx, gty, gtz)
    gx, gy, gz = f == 1 ? (grx + gsx + gtx, gry + gsy + gty, grz + gsz + gtz) :
                 f == 2 ? (-grx, -gry, -grz) :
                 f == 3 ? (-gsx, -gsy, -gsz) : (-gtx, -gty, -gtz)
    sJ = sqrt(gx * gx + gy * gy + gz * gz)
    return gx / sJ, gy / sJ, gz / sJ, sJ
end

"""
    curved_surfaces_3d(scene, mesh, owners, element_medium, joined) -> (edges, faces, surfaces)

Identify faces and edges on spheres or cylindrical walls that sit on a material
interface or on the outer boundary of `mesh`, leaving out the faces `joined` across a
periodic axis or a film.
"""
function curved_surfaces_3d(scene::Scene{3}, mesh::TetrahedronMesh, owners, element_medium, joined)
    surfaces = Tuple{NTuple{3,Float64},Float64,Int}[]
    for s in scene.shapes
        s isa Sphere && push!(surfaces, (s.center, s.radius, 0))
        s isa Cylinder && push!(surfaces, (s.center, s.radius, s.axis))
    end
    surf_faces = Dict{NTuple{3,Int},Int}()
    surf_edges = Dict{NTuple{2,Int},Int}()
    isempty(surfaces) && return surf_edges, surf_faces, surfaces
    function on_surface(p, (c, R, axis))
        r = sqrt(sum(i == axis ? 0.0 : (p[i] - c[i])^2 for i in 1:3))
        return abs(r - R) ≤ 1e-7 * R
    end
    for (fkey, inc) in owners
        interface = length(inc) == 1 || element_medium[inc[1][1]] != element_medium[inc[2][1]]
        interface && !(fkey in joined) || continue
        a, b, c = mesh.points[fkey[1]], mesh.points[fkey[2]], mesh.points[fkey[3]]
        for (sid, sph) in enumerate(surfaces)
            axis = sph[3]
            # A flat end cap can also have three vertices on the circular rim.
            axis > 0 && maximum(abs, (a[axis]-b[axis], b[axis]-c[axis])) ≤ 1e-10 * sph[2] && continue
            if on_surface(a, sph) && on_surface(b, sph) && on_surface(c, sph)
                surf_faces[fkey] = sid
                surf_edges[minmax(fkey[1], fkey[2])] = sid
                surf_edges[minmax(fkey[2], fkey[3])] = sid
                surf_edges[minmax(fkey[1], fkey[3])] = sid
                break
            end
        end
    end
    return surf_edges, surf_faces, surfaces
end

"Node positions (m) of every 3D tetrahedron, curving edges and faces on surfaces."
function element_nodes_3d(ref::ReferenceTetrahedron, mesh::TetrahedronMesh, surf_edges, surf_faces, surfaces)
    K, Np = length(mesh.tetrahedra), nnodes(ref)
    x, y, z = zeros(Np, K), zeros(Np, K), zeros(Np, K)
    is_curved = fill(false, K)
    L = ref.L
    pts = mesh.points
    tets = mesh.tetrahedra

    @inline function lift_surface(px, py, pz, (c, R, axis))
        dx = axis == 1 ? 0.0 : px - c[1]
        dy = axis == 2 ? 0.0 : py - c[2]
        dz = axis == 3 ? 0.0 : pz - c[3]
        fac = R / sqrt(dx * dx + dy * dy + dz * dz) - 1.0
        return (dx * fac, dy * fac, dz * fac)
    end
    @inline function edge_disp(vi, vj, li, lj, sph)
        s = li + lj
        s < 1e-12 && return (0.0, 0.0, 0.0)
        d = lift_surface((li * vi[1] + lj * vj[1]) / s, (li * vi[2] + lj * vj[2]) / s,
                        (li * vi[3] + lj * vj[3]) / s, sph)
        s2 = s * s
        return (s2 * d[1], s2 * d[2], s2 * d[3])
    end

    Threads.@threads for k in 1:K
        t = tets[k]
        v = (pts[t[1]], pts[t[2]], pts[t[3]], pts[t[4]])
        # Collect curved edges and curved faces of this tetrahedron.
        e_list = Tuple{Int,Int,Int}[]
        for i in 1:4, j in i+1:4
            sid = get(surf_edges, minmax(t[i], t[j]), 0)
            sid != 0 && push!(e_list, (i, j, sid))
        end
        f_list = Tuple{Int,Int,Int,Int}[]
        if !isempty(e_list)
            is_curved[k] = true
            for f in 1:4
                a, b, c = TET_FACES[f]
                sid = get(surf_faces, sorted3(t[a], t[b], t[c]), 0)
                sid != 0 && push!(f_list, (a, b, c, sid))
            end
        end
        for n in 1:Np
            l1, l2, l3, l4 = L[n, 1], L[n, 2], L[n, 3], L[n, 4]
            px = l1 * v[1][1] + l2 * v[2][1] + l3 * v[3][1] + l4 * v[4][1]
            py = l1 * v[1][2] + l2 * v[2][2] + l3 * v[3][2] + l4 * v[4][2]
            pz = l1 * v[1][3] + l2 * v[2][3] + l3 * v[3][3] + l4 * v[4][3]
            if is_curved[k]
                lv = (l1, l2, l3, l4)
                for (i, j, sid) in e_list
                    d = edge_disp(v[i], v[j], lv[i], lv[j], surfaces[sid])
                    px += d[1]; py += d[2]; pz += d[3]
                end
                for (i, j, m, sid) in f_list
                    li, lj, lm = lv[i], lv[j], lv[m]
                    s = li + lj + lm
                    s < 1e-12 && continue
                    a, b, c = li / s, lj / s, lm / s
                    sph = surfaces[sid]
                    df = lift_surface(a * v[i][1] + b * v[j][1] + c * v[m][1],
                                     a * v[i][2] + b * v[j][2] + c * v[m][2],
                                     a * v[i][3] + b * v[j][3] + c * v[m][3], sph)
                    e1 = edge_disp(v[i], v[j], a, b, sph)
                    e2 = edge_disp(v[j], v[m], b, c, sph)
                    e3 = edge_disp(v[i], v[m], a, c, sph)
                    s2 = s * s
                    px += s2 * (df[1] - e1[1] - e2[1] - e3[1])
                    py += s2 * (df[2] - e1[2] - e2[2] - e3[2])
                    pz += s2 * (df[3] - e1[3] - e2[3] - e3[3])
                end
            end
            x[n, k], y[n, k], z[n, k] = px, py, pz
        end
    end
    isnothing(mesh.tags) || blend_interior!(ref, is_curved, x, y, z)
    return x, y, z, is_curved
end

"""
    check_conforming_3d(mesh, owners)

Refuse non-conforming 3D meshes: any boundary vertex lying on the interior of a boundary
triangle face or on the interior of a boundary edge. Uses a spatial hash so large 3D meshes
validate in milliseconds.
"""
function check_conforming_3d(mesh::TetrahedronMesh, owners)
    bfaces = [fkey for (fkey, inc) in owners if length(inc) == 1]
    isempty(bfaces) && return nothing
    bverts = unique!(reduce(vcat, [collect(f) for f in bfaces]; init = Int[]))
    pts = mesh.points
    # Spatial hash cell size from median boundary edge length.
    elens = Float64[]
    sizehint!(elens, min(length(bfaces), 500))
    for i in 1:min(length(bfaces), 500)
        a, b, _ = bfaces[i]
        p, q = pts[a], pts[b]
        push!(elens, sqrt((p[1] - q[1])^2 + (p[2] - q[2])^2 + (p[3] - q[3])^2))
    end
    cell = max(1e-12, sort!(elens)[cld(length(elens), 2)])
    grid = Dict{NTuple{3,Int},Vector{Int}}()
    bin(p) = (floor(Int, p[1] / cell), floor(Int, p[2] / cell), floor(Int, p[3] / cell))
    for v in bverts
        push!(get!(() -> Int[], grid, bin(pts[v])), v)
    end
    for (i1, i2, i3) in bfaces
        a, b, c = pts[i1], pts[i2], pts[i3]
        lo = (min(a[1], b[1], c[1]), min(a[2], b[2], c[2]), min(a[3], b[3], c[3]))
        hi = (max(a[1], b[1], c[1]), max(a[2], b[2], c[2]), max(a[3], b[3], c[3]))
        ux, uy, uz = b[1] - a[1], b[2] - a[2], b[3] - a[3]
        vx, vy, vz = c[1] - a[1], c[2] - a[2], c[3] - a[3]
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        n2 = nx * nx + ny * ny + nz * nz
        scale = sqrt(n2)
        tol = 1e-8 * sqrt(scale)
        # A point counts as in the plane when its distance |d · n| / |n| is below 1e-8 of the
        # longest edge, so the test does not depend on the size of the mesh.
        h = sqrt(max(ux^2 + uy^2 + uz^2, vx^2 + vy^2 + vz^2, (vx - ux)^2 + (vy - uy)^2 + (vz - uz)^2))
        b0, b1 = bin(lo .- tol), bin(hi .+ tol)
        for ix in b0[1]:b1[1], iy in b0[2]:b1[2], iz in b0[3]:b1[3]
            cand = get(grid, (ix, iy, iz), nothing)
            cand === nothing && continue
            for v in cand
                (v == i1 || v == i2 || v == i3) && continue
                p = pts[v]
                dx, dy, dz = p[1] - a[1], p[2] - a[2], p[3] - a[3]
                abs(dx * nx + dy * ny + dz * nz) ≤ 1e-8 * scale * h || continue
                # Barycentric coordinates of p projected onto triangle (a, b, c).
                c1x, c1y, c1z = dy * vz - dz * vy, dz * vx - dx * vz, dx * vy - dy * vx
                c2x, c2y, c2z = uy * dz - uz * dy, uz * dx - ux * dz, ux * dy - uy * dx
                β = (c1x * nx + c1y * ny + c1z * nz) / n2
                γ = (c2x * nx + c2y * ny + c2z * nz) / n2
                α = 1.0 - β - γ
                if α ≥ -1e-7 && β ≥ -1e-7 && γ ≥ -1e-7
                    throw(ArgumentError(
                        "point $v lies on the boundary face ($i1, $i2, $i3): the 3D mesh has a hanging node and is not conforming"))
                end
            end
        end
    end
    return nothing
end

"""
    dg_mesh(scene::Scene{3}, settings::NodalDGTD{TetrahedronMesh}, units;
            pad = false, periodic = (false, false, false)) -> DGMesh3D

Build the 3D tetrahedral mesh in internal units: curve sphere surfaces, check conformity
and media, match neighbour face nodes (across the `periodic` axes too), and precompute
straight and curved WADG geometric factors, and add film elements as in 2D. The time step is
set later by [`discretize`](@ref), which measures it on the assembled operator.
"""
function dg_mesh(scene::Scene{3}, settings::NodalDGTD{TetrahedronMesh}, units::OpticalUnits;
                 pad::Bool = false, periodic::NTuple{3,Bool} = (false, false, false))
    layers = film_layers(scene, settings.film)
    scene = with_images(scene, periodic)
    mesh, ref = settings.mesh, ReferenceTetrahedron(settings.degree)
    K, Np, Nfp = length(mesh.tetrahedra), nnodes(ref), nface_nodes(ref)
    npad = pad ? padded_nodes(Np) : Np
    L = scene.size
    for (i, p) in enumerate(mesh.points)
        all(-1e-9 * L[a] ≤ p[a] ≤ (1 + 1e-9) * L[a] for a in 1:3) || throw(ArgumentError(
            "mesh point $i at $p m lies outside the scene, which spans $(L) m"))
    end

    # Face ownership map (sorted vertex triple -> list of (tet, local face)).
    owners = Dict{NTuple{3,Int},Vector{NTuple{2,Int}}}()
    sizehint!(owners, 2K)
    for (k, t) in enumerate(mesh.tetrahedra), f in 1:4
        a, b, c = TET_FACES[f]
        fkey = sorted3(t[a], t[b], t[c])
        inc = get!(() -> NTuple{2,Int}[], owners, fkey)
        push!(inc, (k, f))
        length(inc) ≤ 2 || throw(ArgumentError("face $fkey belongs to more than two tetrahedra"))
    end
    check_face_sides(mesh.points, mesh.tetrahedra, owners)
    check_conforming_3d(mesh, owners)
    wrapped = periodic_faces(mesh.points, owners, L, periodic)
    sheets = film_faces(mesh.points, mesh.tetrahedra, owners, layers, L, mesh.tags)
    joined = Set(face for (low, high, _) in [wrapped; sheets] for face in (low, high))

    # Media from straight centroid; verified below at all volume quadrature points.
    names = Dict{String,Medium}()
    element_medium = element_media(scene, mesh.points, mesh.tetrahedra, mesh.tags)
    isnothing(mesh.tags) || check_facet_tags(mesh.tags, owners)
    for m in element_medium
        haskey(names, m.name) && names[m.name] != m && throw(ArgumentError("two different media are named \"$(m.name)\""))
        names[m.name] = m
    end
    media = sort!(collect(values(names)); by = m -> m.name)
    medium = [findfirst(==(m), media) for m in element_medium]

    surf_edges, surf_faces, surfaces = curved_surfaces_3d(scene, mesh, owners, element_medium, joined)
    x_si, y_si, z_si, is_curved = element_nodes_3d(ref, mesh, surf_edges, surf_faces, surfaces)
    inv_L0 = 1.0 / unit_scale(units, Length())
    x, y, z = x_si .* inv_L0, y_si .* inv_L0, z_si .* inv_L0

    # Match face nodes between adjacent tetrahedra using canonical global vertex order.
    exterior = zeros(Int, 4Nfp, K)
    canon = [sortperm([ref.al[n][TET_FACES[f][q[1]]] * 100 + ref.al[n][TET_FACES[f][q[2]]] for n in ref.face_nodes[:, f]])
             for q in TET_PERMS, f in 1:4]
    function perm_idx(t, f)
        a, b, c = t[TET_FACES[f][1]], t[TET_FACES[f][2]], t[TET_FACES[f][3]]
        p = a < b ? (b < c ? (1, 2, 3) : (a < c ? (1, 3, 2) : (3, 1, 2))) :
                    (a < c ? (2, 1, 3) : (b < c ? (2, 3, 1) : (3, 2, 1)))
        return findfirst(==(p), TET_PERMS)::Int
    end
    tol = 1e-8 * max(L...) * inv_L0
    for inc in values(owners)
        length(inc) == 2 || continue
        (k1, f1), (k2, f2) = inc[1], inc[2]
        c1, c2 = canon[perm_idx(mesh.tetrahedra[k1], f1), f1], canon[perm_idx(mesh.tetrahedra[k2], f2), f2]
        for m in 1:Nfp
            n1, n2 = ref.face_nodes[c1[m], f1], ref.face_nodes[c2[m], f2]
            abs(x[n1, k1] - x[n2, k2]) < tol && abs(y[n1, k1] - y[n2, k2]) < tol && abs(z[n1, k1] - z[n2, k2]) < tol ||
                error("the nodes of the face shared by tetrahedra $k1 and $k2 do not match")
            exterior[(f1 - 1) * Nfp + c1[m], k1] = 6npad * (k2 - 1) + n2
            exterior[(f2 - 1) * Nfp + c2[m], k2] = 6npad * (k1 - 1) + n1
        end
    end
    for (low, high, a) in wrapped                    # by position: the vertices differ
        (k1, f1), (k2, f2) = only(owners[low]), only(owners[high])
        shift = Base.setindex((0.0, 0.0, 0.0), L[a] * inv_L0, a)
        for i in 1:Nfp
            n1 = ref.face_nodes[i, f1]
            p = (x[n1, k1], y[n1, k1], z[n1, k1]) .+ shift
            d, j = findmin(n -> maximum(abs, (x[n, k2], y[n, k2], z[n, k2]) .- p), ref.face_nodes[:, f2])
            d < tol || error("the nodes of the face shared by tetrahedra $k1 and $k2 do not match")
            exterior[(f1 - 1) * Nfp + i, k1] = 6npad * (k2 - 1) + ref.face_nodes[j, f2]
            exterior[(f2 - 1) * Nfp + j, k2] = 6npad * (k1 - 1) + n1
        end
    end

    factors = element_factors(ref, x, y, z, is_curved, mesh.points, mesh.tetrahedra, inv_L0)

    # Verify every tetrahedron holds a single medium at all volume quadrature points.
    if !isempty(scene.shapes)
        bad = Threads.Atomic{Int}(0)
        Threads.@threads for k in 1:K
            bad[] != 0 && continue
            md = media[medium[k]]
            X = ref.Vq * @view(x_si[:, k])
            Y = ref.Vq * @view(y_si[:, k])
            Z = ref.Vq * @view(z_si[:, k])
            for q in eachindex(X)
                if medium_at(scene, (X[q], Y[q], Z[q])) != md
                    Threads.atomic_cas!(bad, 0, k)
                    break
                end
            end
        end
        if bad[] != 0
            k = bad[]
            throw(ArgumentError("tetrahedron $k straddles two media: the 3D mesh must follow every material interface"))
        end
    end

    m = DGMesh3D(ref, mesh, npad, x, y, z, medium, media, exterior, factors..., mean_positions(ref, (x, y, z)),
                 0.0, 0.0, periodic, nothing, nothing, nothing)
    isempty(sheets) && return m
    return with_film(m, film_mesh!(m, scene, layers, sheets, owners, units))
end

"""
    element_factors(ref::ReferenceTetrahedron, x, y, z, is_curved, points, tetrahedra, inv_L0) -> NamedTuple

The geometric factors of tetrahedra with nodes at `x`, `y`, `z`, straight or curved: the fields `vol` to `size` of a [`DGMesh3D`](@ref), in their
order. Those of straight ones come from their vertices, the `points` (m) of `tetrahedra` times `inv_L0`.
"""
function element_factors(ref::ReferenceTetrahedron, x, y, z, is_curved, points, tetrahedra, inv_L0)
    K = size(x, 2)
    curved = findall(is_curved)
    curved_id = zeros(Int, K)
    curved_id[curved] = eachindex(curved)
    Kc, Nq, Nfq = length(curved), length(ref.wq), length(ref.wfq)
    vol = zeros(10, K)
    Js = zeros(K)
    face_n = zeros(3, 4, K)
    fscale = zeros(4, K)
    invJq = zeros(Nq, Kc)
    nq = zeros(3, 4Nfq, Kc)
    sJq = zeros(4Nfq, Kc)
    sizes = zeros(K)
    inverted = Threads.Atomic{Int}(0)

    Threads.@threads for k in 1:K
        if !is_curved[k]
            # Affine tetrahedron: constant Jacobian from the four vertices (L₂=r, L₃=s, L₄=t).
            p1, p2, p3, p4 = map(v -> points[v], tetrahedra[k])
            arx, ary, arz = (p2[1] - p1[1]) * inv_L0, (p2[2] - p1[2]) * inv_L0, (p2[3] - p1[3]) * inv_L0
            asx, asy, asz = (p3[1] - p1[1]) * inv_L0, (p3[2] - p1[2]) * inv_L0, (p3[3] - p1[3]) * inv_L0
            atx, aty, atz = (p4[1] - p1[1]) * inv_L0, (p4[2] - p1[2]) * inv_L0, (p4[3] - p1[3]) * inv_L0
            g, J = jacobian_cofactors(arx, ary, arz, asx, asy, asz, atx, aty, atz)
            if !(isfinite(J) && J > 0)
                Threads.atomic_cas!(inverted, 0, k)
                continue
            end
            vol[1, k], vol[2, k], vol[3, k] = arx, ary, arz
            vol[4, k], vol[5, k], vol[6, k] = asx, asy, asz
            vol[7, k], vol[8, k], vol[9, k] = atx, aty, atz
            vol[10, k] = 1 / J
            Js[k] = J
            area_sum = 0.0
            for f in 1:4
                nx, ny, nz, sJ = tet_face_geometry(f, g...)
                face_n[1, f, k], face_n[2, f, k], face_n[3, f, k] = nx, ny, nz
                fscale[f, k] = sJ / J
                area_sum += sJ
            end
            sizes[k] = J / area_sum
        else
            c = curved_id[k]
            xk, yk, zk = @view(x[:, k]), @view(y[:, k]), @view(z[:, k])
            xr, xs, xt = ref.VqDr * xk, ref.VqDs * xk, ref.VqDt * xk
            yr, ys, yt = ref.VqDr * yk, ref.VqDs * yk, ref.VqDt * yk
            zr, zs, zt = ref.VqDr * zk, ref.VqDs * zk, ref.VqDt * zk
            Jmin = Inf
            for q in 1:Nq
                g, J = jacobian_cofactors(xr[q], yr[q], zr[q], xs[q], ys[q], zs[q], xt[q], yt[q], zt[q])
                if !(isfinite(J) && J > 0)
                    Threads.atomic_cas!(inverted, 0, k)
                    Jmin = 0.0
                    break
                end
                Jmin = min(Jmin, J)
                invJq[q, c] = 1 / J
            end
            Jmin > 0 || continue
            fxr, fxs, fxt = ref.Dfr * xk, ref.Dfs * xk, ref.Dft * xk
            fyr, fys, fyt = ref.Dfr * yk, ref.Dfs * yk, ref.Dft * yk
            fzr, fzs, fzt = ref.Dfr * zk, ref.Dfs * zk, ref.Dft * zk
            area_max_sum = 0.0
            for f in 1:4
                sJ_max = 0.0
                for iq in 1:Nfq
                    q = (f - 1) * Nfq + iq
                    g, Jface = jacobian_cofactors(fxr[q], fyr[q], fzr[q], fxs[q], fys[q], fzs[q], fxt[q], fyt[q], fzt[q])
                    if !(isfinite(Jface) && Jface > 0)
                        Threads.atomic_cas!(inverted, 0, k)
                        break
                    end
                    nx, ny, nz, sJ = tet_face_geometry(f, g...)
                    nq[1, q, c], nq[2, q, c], nq[3, q, c] = nx, ny, nz
                    sJq[q, c] = sJ
                    sJ_max = max(sJ_max, sJ)
                end
                area_max_sum += sJ_max
            end
            sizes[k] = Jmin / area_max_sum
        end
    end
    inverted[] == 0 || throw(ArgumentError(
        "tetrahedron $(inverted[]) is inverted (J ≤ 0 at a quadrature point): refine the mesh along the curved surface"))
    return (; vol, J = Js, face_n, fscale, curved, curved_id, invJq, nq, sJq, size = sizes)
end

"""
    mass_matrix(m::DGMesh3D, k)

The mass matrix of tetrahedron k that measures the discrete energy: J M for a straight
element, M (M₁/J)⁻¹ M = M Wₖ⁻¹ for a curved element (weight-adjusted, Wₖ = Pq diag(1/J) Vq).
"""
function mass_matrix(m::DGMesh3D, k)
    c = m.curved_id[k]
    c == 0 && return m.J[k] * m.ref.mass
    Wk = m.ref.Pq * (m.ref.Vq .* @view(m.invJq[:, c]))
    return m.ref.mass / Wk
end
