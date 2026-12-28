# 3D tetrahedral meshes and exact 3D analytic cavity modes for NodalDGTD tests.

"""
    box_mesh_3d(; size, n) -> TetrahedronMesh

The 3D box 0 ≤ x ≤ size[1], 0 ≤ y ≤ size[2], 0 ≤ z ≤ size[3] (m) cut into n[1] × n[2] × n[3]
hexahedra, each split into 6 conforming Kuhn tetrahedra along the main diagonal.
"""
function box_mesh_3d(; size, n)
    nx, ny, nz = n
    points = [(size[1] * i / nx, size[2] * j / ny, size[3] * k / nz)
              for k in 0:nz for j in 0:ny for i in 0:nx]
    id(i, j, k) = (k * (ny + 1) + j) * (nx + 1) + i + 1
    tets = NTuple{4,Int}[]
    sizehint!(tets, 6 * nx * ny * nz)
    for k in 0:nz-1, j in 0:ny-1, i in 0:nx-1
        v000 = id(i, j, k)
        v100 = id(i + 1, j, k)
        v010 = id(i, j + 1, k)
        v110 = id(i + 1, j + 1, k)
        v001 = id(i, j, k + 1)
        v101 = id(i + 1, j, k + 1)
        v011 = id(i, j + 1, k + 1)
        v111 = id(i + 1, j + 1, k + 1)
        push!(tets,
              (v000, v100, v110, v111),
              (v000, v100, v101, v111),
              (v000, v010, v110, v111),
              (v000, v010, v011, v111),
              (v000, v001, v101, v111),
              (v000, v001, v011, v111))
    end
    return TetrahedronMesh(points, tets)
end

"Unit sphere surface triangulation from `subdiv` recursive 1-to-4 subdivisions of an icosahedron."
function unit_sphere_triangulation(subdiv::Int)
    φ = (1 + sqrt(5)) / 2
    raw = [(-1.0, φ, 0.0), (1.0, φ, 0.0), (-1.0, -φ, 0.0), (1.0, -φ, 0.0),
           (0.0, -1.0, φ), (0.0, 1.0, φ), (0.0, -1.0, -φ), (0.0, 1.0, -φ),
           (φ, 0.0, -1.0), (φ, 0.0, 1.0), (-φ, 0.0, -1.0), (-φ, 0.0, 1.0)]
    norm3(p) = (s = 1 / sqrt(p[1]^2 + p[2]^2 + p[3]^2); (p[1] * s, p[2] * s, p[3] * s))
    verts = norm3.(raw)
    faces = [(1, 12, 6), (1, 6, 2), (1, 2, 8), (1, 8, 11), (1, 11, 12),
             (2, 6, 10), (6, 12, 5), (12, 11, 3), (11, 8, 7), (8, 2, 9),
             (4, 10, 5), (4, 5, 3), (4, 3, 7), (4, 7, 9), (4, 9, 10),
             (5, 10, 6), (3, 5, 12), (7, 3, 11), (9, 7, 8), (10, 9, 2)]
    for _ in 1:subdiv
        mid = Dict{NTuple{2,Int},Int}()
        function get_mid(a, b)
            key = minmax(a, b)
            get!(mid, key) do
                pa, pb = verts[a], verts[b]
                push!(verts, norm3(((pa[1] + pb[1]) / 2, (pa[2] + pb[2]) / 2, (pa[3] + pb[3]) / 2)))
                length(verts)
            end
        end
        next_faces = NTuple{3,Int}[]
        sizehint!(next_faces, 4 * length(faces))
        for (a, b, c) in faces
            ab, bc, ca = get_mid(a, b), get_mid(b, c), get_mid(c, a)
            push!(next_faces, (a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca))
        end
        faces = next_faces
    end
    return verts, faces
end

"""
    ball_mesh_3d(; center, radii, subdiv = 1) -> TetrahedronMesh

Concentric spherical shells around `center` (m) at increasing `radii` (m), built by
radially extruding a subdivided icosahedron (`20 * 4^subdiv` surface triangles per shell).
Every shell surface is triangulated conformingly so sphere interfaces bend smoothly.
"""
function ball_mesh_3d(; center, radii, subdiv::Int = 1)
    rs = sort(Float64[radii...])
    uverts, ufaces = unit_sphere_triangulation(subdiv)
    nv = length(uverts)
    points = NTuple{3,Float64}[Tuple(Float64.(center))]
    for r in rs
        for u in uverts
            push!(points, (center[1] + r * u[1], center[2] + r * u[2], center[3] + r * u[3]))
        end
    end
    tets = NTuple{4,Int}[]
    # Innermost core: center vertex 1 to shell 1.
    for (a, b, c) in ufaces
        push!(tets, (1, 1 + a, 1 + b, 1 + c))
    end
    # Concentric shells: conforming 3-tet prism split keyed on ascending vertex indices.
    for s in 1:length(rs)-1
        off0 = 1 + (s - 1) * nv
        off1 = 1 + s * nv
        for (i1, i2, i3) in ufaces
            a, b, c = i1, i2, i3
            a > b && ((a, b) = (b, a))
            b > c && ((b, c) = (c, b))
            a > b && ((a, b) = (b, a))
            a0, b0, c0 = off0 + a, off0 + b, off0 + c
            a1, b1, c1 = off1 + a, off1 + b, off1 + c
            push!(tets, (a0, b0, c0, c1), (a0, b0, b1, c1), (a0, a1, b1, c1))
        end
    end
    return TetrahedronMesh(points, tets)
end

"""
    drawn_mesh(mesh, heights) -> TetrahedronMesh

A `mesh` of triangles drawn along z: between two of the `heights` (m) each triangle makes three tetrahedra.
"""
function drawn_mesh(mesh::TriangleMesh, heights)
    n = length(mesh.points)
    tets = NTuple{4,Int}[]
    for i in 1:length(heights)-1, cell in mesh.triangles
        a, b, c = sort(collect(cell)) .+ (i - 1) * n
        push!(tets, (a, b, c, c + n), (a, b, b + n, c + n), (a, a + n, b + n, c + n))
    end
    return TetrahedronMesh([(p..., h) for h in heights for p in mesh.points], tets)
end

# First positive root of j₁(k) = (sin k − k cos k)/k² = 0 (tan k = k).
const SPHERE_TE101_K = 4.493409457909064

"""
    spherical_cavity_te101(x, y, z, t) -> (Ex, Ey, Ez, Hx, Hy, Hz)

Exact TE₁₀₁ mode of a unit-radius PEC spherical cavity centered at the origin (c = 1, Z = 1):
E is purely azimuthal with E_φ = j₁(kr) sin θ sin(kt) and vanishes identically on r = 1.
Smooth everywhere including r = 0 via Taylor expansion of j₁(u)/u and (j₁(u)/u)'/u.
"""
function spherical_cavity_te101(x, y, z, t)
    k = SPHERE_TE101_K
    r = sqrt(x * x + y * y + z * z)
    u = k * r
    if u < 1e-4
        u2 = u * u
        f = 1 / 3 - u2 / 30 + u2 * u2 / 840 - u2 * u2 * u2 / 45360
        df_over_u = -1 / 15 + u2 / 210 - u2 * u2 / 7560 + u2 * u2 * u2 / 498960
    else
        su, cu = sin(u), cos(u)
        f = (su - u * cu) / (u * u * u)
        df_over_u = ((u * u - 3) * su + 3 * u * cu) / (u^5)
    end
    st, ct = sin(k * t), cos(k * t)
    kf = k * f * st
    k2q = k * k * df_over_u * ct
    Ex = -y * kf
    Ey = x * kf
    Ez = 0.0
    Hx = -x * z * k2q
    Hy = -y * z * k2q
    Hz = 2 * f * ct + (x * x + y * y) * k2q
    return (Ex, Ey, Ez, Hx, Hy, Hz)
end
