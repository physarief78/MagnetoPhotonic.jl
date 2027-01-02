# The reference tetrahedron {r, s, t ≥ 0, r + s + t ≤ 1} with barycentric coordinates
# L = (1 − r − s − t, r, s, t) of volume 1/6, symmetric Isaac (2020) Lagrange nodes of
# degree N, exact Bernstein mass and differentiation matrices, and S₄/S₃-symmetric positive
# quadrature rules for skew-symmetric weight-adjusted curved elements (WADG).
# Faces: face f is L_f = 0, carrying vertices TET_FACES[f].

const TET_FACES = ((2, 3, 4), (1, 3, 4), (1, 2, 4), (1, 2, 3))
const TET_PERMS = ((1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1))

"All d-tuples of non-negative integers that sum to N."
multi_indices(N, d) = d == 1 ? [(N,)] : [(a, b...) for a in 0:N for b in multi_indices(N - a, d - 1)]

# Recursive symmetric interpolation nodes on a simplex (Isaac 2020), with Lobatto points on
# every edge and identical nodes on all four faces under any vertex permutation.
function isaac_node(al)
    length(al) == 1 && return [1.0]
    n = sum(al)
    n == 0 && return fill(1 / length(al), length(al))
    g = (lobatto_points(n) .+ 1) ./ 2
    x, w = zeros(length(al)), 0.0
    for i in eachindex(al)
        wi = g[n - al[i] + 1]
        wi == 0 && continue
        rest = [j for j in eachindex(al) if j != i]
        x[rest] .+= wi .* isaac_node(al[rest])
        w += wi
    end
    return x ./ w
end

# Bernstein polynomials on a simplex give exact derivatives and exact rational mass matrices.
bernstein(al, L) = Float64(factorial(sum(al))) * prod(L[i]^al[i] / factorial(al[i]) for i in eachindex(al))
dbernstein(al, L, i) = al[i] == 0 ? 0.0 : sum(al) * bernstein(ntuple(j -> al[j] - (j == i), length(al)), L)

"Mass matrix of the degree-N Bernstein basis on a simplex of unit volume."
function bernstein_mass(A)
    d, N = length(A[1]) - 1, sum(A[1])
    c(a) = Float64(factorial(N)) / prod(factorial, a)
    return [c(a) * c(b) * Float64(factorial(big(d)) * prod(x -> factorial(big(x)), a .+ b) /
                                  factorial(big(2N + d))) for a in A, b in A]
end

# S₃-symmetric positive interior quadrature rules on the unit triangle (weights sum to 1/2),
# verified to 1e-15 against exact simplex integrals.
function expand_tri_orbits(orbits)
    L = NTuple{3,Float64}[]
    w = Float64[]
    for (kind, params, wt) in orbits
        if kind === :o1
            push!(L, (1 / 3, 1 / 3, 1 / 3))
            push!(w, wt)
        elseif kind === :o3
            a = params[1]
            b = 1 - 2a
            for p in ((b, a, a), (a, b, a), (a, a, b))
                push!(L, p)
                push!(w, wt)
            end
        elseif kind === :o6
            a, b = params[1], params[2]
            c = 1 - a - b
            for p in ((a, b, c), (a, c, b), (b, a, c), (b, c, a), (c, a, b), (c, b, a))
                push!(L, p)
                push!(w, wt)
            end
        end
    end
    return L, w .* 0.5
end

function symmetric_tri_rule(N)
    orbits = if N == 1                    # degree 2, 3 pts (exact to max(2N, 3N − 2) = 2)
        ((:o3, (1 / 6,), 1 / 3),)
    elseif N == 2                         # degree 4, 6 pts (exact to 4)
        ((:o3, (0.44594849091596488,), 0.22338158967801147),
         (:o3, (0.09157621350977074,), 0.10995174365532187))
    elseif N == 3                         # degree 8, 16 pts (exact to ≥ 7)
        ((:o1, (), 0.14431560767778687),
         (:o3, (0.17056930775176019,), 0.10321737053471813),
         (:o3, (0.050547228317031026,), 0.03245849762319815),
         (:o3, (0.45929258829272296,), 0.09509163426728466),
         (:o6, (0.26311282963463867, 0.00839477740995757), 0.027230314174435073))
    elseif N == 4                         # degree 10, 25 pts (exact to 3N − 2 = 10 for free-stream)
        ((:o1, (), 0.09081799038270924),
         (:o3, (0.48557763338365234,), 0.03672595775647459),
         (:o3, (0.10948157548507159,), 0.0453210594355285),
         (:o6, (0.7283239045973846, 0.025003534762699783), 0.028327242531068268),
         (:o6, (0.5503529418209555, 0.3079398387641342), 0.07275791684540535),
         (:o6, (0.9236559335874694, 0.06680325101221406), 0.009421666963740019))
    else                                  # N = 5: degree 13, 40 pts (exact to 3N − 2 = 13 for free-stream)
        ((:o1, (), 0.04055941390262708),
         (:o3, (0.135775410417836,), 0.024747585473662174),
         (:o3, (0.252604550362844,), 0.05653062132743141),
         (:o3, (0.4371240560845413,), 0.05345993237927523),
         (:o6, (0.39273340083238417, 0.583784474571048), 0.022606374905275343),
         (:o6, (0.10544558365348597, 0.04084106028694661), 0.015284611235796686),
         (:o6, (0.951048181183324, 0.004876093659779379), 0.0038702426463935666),
         (:o6, (0.21474075664036335, 0.7697666792552311), 0.013418869796905215),
         (:o6, (0.6419445963503381, 0.2594526143305215), 0.03735759617500694))
    end
    return expand_tri_orbits(orbits)
end

# S₄-symmetric positive interior quadrature rules on the unit tetrahedron (weights sum to 1/6),
# verified to 1e-15 against exact simplex integrals. N = 5 uses collapsed Stroud (degree 11).
function expand_tet_orbits(orbits)
    L = NTuple{4,Float64}[]
    w = Float64[]
    for (kind, params, wt) in orbits
        if kind === :o4
            a = params[1]
            b = 1 - 3a
            for p in ((b, a, a, a), (a, b, a, a), (a, a, b, a), (a, a, a, b))
                push!(L, p)
                push!(w, wt)
            end
        elseif kind === :o6
            a = params[1]
            b = 0.5 - a
            for p in ((a, a, b, b), (a, b, a, b), (a, b, b, a), (b, a, a, b), (b, a, b, a), (b, b, a, a))
                push!(L, p)
                push!(w, wt)
            end
        elseif kind === :o12
            a, b = params[1], params[2]
            c = 1 - 2a - b
            for p in ((a, a, b, c), (a, a, c, b), (a, b, a, c), (a, c, a, b), (a, b, c, a), (a, c, b, a),
                      (b, a, a, c), (c, a, a, b), (b, a, c, a), (c, a, b, a), (b, c, a, a), (c, b, a, a))
                push!(L, p)
                push!(w, wt)
            end
        end
    end
    return L, w ./ 6.0
end

"Collapsed Stroud rule on the unit tetrahedron of order n (n³ points, exact to degree 2n − 1)."
function stroud_tet_rule(n)
    a, wa = gauss_jacobi(n, 0, 0)
    b, wb = gauss_jacobi(n, 1, 0)
    c, wc = gauss_jacobi(n, 2, 0)
    L = NTuple{4,Float64}[]
    w = Float64[]
    for k in 1:n, j in 1:n, i in 1:n
        r = (1 + a[i]) * (1 - b[j]) * (1 - c[k]) / 8
        s = (1 + b[j]) * (1 - c[k]) / 4
        t = (1 + c[k]) / 2
        push!(L, (1 - r - s - t, r, s, t))
        push!(w, wa[i] * wb[j] * wc[k] / 64)
    end
    return L, w
end

function symmetric_tet_rule(N)
    if N == 1                             # degree 2, 4 pts
        return expand_tet_orbits(((:o4, ((5 - sqrt(5)) / 20,), 0.25),))
    elseif N == 2                         # degree 4, 14 pts (Shunn–Ham)
        return expand_tet_orbits(((:o4, (0.09273525031089123,), 0.07349304311636196),
                                  (:o4, (0.3108859192633006,), 0.11268792571801585),
                                  (:o6, (0.04550370412564965,), 0.04254602077708147)))
    elseif N == 3                         # degree 6, 24 pts (Shunn–Ham)
        return expand_tet_orbits(((:o4, (0.21460287125915168,), 0.0399227502581679),
                                  (:o4, (0.04067395853461134,), 0.01007721105532074),
                                  (:o4, (0.32233789014227565,), 0.05535718154365445),
                                  (:o12, (0.06366100187501753, 0.2696723314583159), 0.04821428571428571)))
    elseif N == 4                         # degree 8, 56 pts (Shunn–Ham CCP)
        return expand_tet_orbits(((:o4, (0.018614144267570302,), 0.0019478749381042456),
                                  (:o12, (0.04389543439349206, 0.7334922789541349), 0.016507466974284637),
                                  (:o12, (0.03792061880196363, 0.509101876087597), 0.00876442030490812),
                                  (:o12, (0.21730956178548994, 0.5313393155310644), 0.022074501091391686),
                                  (:o12, (0.39235432910467155, 0.17183167447282788), 0.017345586783470413),
                                  (:o4, (0.1910920442871513,), 0.053976199599731205)))
    end
    return stroud_tet_rule(N + 1)         # N = 5: degree 11, 216 pts
end

"""
    skew_volume_tet_rule(N)

Volume quadrature rule exact to at least `max(2N, 3N − 3)` so the skew-symmetric volume
stiffness integrand `∇ℓᵢ · g_α ∈ P_{3N−3}` is integrated exactly on curved degree-`N`
tetrahedra (free-stream preservation). Used only at setup to precompute `D_c`.
"""
function skew_volume_tet_rule(N)
    N ≤ 3 && return symmetric_tet_rule(N) # degrees 2, 4, 6 already satisfy ≥ 3N − 3
    N == 4 && return stroud_tet_rule(5)   # degree 9, 125 pts (3N − 3 = 9)
    return stroud_tet_rule(7)             # N = 5: degree 13, 343 pts (3N − 3 = 12)
end

"""
    ReferenceTetrahedron(N)

Nodes and matrices of the unit reference tetrahedron (volume 1/6) for degree N (1 to 5):

- `L`: barycentric coordinates (Np × 4) of the Np = (N + 1)(N + 2)(N + 3)/6 Isaac nodes;
  reference coordinates are (r, s, t) = (L₂, L₃, L₄);
- `face_nodes`: Nfp × 4 indices of the nodes on each face f (`L[:, f] == 0`), where
  Nfp = (N + 1)(N + 2)/2;
- `Dr`, `Ds`, `Dt`: exact differentiation matrices ∂/∂r, ∂/∂s, ∂/∂t;
- `lift`: M⁻¹ times the four unit-area face mass matrices (Np × 4Nfp);
- `mass`: exact mass matrix M (Np × Np);
- curved-element operators: volume quadrature (`Lq`, `wq`, `Vq`, `VqDr`, `VqDs`, `VqDt`,
  `Pq`, `PqDr`, `PqDs`, `PqDt`) and S₃-symmetric face quadrature (`Lfq`, `wfq`, `Vf`,
  `liftq`, `Dfr`, `Dfs`, `Dft`) for skew-symmetric WADG.
"""
struct ReferenceTetrahedron
    N::Int
    al::Vector{NTuple{4,Int}}
    L::Matrix{Float64}
    face_nodes::Matrix{Int}
    Dr::Matrix{Float64}
    Ds::Matrix{Float64}
    Dt::Matrix{Float64}
    lift::Matrix{Float64}
    mass::Matrix{Float64}
    invV::Matrix{Float64}
    Lq::Matrix{Float64}
    wq::Vector{Float64}
    Vq::Matrix{Float64}
    VqDr::Matrix{Float64}
    VqDs::Matrix{Float64}
    VqDt::Matrix{Float64}
    Pq::Matrix{Float64}
    PqDr::Matrix{Float64}
    PqDs::Matrix{Float64}
    PqDt::Matrix{Float64}
    Lfq::Matrix{Float64}
    wfq::Vector{Float64}
    Vf::Matrix{Float64}
    liftq::Matrix{Float64}
    Dfr::Matrix{Float64}
    Dfs::Matrix{Float64}
    Dft::Matrix{Float64}
end

function ReferenceTetrahedron(N::Integer)
    1 ≤ N ≤ 5 || throw(ArgumentError("the 3D degree must lie between 1 and 5; got $N"))
    al = multi_indices(N, 4)
    Np = length(al)
    L = reduce(hcat, isaac_node.(al))' |> Matrix{Float64}
    V = [bernstein(a, L[n, :]) for n in 1:Np, a in al]
    invV = inv(V)
    D = [[dbernstein(a, L[n, :], d) - dbernstein(a, L[n, :], 1) for n in 1:Np, a in al] * invV for d in 2:4]
    Dr, Ds, Dt = D[1], D[2], D[3]
    M_bern = bernstein_mass(al) ./ 6
    mass = invV' * M_bern * invV
    invM = V * (M_bern \ V')

    face_nodes = reduce(hcat, [findall(a -> a[f] == 0, al) for f in 1:4])
    Nfp = size(face_nodes, 1)
    tri_al = multi_indices(N, 3)
    M_tri_bern = bernstein_mass(tri_al) ./ 2
    lift = reduce(hcat, map(1:4) do f
        Vf_b = [bernstein(a, L[n, collect(TET_FACES[f])]) for n in face_nodes[:, f], a in tri_al]
        invM[:, face_nodes[:, f]] * (Vf_b' \ M_tri_bern / Vf_b)
    end)

    # Volume quadrature and skew-symmetric projection matrices.
    Lq_t, wq = symmetric_tet_rule(N)
    Nq = length(wq)
    Lq = [Lq_t[q][i] for q in 1:Nq, i in 1:4]
    Vq = [bernstein(a, Lq[q, :]) for q in 1:Nq, a in al] * invV
    VqDr, VqDs, VqDt = Vq * Dr, Vq * Ds, Vq * Dt
    Wq = Diagonal(wq)
    Pq = invM * Vq' * Wq
    PqDr = invM * VqDr' * Wq
    PqDs = invM * VqDs' * Wq
    PqDt = invM * VqDt' * Wq

    # S₃-symmetric face quadrature: identical physical points from either side of a curved face.
    Lfq_t, wfq = symmetric_tri_rule(N)
    Nfq = length(wfq)
    Lfq = [Lfq_t[q][i] for q in 1:Nfq, i in 1:3]
    # Because the face nodes on all four faces follow the same multi-index order of TET_FACES[f],
    # one Vf matrix interpolates from the Nfp face nodes of any face f to its Nfq quadrature points.
    Vf_face1 = [bernstein(a, L[n, collect(TET_FACES[1])]) for n in face_nodes[:, 1], a in tri_al]
    Vf = [bernstein(a, Lfq[q, :]) for q in 1:Nfq, a in tri_al] / Vf_face1
    Wf = zeros(Np, 4Nfq)
    L_face_all = zeros(4Nfq, 4)
    for f in 1:4
        cols = (f - 1) * Nfq + 1:f * Nfq
        Wf[face_nodes[:, f], cols] = Vf' * Diagonal(wfq)
        verts = TET_FACES[f]
        for q in 1:Nfq, j in 1:3
            L_face_all[(f - 1) * Nfq + q, verts[j]] = Lfq[q, j]
        end
    end
    liftq = invM * Wf
    Vfaces = [bernstein(a, L_face_all[q, :]) for q in 1:4Nfq, a in al] * invV
    Dfr, Dfs, Dft = Vfaces * Dr, Vfaces * Ds, Vfaces * Dt
    return ReferenceTetrahedron(N, al, L, face_nodes, Dr, Ds, Dt, lift, mass, invV,
                                Lq, wq, Vq, VqDr, VqDs, VqDt, Pq, PqDr, PqDs, PqDt,
                                Lfq, wfq, Vf, liftq, Dfr, Dfs, Dft)
end

nnodes(ref::ReferenceTetrahedron) = size(ref.L, 1)
nface_nodes(ref::ReferenceTetrahedron) = size(ref.face_nodes, 1)

"""
    tet_interpolation_matrix(ref::ReferenceTetrahedron, L)

Values at the barycentric points `L` (M × 4) of a degree-N polynomial with given nodal values.
"""
tet_interpolation_matrix(ref::ReferenceTetrahedron, L) =
    [bernstein(a, L[m, :]) for m in axes(L, 1), a in ref.al] * ref.invV

function skew_volume_operators(ref::ReferenceTetrahedron)
    if ref.N ≤ 3
        return (ref.Vq, ref.VqDr, ref.VqDs, ref.VqDt, ref.Pq, ref.PqDr, ref.PqDs, ref.PqDt)
    end
    Lq_t, wq = skew_volume_tet_rule(ref.N)
    Nq = length(wq)
    Lq = [Lq_t[q][i] for q in 1:Nq, i in 1:4]
    Vq = [bernstein(a, Lq[q, :]) for q in 1:Nq, a in ref.al] * ref.invV
    VqDr, VqDs, VqDt = Vq * ref.Dr, Vq * ref.Ds, Vq * ref.Dt
    invM = inv(ref.mass)
    Wq = Diagonal(wq)
    return (Vq, VqDr, VqDs, VqDt, invM * Vq' * Wq, invM * VqDr' * Wq, invM * VqDs' * Wq, invM * VqDt' * Wq)
end
