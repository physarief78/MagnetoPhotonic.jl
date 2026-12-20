# The reference triangle {r, s ≥ −1, r + s ≤ 0} with Lagrange nodes of degree N, and the
# matrices that every element shares (Hesthaven and Warburton, Nodal Discontinuous Galerkin
# Methods, 2008, chapters 3 and 6). Faces: 1 from vertex 1 to 2 (s = −1), 2 from vertex 2
# to 3 (r + s = 0), 3 from vertex 1 to 3 (r = −1).

"Orthonormal Jacobi polynomial P_n^(α,β) on [−1, 1] at x."
function jacobi(x, α, β, n)
    γ₀ = 2.0^(α + β + 1) / (α + β + 1) * gamma_int(α + 1) * gamma_int(β + 1) / gamma_int(α + β + 1)
    p₀ = 1 / sqrt(γ₀)
    n == 0 && return p₀
    γ₁ = (α + 1) * (β + 1) / (α + β + 3) * γ₀
    p₁ = ((α + β + 2) * x / 2 + (α - β) / 2) / sqrt(γ₁)
    a_old = 2 / (2 + α + β) * sqrt((α + 1) * (β + 1) / (α + β + 3))
    for i in 1:n-1
        h = 2i + α + β
        a_new = 2 / (h + 2) * sqrt((i + 1) * (i + 1 + α + β) * (i + 1 + α) * (i + 1 + β) / (h + 1) / (h + 3))
        b_new = -(α^2 - β^2) / h / (h + 2)
        p₀, p₁ = p₁, (-a_old * p₀ + (x - b_new) * p₁) / a_new
        a_old = a_new
    end
    return p₁
end

gamma_int(n) = Float64(factorial(n - 1))      # Γ(n) for the integer orders used here

"Derivative of the orthonormal Jacobi polynomial."
djacobi(x, α, β, n) = n == 0 ? 0.0 : sqrt(n * (n + α + β + 1)) * jacobi(x, α + 1, β + 1, n - 1)

"""
    gauss_jacobi(n, α, β) -> (x, w)

The n-point Gauss–Jacobi rule on [−1, 1] for the weight (1 − x)^α (1 + x)^β, exact for
polynomials of degree 2n − 1 (Golub–Welsch).
"""
function gauss_jacobi(n, α, β)
    n == 1 && return [(β - α) / (α + β + 2)], [2.0^(α + β + 1) * gamma_int(α + 1) * gamma_int(β + 1) / gamma_int(α + β + 2)]
    h(i) = 2i + α + β
    diag = [h(i) == 0 ? (β - α) / (α + β + 2) : (β^2 - α^2) / (h(i) * (h(i) + 2)) for i in 0:n-1]
    off = [2 / (2i + α + β) * sqrt(i * (i + α + β) * (i + α) * (i + β) / ((2i + α + β - 1) * (2i + α + β + 1))) for i in 1:n-1]
    F = eigen(SymTridiagonal(diag, off))
    μ₀ = 2.0^(α + β + 1) * gamma_int(α + 1) * gamma_int(β + 1) / gamma_int(α + β + 2)
    return F.values, μ₀ .* F.vectors[1, :] .^ 2
end

"Legendre–Gauss–Lobatto points on [−1, 1]: the ends and the zeros of P′_N."
function lobatto_points(N)
    N == 1 && return [-1.0, 1.0]
    return [-1.0; gauss_jacobi(N - 1, 1, 1)[1]; 1.0]
end

# Warp-and-blend nodes (Warburton 2006): equispaced nodes moved toward Lobatto points along
# each edge, blended into the interior. α is the optimized blending of table 6.1.
function warp_factor(N, x)
    xg, xe = lobatto_points(N), range(-1, 1, N + 1)
    w = sum((xg[i] - xe[i]) * prod((x - xe[j]) / (xe[i] - xe[j]) for j in 1:N+1 if j != i) for i in 1:N+1)
    return abs(x) < 1 - 1e-10 ? w / (1 - x^2) : 0.0
end

function triangle_nodes(N)
    α = (0.0, 0.0, 1.4152, 0.1001, 0.2751, 0.9800, 1.0999, 1.2832)[N]
    r, s = Float64[], Float64[]
    for n in 0:N, m in 0:N-n
        L₁, L₃ = n / N, m / N
        L₂ = 1 - L₁ - L₃
        x, y = L₃ - L₂, (2L₁ - L₂ - L₃) / sqrt(3)
        w = (4L₂ * L₃ * warp_factor(N, L₃ - L₂) * (1 + (α * L₁)^2),
             4L₁ * L₃ * warp_factor(N, L₁ - L₃) * (1 + (α * L₂)^2),
             4L₁ * L₂ * warp_factor(N, L₂ - L₁) * (1 + (α * L₃)^2))
        for (i, θ) in enumerate((0, 2π / 3, 4π / 3))
            x += w[i] * cos(θ)
            y += w[i] * sin(θ)
        end
        l₁, l₂, l₃ = (sqrt(3)y + 1) / 3, (-3x - sqrt(3)y + 2) / 6, (3x - sqrt(3)y + 2) / 6
        push!(r, l₃ - l₂ - l₁)
        push!(s, l₁ - l₂ - l₃)
    end
    return r, s
end

# The orthonormal modal basis on the triangle (Dubiner), through the collapsed coordinates (a, b).
collapse(r, s) = (abs(s - 1) < 1e-12 ? -1.0 : 2 * (1 + r) / (1 - s) - 1, s)

function mode(r, s, i, j)
    a, b = collapse(r, s)
    return sqrt(2) * jacobi(a, 0, 0, i) * jacobi(b, 2i + 1, 0, j) * (1 - b)^i
end

function mode_gradient(r, s, i, j)
    a, b = collapse(r, s)
    fa, gb = jacobi(a, 0, 0, i), jacobi(b, 2i + 1, 0, j)
    dfa, dgb = djacobi(a, 0, 0, i), djacobi(b, 2i + 1, 0, j)
    hb = (1 - b) / 2
    dr = dfa * gb * (i > 0 ? hb^(i - 1) : 1.0)
    ds = dr * (1 + a) / 2
    t = dgb * hb^i
    i > 0 && (t -= i / 2 * gb * hb^(i - 1))
    return 2.0^(i + 0.5) .* (dr, ds + fa * t)
end

modes(N) = [(i, j) for i in 0:N for j in 0:N-i]
vandermonde(N, r, s) = [mode(r[n], s[n], m...) for n in eachindex(r), m in modes(N)]

"""
    stroud_rule(n) -> (r, s, w)

Gauss rule on the reference triangle from n × n collapsed Gauss points, exact for
polynomials of degree 2n − 1. The weights add up to the area, 2.
"""
function stroud_rule(n)
    a, wa = gauss_jacobi(n, 0, 0)
    b, wb = gauss_jacobi(n, 1, 0)
    r, s, w = Float64[], Float64[], Float64[]
    for j in 1:n, i in 1:n
        push!(r, (1 + a[i]) * (1 - b[j]) / 2 - 1)
        push!(s, b[j])
        push!(w, wa[i] * wb[j] / 2)
    end
    return r, s, w
end

"""
    ReferenceTriangle(N)

Nodes and matrices of the reference triangle for degree N:

- `r`, `s`: the Np = (N + 1)(N + 2)/2 nodes; `face_nodes[:, f]` lists the N + 1 nodes of face f
  in the order of increasing edge coordinate (from its first vertex to its second);
- `Dr`, `Ds`: differentiation, nodal values to nodal values of ∂u/∂r and ∂u/∂s;
- `lift`: M⁻¹ times the face mass matrices, Np × 3(N + 1), for straight-sided elements;
- `mass`: the mass matrix M = (V Vᵀ)⁻¹;
- for curved elements, a volume rule exact to degree 3N − 1 (`rq`, `sq`, `wq`, with
  `Vq` interpolating nodal values there, `VqDr`, `VqDs` their derivatives and `Pq` the L²
  projection back) and a Gauss rule on each face exact to degree 3N (`tf`, `wf`, with
  `Vf[:, :, f]` interpolating from the face nodes and `liftq` = M⁻¹ Vfᵀ W on all faces).
"""
struct ReferenceTriangle
    N::Int
    r::Vector{Float64}
    s::Vector{Float64}
    face_nodes::Matrix{Int}
    Dr::Matrix{Float64}
    Ds::Matrix{Float64}
    lift::Matrix{Float64}
    mass::Matrix{Float64}
    invV::Matrix{Float64}
    rq::Vector{Float64}
    sq::Vector{Float64}
    wq::Vector{Float64}
    Vq::Matrix{Float64}
    VqDr::Matrix{Float64}
    VqDs::Matrix{Float64}
    Pq::Matrix{Float64}
    tf::Vector{Float64}
    wf::Vector{Float64}
    Vf::Matrix{Float64}
    liftq::Matrix{Float64}
end

function ReferenceTriangle(N::Integer)
    1 ≤ N ≤ 7 || throw(ArgumentError("the degree must lie between 1 and 7; got $N"))
    r, s = triangle_nodes(N)
    V = vandermonde(N, r, s)
    Vr = [mode_gradient(r[n], s[n], m...)[1] for n in eachindex(r), m in modes(N)]
    Vs = [mode_gradient(r[n], s[n], m...)[2] for n in eachindex(r), m in modes(N)]
    invV = inv(V)
    Dr, Ds = Vr * invV, Vs * invV
    mass = invV' * invV
    on(f) = f == 1 ? abs.(s .+ 1) .< 1e-9 : f == 2 ? abs.(r .+ s) .< 1e-9 : abs.(r .+ 1) .< 1e-9
    # Along face 1 the edge coordinate is r, along faces 2 and 3 it is s; each increases
    # from the first vertex of the face to the second (face 2 goes from (1, −1) to (−1, 1)).
    edge(f, n) = f == 1 ? r[n] : f == 2 ? -r[n] : s[n]
    face_nodes = hcat((sort!(findall(on(f)); by = n -> edge(f, n)) for f in 1:3)...)
    Nfp = N + 1

    # Straight faces: the face mass matrix of the 1D Lagrange basis on the face nodes.
    E = zeros(length(r), 3Nfp)
    t_nodes = [edge(1, n) for n in face_nodes[:, 1]]       # the same Lobatto points on every face
    V1 = [jacobi(x, 0, 0, j) for x in t_nodes, j in 0:N]
    face_mass = inv(V1 * V1')
    for f in 1:3
        E[face_nodes[:, f], (f-1)*Nfp+1:f*Nfp] = face_mass
    end
    lift = V * (V' * E)

    # Curved elements: volume and face rules.
    rq, sq, wq = stroud_rule(cld(3N, 2))
    Vmq = vandermonde(N, rq, sq)                      # modal basis at the points; M⁻¹ = V Vᵀ
    Vq = Vmq * invV
    Pq = V * (Vmq' * Diagonal(wq))
    tf, wf = gauss_jacobi(cld(3N + 1, 2), 0, 0)
    Vf = [jacobi(x, 0, 0, j) for x in tf, j in 0:N] / V1     # face nodes -> face quadrature points
    Wf = zeros(length(r), 3length(tf))
    for f in 1:3
        Wf[face_nodes[:, f], (f-1)*length(tf)+1:f*length(tf)] = Vf' * Diagonal(wf)
    end
    liftq = V * (V' * Wf)
    return ReferenceTriangle(N, r, s, face_nodes, Dr, Ds, lift, mass, invV, rq, sq, wq, Vq, Vq * Dr, Vq * Ds, Pq,
                             tf, wf, Vf, liftq)
end

nnodes(ref::ReferenceTriangle) = length(ref.r)
nface_nodes(ref::ReferenceTriangle) = ref.N + 1

"""
    interpolation_matrix(ref, r, s)

Values at the points (r, s) of the degree-N polynomial with the given nodal values.
"""
interpolation_matrix(ref::ReferenceTriangle, r, s) = vandermonde(ref.N, r, s) * ref.invV
