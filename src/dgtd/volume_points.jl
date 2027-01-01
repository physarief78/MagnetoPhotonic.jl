# Points that share out the volume of the elements and of the film elements of a DG mesh, close
# enough together to tell the cells of a magnet apart.

"The orders in which the axes of a D-dimensional cube can be walked."
axis_orders(D) = D == 1 ? [(1,)] : D == 2 ? [(1, 2), (2, 1)] : [(1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1)]

"""
    simplex_parts(D, n) -> Vector{Matrix{Float64}}

The nᴰ parts of equal volume of a D-dimensional simplex: the barycentric coordinates of their
corners, one row for each. The cubes of a lattice of spacing 1/n are cut along their diagonals, and
the parts with n ≥ x₁ ≥ x₂ ≥ … ≥ 0 make up a simplex.
"""
function simplex_parts(D::Int, n::Int)
    parts = Matrix{Float64}[]
    for I in CartesianIndices(ntuple(_ -> 0:n-1, D)), order in axis_orders(D)
        corners = zeros(Int, D + 1, D)
        corners[1, :] .= Tuple(I)
        for (j, a) in enumerate(order)
            corners[j + 1, :] .= corners[j, :]
            corners[j + 1, a] += 1
        end
        all(c -> issorted(c; rev = true), eachrow(corners)) || continue
        push!(parts, [((j == 1 ? n : corners[i, j - 1]) - (j == D + 1 ? 0 : corners[i, j])) / n for i in 1:D+1, j in 1:D+1])
    end
    return parts
end

"A rule for a simplex, repeated in each of its nᴰ parts: the barycentric coordinates λ (points × corners) and weights w that sum to 1."
function repeated_rule(λ, w, n)
    parts = simplex_parts(size(λ, 2) - 1, n)
    return reduce(vcat, (λ * corners for corners in parts)), repeat(w ./ (sum(w) * length(parts)), length(parts))
end

"A rule of degree 2 for a D-dimensional simplex: D + 1 points of equal weight."
function second_degree_rule(D)
    inner = (1 - 1 / sqrt(D + 2)) / (D + 1)
    return [i == j ? 1 - D * inner : inner for i in 1:D+1, j in 1:D+1], fill(1 / (D + 1), D + 1)
end

"The `rule` of an element repeated in n parts along an edge. Parts smaller than half an element need no more than degree 2."
parts_rule(rule, D, n) = repeated_rule((n ≤ 2 ? rule : second_degree_rule(D))..., n)

"The volume rule of the reference element, and the values of its nodal basis at barycentric points (points × nodes)."
volume_rule(ref::ReferenceTriangle) = [-(ref.rq .+ ref.sq) ./ 2 (1 .+ ref.rq) ./ 2 (1 .+ ref.sq) ./ 2], ref.wq
volume_rule(ref::ReferenceTetrahedron) = ref.Lq, ref.wq
basis_at(ref::ReferenceTriangle, λ) = interpolation_matrix(ref, 2 .* λ[:, 2] .- 1, 2 .* λ[:, 3] .- 1)
basis_at(ref::ReferenceTetrahedron, λ) = tet_interpolation_matrix(ref, λ)

# A function that varies as a quadratic polynomial inside a simplex is Σ c B by its Bernstein coefficients c: the
# polynomials B are λᵢ² and 2λᵢλⱼ of the barycentric coordinates λ, for the pairs i ≤ j. They add up to 1, so all the
# coefficients of a constant are that constant.

"The pairs (i, j) of the quadratic polynomials of a simplex with K corners."
quadratic_pairs(K) = Tuple((i, j) for j in 1:K for i in 1:j)
const QUADRATIC_PAIRS = map(quadratic_pairs, (1, 2, 3, 4))

"The mean of each quadratic polynomial over a part of a simplex, given by the barycentric coordinates of its corners."
function quadratic_means(corners::NTuple{K,NTuple{K,Float64}}) where {K}
    Λ = reduce(.+, corners)
    return map(QUADRATIC_PAIRS[K]) do (i, j)
        (i == j ? 1 : 2) * (Λ[i] * Λ[j] + sum(λ -> λ[i] * λ[j], corners)) / (K * (K + 1))
    end
end

"Their values at the barycentric point λ."
quadratic_values(λ::NTuple{K,Float64}) where {K} = map(((i, j),) -> (i == j ? 1 : 2) * λ[i] * λ[j], QUADRATIC_PAIRS[K])

"The mean of the product of each two of them over the whole simplex with K corners."
quadratic_gram(K) = bernstein_mass([ntuple(n -> (n == i) + (n == j), K) for (i, j) in QUADRATIC_PAIRS[K]])

"The rule of a face in the barycentric coordinates of the face, and the vertices of the first face."
face_rule(ref::ReferenceTriangle) = [(1 .- ref.tf) ./ 2 (1 .+ ref.tf) ./ 2], ref.wf
face_rule(ref::ReferenceTetrahedron) = ref.Lfq, ref.wfq
first_face(::ReferenceTriangle) = FACE_VERTICES[1]
first_face(::ReferenceTetrahedron) = TET_FACES[1]

"The values of the nodal basis of the first face at barycentric points `μ` of the face (points × nodes)."
function face_basis_at(ref, μ)
    λ = zeros(size(μ, 1), size(μ, 2) + 1)
    λ[:, collect(first_face(ref))] = μ
    return basis_at(ref, λ)[:, ref.face_nodes[:, 1]]
end

"""
    product_rule(Val(D), N) -> (λ, w)

A rule for a D-dimensional simplex that is exact for the product of two polynomials of degree N: barycentric points (points ×
corners) and weights that sum to 1.
"""
product_rule(::Val{1}, N) = ((t, w) = gauss_jacobi(N + 1, 0, 0); ([(1 .- t) ./ 2 (1 .+ t) ./ 2], w ./ 2))
function product_rule(::Val{2}, N)
    N ≤ 6 && return as_rule(symmetric_tri_rule((1, 2, 3, 3, 4, 5)[N])...)
    r, s, w = stroud_rule(N + 1)
    return [-(r .+ s) ./ 2 (1 .+ r) ./ 2 (1 .+ s) ./ 2], w ./ 2
end
product_rule(::Val{3}, N) = as_rule(symmetric_tet_rule(N)...)
as_rule(λ, w) = [l[i] for l in λ, i in eachindex(first(λ))], w ./ sum(w)

"""
    VolumePoints

Points in a list of elements (or film elements) of a mesh:

- `basis`: the values of the nodal basis at the points (points × nodes), the same for every element;
- `λ`: the barycentric coordinates of the points in the element, or in the face that is the film element;
- `ζ`: for film elements, the place of each point across the film, from −½ to ½, else zero;
- `volume`: what each point stands for (points × elements, internal units);
- `position`: of the points (m), points × elements for each axis of the scene;
- `factors`: the elements as products of simplices, each given by its axes and the coordinates of its corners along
  them (m, corners × elements for each axis);
- `curved`: whether an element has curved sides, which its corners do not show.
"""
struct VolumePoints{D,K,S<:Tuple}
    basis::Matrix{Float64}
    λ::Vector{NTuple{K,Float64}}
    ζ::Vector{Float64}
    volume::Matrix{Float64}
    position::NTuple{D,Matrix{Float64}}
    factors::S
    curved::Vector{Bool}
end

"The largest number of cells of the size `width` (m) across one of the elements with the nodes `x` (nodes × elements for each axis, m)."
function cells_across(x, width)
    extent(nodes) = maximum(nodes; init = -Inf) - minimum(nodes; init = Inf)
    return maximum(((nodes, w),) -> maximum(k -> extent(@view nodes[:, k]) / w, axes(nodes, 2); init = 0.0), zip(x, width); init = 0.0)
end

"""
The number of parts along an edge that keeps every part of an element within a cell or two, and gives the points of the `rule`
that a quadratic polynomial needs.
"""
parts_for(cells, rule) = max(length(rule[2]) < length(QUADRATIC_PAIRS[size(rule[1], 2)]) ? 2 : 1, ceil(Int, cells - 1e-6))

"The Jacobian determinants of a list of elements at points where `basis` (points × nodes) holds the values of the nodal basis."
function jacobians(m::AbstractDGMesh{D}, elements, basis) where {D}
    slopes = [[basis * (∂ * x[1:nnodes(m), elements]) for ∂ in derivatives(m.ref)] for x in coordinates(m)]          # ∂x_a/∂ξ_b
    return [abs(det([slopes[a][b][q, k] for a in 1:D, b in 1:D])) for q in axes(basis, 1), k in eachindex(elements)]
end

"""
    VolumePoints(mesh, elements, width, units)

The points of a list of elements: a volume rule, repeated in parts that are no wider than the
cells of a magnet, `width` (m).
"""
function VolumePoints(m::AbstractDGMesh{D}, elements, width, units) where {D}
    ref, L₀ = m.ref, unit_scale(units, Length())
    nodes, rule = map(x -> x[1:nnodes(m), elements] .* L₀, coordinates(m)), volume_rule(ref)
    λ, w = parts_rule(rule, D, parts_for(cells_across(nodes, width), rule))
    basis = basis_at(ref, λ)
    volume = isempty(elements) ? zeros(length(w), 0) : sum(rule[2]) .* w .* jacobians(m, elements, basis)
    at_corners = basis_at(ref, Matrix(1.0I, D + 1, D + 1))
    return VolumePoints(basis, barycentric(λ, Val(D + 1)), zeros(length(w)), volume, map(x -> basis * x, nodes),
                        ((ntuple(identity, Val(D)), map(x -> at_corners * x, nodes)),), Vector{Bool}(m.curved_id[elements] .> 0))
end
barycentric(λ, ::Val{K}) where {K} = [ntuple(i -> λ[q, i], Val(K)) for q in axes(λ, 1)]

"The same for the film elements `items`: the rule of their faces, and pairs of Gauss points across the film."
function film_points(m::AbstractDGMesh{D}, items, width, units) where {D}
    ref, f, L₀ = m.ref, m.film, unit_scale(units, Length())
    nodes = map(x -> x[:, items], film_positions(m))
    along, rule = ntuple(i -> i < f.axis ? i : i + 1, Val(D - 1)), face_rule(ref)
    μ, w = parts_rule(rule, D - 1, parts_for(cells_across(map(a -> nodes[a] .* L₀, along), map(a -> width[a], along)), rule))
    face_basis, at_corners = face_basis_at(ref, μ), face_basis_at(ref, Matrix(1.0I, D, D))
    layers = max(1, ceil(Int, maximum(f.thickness[items]; init = 0.0) * L₀ / width[f.axis] - 1e-6))
    ζ = [(j - 0.5 + side / (2sqrt(3))) / layers - 0.5 for j in 1:layers for side in (-1, 1)]
    basis, across = repeat(face_basis, length(ζ)), repeat(ζ; inner = length(w))
    whole = sum(face_weights(ref))                                                        # of the reference face
    volume = [whole * f.area[e] * f.thickness[e] * w[mod1(q, length(w))] / length(ζ) for q in eachindex(across), e in items]
    position = ntuple(a -> (basis * nodes[a] .+ (a == f.axis) .* across .* f.thickness[items]') .* L₀, D)
    ends = (nodes[f.axis][1, :]' .+ [-0.5, 0.5] .* f.thickness[items]') .* L₀
    factors = ((along, map(a -> at_corners * nodes[a] .* L₀, along)), ((f.axis,), (ends,)))
    return VolumePoints(basis, repeat(barycentric(μ, Val(D)), length(ζ)), across, volume, position, factors, fill(false, length(items)))
end

"The position (m) of point q of element k."
position_of(p::VolumePoints, q, k) = map(x -> x[q, k], p.position)

"""
    cut_simplex(corners, axes, cells) -> [(indices, share, corners), …]

Cut a simplex along the faces of the cells of a magnet: the indices of the cell of each part along the `axes`, its share of
the volume, and its corners. A corner has a coordinate (m) for each of the `axes`, and behind them any other numbers that
vary linearly in the simplex.

The edge from the lowest to the highest corner along an axis meets a face at the point p, at the fraction t of its
length. p splits the simplex into one with p in place of the highest corner, whose share is t, and one with p in
place of the lowest. The two are cut further until no face runs through them.
"""
function cut_simplex(corners::C, axes::NTuple{K,Int}, cells::MagneticCells) where {M,K,C<:NTuple{M,NTuple{<:Any,Float64}}}
    parts, todo = Tuple{NTuple{K,Int},Float64,C}[], [(corners, 1.0)]
    while !isempty(todo)
        c, share = pop!(todo)
        j, face = face_within(c, axes, cells)
        if j == 0
            push!(parts, (ntuple(j -> cell_index(cells, axes[j], sum(x -> x[j], c) / M), Val(K)), share, c))
        else
            low, high = argmin(i -> c[i][j], 1:M), argmax(i -> c[i][j], 1:M)
            t = (face - c[low][j]) / (c[high][j] - c[low][j])
            p = Base.setindex(c[low] .+ t .* (c[high] .- c[low]), face, j)
            push!(todo, (Base.setindex(c, p, high), t * share), (Base.setindex(c, p, low), (1 - t) * share))
        end
    end
    return parts
end

"A face between two cells that runs through a simplex, as (place of its axis in `axes`, coordinate), or (0, 0.0)."
function face_within(corners, axes, cells)
    for (j, a) in enumerate(axes)
        lo, hi = extrema(c -> (c[j] - cells.lo[a]) / cells.width[a], corners)
        first, last = max(floor(Int, lo + 1e-9) + 1, 1), min(ceil(Int, hi - 1e-9) - 1, cells.count[a] - 1)
        first ≤ last && return j, cells.lo[a] + (first + last) ÷ 2 * cells.width[a]
    end
    return 0, 0.0
end

"""
    cell_moments(points, k, cells) -> [(number of the cell, moments), …]

The parts of element k of the list in the cells of a magnet: the integral of each quadratic polynomial over a part, divided
by the volume of the element. The moments of a part add up to its share of the volume. They are exact for an element with
straight sides, and summed over its points for a curved one.
"""
function cell_moments(p::VolumePoints{D,K}, k, cells::MagneticCells) where {D,K}
    p.curved[k] && return point_moments(p, k, r -> cell_at(cells, r))
    axes, x = p.factors[1]
    parts = [(put((1, 1, 1), axes, I), share .* quadratic_means(map(c -> last_entries(c, Val(K)), corners)))
             for (I, share, corners) in cut_simplex(near_corners(axes, x, k, cells), axes, cells)]
    for (axes, x) in Base.tail(p.factors)                                          # across a film
        cuts = cut_simplex(near_corners(axes, x, k, cells), axes, cells)
        parts = [(put(I, axes, J), share .* moments) for (I, moments) in parts for (J, share, _) in cuts]
    end
    return merged([(cell_number(cells, I), moments) for (I, moments) in parts])
end
last_entries(c::NTuple{N}, ::Val{K}) where {N,K} = ntuple(i -> c[N - K + i], Val(K))

"The same for the points of the element, sorted by `place` of their positions."
function point_moments(p::VolumePoints, k, place::F) where {F}
    volume = @view p.volume[:, k]
    total = sum(volume)
    return merged([(place(position_of(p, q, k)), volume[q] / total .* quadratic_values(p.λ[q])) for q in eachindex(volume)])
end

"The mean of the product of each two quadratic polynomials over the points of element k."
point_gram(p::VolumePoints, k) = (B = reduce(hcat, collect.(quadratic_values.(p.λ))); B * Diagonal(p.volume[:, k] ./ sum(@view p.volume[:, k])) * B')

"The shares of the volume of element k of the list in the cells of a magnet, as (number of the cell, share) pairs."
cell_shares(p::VolumePoints, k, cells) = [(number, sum(moments)) for (number, moments) in cell_moments(p, k, cells)]

"The indices I with J in the places `axes`."
put(I, axes, J) = ntuple(a -> (j = findfirst(==(a), axes); j === nothing ? I[a] : J[j]), Val(3))

"The corners of a simplex, on a periodic axis on the side of the magnet, each with its barycentric coordinates behind its position."
function near_corners(axes::NTuple{K}, x, k, cells) where {K}
    shift = ntuple(j -> (middle = sum(@view x[j][:, k]) / (K + 1); near_magnet(cells, axes[j], middle) - middle), Val(K))
    return ntuple(i -> (ntuple(j -> x[j][i, k] + shift[j], Val(K))..., ntuple(n -> Float64(n == i), Val(K + 1))...), Val(K + 1))
end
