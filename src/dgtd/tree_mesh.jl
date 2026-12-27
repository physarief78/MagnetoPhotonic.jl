# The DG mesh whose elements are the leaves of an `ElementTree`, made from the mesh before the change, and the matrices that carry fields
# from one to the other.
#
# A half covers a part of the reference element of its parent, so the polynomials of the parent are polynomials there too:
#
#     split:  u_h = P_h u,                                 joined:  M u = Σ_h P_hᵀ M_h u_h,    M = Σ_h P_hᵀ M_h P_h,
#
# with the matrix P_h that takes the values at the nodes of the parent to those at the nodes of the half h, and the mass matrices M_h of
# `mass_matrix`. To split changes no field. To join is the projection for which ∫u keeps its value and the energy Σ_h u_hᵀM_h u_h never grows, on
# straight and on curved elements, whose weight-adjusted mass matrices it uses; it gives back what a split had made. The map of a curved element is
# a polynomial of the same kind, and P_h gives that of its halves: the shape of the mesh stays that of the first one.
#
# For straight elements M is the mass matrix of the parent. For a curved one that would be at most M with exact integrals. The solver
# integrates 1/J by a rule that is exact for constant J, so the energy that it finds for the same field in the parent differs a little: by up to 1e-7 for a field of
# degree 1, and up to 7 % for the part of degree 3 in the tetrahedra along a gold sphere of 200 nm in a mesh of 48 nm. That part is what the
# criterion keeps small.

"The barycentric coordinates of the nodes of an element, nodes × corners."
barycentric_nodes(ref::ReferenceTriangle) = hcat(-(ref.r .+ ref.s) ./ 2, (1 .+ ref.r) ./ 2, (1 .+ ref.s) ./ 2)
barycentric_nodes(ref::ReferenceTetrahedron) = ref.L

"The matrices P_h of all `halves` h."
function halving_matrices(ref, ::Val{D}) where {D}
    L = barycentric_nodes(ref)
    corner(i) = [i == D + 2 ? (j ≤ 2 ? 0.5 : 0.0) : Float64(i == j) for j in 1:D+1]
    return [basis_at(ref, L * reduce(hcat, corner.(half))') for half in halves(Val(D))]
end

"""
    FieldMoves

How nodal values on one mesh give those on the next: for element k the sum over the entries e = `first[k]`, …, `first[k + 1]` - 1 of matrix `matrix[e]`
times the values of the old element `source[e]`. Number 0 stands for the matrix 1, of an element that stays.
"""
struct FieldMoves{I<:AbstractVector,A}
    first::I
    source::I
    matrix::I
    matrices::A
end

"The [`FieldMoves`](@ref) from the leaves `before`, the elements of the mesh m, to the leaves `now`, with their [`origins`](@ref) and the P_h of [`halving_matrices`](@ref)."
function FieldMoves(m::AbstractDGMesh, tree::ElementTree, before, now, (from, count), P)
    M = m.ref.mass
    matrices, number = Matrix{Float64}[], Dict{Tuple{Bool,Vector{Int}},Int}()
    down(way) = foldl((T, h) -> P[h] * T, way; init = Matrix(1.0I, size(M)))
    known(joined, way) = get!(number, (joined, way)) do
        T = down(way)
        push!(matrices, joined ? M \ (T' * M) .* exp2(-length(way)) : T)
        length(matrices)
    end
    first, source, matrix = Int[1], Int[], Int[]
    for (i, e) in enumerate(now)
        old = from[i]:from[i] + count[i] - 1
        append!(source, old)
        if count[i] == 1
            push!(matrix, e == before[old[1]] ? 0 : known(false, way_down(tree, before[old[1]], e)))
        elseif m.curved_id[old[1]] == 0
            append!(matrix, [known(true, way_down(tree, e, before[k])) for k in old])
        else
            parts = [(T = down(way_down(tree, e, before[k])); (T' * mass_matrix(m, k), T)) for k in old]
            total = cholesky(Symmetric(sum(PM * T for (PM, T) in parts)))
            append!(matrices, [total \ PM for (PM, _) in parts])
            append!(matrix, length(matrices) - length(parts) + 1:length(matrices))
        end
        push!(first, length(source) + 1)
    end
    return FieldMoves(first, source, matrix, matrices)
end

"The columns of nodal values `x` of the elements `list` of the new mesh."
function moved_columns(moves::FieldMoves, x, list)
    out = zeros(size(x, 1), length(list))
    Threads.@threads for i in eachindex(list)
        for e in moves.first[list[i]]:moves.first[list[i] + 1]-1
            t = moves.matrix[e]
            old = view(x, :, moves.source[e])
            t == 0 ? (out[:, i] .+= old) : mul!(view(out, :, i), moves.matrices[t], old, 1.0, 1.0)
        end
    end
    return out
end

"The arrays of a mesh with a column for each element; those with one for each curved element are its `curved_arrays`."
element_arrays(m::DGMesh) = (; m.x, m.y, m.rx, m.sx, m.ry, m.sy, m.J, m.nx, m.ny, m.fscale, m.size)
element_arrays(m::DGMesh3D) = (; m.x, m.y, m.z, m.vol, m.J, m.face_n, m.fscale, m.size)

"Column `from[i]` of `a`, or column -`from[i]` of `b`, for each i."
function picked_columns(a::Array{T,N}, b::Array{T,N}, from) where {T,N}
    n = prod(Base.front(size(a)); init = 1)
    out = Array{T,N}(undef, Base.front(size(a))..., length(from))
    Threads.@threads for i in eachindex(from)
        k = from[i]
        k > 0 ? copyto!(out, (i - 1) * n + 1, a, (k - 1) * n + 1, n) : copyto!(out, (i - 1) * n + 1, b, (-k - 1) * n + 1, n)
    end
    return out
end

"""
    leaf_mesh(m, first_mesh, tree, before, now, P, units) -> (; mesh, moves, fresh)

The mesh of the leaves `now` from the mesh `m` of the leaves `before`: elements that stay keep their geometry, and only that of the `fresh` ones is
worked out. The medium of an element, its codes at outer faces and the point that says on which side of a surface it lies are those of its root in
the `first_mesh`: the regions of sources and monitors never move.
"""
function leaf_mesh(m::M, first_mesh::M, tree::ElementTree{D}, before, now, P, units) where {D,M<:AbstractDGMesh{D}}
    from, count = origins(tree, before, now)
    moves = FieldMoves(m, tree, before, now, (from, count), P)
    fresh = [i for i in eachindex(now) if before[from[i]] != now[i]]
    nodes, root = tree.nodes, [tree.nodes[e].root for e in now]
    bends = [first_mesh.curved_id[r] > 0 for r in root]

    # The nodes of new elements: from their corners, or with the map of a curved element from its parent or its halves.
    x = map(xa -> moved_columns(moves, xa, fresh), coordinates(m))
    λ, inv_L₀ = barycentric_nodes(m.ref), 1 / unit_scale(units, Length())
    for (i, k) in enumerate(fresh)
        bends[k] && continue
        for a in 1:D
            mul!(view(x[a], :, i), λ, [p[a] * inv_L₀ for p in nodes[now[k]].places])
        end
    end
    factors = leaf_factors(m.ref, x, bends[fresh], [nodes[now[k]].places for k in fresh], inv_L₀)
    place = copy(from)                                            # of the columns, below 0 in the arrays of the new elements
    place[fresh] .= .-eachindex(fresh)
    arrays, new_arrays = element_arrays(m), (; NamedTuple{(:x, :y, :z)[1:D]}(x)..., factors...)
    columns = map(f -> picked_columns(arrays[f], new_arrays[f], place), NamedTuple{keys(arrays)}(keys(arrays)))
    curved = findall(bends)
    curved_id = zeros(Int, length(now))
    curved_id[curved] = eachindex(curved)
    curved_place = [place[k] > 0 ? m.curved_id[place[k]] : -factors.curved_id[-place[k]] for k in curved]
    curves = curved_arrays(m)
    curved_columns = map(f -> picked_columns(curves[f], new_arrays[f], curved_place), NamedTuple{keys(curves)}(keys(curves)))

    mesh = remade(m; columns..., curved_columns..., curved, curved_id, medium = first_mesh.medium[root], centre = first_mesh.centre[:, root],
                  exterior = leaf_neighbours(tree, now, first_mesh))
    return (; mesh, moves, fresh)
end

leaf_factors(ref::ReferenceTriangle, x, bends, places, inv_L₀) = element_factors(ref, x..., bends)
leaf_factors(ref::ReferenceTetrahedron, x, bends, places, inv_L₀) =
    element_factors(ref, x..., bends, [p for corners in places for p in corners], [ntuple(i -> 4k + i, 4) for k in 0:length(places)-1], inv_L₀)

"A number for the order of the vertices of a face."
order_number(c::NTuple{2,Int}) = 1 + (c[1] < c[2])
order_number(c::NTuple{3,Int}) = 1 + (c[1] < c[2]) + 2(c[2] < c[3]) + 4(c[1] < c[3])

"The nodes of each face, among those of the face, in an order that the vertices alone settle, for each [`order_number`](@ref) of the vertices."
function face_orders(ref, ::Val{D}) where {D}
    λ = barycentric_nodes(ref)
    orders = fill(Int[], D == 2 ? 2 : 8, D + 1)
    for (f, left_out) in enumerate(across_from(Val(D))), c in Iterators.product(ntuple(_ -> 1:D, D)...)
        allunique(c) || continue
        vertices = [i for i in 1:D+1 if i != left_out][sortperm(collect(c))]
        orders[order_number(c), f] = sortperm([Tuple(round(λ[n, v]; digits = 9) for v in vertices) for n in ref.face_nodes[:, f]])
    end
    return orders
end

"The node across each face node of a mesh of leaves, as `exterior` in the [`DGMesh`](@ref), from the vertices that two elements share."
function leaf_neighbours(tree::ElementTree{D}, now, first_mesh) where {D}
    ref, K = first_mesh.ref, length(now)
    Nfp, stride, orders = nface_nodes(ref), ncomponents(first_mesh) * first_mesh.npad, face_orders(ref, Val(D))
    vertices = map(o -> Tuple(i for i in 1:D+1 if i != o), across_from(Val(D)))
    corners(f, k) = (c = tree.nodes[now[k]].corners; map(i -> c[i], vertices[f]))
    bits = 64 ÷ D
    length(tree.uses) < 2^min(bits, 62) || throw(ArgumentError("the mesh has too many vertices to change"))
    names = Matrix{UInt64}(undef, D + 1, K)                       # one number for each face, the same from both sides
    Threads.@threads for k in 1:K
        for f in 1:D+1
            names[f, k] = foldl((n, v) -> (n << bits) | v % UInt64, sort_few(corners(f, k)); init = UInt64(0))
        end
    end
    exterior = zeros(Int, (D + 1) * Nfp, K)
    function connect!((f, k), (f2, k2))
        mine, theirs = orders[order_number(corners(f, k)), f], orders[order_number(corners(f2, k2)), f2]
        for i in 1:Nfp
            exterior[(f - 1) * Nfp + mine[i], k] = stride * (k2 - 1) + ref.face_nodes[theirs[i], f2]
        end
    end
    sorted, places, i = sortperm(vec(names)), CartesianIndices(names), 1
    while i ≤ length(sorted)
        a = places[sorted[i]]
        if i < length(sorted) && names[sorted[i + 1]] == names[a]
            b = places[sorted[i + 1]]
            connect!(Tuple(a), Tuple(b))
            connect!(Tuple(b), Tuple(a))
            i += 2
        else
            f, k = Tuple(a)
            (; root, sides) = tree.nodes[now[k]]
            code = sides[f] == 0 ? 1 : neighbour(first_mesh, root, sides[f])
            code ≤ 0 || error("a face of the changed mesh has no neighbour")
            exterior[(f - 1) * Nfp + 1:f * Nfp, k] .= code
            i += 1
        end
    end
    return exterior
end
sort_few(c::NTuple{2,Int}) = minmax(c...)
sort_few(c::NTuple{3,Int}) = sorted3(c...)
