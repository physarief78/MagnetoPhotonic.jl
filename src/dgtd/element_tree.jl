# Meshes that change by halving. Every element of the first mesh is the root of a binary tree, and the leaves of the trees are the
# elements of the present mesh. An element (v₁, v₂, …) is halved at the middle m of the edge from v₁ to v₂. Each half lists the edge
# where it will be halved itself first and m last.
#
# Triangles follow the rule of the newest vertex, (v₁, v₂, v₃) → (v₃, v₁, m) and (v₂, v₃, m). Tetrahedra follow Arnold, Mukherjee and
# Pouly (2000, SIAM J. Sci. Comput. 22, 431): every face has a marked edge, the same for both elements that share it.
#
#   - A half is halved next at the marked edge of the face that it keeps whole.
#   - The two halves of a face that was cut are marked at the edge across from m.
#   - The new face between the halves is marked there too. If the marked edges of the parent lay in one plane and it had the flag, the mark
#     goes from m to the edge where the half is halved next instead.
#   - A half gets the flag if the marked edges of its parent lay in one plane and it had none.
#
# With both rules a root has halves of only a few shapes, however often they are halved, and halving every element with a vertex in the
# middle of an edge ends after a few rounds.

"The halves of a triangle and of a tetrahedron by the numbers of the vertices of their parent, with m as the next number."
const TRIANGLE_HALVES = ((3, 1, 4), (2, 3, 4))
const TETRAHEDRON_HALVES = Tuple((a..., 5) for s in (1, 2) for a in ((s, 3, 4), (3, s, 4), (s, 4, 3), (4, s, 3), (3, 4, s), (4, 3, s)))
halves(::Val{2}) = TRIANGLE_HALVES
halves(::Val{3}) = TETRAHEDRON_HALVES

"The vertex that each face leaves out, and the edges of an element."
across_from(::Val{2}) = (3, 1, 2)
across_from(::Val{3}) = (1, 2, 3, 4)
simplex_edges(::Val{2}) = ((1, 2), (1, 3), (2, 3))
simplex_edges(::Val{3}) = ((1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4))

"The marked edges of the faces across from v₁ and from v₂, by the numbers of their vertices, and the flag of the rule above."
struct FaceMarks
    edges::NTuple{2,NTuple{2,Int}}
    flag::Bool
end

"The two halves of an element: the number of each in `halves` and its marks."
divide(::Nothing) = ((1, nothing), (2, nothing))
function divide(marks::FaceMarks)
    end_across(edge, i) = edge[1] == i ? edge[2] : edge[2] == i ? edge[1] : 0
    planar = end_across(marks.edges[1], 2) == end_across(marks.edges[2], 1) != 0
    return ntuple(Val(2)) do s                                    # the half that keeps vertex s
        a, b = marks.edges[3 - s]
        c = 3 + 4 + s - a - b
        is_even((a, b, c, 3 - s)) || ((a, b) = (b, a))            # so that its volume is positive
        mark(across, i) = (i, across == s && planar && marks.flag ? 4 : 3)
        return findfirst(==((a, b, c, 5)), TETRAHEDRON_HALVES)::Int, FaceMarks((mark(a, 2), mark(b, 1)), planar && !marks.flag)
    end
end
is_even(p) = iseven(count(p[i] > p[j] for j in eachindex(p) for i in 1:j-1))

"""
    TreeNode

An element that is or was part of the mesh, or will be again.

- `corners`: its vertices. On a periodic axis the two ends share theirs;
- `places`: the positions of the vertices (m), for straight elements;
- `marks`: [`FaceMarks`](@ref) of a tetrahedron, nothing for a triangle;
- `parent`, and `half`, its number among the `halves` of the parent; both 0 for a root;
- `splits`: how often its `root` was halved to make it;
- `sides`: the face of the root on which each of its faces lies, or 0 for a face inside the root.
"""
struct TreeNode{D,V,M}
    corners::NTuple{V,Int}
    places::NTuple{V,NTuple{D,Float64}}
    marks::M
    parent::Int
    half::Int
    splits::Int
    root::Int
    sides::NTuple{V,Int}
end

"""
    ElementTree(mesh; same = nothing)

The trees of the elements of a mesh from [`turned`](@ref). `same[v]` is the vertex that v coincides with across the periodic axes.

- `nodes`: the roots in the order of the mesh, then the halves, the two of an element together;
- `child`: the first half of each node, or 0;
- `leaf`: whether a node is an element of the present mesh;
- `middle`: the vertex in the middle of every edge that was ever halved;
- `uses`: the number of leaves at each vertex;
- `cut`: the vertices at the ends of an edge halved since the mesh was last closed;
- `side_of_half`: the face of the parent on which face f of half h lies, or 0.
"""
struct ElementTree{D,V,M}
    nodes::Vector{TreeNode{D,V,M}}
    roots::Int
    child::Vector{Int}
    leaf::Vector{Bool}
    middle::Dict{NTuple{2,Int},Int}
    uses::Vector{Int}
    cut::Vector{Bool}
    side_of_half::Matrix{Int}
end

dimension(::ElementTree{D}) where {D} = D

function ElementTree(mesh::DGGeometryMesh; same = 1:length(mesh.points))
    D = length(first(mesh.points))
    lengths = edge_lengths(mesh, same)
    root(k, t, corners) = TreeNode(corners, map(v -> mesh.points[v], t), root_marks(Val(D), corners, lengths), 0, 0, 0, k, ntuple(identity, D + 1))
    roots = TreeNode{D,D + 1,D == 2 ? Nothing : FaceMarks}[root(k, t, map(v -> same[v], t)) for (k, t) in enumerate(simplices(mesh))]
    side_of_half = zeros(Int, D + 1, length(halves(Val(D))))
    for (h, half) in enumerate(halves(Val(D))), (f, left_out) in enumerate(across_from(Val(D)))
        # A face lies on the face of the parent across from its vertex g if none of its vertices is g, or m with g at an end of the edge.
        numbers = [half[i] for i in 1:D+1 if i != left_out]
        g = findfirst(g -> !(g in numbers) && !(g ≤ 2 && D + 2 in numbers), 1:D+1)
        side_of_half[f, h] = g === nothing ? 0 : findfirst(==(g), across_from(Val(D)))
    end
    tree = ElementTree(roots, length(roots), zeros(Int, length(roots)), fill(false, length(roots)), Dict{NTuple{2,Int},Int}(),
                       zeros(Int, length(mesh.points)), fill(false, length(mesh.points)), side_of_half)
    foreach(k -> set_leaf!(tree, k, true), eachindex(roots))
    return tree
end

"The lengths of the edges of a mesh under their two vertices, sorted; the two sides of a periodic axis have to agree on them."
function edge_lengths(mesh, same)
    D = length(first(mesh.points))
    found = Dict{NTuple{2,Int},Tuple{Float64,NTuple{D,Float64}}}()
    for t in simplices(mesh), (i, j) in simplex_edges(Val(D))
        a, b = same[t[i]], same[t[j]]
        a > b && ((a, b, i, j) = (b, a, j, i))
        along = mesh.points[t[j]] .- mesh.points[t[i]]
        l, first_along = get!(() -> (norm(along), along), found, (a, b))
        a != b && norm(along .- first_along) < 1e-6 * l ||
            throw(ArgumentError("a mesh that changes needs at least three elements along a periodic axis"))
    end
    return Dict(edge => l for (edge, (l, _)) in found)
end

"The longest edge in a list of pairs of corners. Edges of the same length rank by their vertices, so that all elements agree."
longest_edge(corners, list, lengths) =
    argmax(((i, j),) -> (edge = minmax(corners[i], corners[j]); (lengths[edge], edge)), list)

root_marks(::Val{2}, corners, lengths) = nothing
root_marks(::Val{3}, corners, lengths) =
    FaceMarks((longest_edge(corners, ((2, 3), (2, 4), (3, 4)), lengths), longest_edge(corners, ((1, 3), (1, 4), (3, 4)), lengths)), false)

"""
    turned(mesh, same) -> mesh

The mesh with the vertices of each element in an order that puts its longest edge first, where an [`ElementTree`](@ref) halves it.
"""
function turned(mesh::TriangleMesh, same)
    lengths = edge_lengths(mesh, same)
    triangles = map(mesh.triangles) do t
        edge = longest_edge(map(v -> same[v], t), simplex_edges(Val(2)), lengths)
        edge == (1, 2) ? t : edge == (2, 3) ? (t[2], t[3], t[1]) : (t[3], t[1], t[2])
    end
    return TriangleMesh(mesh.points, triangles; mesh.tags)
end
function turned(mesh::TetrahedronMesh, same)
    lengths = edge_lengths(mesh, same)
    tetrahedra = map(mesh.tetrahedra) do t
        a, b = longest_edge(map(v -> same[v], t), simplex_edges(Val(3)), lengths)
        c, d = (i for i in 1:4 if i != a && i != b)
        (t[a], t[b], t[c], t[d])                                  # the constructor puts the last two in the right order
    end
    return TetrahedronMesh(mesh.points, tetrahedra; mesh.tags)
end

"Make a node a leaf, or not, and count the leaves at its vertices."
function set_leaf!(tree::ElementTree, e, on)
    tree.leaf[e] = on
    for v in tree.nodes[e].corners
        tree.uses[v] += on ? 1 : -1
    end
    return nothing
end

"The first of the two halves of a node, made at the first call."
function halves_of!(tree::ElementTree{D}, e) where {D}
    tree.child[e] > 0 && return tree.child[e]
    n = tree.nodes[e]
    m = get!(tree.middle, minmax(n.corners[1], n.corners[2])) do
        push!(tree.uses, 0)
        push!(tree.cut, false)
        length(tree.uses)
    end
    corners, places = (n.corners..., m), (n.places..., (n.places[1] .+ n.places[2]) ./ 2)
    for (h, marks) in divide(n.marks)
        numbers = halves(Val(D))[h]
        sides = ntuple(f -> (g = tree.side_of_half[f, h]; g == 0 ? 0 : n.sides[g]), Val(D + 1))
        push!(tree.nodes, TreeNode(map(i -> corners[i], numbers), map(i -> places[i], numbers), marks, e, h, n.splits + 1, n.root, sides))
        push!(tree.child, 0)
        push!(tree.leaf, false)
    end
    return tree.child[e] = length(tree.nodes) - 1
end

"The present leaves in the order of the trees, in which the leaves below any node stand together."
function present_leaves(tree::ElementTree)
    list = Int[]
    foreach(e -> add_leaves!(list, tree, e), 1:tree.roots)
    return list
end
function add_leaves!(list, tree, e)
    tree.leaf[e] && return push!(list, e)
    add_leaves!(list, tree, tree.child[e])
    return add_leaves!(list, tree, tree.child[e] + 1)
end

"The tree only appends nodes and vertices. Keep their lengths to undo an unsuccessful proposal."
tree_snapshot(tree::ElementTree) = (length(tree.nodes), length(tree.uses))

"Discard new branches and midpoints and rebuild the active vertex counts, even after an interrupted split."
function restore_tree!(tree::ElementTree, before, snapshot)
    nodes, vertices = snapshot
    resize!(tree.nodes, nodes)
    resize!(tree.child, nodes)
    for e in eachindex(tree.child)
        tree.child[e] > nodes && (tree.child[e] = 0)
    end
    filter!(pair -> last(pair) ≤ vertices, tree.middle)
    fill!(resize!(tree.cut, vertices), false)
    fill!(resize!(tree.uses, vertices), 0)
    fill!(resize!(tree.leaf, nodes), false)
    foreach(e -> set_leaf!(tree, e, true), before)
    return nothing
end

# ---------------------------------------------------------------------------------------
# Finer and coarser meshes.

"""
    split_leaves!(tree, list, times)

Halve the leaf `list[i]` `times[i]` times, and then every leaf that has a vertex in the middle of one of its edges, until there is none.
"""
function split_leaves!(tree::ElementTree{D}, list, times) where {D}
    now = Int[]
    foreach((e, n) -> split_leaf!(now, tree, e, n), list, times)
    done = false
    while !done
        done = true
        for i in eachindex(now)
            has_middle(tree, tree.nodes[now[i]].corners) || continue
            first_half = replace_leaf!(tree, now[i])
            now[i], done = first_half, false
            push!(now, first_half + 1)
        end
    end
    fill!(tree.cut, false)
    return nothing
end

function split_leaf!(now, tree, e, times)
    times == 0 && return push!(now, e)
    first_half = replace_leaf!(tree, e)
    split_leaf!(now, tree, first_half, times - 1)
    return split_leaf!(now, tree, first_half + 1, times - 1)
end

"Put the two halves of a leaf in its place."
function replace_leaf!(tree, e)
    first_half = halves_of!(tree, e)
    foreach(v -> tree.cut[v] = true, tree.nodes[e].corners[1:2])
    set_leaf!(tree, e, false)
    set_leaf!(tree, first_half, true)
    set_leaf!(tree, first_half + 1, true)
    return first_half
end

"Whether the mesh has a vertex in the middle of an edge between these corners."
function has_middle(tree::ElementTree{D}, corners) where {D}
    for (i, j) in simplex_edges(Val(D))
        a, b = corners[i], corners[j]
        tree.cut[a] && tree.cut[b] || continue
        m = get(tree.middle, minmax(a, b), 0)
        m > 0 && tree.uses[m] > 0 && return true
    end
    return false
end

"""
    join_leaves!(tree, list, value, growth, limit, stays)

Put elements in the place of their two halves, and again of theirs. `value[i]` belongs to the leaf `list[i]`; an element has `growth` times the larger
value of its halves, and gets their place if that is at most `limit`. All elements around the vertex that vanishes have to agree, and none with
`stays(e)` does.
"""
function join_leaves!(tree::ElementTree, list, value, growth, limit, stays)
    of_node = fill(Inf, length(tree.nodes))
    foreach((e, v) -> tree.leaf[e] && (of_node[e] = v), list, value)
    agree = zeros(Int, length(tree.uses))
    while true
        found = Int[]
        for e in present_leaves(tree)
            parent = tree.nodes[e].parent
            parent > 0 && tree.child[parent] == e && tree.leaf[e + 1] || continue
            growth * max(of_node[e], of_node[e + 1]) ≤ limit && !stays(parent) || continue
            push!(found, e)
            agree[last(tree.nodes[e].corners)] += 2
        end
        joined = filter(e -> (m = last(tree.nodes[e].corners); agree[m] == tree.uses[m]), found)
        foreach(e -> agree[last(tree.nodes[e].corners)] = 0, found)
        isempty(joined) && return nothing
        for e in joined
            parent = tree.nodes[e].parent
            of_node[parent] = growth * max(of_node[e], of_node[e + 1])
            set_leaf!(tree, e, false)
            set_leaf!(tree, e + 1, false)
            set_leaf!(tree, parent, true)
        end
    end
end

"""
    origins(tree, before, now) -> (first, count)

The leaves of the list `before` that take up the place of each leaf in the list `now`: `count` of them from number `first` on. That is one,
the leaf itself or one that was split, or all those that were joined. Both lists stand in the order of the trees.
"""
function origins(tree::ElementTree, before, now)
    share(e) = exp2(-tree.nodes[e].splits)                        # of the root
    first, count = zeros(Int, length(now)), ones(Int, length(now))
    p, left = 1, share(before[1])                                 # what is left of before[p]
    for (i, e) in enumerate(now)
        first[i] = p
        s = share(e)
        while s ≥ left > 0
            s -= left
            p += 1
            left = p ≤ length(before) ? share(before[p]) : 0.0
        end
        s > 0 && (left -= s)
        count[i] = max(1, p - first[i])
    end
    return first, count
end

"The halves on the way from a node down to another one below it, by their numbers in `halves`."
function way_down(tree::ElementTree, from, to)
    way = Int[]
    while to != from
        push!(way, tree.nodes[to].half)
        to = tree.nodes[to].parent
    end
    return reverse!(way)
end

"The leaf below a node that holds the point with the barycentric coordinates λ in the node, and its coordinates there."
function leaf_at(tree::ElementTree{D}, e, λ) where {D}
    while !tree.leaf[e]
        s = λ[1] ≥ λ[2] ? 1 : 2                                   # the half that keeps vertex s: v = 2m - vₛ for the other vertex
        e = tree.child[e] + s - 1
        λ = map(i -> i == s ? λ[s] - λ[3 - s] : i == D + 2 ? 2λ[3 - s] : λ[i], halves(Val(D))[tree.nodes[e].half])
    end
    return e, λ
end
