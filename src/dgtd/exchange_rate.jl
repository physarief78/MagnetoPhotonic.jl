# The rate at which the neighbours of an element change its fields, for the start of a step of `ADER_LTS` (dgtd/local_steps.jl):
#
#     g = P F(q, q′),    F(q, q′) = Σ_p L[:, p] f_p,
#
# with the fields q of the element and q′ of its neighbours at that time, the upwind fluxes f_p of `LinearMaxwell` for the jump at the
# face node p, times sJ/J, and the matrix L that lifts them into the element. The series of the element begins with this rate
# (dgtd/element_series.jl). It is a prediction: what one element gives to another is settled by the exchange at the end of the step,
# which takes the integrals over curved faces as `LinearMaxwell` does. Here the normal and sJ/J at the nodes of a face are enough.
#
# Why P. With all of F, waves about two elements long would grow slowly at degrees 3 and 4, and the steps could not be longer than without g.
# The projection P keeps the polynomials of low degree in full and of the highest one nothing, or only a part:
#
#     P = Σₘ wₘ (Πₘ − Πₘ₋₁),
#
# with Πₘ the L² projection onto the polynomials of degree m on the reference element and the weights wₘ of `START_WEIGHTS`. They were chosen on
# periodic meshes of triangles and tetrahedra of ten shapes, from the eigenvalues of one step of elements with one or two step lengths. With them
# steps are up to `step_factor` times as long as 2/(c μ), no wave grows by more than 10⁻⁹ of its size in a step at degree 4 and
# 10⁻¹⁰ at the others, and a resolved wave loses little more energy than the upwind fluxes themselves take.
#
# Around a `PointDipole` the jumps between the elements are as large as the fields, and what P leaves out is not small. There P = 1, with steps a
# quarter as long as elsewhere.

"The weights of the polynomials of degree 0, 1, …, N in the rate that a step starts with, for the degrees N of the elements."
const START_WEIGHTS = ((1, 1/2), (1, 1/2, 0), (1, 1, 3/4, 0), (1, 1, 1, 1, 0), (1, 1, 1, 1, 1, 3/5), (1, 1, 1, 1, 1, 1, 1), (1, 1, 1, 1, 1, 1, 1, 1))

"""
    step_factor(N, D)

How long a step of [`ADER_LTS`](@ref) may be with elements of degree N in D dimensions, in units of 2/(c μ) with the [`face_rates`](@ref) μ.
"""
step_factor(N, D) = (D == 2 ? (1.4, 1.2, 1.3, 1.4, 1.3, 1.0, 1.0) : (1.8, 1.3, 1.5, 1.5, 1.3))[N]

"Orthonormal polynomials on the reference element in the order of their degrees: QᵀR takes nodal values to the coefficients."
function ordered_modes(ref)
    N, x = ref.N, node_places(ref)
    powers = sort!(vec([p for p in Iterators.product(ntuple(_ -> 0:N, length(x))...) if sum(p) ≤ N]); by = sum)
    R = cholesky(Symmetric(ref.mass)).U
    Q = Matrix(qr(R * [prod(x[a][i]^p[a] for a in eachindex(x)) for i in eachindex(x[1]), p in powers]).Q)
    return (; Q, R, degrees = map(sum, powers))
end

"The projection P above as a matrix on the nodal values of an element."
function start_projection(ref)
    (; Q, R, degrees) = ordered_modes(ref)
    return R \ (Q * Diagonal([Float64(START_WEIGHTS[ref.N][n + 1]) for n in degrees]) * Q' * R)
end

"The transposed matrix from the nodal values of an element to the coefficients of the highest degree, whose squares add up to a mean over the element."
function highest_modes(ref)
    (; Q, R, degrees) = ordered_modes(ref)
    return R' * Q[:, degrees .== ref.N] ./ sqrt(sum(ref.mass))
end
node_places(ref::ReferenceTriangle) = (ref.r, ref.s)
node_places(ref::ReferenceTetrahedron) = ntuple(a -> ref.L[:, a + 1], 3)

# ---------------------------------------------------------------------------------------
# What a face node adds to the rates of the six or three components, times sJ/J, before the lift.

struct StraightFaces2D{M,Ar,A}
    nx::M
    ny::M
    fscale::M
    upwind::Ar
    Z::A
    inv_eps::A
end
struct StraightFaces3D{Ar,A}
    face::Ar
    inv_eps::A
end
"The faces of curved elements; `face` holds the normal n and sJ/J at their nodes, see [`face_normals`](@ref)."
struct CurvedFaces{D,Ar,I,A}
    dimension::Val{D}
    face::Ar
    curved_id::I
    upwind::Ar
    Z::A
    inv_eps::A
end
Adapt.@adapt_structure StraightFaces2D
Adapt.@adapt_structure StraightFaces3D
Adapt.@adapt_structure CurvedFaces

"The rates that face node p of element k, its node n on face f, gives to the fields `q`; e is the node across the face (`face_jump`)."
@inline function face_rate(s::StraightFaces2D, q, p, n, f, k, e, stride)
    @inbounds begin
        nx, ny, ie = s.nx[f, k], s.ny[f, k], s.inv_eps[k]
        c = s.fscale[f, k] * upwind_correction(nx, ny, face_jump(q, n, k, e, stride)..., s.upwind[1, f, k], s.upwind[2, f, k])
        return ie * ny * c, -ie * nx * c, s.Z[k] * c
    end
end
@inline function face_rate(s::StraightFaces3D, q, p, n, f, k, e, stride)
    @inbounds begin
        a, ie = ntuple(d -> s.face[d, f, k], Val(6)), s.inv_eps[k]
        e1, e2, e3, h1, h2, h3 = upwind_3d(a..., face_jump_3d(q, n, k, e, stride)...)
        return ie * e1, ie * e2, ie * e3, h1, h2, h3
    end
end
@inline function face_rate(s::CurvedFaces{2}, q, p, n, f, k, e, stride)
    @inbounds begin
        nx, ny, scale = ntuple(d -> s.face[d, p, s.curved_id[k]], Val(3))
        c = scale * upwind_correction(nx, ny, face_jump(q, n, k, e, stride)..., s.upwind[1, f, k], s.upwind[2, f, k])
        ie = s.inv_eps[k]
        return ie * ny * c, -ie * nx * c, s.Z[k] * c
    end
end
@inline function face_rate(s::CurvedFaces{3}, q, p, n, f, k, e, stride)
    @inbounds begin
        nx, ny, nz, scale = ntuple(d -> s.face[d, p, s.curved_id[k]], Val(4))
        ie = s.inv_eps[k]
        e1, e2, e3, h1, h2, h3 = upwind_3d(nx, ny, nz, scale * s.upwind[1, f, k], s.upwind[2, f, k], s.upwind[3, f, k],
                                           face_jump_3d(q, n, k, e, stride)...)
        return ie * e1, ie * e2, ie * e3, h1, h2, h3
    end
end

"""
    face_normals(m, metric) -> (D + 1) × face nodes × curved elements

The outward normal n and sJ/J at the face nodes of the curved elements, from the `metric` of [`node_metrics`](@ref). n sJ/J is −∇λ of the corner
across the face, with the barycentric coordinate λ on a scale that runs over the length of the reference element. Of the reference coordinates ξ, that
of corner b + 1 is ξ_b, and that of the first corner falls with all of them.
"""
function face_normals(m::AbstractDGMesh{D}, metric) where {D}
    nodes, corners = m.ref.face_nodes, D == 2 ? (3, 1, 2) : (1, 2, 3, 4)
    faces = zeros(D + 1, length(nodes), size(metric, 3))
    for c in axes(metric, 3), f in 1:D+1, l in axes(nodes, 1)
        slope(b) = [metric[nodes[l, f], b + D * (a - 1), c] for a in 1:D]
        v = corners[f] == 1 ? sum(slope, 1:D) : -slope(corners[f] - 1)
        faces[:, (f - 1) * size(nodes, 1) + l, c] = [v ./ norm(v); norm(v)]
    end
    return faces
end

@inline nfaces(::Val{3}) = 3
@inline nfaces(::Val{6}) = 4

# ---------------------------------------------------------------------------------------
# f ← w Σ_p L[:, p] f_p for the fields `q`, or that added to f, in the elements of a list. `exterior` is that of the mesh or one that
# points to other columns of `q`. NF counts the nodes of one face.

"CPU: one work-item per element."
@kernel function rate_elements!(f, @Const(q), @Const(list), faces, @Const(face_nodes), @Const(exterior), @Const(lift), w, ::Val{Added},
                                vc::Val{C}, vnp::Val{NP}, ::Val{NF}) where {Added,C,NP,NF}
    k = Int(@inbounds list[@index(Global)])
    R = zero_work(typeof(w), Val(C * NP))
    for side in 1:nfaces(vc), l in 1:NF
        p = (side - 1) * NF + l
        rate = @inbounds face_rate(faces, q, p, Int(face_nodes[p]), side, k, Int(exterior[p, k]), NP)
        lift_rate!(R, lift, p, rate, 0, vnp)
    end
    X = zero_work(typeof(w), Val(C * NP))
    scale_to!(X, w, R, Val(C * NP))
    Added ? add_fields!(f, k, X, vc, vnp) : store_fields!(f, k, X, vc, vnp)
end

# One component after the other: a closure over the work array would put it on the heap, which a kernel cannot do.
@inline lift_rate!(R, lift, p, ::Tuple{}, start, ::Val) = nothing
@inline function lift_rate!(R, lift, p, rate::Tuple, start, vnp::Val{NP}) where {NP}
    r = first(rate)
    @inbounds @simd ivdep for i in 1:NP
        R[start + i] = muladd(lift[i, p], r, R[start + i])
    end
    return lift_rate!(R, lift, p, Base.tail(rate), start + NP, vnp)
end

"GPU: one work-item per node, NB of the `count` elements in each work-group."
@kernel unsafe_indices = true function rate_block!(f, @Const(q), @Const(list), faces, @Const(face_nodes), @Const(exterior), @Const(lift), w, count,
                                                   ::Val{Added}, ::Val{C}, ::Val{NP}, ::Val{NF}, ::Val{NB}) where {Added,C,NP,NF,NB}
    F = @localmem eltype(f) (C, nfaces(Val(C)) * NF, NB)
    g, l = @index(Group, Linear), @index(Local, Linear)
    points = nfaces(Val(C)) * NF
    @inbounds for m in l:(NP * NB):(points * NB)              # as many face nodes as fall to this work-item
        point, slot = (m - 1) % points + 1, (m - 1) ÷ points + 1
        place = (g - 1) * NB + slot
        if place ≤ count
            element = Int(list[place])
            put_local!(F, point, slot, face_rate(faces, q, point, Int(face_nodes[point]), (point - 1) ÷ NF + 1, element, Int(exterior[point, element]), NP))
        end
    end
    @synchronize()
    i, el = (l - 1) % NP + 1, (l - 1) ÷ NP + 1
    e = (g - 1) * NB + el
    if e ≤ count
        k = Int(@inbounds list[e])
        r = ntuple(_ -> zero(w), Val(C))
        for p in 1:points
            r = @inbounds plus(lift[i, p], ntuple(c -> F[c, p, el], Val(C)), r)
        end
        put_fields!(f, i, k, Added ? plus(w, r, held_fields(f, i, k, Val(C))) : times(w, r))
    end
end

"""
The faces of a kind of elements, listed for each level, with the matrices that lift the fluxes for the rate at the start of a step and for the
`rest` of the exchange, `nothing` where the first has all of it.
"""
struct FacePart{F,S,R,I,K}
    faces::F
    start::S
    rest::R
    lists::Vector{I}
    kernel!::K
end
@inline lift_of(part::FacePart, ::Val{:start}) = part.start
@inline lift_of(part::FacePart, ::Val{:rest}) = part.rest
