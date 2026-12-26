# The first half of a step of `ADER_LTS` (dgtd/local_steps.jl): every element for itself. Inside an element the
# discrete equations are linear with constant coefficients,
#
#     ∂ₜu = C u + G m + g,    ∂ₜm = B u + R m,
#
# for the fields u and the variables m of its poles or of its absorbing layer, with C the curl of its own
# polynomials and g the rate at which its neighbours change it at the start of the step (dgtd/exchange_rate.jl). Applied again
# and again they give the terms of the Taylor series about the start of the step, x_n = Δtⁿ/n! ∂ₜⁿu and y_n = Δtⁿ/n! ∂ₜⁿm:
#
#     x_{n+1} = Δt/(n+1) (C x_n + G y_n),    y_{n+1} = Δt/(n+1) (B x_n + R y_n),    and Δt g in x₁.
#
# Up to n = N, the degree of the polynomials, they are summed to
#
#     U = ∫ u dt = Δt Σ x_n/(n+1),    A = ∫ G m dt = Δt Σ G y_n/(n+1),    m⁺ = m + Δt Σ (B x_n + R y_n)/(n+1).
#
# U goes to the second half of the step, q⁺ = q + A + (C + F) U with F the upwind fluxes; m⁺ is final, since m does not see
# the neighbours. A neighbour with half the step gets the integral over each half of this one, and the fields at its start and in its middle for its
# own rates g; one with twice the step gets the sum of U over two steps.
#
# The variables of poles and layers go on with their own rates alone, x_{n+1} = Δt/(n+1) G y_n for n > N, up to `memory_order(N)`
# terms: that costs little, holds the oscillation of the poles to almost all digits, and does not let it grow, as a series of
# 1, 2, 5 or 6 terms would.
#
# Why g. An element that knows nothing of its neighbours during a step drifts away from them, until the exchange at the end takes that back. With
# L = C + F the scheme then solves ∂ₜq = L (1 − ½Δt F) q to first order in Δt. The added term is small, since F acts on the jumps between
# the elements alone, but it takes 2 to 30 times as much energy from a wave as the upwind fluxes do, or even adds some at degree 5. With g the
# term is ½Δt L (1 − P) F q, which leaves the loss of a resolved wave about as it is.

"""
    NoMemory()

The memory of the elements without poles and layers, for [`series_block!`](@ref) and `series_elements!`. A memory holds the
variables m that a term keeps at the nodes of its elements, with the methods

- `memory_slot(v, k)`: the position d of element k in the arrays of the term;
- `nvariables(v)`: how many there are at a node, as a `Val`;
- `node_constants(v, i, d)`: what `node_rates` needs to know about node i;
- `node_memory(v, i, d)` and `save_memory!(v, i, d, m)`: the variables there, as a tuple;
- `node_rates(v, constants, u, m) -> (∂u, ∂m)`: what the term adds to the rates of the fields, or `nothing`, and the
  rates of its variables.

If the rates at a node depend on the variables at the other nodes of the element, it also has

- `nshared(v)`: how many variables of a node the others see, as a `Val`, and `shared_values(v, m)`: these;
- `shared_rates!(G, v, Y, d, Val(NP))`: what they add to rates, for all nodes and the variables Y, on the CPU;
- `shared_rates_at(v, V, i, e, d, Val(NP))`: the same at node i on a GPU, from the shared values V of element e of the work-group;
- `with_shared(v, ∂m, g)`: the rates ∂m with that.

A term gives its memory with [`series_memory`](@ref) or [`series_memories`](@ref).
"""
struct NoMemory end
@inline memory_slot(::NoMemory, k) = 0
@inline nvariables(::NoMemory) = Val(0)
@inline node_constants(::NoMemory, i, d) = nothing
@inline node_memory(::NoMemory, i, d) = ()
@inline save_memory!(::NoMemory, i, d, m) = nothing
@inline node_rates(::NoMemory, constants, u, m) = (nothing, ())
@inline nshared(v) = Val(0)

"""
    memory_order(N)

The order of the Taylor series for the rates of the poles and layers with polynomials of degree N: at least N + 1 and 4, and one
whose series of cos and sin does not grow, which are 3, 4, 7, 8, 11, 12, ….
"""
memory_order(N) = (p = max(4, N + 1); p % 4 in (1, 2) ? 4 * (p ÷ 4) + 3 : p)

"""
    series_memory(state) -> memory or nothing

The variables of a term that take part in the series of its elements ([`NoMemory`](@ref) lists the methods they need);
`nothing` for a term without any.
"""
series_memory(state) = nothing

"The memories of a term, each with the elements that take it."
function series_memories(state)
    memory = series_memory(state)
    return memory === nothing ? () : ((memory, Int.(Array(state.elements))),)
end

# Arithmetic on the values at a node; `nothing` stands for zeros.
@inline times(w, x::NTuple{N,Any}) where {N} = ntuple(c -> w * x[c], Val(N))
@inline plus(w, x::NTuple{N,Any}, y::NTuple{N,Any}) where {N} = ntuple(c -> muladd(w, x[c], y[c]), Val(N))
@inline plus(w, ::Nothing, y) = y
@inline added(x::NTuple{N,Any}, y::NTuple{N,Any}) where {N} = ntuple(c -> x[c] + y[c], Val(N))
@inline added(x, ::Nothing) = x

@inline held_fields(q, i, k, ::Val{C}) where {C} = ntuple(c -> @inbounds(q[i, c, k]), Val(C))
@inline function put_fields!(u, i, k, x::NTuple{C,Any}) where {C}
    ntuple(c -> (@inbounds u[i, c, k] = x[c]; nothing), Val(C))
    return nothing
end
@inline function put_local!(W, i, e, x::NTuple{C,Any}) where {C}
    ntuple(c -> (@inbounds W[c, i, e] = x[c]; nothing), Val(C))
    return nothing
end

# ---------------------------------------------------------------------------------------
# The curl C inside an element: the volume terms of LinearMaxwell alone. `curl_at` gives it at one node of an element,
# from the values that `in_frame` left in the shared memory W of a GPU work-group; `element_curl!` at all of them on the CPU.

struct StraightCurl2D{M,A}
    Dr::M
    Ds::M
    metric::M
    inv_eps::A
end
struct StraightCurl3D{Ar,M,A}
    D::Ar                # D_r, D_s, D_t: Np × Np × 3
    vol::M
    inv_eps::A
end
"""
The curl inside curved elements for their series, at each node from the derivatives in the reference element and the
`metric` there: ∂ξ_b/∂x_a in the row b + D(a - 1), nodes × D² × curved elements. `LinearMaxwell` takes the projection of the same
curl onto the polynomials, whose matrices have a few times as many numbers. The two differ by less than the error of
the polynomials themselves, and only the exchange has to conserve anything.
"""
struct CurvedCurl{D,Ar,I,A}
    dimension::Val{D}
    D::Ar                # D_r, D_s and in 3D D_t: Np × Np × D
    metric::Ar
    curved_id::I
    inv_eps::A
end
Adapt.@adapt_structure StraightCurl2D
Adapt.@adapt_structure StraightCurl3D
Adapt.@adapt_structure CurvedCurl

"What `curl_at` needs to know about node i of element k."
@inline curl_geometry(op, i, k) = curl_geometry(op, k)
@inline curl_geometry(op::StraightCurl2D, k) = @inbounds (op.metric[1, k], op.metric[2, k], op.metric[3, k], op.metric[4, k], op.inv_eps[k])
@inline function in_frame(::StraightCurl2D, (rx, sx, ry, sy, ie), (Ex, Ey, Hz))
    return ry * Ex - rx * Ey, sy * Ex - sx * Ey, Hz
end
@inline function curl_at(op::StraightCurl2D, (rx, sx, ry, sy, ie), W, i, e, ::Val{NP}) where {NP}
    fH = hr = hs = zero(ie)
    @inbounds for j in 1:NP
        dr, ds, Hz = op.Dr[i, j], op.Ds[i, j], W[3, j, e]
        fH = muladd(ds, W[2, j, e], muladd(dr, W[1, j, e], fH))
        hr, hs = muladd(dr, Hz, hr), muladd(ds, Hz, hs)
    end
    return ie * (ry * hr + sy * hs), -ie * (rx * hr + sx * hs), fH
end

@inline curl_geometry(op::StraightCurl3D, k) = (ntuple(c -> @inbounds(op.vol[c, k]), Val(10)), @inbounds(op.inv_eps[k]))
@inline function in_frame(::StraightCurl3D, (a, ie), (E1, E2, E3, H1, H2, H3))
    return (a[1] * E1 + a[2] * E2 + a[3] * E3, a[4] * E1 + a[5] * E2 + a[6] * E3, a[7] * E1 + a[8] * E2 + a[9] * E3,
            a[1] * H1 + a[2] * H2 + a[3] * H3, a[4] * H1 + a[5] * H2 + a[6] * H3, a[7] * H1 + a[8] * H2 + a[9] * H3)
end
@inline function curl_at(op::StraightCurl3D, (a, ie), W, i, e, ::Val{NP}) where {NP}
    Base.Cartesian.@nexprs 6 c -> (c_c = zero(ie))
    @inbounds for j in 1:NP
        dr, ds, d_t = op.D[i, j, 1], op.D[i, j, 2], op.D[i, j, 3]
        u1, u2, u3 = W[1, j, e], W[2, j, e], W[3, j, e]
        v1, v2, v3 = W[4, j, e], W[5, j, e], W[6, j, e]
        c_1 = muladd(ds, u3, muladd(-d_t, u2, c_1))
        c_2 = muladd(d_t, u1, muladd(-dr, u3, c_2))
        c_3 = muladd(dr, u2, muladd(-ds, u1, c_3))
        c_4 = muladd(ds, v3, muladd(-d_t, v2, c_4))
        c_5 = muladd(d_t, v1, muladd(-dr, v3, c_5))
        c_6 = muladd(dr, v2, muladd(-ds, v1, c_6))
    end
    ch, ce = ie * a[10], -a[10]
    return (ch * (a[1] * c_4 + a[4] * c_5 + a[7] * c_6), ch * (a[2] * c_4 + a[5] * c_5 + a[8] * c_6), ch * (a[3] * c_4 + a[6] * c_5 + a[9] * c_6),
            ce * (a[1] * c_1 + a[4] * c_2 + a[7] * c_3), ce * (a[2] * c_1 + a[5] * c_2 + a[8] * c_3), ce * (a[3] * c_1 + a[6] * c_2 + a[9] * c_3))
end

@inline curl_geometry(op::CurvedCurl{D}, i, k) where {D} =
    (c = Int(@inbounds op.curved_id[k]); (ntuple(b -> @inbounds(op.metric[i, b, c]), Val(D * D)), @inbounds(op.inv_eps[k])))
@inline in_frame(::CurvedCurl, geometry, x) = x
@inline function curl_at(op::CurvedCurl{2}, (g, ie), W, i, e, ::Val{NP}) where {NP}
    Base.Cartesian.@nexprs 3 c -> (r_c = s_c = zero(ie))
    @inbounds for j in 1:NP
        dr, ds = op.D[i, j, 1], op.D[i, j, 2]
        Base.Cartesian.@nexprs 3 c -> (u = W[c, j, e]; r_c = muladd(dr, u, r_c); s_c = muladd(ds, u, s_c))
    end
    return curl_of_slopes(g, ie, (r_1, r_2, r_3, s_1, s_2, s_3))
end
@inline function curl_at(op::CurvedCurl{3}, (g, ie), W, i, e, ::Val{NP}) where {NP}
    Base.Cartesian.@nexprs 6 c -> (r_c = s_c = t_c = zero(ie))
    @inbounds for j in 1:NP
        dr, ds, d_t = op.D[i, j, 1], op.D[i, j, 2], op.D[i, j, 3]
        Base.Cartesian.@nexprs 6 c -> (u = W[c, j, e]; r_c = muladd(dr, u, r_c); s_c = muladd(ds, u, s_c); t_c = muladd(d_t, u, t_c))
    end
    return curl_of_slopes(g, ie, (r_1, r_2, r_3, r_4, r_5, r_6, s_1, s_2, s_3, s_4, s_5, s_6, t_1, t_2, t_3, t_4, t_5, t_6))
end

"The curl at a node from the slopes there of all components along r, then along s and in 3D along t, with the metric `g` and 1/ε∞."
@inline function curl_of_slopes(g::NTuple{4}, ie, s::NTuple{6,Any})
    slope(a, c) = @inbounds muladd(g[2a - 1], s[c], g[2a] * s[c + 3])
    return ie * slope(2, 3), -ie * slope(1, 3), slope(2, 1) - slope(1, 2)
end
@inline function curl_of_slopes(g::NTuple{9}, ie, s::NTuple{18,Any})
    slope(a, c) = @inbounds muladd(g[3a - 2], s[c], muladd(g[3a - 1], s[c + 6], g[3a] * s[c + 12]))
    return (ie * (slope(2, 6) - slope(3, 5)), ie * (slope(3, 4) - slope(1, 6)), ie * (slope(1, 5) - slope(2, 4)),
            slope(3, 2) - slope(2, 3), slope(1, 3) - slope(3, 1), slope(2, 1) - slope(1, 2))
end

# On the CPU the values of an element stand in one work array, NP for each component.

@inline function element_curl!(R, X, op::StraightCurl2D, k, ::Val{NP}, ::Val{NN}) where {NP,NN}
    rx, sx, ry, sy, ie = geometry = curl_geometry(op, k)
    T = typeof(ie)
    fH, hr, hs = zero_work(T, Val(NP)), zero_work(T, Val(NP)), zero_work(T, Val(NP))
    @inbounds begin
        for j in 1:NN                                   # the padded columns are zero
            ur, us, Hz = in_frame(op, geometry, (X[j], X[j + NP], X[j + 2NP]))
            @simd ivdep for i in 1:NP
                dr, ds = op.Dr[i, j], op.Ds[i, j]
                fH[i] = muladd(ds, us, muladd(dr, ur, fH[i]))
                hr[i] = muladd(dr, Hz, hr[i])
                hs[i] = muladd(ds, Hz, hs[i])
            end
        end
        @simd ivdep for i in 1:NP
            R[i] = ie * (ry * hr[i] + sy * hs[i])
            R[i + NP] = -ie * (rx * hr[i] + sx * hs[i])
            R[i + 2NP] = fH[i]
        end
    end
    return nothing
end

@inline function element_curl!(R, X, op::StraightCurl3D, k, ::Val{NP}, ::Val{NN}) where {NP,NN}
    a, ie = geometry = curl_geometry(op, k)
    T = typeof(ie)
    Base.Cartesian.@nexprs 6 c -> (c_c = zero_work(T, Val(NP)))
    @inbounds begin
        for j in 1:NN
            u1, u2, u3, v1, v2, v3 = in_frame(op, geometry, (X[j], X[j + NP], X[j + 2NP], X[j + 3NP], X[j + 4NP], X[j + 5NP]))
            @simd ivdep for i in 1:NP
                dr, ds, d_t = op.D[i, j, 1], op.D[i, j, 2], op.D[i, j, 3]
                c_1[i] = muladd(ds, u3, muladd(-d_t, u2, c_1[i]))
                c_2[i] = muladd(d_t, u1, muladd(-dr, u3, c_2[i]))
                c_3[i] = muladd(dr, u2, muladd(-ds, u1, c_3[i]))
                c_4[i] = muladd(ds, v3, muladd(-d_t, v2, c_4[i]))
                c_5[i] = muladd(d_t, v1, muladd(-dr, v3, c_5[i]))
                c_6[i] = muladd(dr, v2, muladd(-ds, v1, c_6[i]))
            end
        end
        ch, ce = ie * a[10], -a[10]
        @simd ivdep for i in 1:NP
            e1, e2, e3, h1, h2, h3 = c_1[i], c_2[i], c_3[i], c_4[i], c_5[i], c_6[i]
            R[i] = ch * (a[1] * h1 + a[4] * h2 + a[7] * h3)
            R[i + NP] = ch * (a[2] * h1 + a[5] * h2 + a[8] * h3)
            R[i + 2NP] = ch * (a[3] * h1 + a[6] * h2 + a[9] * h3)
            R[i + 3NP] = ce * (a[1] * e1 + a[4] * e2 + a[7] * e3)
            R[i + 4NP] = ce * (a[2] * e1 + a[5] * e2 + a[8] * e3)
            R[i + 5NP] = ce * (a[3] * e1 + a[6] * e2 + a[9] * e3)
        end
    end
    return nothing
end

@inline function element_curl!(R, X, op::CurvedCurl{D}, k, vnp::Val{NP}, ::Val{NN}) where {D,NP,NN}
    T, C = eltype(op.metric), D == 2 ? 3 : 6
    slopes = zero_work(T, Val(NP * C * D))                       # of all components along r, then along s and t
    @inbounds begin
        for b in 1:D, c in 1:C, j in 1:NN
            u, o = X[j + (c - 1) * NP], (c - 1 + C * (b - 1)) * NP
            @simd ivdep for i in 1:NP
                slopes[i + o] = muladd(op.D[i, j, b], u, slopes[i + o])
            end
        end
        @simd ivdep for i in 1:NP
            g, ie = curl_geometry(op, i, k)
            put_node!(R, i, one(T), curl_of_slopes(g, ie, node_values(slopes, i, Val(C * D), vnp)), vnp)
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# CPU: one work-item per element, its nodes in SIMD lanes.

"The values at node i of a work array that holds NP of them for each of M components."
@inline node_values(X, i, ::Val{M}, ::Val{NP}) where {M,NP} = ntuple(c -> @inbounds(X[i + (c - 1) * NP]), Val(M))
@inline function add_node!(X, i, w, x::NTuple{M,Any}, ::Val{NP}) where {M,NP}
    ntuple(c -> (@inbounds X[i + (c - 1) * NP] = muladd(w, x[c], X[i + (c - 1) * NP]); nothing), Val(M))
    return nothing
end
@inline function put_node!(X, i, w, x::NTuple{M,Any}, ::Val{NP}) where {M,NP}
    ntuple(c -> (@inbounds X[i + (c - 1) * NP] = w * x[c]; nothing), Val(M))
    return nothing
end

"The part of the memory in one order of the series: G y_n into R and w G y_n into A; y_{n+1} = w (B x_n + R y_n) into Y and to m⁺."
@inline memory_order!(R, A, Y, total, X, ::NoMemory, d, w, ::Val, ::Val) = nothing
@inline function memory_order!(R, A, Y, total, X, memory, d, w, vc::Val, vnp::Val{NP}) where {NP}
    G = rates_of_all(memory, nshared(memory), Y, d, w, vnp)
    @inbounds @simd ivdep for i in 1:NP
        ∂u, ∂m = node_rates(memory, node_constants(memory, i, d), node_values(X, i, vc, vnp), node_values(Y, i, nvariables(memory), vnp))
        ∂m = with_rates_of_all(memory, nshared(memory), ∂m, G, i, vnp)
        add_node!(R, i, one(w), ∂u, vnp)
        add_node!(A, i, w, ∂u, vnp)
        put_node!(Y, i, w, ∂m, vnp)
        add_node!(total, i, w, ∂m, vnp)
    end
    return nothing
end

"What the variables at all nodes of the element add to the rates, in a work array, if the memory has such."
@inline rates_of_all(memory, ::Val{0}, Y, d, w, ::Val) = nothing
@inline function rates_of_all(memory, ::Val{M}, Y, d, w, vnp::Val{NP}) where {M,NP}
    G = zero_work(typeof(w), Val(M * NP))
    shared_rates!(G, memory, Y, d, vnp)
    return G
end
@inline with_rates_of_all(memory, ::Val{0}, ∂m, G, i, ::Val) = ∂m
@inline with_rates_of_all(memory, vm::Val, ∂m, G, i, vnp::Val) = with_shared(memory, ∂m, node_values(G, i, vm, vnp))

"The orders after the last one that the fields need."
@inline finish_memory!(R, A, Y, total, X, ::NoMemory, d, dt, ::Val, ::Val, ::Val) = nothing
@inline function finish_memory!(R, A, Y, total, X, memory, d, dt, vc::Val{C}, vnp::Val{NP}, ::Val{N}) where {C,NP,N}
    @inbounds for n in N:memory_order(N)-1
        w = dt / (n + 1)
        @simd ivdep for j in 1:C*NP
            R[j] = zero(dt)
        end
        memory_order!(R, A, Y, total, X, memory, d, w, vc, vnp)
        @simd ivdep for j in 1:C*NP
            X[j] = w * R[j]
        end
    end
    return nothing
end

@inline load_memory!(Y, ::NoMemory, d, ::Val) = nothing
@inline function load_memory!(Y, memory, d, vnp::Val{NP}) where {NP}
    @inbounds @simd ivdep for i in 1:NP
        put_node!(Y, i, one(eltype(Y)), node_memory(memory, i, d), vnp)
    end
    return nothing
end
@inline store_memory!(::NoMemory, total, d, ::Val) = nothing
@inline function store_memory!(memory, total, d, vnp::Val{NP}) where {NP}
    @inbounds @simd ivdep for i in 1:NP
        save_memory!(memory, i, d, node_values(total, i, nvariables(memory), vnp))
    end
    return nothing
end
@inline memory_work(::Type{T}, ::Val{M}, ::Val{NP}) where {T,M,NP} = zero_work(T, Val(max(1, M * NP)))

"X ← w R for the n values of work arrays, and Y ← Y + w X."
@inline function scale_to!(X, w, R, ::Val{M}) where {M}
    @inbounds @simd ivdep for j in 1:M
        X[j] = w * R[j]
    end
    return nothing
end
@inline function add_to!(Y, w, X, ::Val{M}) where {M}
    @inbounds @simd ivdep for j in 1:M
        Y[j] = muladd(w, X[j], Y[j])
    end
    return nothing
end

"The values of an element from the column k of a field array to a work array."
@inline function load_fields!(X, u, k, ::Val{C}, ::Val{NP}) where {C,NP}
    @inbounds for c in 1:C
        @simd ivdep for i in 1:NP
            X[i + (c - 1) * NP] = u[i, c, k]
        end
    end
    return nothing
end

"The values of an element in a work array to the column k of a field array, or added to it."
@inline function store_fields!(u, k, X, ::Val{C}, ::Val{NP}) where {C,NP}
    @inbounds for c in 1:C
        @simd ivdep for i in 1:NP
            u[i, c, k] = X[i + (c - 1) * NP]
        end
    end
    return nothing
end
@inline function add_fields!(u, k, X, ::Val{C}, ::Val{NP}) where {C,NP}
    @inbounds for c in 1:C
        @simd ivdep for i in 1:NP
            u[i, c, k] += X[i + (c - 1) * NP]
        end
    end
    return nothing
end

@inline function element_series!(u, q, k, h, s, second, curl, memory, dt, vc::Val{C}, vnp::Val{NP}, vnn::Val, vn::Val{N}) where {C,NP,N}
    T, vm = typeof(dt), Val(C * NP)
    d = memory_slot(memory, k)
    X, R, A, G = zero_work(T, vm), zero_work(T, vm), zero_work(T, vm), zero_work(T, vm)
    U, H, M = zero_work(T, vm), zero_work(T, vm), zero_work(T, vm)
    Y, total = memory_work(T, nvariables(memory), vnp), memory_work(T, nvariables(memory), vnp)
    load_fields!(X, q, k, vc, vnp)
    load_fields!(G, u, k, vc, vnp)
    load_memory!(Y, memory, d, vnp)
    load_memory!(total, memory, d, vnp)
    h > 0 && store_fields!(q, h, X, vc, vnp)
    part = one(dt)                                       # 2⁻ⁿ
    for n in 0:N
        w = dt / (n + 1)
        add_to!(U, w, X, vm)
        if h > 0
            add_to!(H, w * part / 2, X, vm)
            add_to!(M, part, X, vm)
        end
        n == N && break
        element_curl!(R, X, curl, k, vnp, vnn)
        memory_order!(R, A, Y, total, X, memory, d, w, vc, vnp)
        n == 0 && add_to!(R, one(dt), G, vm)
        scale_to!(X, w, R, vm)
        part /= 2
    end
    finish_memory!(R, A, Y, total, X, memory, d, dt, vc, vnp, vn)
    store_fields!(u, k, U, vc, vnp)
    if s > 0
        second ? add_fields!(u, s, U, vc, vnp) : store_fields!(u, s, U, vc, vnp)
    end
    if h > 0
        store_fields!(q, h + 1, M, vc, vnp)
        store_fields!(u, h, H, vc, vnp)
        add_to!(U, -one(dt), H, vm)
        store_fields!(u, h + 1, U, vc, vnp)
    end
    memory isa NoMemory || add_fields!(q, k, A, vc, vnp)
    store_memory!(memory, total, d, vnp)
    return nothing
end

@kernel function series_elements!(u, q, @Const(list), @Const(half), @Const(whole), second, curl, memory, dt, vc, vnp, vnn, vn)
    k = Int(@inbounds list[@index(Global)])
    element_series!(u, q, k, Int(@inbounds half[k]), Int(@inbounds whole[k]), second, curl, memory, dt, vc, vnp, vnn, vn)
end

# ---------------------------------------------------------------------------------------
# GPU: one work-item per node, the series in its registers and one order of it at a time in shared memory.

"""
    series_block!(backend, NP * NB)(u, q, list, half, whole, second, curl, memory, dt, count, Val(C), Val(NP), Val(NB), Val(N), nshared(memory))

The series of the `count` elements in `list`, NB in each work-group. It finds the rate g of an element k in the column k of `u` and leaves the integral U
there. An element with neighbours that take half its step puts its integrals over the two halves of the step in the columns `half[k]` and
`half[k] + 1` of `u`, and its fields at the start and in the middle of the step in the same columns of `q`. With a neighbour that takes twice the step
the sum of U over two steps goes to the column `whole[k]` of `u`, to which the `second` step adds its own. A 0 stands for no such neighbour. A goes to the
fields `q`.
"""
@kernel unsafe_indices = true function series_block!(u, q, @Const(list), @Const(half), @Const(whole), second, curl, memory, dt, count,
                                                     ::Val{C}, ::Val{NP}, ::Val{NB}, ::Val{N}, ::Val{M}) where {C,NP,NB,N,M}
    W = @localmem eltype(u) (C, NP, NB)
    V = @localmem eltype(u) (max(M, 1), M > 0 ? NP : 1, NB)
    group, l = @index(Group, Linear), @index(Local, Linear)
    i, el = (l - 1) % NP + 1, (l - 1) ÷ NP + 1
    e = (group - 1) * NB + el
    here = e ≤ count
    k = Int(@inbounds list[ifelse(here, e, 1)])
    d = memory_slot(memory, k)
    geometry, constants = curl_geometry(curl, i, k), node_constants(memory, i, d)
    x, g, y = held_fields(q, i, k, Val(C)), held_fields(u, i, k, Val(C)), node_memory(memory, i, d)
    total, part = y, one(dt)                             # part = 2⁻ⁿ
    U, H, middle, A = times(dt, x), times(dt / 2, x), x, times(zero(dt), x)
    for n in 0:N-1
        w = dt / (n + 1)
        put_local!(W, i, el, in_frame(curl, geometry, x))
        M > 0 && put_local!(V, i, el, shared_values(memory, y))
        @synchronize()
        r = curl_at(curl, geometry, W, i, el, Val(NP))
        others = M > 0 ? shared_rates_at(memory, V, i, el, d, Val(NP)) : ()
        @synchronize()
        ∂u, ∂m = node_rates(memory, constants, x, y)
        M > 0 && (∂m = with_shared(memory, ∂m, others))
        A = plus(w, ∂u, A)
        y = times(w, ∂m)
        total = plus(one(dt), y, total)
        x = times(w, added(r, ∂u))
        n == 0 && (x = plus(w, g, x))
        part /= 2
        w = dt / (n + 2)
        U, H, middle = plus(w, x, U), plus(w * part / 2, x, H), plus(part, x, middle)
    end
    if !(memory isa NoMemory)
        for n in N:memory_order(N)-1
            w = dt / (n + 1)
            ∂u, ∂m = node_rates(memory, constants, x, y)
            if M > 0
                put_local!(V, i, el, shared_values(memory, y))
                @synchronize()
                ∂m = with_shared(memory, ∂m, shared_rates_at(memory, V, i, el, d, Val(NP)))
                @synchronize()
            end
            A = plus(w, ∂u, A)
            y = times(w, ∂m)
            total = plus(one(dt), y, total)
            x = times(w, ∂u)
        end
    end
    if here
        put_fields!(u, i, k, U)
        h, s = Int(@inbounds half[k]), Int(@inbounds whole[k])
        s > 0 && put_fields!(u, i, s, second ? added(held_fields(u, i, s, Val(C)), U) : U)
        if h > 0
            put_fields!(q, i, h, held_fields(q, i, k, Val(C)))
            put_fields!(q, i, h + 1, middle)
            put_fields!(u, i, h, H)
            put_fields!(u, i, h + 1, plus(-one(dt), H, U))
        end
        memory isa NoMemory || put_fields!(q, i, k, added(held_fields(q, i, k, Val(C)), A))
        save_memory!(memory, i, d, total)
    end
end
