# Batched plane copies for monitors that read several field planes at once.
#
# `plane_to_host` copies one plane per call. On a GPU each call gathers the strided plane into a
# temporary device array, waits for the device and copies the plane into a new host array. A
# monitor that reads many planes every few steps waits once per plane, and the temporaries
# become garbage whose collection pauses the stepping loop. A `PlaneGather` gathers all its
# planes with one kernel into a reused device buffer and copies them with one transfer into a
# reused host buffer. Each plane holds the same values that `plane_to_host` returns.

"""
    PlaneGather(backend, A, axis, src, pos)

Plan for copying `length(src)` planes normal to `axis` (`:x`, `:y` or `:z`) of 3-D arrays with
the size and element type of `A`. Plane `q` comes from array number `src[q]` (1 to 4) of the tuple
passed to `gather_planes!`, at index `pos[q]` along `axis`. For host arrays the plan copies on the
host and holds no device memory.
"""
mutable struct PlaneGather{B,AX,D,H,V}
    backend::B
    axis::Val{AX}
    dims::NTuple{3,Int}
    src::Vector{Int32}
    pos::Vector{Int32}
    src_dev::V
    pos_dev::V
    dev::D
    host::H
end

function PlaneGather(backend::AbstractBackend, A::AbstractArray{T,3}, axis::Symbol,
                     src, pos) where {T}
    axis in (:x, :y, :z) || throw(ArgumentError("plane axis must be :x, :y or :z, got $(repr(axis))"))
    length(src) == length(pos) || throw(ArgumentError("src and pos must have the same length"))
    isempty(src) && throw(ArgumentError("a PlaneGather needs at least one plane"))
    all(s -> 1 <= s <= 4, src) || throw(ArgumentError("array numbers in src must lie in 1:4"))
    dims = size(A)
    d = axis === :x ? 1 : axis === :y ? 2 : 3
    all(p -> 1 <= p <= dims[d], pos) || throw(BoundsError(A, collect(pos)))
    shape = axis === :x ? (dims[2], dims[3]) : axis === :y ? (dims[1], dims[3]) : (dims[1], dims[2])
    host = Array{T}(undef, shape..., length(src))
    s32 = Int32[s for s in src]
    p32 = Int32[p for p in pos]
    A isa Array && return PlaneGather(backend, Val(axis), dims, s32, p32, s32, p32, host, host)
    dev = similar(A, T, (shape..., length(src)))
    return PlaneGather(backend, Val(axis), dims, s32, p32, adapt_backend(backend, s32),
                       adapt_backend(backend, p32), dev, host)
end

gather_axis(::PlaneGather{B,AX}) where {B,AX} = AX

"""
    gather_matches(g::PlaneGather, A, axis, src, pos) -> Bool

True when `g` copies the planes `src`, `pos` normal to `axis` of arrays with the size, element
type and memory kind of `A`, so that a monitor can reuse `g` for them.
"""
function gather_matches(g::PlaneGather, A::AbstractArray{T,3}, axis::Symbol, src, pos) where {T}
    gather_axis(g) === axis && g.dims == size(A) && eltype(g.host) === T || return false
    (A isa Array) == (g.dev === g.host) || return false
    length(g.src) == length(src) == length(pos) || return false
    for (q, (s, p)) in enumerate(zip(src, pos))
        (g.src[q] == s && g.pos[q] == p) || return false
    end
    return true
end

@kernel function gather_planes_kernel!(out, A1, A2, A3, A4, src, pos, ::Val{AX}) where {AX}
    a, b, q = @index(Global, NTuple)
    s = src[q]
    p = pos[q]
    if AX === :x
        v = s == Int32(1) ? A1[p, a, b] : s == Int32(2) ? A2[p, a, b] :
            s == Int32(3) ? A3[p, a, b] : A4[p, a, b]
    elseif AX === :y
        v = s == Int32(1) ? A1[a, p, b] : s == Int32(2) ? A2[a, p, b] :
            s == Int32(3) ? A3[a, p, b] : A4[a, p, b]
    else
        v = s == Int32(1) ? A1[a, b, p] : s == Int32(2) ? A2[a, b, p] :
            s == Int32(3) ? A3[a, b, p] : A4[a, b, p]
    end
    out[a, b, q] = v
end

_gather_plane_view(A, ::Val{:x}, p) = view(A, p, :, :)
_gather_plane_view(A, ::Val{:y}, p) = view(A, :, p, :)
_gather_plane_view(A, ::Val{:z}, p) = view(A, :, :, p)

"""
    gather_planes!(g::PlaneGather, arrays::Tuple) -> Array

Copy the planes of `g` from `arrays` (one to four 3-D arrays with the planned size and element
type) and return the host buffer of size `(n1, n2, nq)`, whose slice `[:, :, q]` is plane `q`. The
next call overwrites the buffer.
"""
function gather_planes!(g::PlaneGather, arrays::Tuple)
    n = length(arrays)
    1 <= n <= 4 || throw(ArgumentError("gather_planes! takes one to four arrays"))
    maximum(g.src) <= n || throw(ArgumentError("the plan reads array $(maximum(g.src)) of $n"))
    T = eltype(g.host)
    for A in arrays
        (eltype(A) === T && size(A) == g.dims) ||
            throw(DimensionMismatch("gather_planes! expects arrays of size $(g.dims) and type $T"))
    end
    A1 = arrays[1]
    A2 = n >= 2 ? arrays[2] : A1
    A3 = n >= 3 ? arrays[3] : A1
    A4 = n >= 4 ? arrays[4] : A1
    if g.dev === g.host
        As = (A1, A2, A3, A4)
        for q in eachindex(g.src)
            view(g.host, :, :, q) .= _gather_plane_view(As[g.src[q]], g.axis, g.pos[q])
        end
        return g.host
    end
    kernel = _ka_kernel_cached(gather_planes_kernel!, g.backend, _workgroup(g.backend, _WG_3D))
    kernel(g.dev, A1, A2, A3, A4, g.src_dev, g.pos_dev, g.axis; ndrange=size(g.dev))
    copyto!(g.host, g.dev)
    return g.host
end

"""Return the device buffers of `g` to the allocator. `g` cannot be used afterwards."""
function release!(g::PlaneGather)
    if g.dev !== g.host
        free_device!(g.dev)
        free_device!(g.src_dev)
        free_device!(g.pos_dev)
    end
    return nothing
end
