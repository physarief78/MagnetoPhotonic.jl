# Moving setup data to the backend, reductions that work on every backend, and work arrays of kernels.

"""
    to_device(backend, x)

Copy the host array `x` to `backend`.
"""
function to_device(backend, x::AbstractArray)
    y = KernelAbstractions.allocate(backend, eltype(x), size(x))
    copyto!(y, x)
    return y
end
to_device(backend, ::Nothing) = nothing

"""
    free_memory(backend) -> bytes or nothing

Memory free on the device of `backend`, or `nothing` where it is not known, as on the CPU.
The CUDA extension gives it for `CUDABackend`.
"""
free_memory(backend) = nothing

"""
    free_host_memory() -> bytes

Memory of the computer that new arrays can occupy. `Sys.free_memory` counts only the unused
pages of a Mac. macOS also gives the inactive pages to a program that asks for memory.
"""
function free_host_memory()
    Sys.isapple() || return Sys.free_memory()
    HOST_VM_INFO = 2                            # selects `vm_statistics`, which has 15 numbers
    pages = zeros(UInt32, 15)                   # free, active, inactive, wired, ...
    number = Ref(UInt32(length(pages)))
    host = ccall(:mach_host_self, Cuint, ())
    failed = ccall(:host_statistics, Cint, (Cuint, Cint, Ptr{UInt32}, Ref{UInt32}),
                   host, HOST_VM_INFO, pages, number)
    failed == 0 || return Sys.free_memory()
    return (UInt64(pages[1]) + pages[3]) * UInt64(ccall(:getpagesize, Cint, ()))
end

"""
    collect_memory(backend)

Give back the memory of a device that arrays of earlier runs still hold. Something that wants a large part of the memory calls it first: on Windows a card that is full goes on
in system memory, and every step runs much slower. Nothing to do on the CPU, where Julia sees to it.
"""
collect_memory(backend) = nothing

"""
    KernelOps{T}

Wrapper around a pre-adapted bundle of immutable device array views (`device_view(backend, x)`).
Keeping the owning arrays in the parent state struct and passing `ops.data` inside `GC.@preserve`
avoids repeated host-side `CuArray -> CuDeviceArray` conversion allocations on every GPU launch,
while staying invisible to `array_bytes`, `RunState`, and checkpoint serialization.
"""
struct KernelOps{T}
    data::T
end

"""
    Vec4{T}

Four scalars packed for vector loads and stores in the 3D DG kernels.
The instruction count depends on the backend and scalar width.
"""
const Vec4{T} = NTuple{4,VecElement{T}}
@inline vec4(a::T, b::T, c::T, d::T) where {T} = (VecElement(a), VecElement(b), VecElement(c), VecElement(d))
@inline numbers(v::Vec4) = (v[1].value, v[2].value, v[3].value, v[4].value)

"Convert an immutable bundle of arrays to device kernel views once at setup (no-op on CPU)."
device_view(backend, x) = x

"The name of a backend for printed summaries. The processor is a `POCLBackend` inside KernelAbstractions."
backend_name(backend) = backend isa typeof(KernelAbstractions.CPU()) ? "CPU" : string(nameof(typeof(backend)))

"Human-readable hardware name for `backend`."
device_name(backend) = backend isa typeof(KernelAbstractions.CPU()) ? "CPU ($(Threads.nthreads()) threads)" : backend_name(backend)

"Theoretical peak global memory bandwidth of `backend` in bytes/s, or `nothing` when unavailable."
device_peak_bandwidth(backend) = nothing

"Theoretical peak floating-point throughput of `backend` for element type `T` in FLOP/s, or `nothing`."
device_peak_flops(backend, ::Type{T}) where {T} = nothing

"Currently allocated device memory on `backend` in bytes, or `nothing` when unavailable."
device_used_memory(backend) = nothing

# A backend with peak allocation telemetry can return a measurement handle.
# The caller only starts a measurement on explicit request.
start_memory_peak!(backend) = nothing
memory_peak(::Nothing) = nothing

"""
    time_device(backend, f) -> Float64

Elapsed time in seconds for executing `f()` on `backend`. GPU extensions override this with
hardware event timers (for example `CUDA.@elapsed`) so host scheduling latency is excluded.
"""
function time_device(backend, f::F) where {F}
    t0 = time_ns()
    f()
    KernelAbstractions.synchronize(backend)
    return (time_ns() - t0) * 1e-9
end

"A copy of A in the memory of the host, from which a device can read quickly."
host_buffer(backend, A) = Array(A)

"""
    side_lane(backend, host_sent, sent, got, host_got) -> lane

A second queue of a card, on which copies run beside the kernels, or nothing for a backend without one. The functions for it:

- `send_beside!(lane)`: once all work so far is done, copy `sent` to `host_sent`; later kernels do not wait for that;
- `wait_beside(lane)`: the host waits for this copy;
- `bring_beside!(lane)`: copy `host_got` to `got`; the kernels launched from now on wait for that.

Where the two arrays of a pair are the same one there is nothing to copy.
"""
side_lane(backend, host_sent, sent, got, host_got) = nothing
send_beside!(::Nothing) = nothing
wait_beside(::Nothing) = nothing
bring_beside!(::Nothing) = nothing

"""
    device_zeros(backend, T, dims...)

An array of zeros of type `T` on `backend`.
"""
device_zeros(backend, ::Type{T}, dims...) where {T} = KernelAbstractions.zeros(backend, T, dims...)

"""
    lazy_sum(f, arrays...)

Sum of `f` over the elements of `arrays`, without a temporary array. Works on CPU and GPU
arrays; `f` should return a Float64 so that the sum is accumulated in Float64.
"""
lazy_sum(f, arrays...) = sum(Broadcast.instantiate(Broadcast.broadcasted(f, arrays...)))

"""
    WorkVector{N,T}(undef)
    WorkMatrix{M,N,T}(undef)

Arrays in the memory of one work-item, also made by `zero`. They are an `MVector` and an `MMatrix`
whose failed bounds checks do not refer to the array. Julia keeps the checks in spite of
`@inbounds` under `--check-bounds=yes`, which `Pkg.test` sets up to Julia 1.12. Those of an
`MArray` take the array along into the error, so the compiler may put it on the heap, and a
kernel has none.
"""
struct WorkArray{S,T,N,L}
    data::MArray{S,T,N,L}
end
const WorkVector{N,T} = WorkArray{Tuple{N},T,1,N}
const WorkMatrix{M,N,T} = WorkArray{Tuple{M,N},T,2}
WorkVector{N,T}(::UndefInitializer) where {N,T} = WorkArray(MVector{N,T}(undef))
WorkMatrix{M,N,T}(::UndefInitializer) where {M,N,T} = WorkArray(MMatrix{M,N,T}(undef))
Base.zero(::Type{WorkVector{N,T}}) where {N,T} = WorkArray(zero(MVector{N,T}))
Base.zero(::Type{WorkMatrix{M,N,T}}) where {M,N,T} = WorkArray(zero(MMatrix{M,N,T}))
Base.eltype(::Type{<:WorkArray{S,T}}) where {S,T} = T

"The position of an element in the memory of a work array."
@inline function work_index(::WorkVector{N}, i) where {N}
    @boundscheck 1 ≤ i ≤ N || throw(BoundsError())
    return Int(i)
end
@inline function work_index(::WorkMatrix{M,N}, i, j) where {M,N}
    @boundscheck (1 ≤ i ≤ M) & (1 ≤ j ≤ N) || throw(BoundsError())
    return Int(i) + M * (Int(j) - 1)
end

Base.@propagate_inbounds function Base.getindex(w::WorkArray{S,T}, i...) where {S,T}
    p, x = work_index(w, i...), w.data
    return GC.@preserve x Core.Intrinsics.pointerref(Ptr{T}(pointer_from_objref(x)), p, Base.datatype_alignment(T))
end

Base.@propagate_inbounds function Base.setindex!(w::WorkArray{S,T}, v, i...) where {S,T}
    p, x = work_index(w, i...), w.data
    GC.@preserve x Core.Intrinsics.pointerset(Ptr{T}(pointer_from_objref(x)), convert(T, v), p, Base.datatype_alignment(T))
    return w
end
