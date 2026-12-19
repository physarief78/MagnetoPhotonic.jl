# Moving setup data to the backend, and reductions that work on every backend.

"Copy a host array to `backend`."
function to_device(backend, x::AbstractArray)
    y = KernelAbstractions.allocate(backend, eltype(x), size(x))
    copyto!(y, x)
    return y
end

"""
    free_memory(backend) -> bytes or nothing

Memory free on the device of `backend`, or `nothing` where it is not known, as on the CPU.
The CUDA extension gives it for `CUDABackend`.
"""
free_memory(backend) = nothing

"Zero-initialized array of type `T` on `backend`."
device_zeros(backend, ::Type{T}, dims...) where {T} = KernelAbstractions.zeros(backend, T, dims...)

"""
    lazy_sum(f, arrays...)

Sum of `f` over the elements of `arrays`, without a temporary array. Works on CPU and GPU
arrays; `f` should return a Float64 so that the sum is accumulated in Float64.
"""
lazy_sum(f, arrays...) = sum(Broadcast.instantiate(Broadcast.broadcasted(f, arrays...)))
