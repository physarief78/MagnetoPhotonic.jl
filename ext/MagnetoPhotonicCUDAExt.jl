module MagnetoPhotonicCUDAExt

using CUDA: CUDA, CUDABackend, NVML
import MagnetoPhotonic: collect_memory, free_memory, device_view, device_name,
                        device_peak_bandwidth, device_peak_flops, device_used_memory, time_device, host_buffer,
                        side_lane, send_beside!, wait_beside, bring_beside!,
                        start_memory_peak!, memory_peak

# Free on the card, plus what CUDA's memory pool holds without using it.
free_memory(::CUDABackend) = min(CUDA.free_memory(), free_for_all()) + coalesce(CUDA.cached_memory() - CUDA.used_memory(), 0)

# On Windows `CUDA.free_memory` leaves out what other programs hold on the card. The card's own number counts them, where it gives one.
function free_for_all()
    CUDA.has_nvml() || return typemax(Int)
    try
        return NVML.memory_info(NVML.Device(CUDA.parent_uuid(CUDA.device()))).free
    catch
        return typemax(Int)
    end
end

function collect_memory(::CUDABackend)
    GC.gc()
    CUDA.reclaim()
    return nothing
end

device_view(::CUDABackend, x) = CUDA.cudaconvert(x)
device_name(::CUDABackend) = CUDA.name(CUDA.device())
device_used_memory(::CUDABackend) = coalesce(CUDA.used_memory(), nothing)

function start_memory_peak!(backend::CUDABackend)
    used = device_used_memory(backend)
    used === nothing && return nothing
    pool = CUDA.memory_pool(CUDA.device())
    CUDA.attribute!(pool, CUDA.MEMPOOL_ATTR_USED_MEM_HIGH, UInt64(0))
    return (pool, used)
end

function memory_peak(measurement::Tuple{CUDA.CuMemoryPool,Int})
    pool, initial = measurement
    high = CUDA.attribute(UInt64, pool, CUDA.MEMPOOL_ATTR_USED_MEM_HIGH)
    return max(initial, Int(high))
end

function device_peak_bandwidth(::CUDABackend)
    dev = CUDA.device()
    mem_khz = Float64(CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE))
    bus_bits = Float64(CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH))
    # CUDA reports DDR/GDDR/HBM clock rate at half the effective data rate (2 transfers/cycle).
    mem_khz > 0 && bus_bits > 0 || return nothing
    return 2.0 * mem_khz * 1e3 * (bus_bits / 8.0)
end

# FP32 lanes per SM from NVIDIA cuda-samples/Common/helper_cuda.h
# (_ConvertSMVer2Cores). Leave unfamiliar capabilities unclassified.
function _fp32_lanes(cap)
    cc = (Int(cap.major), Int(cap.minor))
    cc in ((6, 0), (7, 0), (7, 2), (7, 5), (8, 0)) && return 64
    cc in ((6, 1), (6, 2), (8, 6), (8, 7), (8, 9), (9, 0), (10, 0), (10, 1),
           (10, 3), (10, 7), (11, 0), (12, 0), (12, 1)) && return 128
    return 0
end

function device_peak_flops(::CUDABackend, ::Type{T}) where {T}
    T in (Float32, Float64, ComplexF32, ComplexF64) || return nothing
    dev = CUDA.device()
    lanes = _fp32_lanes(CUDA.capability(dev))
    lanes > 0 || return nothing
    sms = CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
    clk_khz = CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_CLOCK_RATE)
    ratio = real(T) === Float64 ? CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO) : 1
    sms > 0 && clk_khz > 0 && ratio > 0 || return nothing
    # Two operations per FMA at the driver's typical clock. Boost can exceed it.
    return 2.0 * sms * lanes * clk_khz * 1e3 / ratio
end

time_device(::CUDABackend, f::F) where {F} = Float64(CUDA.@elapsed f())

# Pinned memory: the card copies to and from it directly.
host_buffer(::CUDABackend, A) = isempty(A) ? Array(A) : CUDA.pin(Array(A))

"A second stream with events in both directions. It uses pointers, because CUDA.jl lets the host wait when an array changes its stream."
struct SideLane{T}
    stream::CUDA.CuStream
    there::CUDA.CuEvent
    back::CUDA.CuEvent
    out::Tuple{Ptr{T},CUDA.CuPtr{T},Int}                      # where to, where from, and how many numbers
    into::Tuple{CUDA.CuPtr{T},Ptr{T},Int}
    arrays::NTuple{4,Any}                                     # kept for the pointers
end

function side_lane(::CUDABackend, host_sent, sent, got::CUDA.CuArray{T}, host_got) where {T}
    copies = host_sent !== sent
    out = copies ? (pointer(host_sent), pointer(sent), length(sent)) : (Ptr{T}(0), pointer(sent), 0)
    into = copies ? (pointer(got), pointer(host_got), length(got)) : (pointer(got), Ptr{T}(0), 0)
    return SideLane{T}(CUDA.CuStream(), CUDA.CuEvent(), CUDA.CuEvent(), out, into, (host_sent, sent, got, host_got))
end

function send_beside!(lane::SideLane)
    CUDA.record(lane.there, CUDA.stream())
    CUDA.wait(lane.there, lane.stream)
    (to, from, n) = lane.out
    n == 0 || unsafe_copyto!(to, from, n; stream = lane.stream, async = true)
    return nothing
end
wait_beside(lane::SideLane) = (CUDA.synchronize(lane.stream); nothing)
function bring_beside!(lane::SideLane)
    (to, from, n) = lane.into
    n == 0 || unsafe_copyto!(to, from, n; stream = lane.stream, async = true)
    CUDA.record(lane.back, lane.stream)
    CUDA.wait(lane.back, CUDA.stream())
    return nothing
end

end
