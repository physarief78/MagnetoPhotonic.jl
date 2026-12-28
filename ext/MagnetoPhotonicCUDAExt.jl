module MagnetoPhotonicCUDAExt

using CUDA: CUDA, CUDABackend, NVML
import MagnetoPhotonic: collect_memory, free_memory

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

end
