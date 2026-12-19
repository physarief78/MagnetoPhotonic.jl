module MagnetoPhotonicCUDAExt

using CUDA: CUDA, CUDABackend
import MagnetoPhotonic: free_memory

# Free on the card, plus what CUDA's memory pool holds without using it.
free_memory(::CUDABackend) = CUDA.free_memory() + coalesce(CUDA.cached_memory() - CUDA.used_memory(), 0)

end
