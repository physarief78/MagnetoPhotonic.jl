"""
    PrecisionPolicy{Tfield, Tgeom, Taccum, Ttime}()

Number types of a workspace: field arrays and per-site coefficients (`Tfield`), grid and
mesh geometry (`Tgeom`), running sums such as DFTs, energy ledgers and temperatures
(`Taccum`), and time and carrier phases (`Ttime`). Use [`Float64Precision`](@ref) or
[`MixedPrecision`](@ref).
"""
struct PrecisionPolicy{Tfield<:AbstractFloat,Tgeom<:AbstractFloat,Taccum<:AbstractFloat,Ttime<:AbstractFloat} end

"""
    Float64Precision()

Float64 everywhere: the default on every backend, so results do not change with the backend.
"""
Float64Precision() = PrecisionPolicy{Float64,Float64,Float64,Float64}()

"""
    MixedPrecision()

Float32 fields and geometry, Float64 time and running sums. About half the memory traffic;
on consumer GPUs also much faster arithmetic.
"""
MixedPrecision() = PrecisionPolicy{Float32,Float32,Float64,Float64}()

field_type(::PrecisionPolicy{F}) where {F} = F
geometry_type(::PrecisionPolicy{F,G}) where {F,G} = G
accum_type(::PrecisionPolicy{F,G,A}) where {F,G,A} = A
time_type(::PrecisionPolicy{F,G,A,T}) where {F,G,A,T} = T

Base.show(io::IO, ::PrecisionPolicy{Float64,Float64,Float64,Float64}) = print(io, "Float64Precision()")
Base.show(io::IO, ::PrecisionPolicy{Float32,Float32,Float64,Float64}) = print(io, "MixedPrecision()")
