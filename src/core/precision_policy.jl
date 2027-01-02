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

Float64 for all quantities. This is the default on every backend, so the results do not
depend on the backend.
"""
Float64Precision() = PrecisionPolicy{Float64,Float64,Float64,Float64}()

"""
    MixedPrecision()

Float32 for fields and geometry, Float64 for time and running sums. This approximately
halves the memory traffic and, on consumer GPUs, also makes the arithmetic much faster.
"""
MixedPrecision() = PrecisionPolicy{Float32,Float32,Float64,Float64}()

"The number type of the fields and of the coefficients at each site under a [`PrecisionPolicy`](@ref)."
field_type(::PrecisionPolicy{F}) where {F} = F
"The number type of grid and mesh geometry under a [`PrecisionPolicy`](@ref)."
geometry_type(::PrecisionPolicy{F,G}) where {F,G} = G
"The number type of running sums under a [`PrecisionPolicy`](@ref)."
accum_type(::PrecisionPolicy{F,G,A}) where {F,G,A} = A
"The number type of time and phases under a [`PrecisionPolicy`](@ref)."
time_type(::PrecisionPolicy{F,G,A,T}) where {F,G,A,T} = T

Base.show(io::IO, ::PrecisionPolicy{Float64,Float64,Float64,Float64}) = print(io, "Float64Precision()")
Base.show(io::IO, ::PrecisionPolicy{Float32,Float32,Float64,Float64}) = print(io, "MixedPrecision()")
