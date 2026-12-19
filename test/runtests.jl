using MagnetoPhotonic
using Test

const MP = MagnetoPhotonic

include("reference/slab_rt.jl")
include("setup.jl")
include("toy_electron_heat.jl")

@testset "MagnetoPhotonic v1" begin
    include("units.jl")
    include("protocol.jl")
    include("vacuum.jl")        # check 1
    include("slab.jl")          # check 2
    include("permutation.jl")   # check 3
    include("ledger.jl")        # check 4
    include("precision.jl")     # check 5
    include("unitful.jl")       # check 6
    include("quality.jl")       # check 7
end
