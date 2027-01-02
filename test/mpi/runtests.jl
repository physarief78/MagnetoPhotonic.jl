# Runs the cases of ranks_models.jl on 2 and 4 processes of MPI: julia --project=test/mpi test/mpi/runtests.jl [numbers of processes...] [cases...]
# With MP_TEST_BACKEND=cuda, and CUDA in the environment, the ranks compute on graphics cards.
using MPI, Test

const COUNTS = filter(!isnothing, tryparse.(Int, ARGS))
const CASES = filter(x -> tryparse(Int, x) === nothing, ARGS)

@testset "MPI, $count processes" for count in (isempty(COUNTS) ? (2, 4) : COUNTS)
    threads = max(1, Sys.CPU_THREADS ÷ 2 ÷ count)
    command = `$(mpiexec()) -n $count $(Base.julia_cmd()) --startup-file=no --threads=$threads --project=$(Base.active_project()) $(joinpath(@__DIR__, "parity.jl")) $CASES`
    @test success(pipeline(command; stdout, stderr))
end
