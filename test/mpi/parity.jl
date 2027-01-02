# One of the processes that runtests.jl starts: the runs of ranks_models.jl on all ranks against the same on the first rank alone.
using MagnetoPhotonic, MPI, Test
const MP = MagnetoPhotonic
foreach(file -> include(joinpath(@__DIR__, "..", file)), ("setup.jl", "dg_meshes.jl", "dg_meshes3d.jl", "dg_models.jl", "magnet_models.jl", "ranks_models.jl"))

@test_throws "call MPI.Init()" mpi_ranks()
MPI.Init()
@test_throws "communicator containing this process" mpi_ranks(MPI.COMM_NULL)
const RANKS = mpi_ranks()
const FIRST = MP.is_first(RANKS)
# Keep the writer in the smaller communicator. Explicit host staging also
# exercises the portable path when the full communicator uses device buffers.
const COUNT = MP.rank_count(RANKS)
const SMALL = MPI.Comm_split(MPI.COMM_WORLD, MP.rank_index(RANKS) < COUNT ? 0 : nothing, MP.rank_index(RANKS))
const READERS = SMALL == MPI.COMM_NULL ? nothing : mpi_ranks(SMALL; device_arrays = false)
if READERS !== nothing
    @test MP.rank_count(READERS) == COUNT - 1
    @test !MP.takes_device_arrays(READERS)
end
# Force many short transfers, including a final partial chunk. Check the
# order and shape of different payloads without allocating GiB in CI.
let index = MP.rank_index(RANKS), limit = 37
    part(i) = (; rank = i, values = reshape(collect(1:100i), 10, :))
    gathered = MP.gather_parts(RANKS, part(index), limit)
    received = MP.scatter_parts(RANKS, FIRST ? reverse(gathered) : nothing, limit)
    shared = MP.broadcast_object(RANKS, FIRST ? gathered : nothing, limit)
    @test MP.all_ranks(RANKS, received == part(COUNT + 1 - index))
    @test MP.all_ranks(RANKS, shared == part.(1:COUNT))
end

# A failed assembly on the writer must reach the other ranks. The following
# collective also checks that all processes can use the communicator again.
missing_entry = try
    MP.gather_array!(zeros(COUNT + 1), MP.ListLayout(1:COUNT+1),
                     MP.ListLayout([MP.rank_index(RANKS)]), [1.0], RANKS)
    false
catch err
    occursin("no rank holds", sprint(showerror, err))
end
@test MP.all_ranks(RANKS, missing_entry)

if ON_CUDA
    node = MPI.Comm_split_type(MPI.COMM_WORLD, MPI.COMM_TYPE_SHARED, FIRST ? 0 : 1)
    CUDA.device!(MPI.Comm_rank(node) % length(CUDA.devices()))
end

"The value of f on the first rank, for all of them."
from_first(f) = MP.from_first(f, RANKS)

FIRST || redirect_stdout(devnull)              # one report is enough; every rank fails by itself
const RUNS = merge(map(case -> () -> case, rank_cases()), mesh_cases())
# Include every model at two ranks. In particular, :guide is the Yee guide
# and :mesh_guide is the DG guide. Repeat representative cases at four.
const DEFAULT_CASES = COUNT == 2 ? keys(RUNS) : (keys(rank_cases())..., :rods, :oblique, :film, :changing_cell)
const CHOSEN = isempty(ARGS) ? DEFAULT_CASES : Tuple(Symbol.(ARGS))
@testset "$(MP.rank_count(RANKS)) ranks: $name" for name in CHOSEN
    case = RUNS[name]()
    dir = from_first(mktempdir)
    whole = from_first(() -> whole_run(case, dir))
    gaps = worst(MP.share_objects(RANKS, rank_gaps(case, whole, dir, RANKS, nothing)))
    again = worst(MP.share_objects(RANKS, resumed_gaps(case, whole, dir, RANKS, nothing)))
    FIRST && @info "$(MP.rank_count(RANKS)) ranks: $name" gaps again
    @test gaps.field < 1e-13 && gaps.result < results_within(case) && gaps.file < 1e-11
    @test again.field < 1e-13 && again.result < results_within(case)
    if COUNT > 1 && name in (:line, :rods, :changing_cell)
        local_gap = READERS === nothing ? (field = 0.0, result = 0.0) : resumed_gaps(case, whole, dir, READERS, nothing)
        resized = worst(MP.share_objects(RANKS, local_gap))
        FIRST && @info "$COUNT → $(COUNT - 1) ranks: $name" resized
        @test resized.field < 1e-13 && resized.result < results_within(case)
    end
end
MPI.Barrier(MPI.COMM_WORLD)
