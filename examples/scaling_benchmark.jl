# Strong and weak scaling of a run that several ranks share: a gold sphere (on a mesh, a cube) beside a dipole, with CPML and dispersive poles.
#
#   mpiexec -n 4 julia --project=<environment with MPI> examples/scaling_benchmark.jl strong 256
#   mpiexec -n 4 julia --project=<environment with MPI and CUDA> examples/scaling_benchmark.jl weak 256 cuda float32
#
#   mpiexec -n 4 julia --project=<environment with MPI and CUDA> examples/scaling_benchmark.jl weak 24 cuda float32 dg
#
# `strong 256` keeps a grid of 256³ cells, `weak 256` gives every rank 256³ cells. With `dg` a cell is a cube of six tetrahedra of degree 3. Run the same command with 1, 2, 4, … ranks. Each run adds a line to
# scaling.csv (override with MP_SCALING_CSV). Start a fresh file for each machine and allocation. Efficiency uses the latest matching one-rank
# row. Weak runs repeat the inclusion in each tile. Only the exterior has CPML. The scripts in slurm/ set MP_EXPECT_RANKS to check the launch.

using MagnetoPhotonic, MPI, Printf

const KIND = Symbol(get(ARGS, 1, "strong"))
const CELLS = parse(Int, get(ARGS, 2, "96"))
const USE_CUDA = "cuda" in ARGS
const ON_MESH = "dg" in ARGS
const PRECISION = "float32" in ARGS ? MixedPrecision() : Float64Precision()
KIND in (:strong, :weak) || error("the first argument is strong or weak; got $KIND")
USE_CUDA && using CUDA

MPI.Init()
const COMM = MPI.COMM_WORLD
const COUNT = MPI.Comm_size(COMM)
const FIRST = MPI.Comm_rank(COMM) == 0
const EXPECTED = parse(Int, get(ENV, "MP_EXPECT_RANKS", string(COUNT)))
COUNT == EXPECTED || error("expected $EXPECTED MPI ranks but found $COUNT. Check the MPI library and launcher.")
const CSV_PATH = get(ENV, "MP_SCALING_CSV", "scaling.csv")

backend = if USE_CUDA
    # One card for each rank of a node.
    node = MPI.Comm_split_type(COMM, MPI.COMM_TYPE_SHARED, MPI.Comm_rank(COMM))
    CUDA.device!(MPI.Comm_rank(node) % length(CUDA.devices()))
    # A scheduler may expose only one card to each rank. Device ordinals
    # then all read zero, even on ranks assigned different physical cards.
    cards = MPI.gather(string(CUDA.parent_uuid(CUDA.device())), COMM; root = 0)
    unique_cards = MPI.bcast(FIRST && allunique(cards), COMM; root = 0)
    unique_cards || error("scaling needs a separate GPU for every MPI rank. Check the device binding.")
    CUDABackend()
else
    MagnetoPhotonic.KernelAbstractions.CPU()
end

"The parts of a cube of ranks, for example 8 = 2 × 2 × 2 and 4 = 1 × 2 × 2: cuts across x take the longest."
function cube_of(count)
    dims = [1, 1, 1]
    for p in (7, 5, 3, 2)
        while count % p == 0
            dims[argmin(dims)] *= p
            count ÷= p
        end
    end
    count == 1 || error("use a number of ranks with the prime factors 2, 3, 5 and 7")
    return Tuple(reverse(dims))
end

"A box of cubes with a side dx, each cut into six tetrahedra."
function cube_mesh(cells, dx)
    n = cells .+ 1
    points = vec([(i, j, k) .* dx for i in 0:cells[1], j in 0:cells[2], k in 0:cells[3]])
    at(p) = 1 + p[1] + n[1] * (p[2] + n[2] * p[3])
    corner(axes...) = ntuple(a -> Int(a in axes), 3)
    ways = ((1, 2, 3), (1, 3, 2), (2, 1, 3), (2, 3, 1), (3, 1, 2), (3, 2, 1))          # from the lowest corner to the highest one
    tetrahedra = [(at(p), at(p .+ corner(a)), at(p .+ corner(a, b)), at(p .+ corner(a, b, c)))
                  for (a, b, c) in ways for p in vec(collect(Iterators.product((0:m-1 for m in cells)...)))]
    return TetrahedronMesh(points, tetrahedra)
end

function time_steps(steps; batches = 5)
    dx = ON_MESH ? 20e-9 : 5e-9
    parts = cube_of(COUNT)
    cells = KIND === :strong ? (CELLS, CELLS, CELLS) : CELLS .* parts
    size = cells .* dx
    gold = Medium("Au, Drude part"; eps_inf = 1.1431, poles = (Drude(omega_p = 1.3202e16, gamma = 1.0805e14),))
    # Keep the volume of metal per rank constant in weak scaling, including
    # for non-cubic rank layouts such as 1 × 2 × 2.
    tiles = KIND === :strong ? (1, 1, 1) : parts
    width, side = CELLS * dx, (CELLS ÷ 4) * dx
    scene = Scene(; size) do s
        for I in CartesianIndices(tiles)
            start = (Tuple(I) .- 1) .* width
            lower = start .+ side
            metal = ON_MESH ? Box(gold; from = lower, to = lower .+ side) : Sphere(gold; center = start .+ width / 2, radius = width / 4)
            add!(s, metal)
        end
    end
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()), boundaries = (CPML(thickness = (ON_MESH ? 3 : 10) * dx),),
                         sources = (PointDipole(position = ntuple(_ -> width * (ON_MESH ? 0.71 : 0.3), 3), polarization = :z, wavelength = 800e-9, duration = 5e-15, moment = 1e-30),))
    common = (; backend, precision = PRECISION, ranks = mpi_ranks(), verbose = false)
    ws = ON_MESH ? discretize(model, NodalDGTD(mesh = cube_mesh(cells, dx), degree = 3); common...) : discretize(model, YeeFDTD(; dx); common..., split = parts)
    run(n) = (foreach(_ -> step!(ws), 1:n); MagnetoPhotonic.KernelAbstractions.synchronize(backend))
    run(steps)                                                  # compile and warm up
    times = map(1:batches) do _
        MPI.Barrier(COMM)
        t = @elapsed run(steps)
        MPI.Allreduce(t, MPI.MAX, COMM) / steps
    end
    MagnetoPhotonic.check_finite(ws)                         # outside the timed batches, on all ranks
    return sort(times)[(batches + 1) ÷ 2], cells
end

seconds, cells = time_steps(CELLS ≥ 192 || !USE_CUDA ? 50 : 200)
if FIRST
    # MixedPrecision() constructs a policy. Use its field type for the CSV
    # and the one-rank baseline so mixed runs cannot match Float64 runs.
    field_precision = lowercase(string(MagnetoPhotonic.field_type(PRECISION)))
    name = "$KIND$(ON_MESH ? " dg" : ""),$CELLS,$(USE_CUDA ? "cuda" : "cpu"),$field_precision"
    before = isfile(CSV_PATH) ? readlines(CSV_PATH) : String[]
    open(CSV_PATH, "a") do io
        isempty(before) && println(io, "kind,cells,device,precision,ranks,seconds_per_step")
        println(io, "$name,$COUNT,$seconds")
    end
    @printf("%s scaling, %d ranks, %d × %d × %d cells: %.3f ms per step, %.3g million cells per second and rank\n",
            KIND, COUNT, cells..., 1e3seconds, prod(cells) / seconds / COUNT / 1e6)
    alone = findlast(startswith("$name,1,"), before)
    if alone !== nothing && COUNT > 1
        t1 = parse(Float64, split(before[alone], ',')[end])
        @printf("efficiency against one rank: %.1f %%\n", 100 * t1 / seconds / (KIND === :strong ? COUNT : 1))
    end
end
