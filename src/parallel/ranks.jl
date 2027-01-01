# Runs on several processes, the ranks. Every rank holds a part of the grid on its own device and does the same steps; a thin layer of
# values beside its part comes from the neighbours. The functions below are all that a run needs from the library that joins the ranks.
# The MPI extension implements them.

"""
    Ranks

The processes that share a simulation. Make one with [`mpi_ranks`](@ref) and pass it to [`discretize`](@ref). Another library can take the
place of MPI. A type for it implements

    rank_index(r), rank_count(r)          # from 1 on
    sum_over_ranks!(r, A::Array)          # A becomes the sum of the A of all ranks
    gather_objects(r, x)                  # the x of all ranks as a vector on rank 1, nothing on the others
    scatter_objects(r, items)             # items[i] of rank 1 for rank i
    share_objects(r, x)                   # the x of all ranks as a vector on every rank
    start_exchange!(r, messages)          # send and receive the messages, a list of `Message`s
    finish_exchange!(r, requests)         # wait for what `start_exchange!` has begun

All ranks call them in the same order.
"""
abstract type Ranks end

rank_index(r::Ranks) = not_defined(r, "rank_index")::Int
rank_count(r::Ranks) = not_defined(r, "rank_count")::Int
sum_over_ranks!(r::Ranks, A) = not_defined(r, "sum_over_ranks!")
gather_objects(r::Ranks, x) = not_defined(r, "gather_objects")
scatter_objects(r::Ranks, items) = not_defined(r, "scatter_objects")
share_objects(r::Ranks, x) = not_defined(r, "share_objects")
start_exchange!(r::Ranks, messages) = not_defined(r, "start_exchange!")
finish_exchange!(r::Ranks, requests) = not_defined(r, "finish_exchange!")
not_defined(r, name) = throw(ArgumentError("$(typeof(r)) needs a method of MagnetoPhotonic.$name"))

# The MPI extension transfers large restart arrays without packing every
# rank's bytes into one collective. Other transports can use the ordinary calls.
gather_parts(r::Ranks, x) = gather_objects(r, x)
scatter_parts(r::Ranks, items) = scatter_objects(r, items)
broadcast_object(r::Ranks, x) = scatter_objects(r, fill(x, rank_count(r)))

"Whether the messages of an exchange may lie in the memory of a device. Otherwise they pass through the host."
takes_device_arrays(::Ranks) = false

"""
    mpi_ranks(comm = MPI.COMM_WORLD; device_arrays = nothing)

The processes of an MPI communicator, for `discretize(model, settings; ranks = mpi_ranks())`. Requires `using MPI`, and MPI has to be initialized
first with `MPI.Init()`. The script is started with `mpiexec -n 4 julia script.jl`. Each rank uses the device represented by its `backend`. On a
node with several GPUs, select one beforehand with `CUDA.device!(MPI.Comm_rank(node) % length(CUDA.devices()))`.

By default, `MPI.has_cuda()` determines whether messages are transferred directly from the device.
`device_arrays = false` routes them through host memory. `true` should be set only for an MPI
library that accepts device buffers.
"""
function mpi_ranks(args...; kwargs...)
    ext = Base.get_extension(@__MODULE__, :MagnetoPhotonicMPIExt)
    ext === nothing && throw(ArgumentError("runs on several ranks need MPI: install it and run `using MPI` before mpi_ranks()"))
    return ext.mpi_ranks(args...; kwargs...)
end

"""
    Message(peer, tag_out, tag_in, sent, got)

What a rank sends to its neighbour `peer` and gets back from it: the arrays `sent` and `got`.
"""
struct Message{A}
    peer::Int
    tag_out::Int
    tag_in::Int
    sent::A
    got::A
end

function exchange!(r::Ranks, messages)
    finish_exchange!(r, start_exchange!(r, messages))
    return nothing
end

# Reductions of numbers and arrays on the host. Without ranks (`nothing`) every value is already the whole one.
all_sum(::Nothing, x) = x
all_sum(r::Ranks, x::Number) = only(sum_over_ranks!(r, [x]))
all_sum(r::Ranks, x::Array) = sum_over_ranks!(r, copy(x))
any_rank(::Nothing, x::Bool) = x
any_rank(r::Ranks, x::Bool) = all_sum(r, Int(x)) > 0
any_rank(r::Ranks, x::AbstractArray{Bool}) = all_sum(r, Int.(Array(x))) .> 0
any_rank(::Nothing, x::AbstractArray{Bool}) = x
all_ranks(r, x::Bool) = !any_rank(r, !x)
least(::Nothing, x) = x
least(r::Ranks, x) = minimum(share_objects(r, x))
is_first(::Nothing) = true
is_first(r::Ranks) = rank_index(r) == 1

"The result of `f()`, whose warnings the first rank shows for all."
with_one_voice(f, ranks) = is_first(ranks) ? f() : Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())

"The memory on the host for the sum of an array of a device over the ranks."
struct RankSum{R<:Ranks,H,B}
    ranks::R
    host::H
    backend::B
end
rank_sum(::Nothing, A, backend) = nothing
rank_sum(ranks::Ranks, A, backend) = RankSum(ranks, host_buffer(backend, A), backend)

"Replace A by its sum over the ranks."
sum_on_ranks!(::Nothing, A) = A
function sum_on_ranks!(s::RankSum, A)
    KernelAbstractions.synchronize(s.backend)
    copyto!(s.host, A)
    sum_over_ranks!(s.ranks, s.host)
    copyto!(A, s.host)
    KernelAbstractions.synchronize(s.backend)
    return A
end

"The sums of numbers with the same key over all ranks. Every rank gets the same bits."
join_sums(::Nothing, sums::Dict) = sums
join_sums(r::Ranks, sums::Dict) = mergewith(+, share_objects(r, sums)...)

"""
    split_counts(cells, count, splittable) -> dims

How many parts to cut the axes into for `count` ranks, so that the ranks have the least to exchange. Only
the axes that are `splittable` are cut, and no part gets fewer than `MIN_PART` cells.
"""
function split_counts(cells::NTuple{3,Int}, count, splittable)
    best, least = nothing, Inf
    for i in 1:count, j in 1:count
        count % (i * j) == 0 || continue
        dims = (i, j, count ÷ (i * j))
        all(a -> dims[a] == 1 || splittable[a] && cells[a] ÷ dims[a] ≥ MIN_PART, 1:3) || continue
        part = cells ./ dims
        # A part between two others has two surfaces. Those across x lie scattered in the memory and take twice the time.
        surface = sum(a -> min(dims[a] - 1, 2) * (a == 1 ? 2 : 1) * prod(part) / part[a], 1:3)
        surface < least * (1 - 1e-12) && ((best, least) = (dims, surface))
    end
    best === nothing && throw(ArgumentError(
        "the grid of $(join(cells, " × ")) cells cannot be cut into $count parts of at least $MIN_PART cells along each axis: use fewer ranks"))
    return best
end

"The fewest cells of a part along an axis that is cut."
const MIN_PART = 4

"The cells of part i of `parts` along an axis with n cells."
part_cells(n, parts, i) = (n * (i - 1)) ÷ parts + 1:(n * i) ÷ parts

"The value z as a number of the type F of the fields: its real part for real ones."
as_number(::Type{F}, z) where {F<:Real} = F(real(z))
as_number(::Type{F}, z) where {F<:Complex} = F(z)
