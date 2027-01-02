module MagnetoPhotonicMPIExt

using MagnetoPhotonic
using MPI
import MagnetoPhotonic: rank_index, rank_count, sum_over_ranks!, gather_objects, scatter_objects, share_objects,
                        gather_parts, scatter_parts, broadcast_object, start_exchange!, finish_exchange!, takes_device_arrays

"The processes of an MPI communicator."
struct MPIRanks <: MagnetoPhotonic.Ranks
    comm::MPI.Comm
    index::Int
    count::Int
    device_arrays::Bool
end

function mpi_ranks(comm::MPI.Comm = MPI.COMM_WORLD; device_arrays::Union{Nothing,Bool} = nothing)
    MPI.Initialized() || throw(ArgumentError("call MPI.Init() before mpi_ranks()"))
    MPI.Finalized() && throw(ArgumentError("mpi_ranks() cannot run after MPI.Finalize()"))
    comm == MPI.COMM_NULL && throw(ArgumentError("mpi_ranks() needs a communicator containing this process"))
    # Some implementations require initialized MPI even to query device support.
    direct = device_arrays === nothing ? MPI.has_cuda() : device_arrays
    own = MPI.Comm_dup(comm)                     # so that messages of the caller cannot get mixed up with ours
    return MPIRanks(own, MPI.Comm_rank(own) + 1, MPI.Comm_size(own), direct)
end

rank_index(r::MPIRanks) = r.index
rank_count(r::MPIRanks) = r.count
takes_device_arrays(r::MPIRanks) = r.device_arrays

# All ranks need the same bits, which MPI only recommends for Allreduce. So one rank adds and tells the others.
function sum_over_ranks!(r::MPIRanks, A::Array)
    MPI.Reduce!(A, +, 0, r.comm)
    MPI.Bcast!(A, 0, r.comm)
    return A
end

gather_objects(r::MPIRanks, x) = (all_of_them = MPI.gather(x, r.comm; root = 0); all_of_them === nothing ? nothing : identity.(all_of_them))
scatter_objects(r::MPIRanks, items) = MPI.scatter(r.index == 1 ? collect(items) : nothing, r.comm; root = 0)
share_objects(r::MPIRanks, x) = MPI.bcast(gather_objects(r, x), r.comm; root = 0)

# MPI.jl's object collectives use Cint byte counts and displacements. One
# field on a 512³ Float64 grid already exceeds that range. Send one part at
# a time on our private communicator, keeping only one serialized part on
# the writer. The length travels as Int64. The limit is in bytes.
const PART_BYTES = 64 * 1024^2
const PART_TAG = 100
chunks(bytes, limit) = (@view(bytes[i:min(i + limit - 1, end)]) for i in 1:limit:length(bytes))

function send_part(comm, dest, x, limit)
    bytes = MPI.serialize(x)
    MPI.Send(Int64(length(bytes)), comm; dest, tag = PART_TAG)
    for chunk in chunks(bytes, limit)
        MPI.Send(chunk, comm; dest, tag = PART_TAG)
    end
end

function receive_part(comm, source, limit)
    n = MPI.Recv(Int64, comm; source, tag = PART_TAG)
    bytes = Vector{UInt8}(undef, n)
    for chunk in chunks(bytes, limit)
        MPI.Recv!(chunk, comm; source, tag = PART_TAG)
    end
    return MPI.deserialize(bytes)
end

function gather_parts(r::MPIRanks, x, limit = PART_BYTES)
    r.index == 1 || return send_part(r.comm, 0, x, limit)
    return [i == 1 ? x : receive_part(r.comm, i - 1, limit) for i in 1:r.count]
end

function scatter_parts(r::MPIRanks, items, limit = PART_BYTES)
    r.index == 1 || return receive_part(r.comm, 0, limit)
    for i in 2:r.count
        send_part(r.comm, i - 1, items[i], limit)
    end
    return first(items)
end

# All ranks need the same mesh or refinement state. Broadcast it once,
# without constructing a separate copy for every recipient on rank one.
function broadcast_object(r::MPIRanks, x, limit = PART_BYTES)
    bytes = r.index == 1 ? MPI.serialize(x) : UInt8[]
    n = MPI.Bcast(Int64(length(bytes)), 0, r.comm)
    resize!(bytes, n)
    for chunk in chunks(bytes, limit)
        MPI.Bcast!(chunk, 0, r.comm)
    end
    return r.index == 1 ? x : MPI.deserialize(bytes)
end

function start_exchange!(r::MPIRanks, messages)
    requests = MPI.MultiRequest(2 * length(messages))
    for (i, m) in enumerate(messages)
        MPI.Irecv!(m.got, r.comm, requests[2i - 1]; source = m.peer - 1, tag = m.tag_in)
    end
    for (i, m) in enumerate(messages)
        MPI.Isend(m.sent, r.comm, requests[2i]; dest = m.peer - 1, tag = m.tag_out)
    end
    return requests
end
finish_exchange!(::MPIRanks, requests) = (MPI.Waitall(requests); nothing)

end
