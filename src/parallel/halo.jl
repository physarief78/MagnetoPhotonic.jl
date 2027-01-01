# What the ranks tell each other in every step: E in the ghost layers, and the values of single entries for terms that need more.

"One neighbour in an exchange of E: the planes to send and to receive along `axis`, with the components `comps`, and their memory on the device."
struct HaloSide{A,F}
    axis::Int
    from::Int                    # the index before the first plane to send
    to::Int                      # and before the first one to receive
    comps_out::NTuple{3,Int}
    comps_in::NTuple{3,Int}
    sent::A                      # planes × the two other axes × components
    got::A
    factor::F                    # of the values that come across the end of a Bloch-periodic axis
end

"""
    HaloExchange

The exchange of E between the parts of a grid. The axes follow one after the other, each with the whole planes across it, so the values at the
edges and corners get to the diagonal neighbours too.
"""
struct HaloExchange{R<:Ranks,S<:HaloSide,M<:Message,K1,K2}
    ranks::R
    sides::Vector{Vector{S}}             # for each axis that is cut
    messages::Vector{Vector{M}}          # in the memory from which the ranks take them
    pack!::K1
    unpack!::K2
end

HaloExchange(::Nothing, grid, ::Type, backend) = nothing
function HaloExchange(ranks::Ranks, grid::YeeGrid, ::Type{F}, backend) where {F}
    p, sizes = grid.part::GridPart, array_size(grid)
    all(==(1), p.dims) && return nothing
    on_device = takes_device_arrays(ranks)
    sides, messages = [], []
    for a in 1:3
        p.dims[a] > 1 || continue
        own, n = p.cells[a], ncells(grid.axes[a])
        others = ntuple(i -> mod1(a + i, 3), 2)
        # Below lies one ghost cell with its lower node: all three components at one index. Above lie the node hi + 1, with the two
        # components along the cut, or with a ghost cell there all three at the indices hi + 1 and hi + 2.
        above, crosswise, all_three = p.above, (others..., 0), (a, others...)
        memory(planes, comps) = device_zeros(backend, F, planes, plane_size(sizes, a)..., count(>(0), comps))
        list, letters = [], []
        for step in (-1, 1)
            place = Base.setindex(p.place, p.place[a] + step, a)
            peer = rank_at(p, place)
            peer == 0 && continue
            upper = (above + 1, above == 1 ? all_three : crosswise)          # what the lower one of two neighbours gets
            lower = (1, all_three)                                           # and the upper one
            (give, take) = step < 0 ? (upper, lower) : (lower, upper)
            crosses = p.axes[a].periodic && !(1 ≤ place[a] ≤ p.dims[a])
            wrap = !crosses ? complex(1.0) : step < 0 ? conj(p.axes[a].wrap) : p.axes[a].wrap
            side = HaloSide(a, step < 0 ? first(own) - 1 : last(own) - 1, step < 0 ? first(own) - 2 : last(own), give[2], take[2],
                            memory(give...), memory(take...), as_number(F, wrap))
            up, down = 2a, 2a + 1                                            # the tags of what goes up and down
            tags = step < 0 ? (down, up) : (up, down)
            on_host(x) = on_device ? x : host_buffer(backend, x)
            push!(list, side)
            push!(letters, Message(peer, tags..., on_host(side.sent), on_host(side.got)))
        end
        push!(sides, identity.(list))
        push!(messages, identity.(letters))
    end
    side_type, message_type = eltype(first(sides)), eltype(first(messages))
    return HaloExchange(ranks, Vector{side_type}[s for s in sides], Vector{message_type}[m for m in messages], pack_planes!(backend), unpack_planes!(backend))
end

@kernel function pack_planes!(sent, @Const(E), axis, from, comps)
    p, u, v, c = @index(Global, NTuple)
    @inbounds sent[p, u, v, c] = E[place(axis, from + p, u, v)..., comps[c]]
end
@kernel function unpack_planes!(E, @Const(got), axis, to, comps, factor)
    p, u, v, c = @index(Global, NTuple)
    @inbounds E[place(axis, to + p, u, v)..., comps[c]] = factor * got[p, u, v, c]
end

"Get E in the ghost layers from the neighbours."
exchange_fields!(::Nothing, E, backend) = nothing
function exchange_fields!(h::HaloExchange, E, backend)
    for (sides, messages) in zip(h.sides, h.messages)
        foreach(s -> h.pack!(s.sent, E, s.axis, s.from, s.comps_out; ndrange = size(s.sent)), sides)
        foreach((s, m) -> bring!(m.sent, s.sent), sides, messages)
        KernelAbstractions.synchronize(backend)
        exchange!(h.ranks, messages)
        foreach((s, m) -> bring!(s.got, m.got), sides, messages)
        foreach(s -> h.unpack!(E, s.got, s.axis, s.to, s.comps_in, s.factor; ndrange = size(s.got)), sides)
    end
    KernelAbstractions.synchronize(backend)
    return nothing
end
bring!(to, from) = to === from ? nothing : (copyto!(to, from); nothing)

"""
    entry_halo(ranks, keys, owned, owner, factor, places, rows, F, backend)

The exchange of the columns of arrays, one column for each entry of a list: a rank gets the columns that it does not own from the ranks that do.
`keys` name the entries in the same way on all ranks. `places` holds one list of columns for every kind of array: where the
entries lie in it. An entry with the owner 0 is not exchanged.
"""
struct EntryHalo{R<:Ranks,I,A,M,F,K1,K2}
    ranks::R
    out_place::Vector{Vector{I}}         # for each kind of array and each neighbour: the columns to send
    in_place::Vector{Vector{I}}          # and those to receive
    sent::Vector{A}                      # rows × columns
    got::Vector{A}
    factor::Vector{F}
    messages::Vector{M}
    pack!::K1
    unpack!::K2
end

entry_halo(::Nothing, args...) = nothing
function entry_halo(ranks::Ranks, keys, owned, owner, factor, places, rows, ::Type{F}, backend) where {F}
    me, at = rank_index(ranks), Dict(k => i for (i, k) in enumerate(keys) if owned[i])
    wanted = [[i for i in eachindex(keys) if !owned[i] && owner[i] == r] for r in 1:rank_count(ranks)]
    asked = share_objects(ranks, [[keys[i] for i in list] for list in wanted])
    index(x) = to_device(backend, Int32.(x))
    peers = [r for r in 1:rank_count(ranks) if r != me && (!isempty(wanted[r]) || !isempty(asked[r][me]))]
    give = [[at[k] for k in asked[r][me]] for r in peers]
    memory(list) = device_zeros(backend, F, rows, length(list))
    sent, got = map(memory, give), map(r -> memory(wanted[r]), peers)
    on_host(x) = takes_device_arrays(ranks) ? x : host_buffer(backend, x)
    messages = [Message(r, 1, 1, on_host(sent[i]), on_host(got[i])) for (i, r) in enumerate(peers)]
    return EntryHalo(ranks, [[index(p[list]) for list in give] for p in places], [[index(p[wanted[r]]) for r in peers] for p in places],
                     sent, got, [to_device(backend, F[as_number(F, factor[i]) for i in wanted[r]]) for r in peers], messages,
                     pack_columns!(backend), unpack_columns!(backend))
end

@kernel function pack_columns!(sent, @Const(A), @Const(place))
    p, i = @index(Global, NTuple)
    @inbounds sent[p, i] = A[p, place[i]]
end
@kernel function unpack_columns!(A, @Const(got), @Const(place), @Const(factor))
    p, i = @index(Global, NTuple)
    @inbounds A[p, place[i]] = factor[i] * got[p, i]
end

"Get the columns of A, an array of the given kind, that other ranks own."
exchange_columns!(::Nothing, A, kind, backend) = nothing
function exchange_columns!(h::EntryHalo, A, kind, backend)
    for i in eachindex(h.sent)
        isempty(h.sent[i]) || h.pack!(h.sent[i], A, h.out_place[kind][i]; ndrange = size(h.sent[i]))
        bring!(h.messages[i].sent, h.sent[i])
    end
    KernelAbstractions.synchronize(backend)
    exchange!(h.ranks, h.messages)
    for i in eachindex(h.got)
        bring!(h.got[i], h.messages[i].got)
        isempty(h.got[i]) || h.unpack!(A, h.got[i], h.in_place[kind][i], h.factor[i]; ndrange = size(h.got[i]))
    end
    KernelAbstractions.synchronize(backend)
    return nothing
end
