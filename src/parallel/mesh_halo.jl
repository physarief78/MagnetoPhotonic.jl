# What the ranks of a DG mesh tell each other: the values at the nodes of the faces that they share. Every rank finds the lists of its neighbours from the
# whole mesh, in the order of the nodes there, so that both sides agree on them.

"""
    SiteHalo

One exchange of all components at the nodes of shared faces: the places of the first component in the array of the fields that go `out` and that come `into` the
ghosts, the neighbours one after the other, and the memory for them, components × nodes. `messages` are views of it, or of buffers of the host.
"""
struct SiteHalo{R<:Ranks,I,A,H,M<:Message,K1,K2}
    ranks::R
    out::I
    into::I
    sent::A
    got::A
    host_sent::H
    host_got::H
    messages::Vector{M}
    pack!::K1
    unpack!::K2
end

"""
    SiteHalo(m, wanted, column, T, backend)

The exchange for the faces of own elements with `wanted(k, n)`: k is the element, n its neighbour, and both are numbers of the whole mesh. `column(k, n)` tells
in which column of the array here the values of n for k stand.
"""
function SiteHalo(m::AbstractDGMesh{D}, wanted, column, T, backend) where {D}
    p, all_of_it = m.part::MeshPart, whole(m)
    ranks, me, stride, Nfp = p.ranks, rank_index(p.ranks), ncomponents(m) * m.npad, nface_nodes(m.ref)
    # The nodes of the elements of rank `from` that the elements `list` of another rank need.
    function sites(list, from)
        found = [(site, k) for k in list for f in 1:D+1 for n in (neighbour(all_of_it, k, f),) if n > 0 && p.owners[n] == from && wanted(k, n)
                 for site in view(all_of_it.exterior, (f - 1) * Nfp + 1:f * Nfp, k)]
        return map(((site, k),) -> (n = (site - 1) ÷ stride + 1; stride * (column(k, n) - 1) + mod1(site, stride)), unique!(first, sort!(found)))
    end
    own, ghosts = view(p.elements, 1:p.owned), view(p.elements, p.owned+1:length(p.elements))
    out, into, peers = Int[], Int[], Tuple{Int,UnitRange{Int},UnitRange{Int}}[]
    for r in sort!(unique(p.owners[ghosts]))
        gives, takes = sites(filter(k -> p.owners[k] == r, ghosts), me), sites(own, r)
        isempty(gives) && isempty(takes) && continue
        push!(peers, (r, length(out)+1:length(out)+length(gives), length(into)+1:length(into)+length(takes)))
        append!(out, gives)
        append!(into, takes)
    end
    memory(list) = device_zeros(backend, T, ncomponents(m), length(list))
    sent, got = memory(out), memory(into)
    on_host(x) = takes_device_arrays(ranks) ? x : host_buffer(backend, x)
    host_sent, host_got = on_host(sent), on_host(got)
    message(r, i, j) = Message(r, 1, 1, view(host_sent, :, i), view(host_got, :, j))
    messages = typeof(message(1, 1:0, 1:0))[message(peer...) for peer in peers]
    index(x) = to_device(backend, Int32.(x))
    return SiteHalo(ranks, index(out), index(into), sent, got, host_sent, host_got, messages, pack_sites!(backend), unpack_sites!(backend))
end

@kernel function pack_sites!(sent, @Const(q), @Const(place))
    c, i = @index(Global, NTuple)
    @inbounds sent[c, i] = q[Int(place[i]) + (c - 1) * size(q, 1)]
end
@kernel function unpack_sites!(q, @Const(got), @Const(place))
    c, i = @index(Global, NTuple)
    @inbounds q[Int(place[i]) + (c - 1) * size(q, 1)] = got[c, i]
end

"Get the values of `q` at the nodes of the ghosts from their owners."
function exchange_sites!(h::SiteHalo, q, backend)
    isempty(h.out) || h.pack!(h.sent, q, h.out; ndrange = size(h.sent))
    bring!(h.host_sent, h.sent)
    KernelAbstractions.synchronize(backend)
    exchange!(h.ranks, h.messages)
    bring!(h.got, h.host_got)
    isempty(h.into) || h.unpack!(q, h.got, h.into; ndrange = size(h.got))
    return nothing
end

"""
    SideWork

What runs beside the exchange on a card with a [`side_lane`](@ref): the Maxwell term in the `inner` straight elements, which read no ghosts and which no other
term has to start. The `outer` ones follow when the ghosts are there. `on_the_way`: whether an exchange has started and not ended.
"""
struct SideWork{L,I,O}
    lane::L
    inner::I
    outer::O
    on_the_way::Base.RefValue{Bool}
end

"""
    RankHalo

The ghosts of a workspace on one of several ranks: the `plain` exchange of the fields and the [`GhostFill`](@ref) `bloch` after it. With [`ADER_LTS`](@ref) the
elements of a level take what they need at the start of their step (`predict`) and at its end (`correct`), one [`SiteHalo`](@ref) for each level. `beside`
is a [`SideWork`](@ref) or nothing.
"""
struct RankHalo{S<:SiteHalo,B,W}
    plain::S
    bloch::B
    predict::Vector{S}
    correct::Vector{S}
    beside::W
end

"""
    mesh_halo(m, level, places, T, backend)

The ghosts of the workspace for the mesh `m`. With `ADER_LTS` `level` lists the levels of all elements of the whole mesh and `places` has the
[`neighbour_columns`](@ref).
"""
function mesh_halo(m::AbstractDGMesh, level, places, T, backend)
    bloch = ghost_fill(m, T, backend)
    m.part === nothing && return bloch
    (; number) = m.part
    halo(wanted, column) = SiteHalo(m, wanted, column, T, backend)
    plain = halo((k, n) -> true, (k, n) -> number[n])
    predict, correct = typeof(plain)[], typeof(plain)[]
    for l in 0:(level === nothing ? -1 : maximum(level))
        at_level(k, n) = level[k] == l
        push!(predict, halo(at_level, (k, n) -> level[n] < l ? places.half[number[n]] : number[n]))
        push!(correct, halo(at_level, (k, n) -> level[n] < l ? places.half[number[n]] : level[n] > l ? places.whole[number[n]] : number[n]))
    end
    return RankHalo(plain, bloch, predict, correct, nothing)
end

"""
    with_side_work(ghosts, maxwell, m, started, backend)

The same ghosts with a [`SideWork`](@ref) for the stages of a Runge–Kutta step, where that is possible. `started` tells which elements another term starts.
"""
with_side_work(ghosts, maxwell, m, started, backend) = ghosts
function with_side_work(g::RankHalo, maxwell, m::AbstractDGMesh{D}, started, backend) where {D}
    h, K = g.plain, nelements(m)
    lane = isempty(h.messages) ? nothing : side_lane(backend, h.host_sent, h.sent, h.got, h.host_got)
    lane === nothing && return g
    exterior, last_site = exterior_nodes(m), K * ncomponents(m) * m.npad
    straight = [k for k in 1:K if m.curved_id[k] == 0]
    outer = [started[k] || any(>(last_site), view(exterior, :, k)) for k in straight]
    all(outer) && return g
    index(x) = to_device(backend, Int32.(x))
    inner = (; straight = index(straight[.!outer]), curved = Int32[])
    return RankHalo(h, g.bloch, g.predict, g.correct, SideWork(lane, inner, stage_elements(maxwell, index(straight[outer])), Ref(false)))
end

"Start to fill the ghosts between two stages of a step. The next stage ends it; without a [`SideWork`](@ref) they are filled at once."
start_halo!(ws) = start_halo!(ws.ghosts, ws)
start_halo!(g, ws) = fill_halo!(g, ws, ws.q)
start_halo!(g::RankHalo, ws) = start_halo!(g, g.beside, ws)
start_halo!(g::RankHalo, ::Nothing, ws) = fill_halo!(g, ws, ws.q)
function start_halo!(g::RankHalo, w::SideWork, ws)
    h = g.plain
    h.pack!(h.sent, ws.q, h.out; ndrange = size(h.sent))
    send_beside!(w.lane)
    w.on_the_way[] = true
    return nothing
end

"Begin a stage: if the ghosts are still on their way, run the Maxwell term in the inner elements and then fill the ghosts."
start_stage!(ws, info) = start_stage!(ws.ghosts, ws, info)
start_stage!(g, ws, info) = nothing
start_stage!(g::RankHalo, ws, info) = start_stage!(g, g.beside, ws, info)
start_stage!(g::RankHalo, ::Nothing, ws, info) = nothing
function start_stage!(g::RankHalo, w::SideWork, ws, info)
    w.on_the_way[] || return nothing
    maxwell_stage!(first(ws.states), ws, w.inner, info)
    h = g.plain
    wait_beside(w.lane)
    exchange!(h.ranks, h.messages)
    bring_beside!(w.lane)
    h.unpack!(ws.q, h.got, h.into; ndrange = size(h.got))
    fill_halo!(g.bloch, ws, ws.q)
    return nothing
end

"The elements in which the Maxwell term still has to run in this stage, or nothing for all."
remaining_elements(ghosts) = nothing
remaining_elements(g::RankHalo) = remaining_elements(g.beside)
remaining_elements(w::SideWork) = w.on_the_way[] ? (w.on_the_way[] = false; w.outer) : nothing

function fill_halo!(g::RankHalo, ws, q)
    exchange_sites!(g.plain, q, ws.backend)
    fill_halo!(g.bloch, ws, q)
    return nothing
end

"""
    fill_level!(ws, q, l, part)

Fill the ghosts that the elements of level l - 1 read from `q`: the fields at the start of their step (`part` = `:predict`) or the integrals over it (`:correct`).
"""
fill_level!(ws, q, l, part::Symbol) = fill_level!(ws.ghosts, ws, q, l, part)
fill_level!(g, ws, q, l, part) = fill_halo!(g, ws, q)
function fill_level!(g::RankHalo, ws, q, l, part)
    exchange_sites!((part === :predict ? g.predict : g.correct)[l], q, ws.backend)
    fill_halo!(g.bloch, ws, q)
    return nothing
end

"At the end of a step of `ADER_LTS` only the ends of Bloch-periodic axes are filled: the elements of other ranks come at the start of the next steps."
fill_after_steps!(ws) = fill_after_steps!(ws.ghosts, ws)
fill_after_steps!(g, ws) = fill_halo!(g, ws, ws.q)
fill_after_steps!(g::RankHalo, ws) = nothing

"Find the [`sampled_fields`](@ref) on all ranks at once: they need an exchange, and a rank may have nothing that asks for them."
share_sample!(ws) = share_sample!(ws.ghosts, ws)
share_sample!(g, ws) = nothing
share_sample!(::RankHalo, ws) = (sampled_fields(ws); nothing)
