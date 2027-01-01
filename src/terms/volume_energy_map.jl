# The light that a medium absorbs, as heat in the cells of a magnet.
#
# A site of a grid, or an element of a mesh, reaches into several cells. What its poles have taken
# from the field so far is an energy q, a power already integrated over its volume and over time.
# The map shares out these energies,
#
#     Q_c = Σ_i w_ci q_i,        Σ_c w_ci = 1,
#
# so none is lost or counted twice, however the cells and the grid lie. Only then does it divide by
# the volume V_c of the medium in the cell, which has the same shares: a uniform heating warms all
# cells alike, also those at the rim that hold little of the medium.

"The shares of the energy of the items of one kind (sites of a grid, elements of a mesh) that go to the cells."
struct EnergyShares{W,Q,M}
    rows::W                      # SparseRows, cells × items: energy per volume (J/m³) of the cell for each unit of energy of the item
    energy::Q                    # of the items so far, in internal units
    meter::M                     # what samples their power after every step, or nothing if another term does
end

"""
    VolumeEnergyMap(cells, medium, grid, ctx)

Where the light goes that the poles of `medium` absorb: `number` lists the [`MagneticCells`](@ref)
that hold some of the medium, and `volume` how much of it (m³). [`absorbed_energy!`](@ref) gives the
energy per volume that each has taken so far.
"""
struct VolumeEnergyMap{P<:Tuple,K,S}
    number::Vector{Int}
    volume::Vector{Float64}
    parts::P
    collect!::K
    total::S                     # RankSum: each rank has a part of the items, but all have all cells
end

"A part of item `item` of one kind that lies in a cell: its share of the energy of the item, and the volume (internal units) of the medium in it."
struct CellShare
    kind::Int
    item::Int
    cell::Int
    share::Float64
    volume::Float64
end

"The volume of the shares in each cell that holds some, over all ranks."
function cell_volumes(shares::Vector{CellShare}, ranks; copies = 1)
    volumes = Dict{Int,Float64}()
    for s in shares
        volumes[s.cell] = get(volumes, s.cell, 0.0) + s.volume / copies
    end
    volumes = join_sums(ranks, volumes)
    isempty(volumes) && throw(ArgumentError("the magnet has no volume on this grid or mesh"))
    return volumes
end

"The map from its shares. `energies` and `meters` hold one entry for each kind of item; `copies` of the scene share the field."
function VolumeEnergyMap(shares::Vector{CellShare}, cells::MagneticCells, N, energies, meters, ctx; copies = 1, ranks = nothing)
    (; units, backend) = ctx
    volumes = cell_volumes(shares, ranks; copies)
    number = sort!(collect(keys(volumes)))
    row, volume = Dict(c => i for (i, c) in enumerate(number)), [volumes[c] for c in number]
    unit = unit_scale(units, energy_dimension(N)) / unit_scale(units, Length())^N        # J/m³
    parts = map(eachindex(energies)) do kind
        rows = [Tuple{Int,Float64}[] for _ in number]
        for s in shares
            s.kind == kind && push!(rows[row[s.cell]], (s.item, s.share * unit / copies / volume[row[s.cell]]))
        end
        EnergyShares(on_device(SparseRows(map(merged, rows)), backend, Float64), energies[kind], meters[kind])
    end
    across = prod(ntuple(a -> a > N ? cells.width[a] : unit_scale(units, Length()), 3))
    return VolumeEnergyMap(number, volume .* across, Tuple(parts), collect_energy!(backend), rank_sum(ranks, zeros(length(number)), backend))
end

@kernel function collect_energy!(u, rows, @Const(energy), add)
    c = @index(Global)
    @inbounds begin
        total = add ? u[c] : zero(eltype(u))
        for k in rows.first[c]:rows.first[c + 1]-1
            total += rows.weight[k] * energy[rows.col[k]]
        end
        u[c] = total
    end
end

"The energy per volume (J/m³) that each cell has absorbed so far, into `u`."
function absorbed_energy!(u, map::VolumeEnergyMap)
    isempty(map.parts) && fill!(u, 0)                                 # a rank without any of the magnet
    collect_parts!(u, map.collect!, map.parts, false)
    return sum_on_ranks!(map.total, u)
end
collect_parts!(u, collect!, ::Tuple{}, add) = nothing
function collect_parts!(u, collect!, parts::Tuple, add)
    p = first(parts)
    collect!(u, p.rows, p.energy, add; ndrange = length(u))
    return collect_parts!(u, collect!, Base.tail(parts), true)
end

"Follow the power of the items after step n (or before the first step, n = 0)."
sample_heat!(map::VolumeEnergyMap, ws, n, dt) = sample_parts!(map.parts, ws, power_rule(n, dt))
sample_parts!(::Tuple{}, ws, rule) = nothing
function sample_parts!(parts::Tuple, ws, rule)
    sample_power!(first(parts).meter, ws, rule)
    return sample_parts!(Base.tail(parts), ws, rule)
end

# Yee grid: the items are the entries of the poles. Each E component averages the medium over its
# own boxes and carries its own part of the energy, so each covers the volume of the magnet once.
# The octants of the cells of the grid (fdtd/octants.jl) tell where the medium in a box lies.
function VolumeEnergyMap(cells::MagneticCells, medium::Medium, grid::YeeGrid{N}, ctx) where {N}
    r, poles = ctx.raster, ctx.providers[:pole_currents]
    entries = PoleEntries(poles, r, findall(==(medium), r.media))
    octants = OctantMedia(ctx.model.scene, grid, r)
    fill = host64(poles.entry_fill)
    shares = CellShare[]
    for i in eachindex(entries.entry)
        I, V = entries.place[i], entries.volume[i]
        owns(grid, :E, I[4], I[1:3]) || continue
        here = Tuple{Int,Float64}[]
        for (cell, half, volume) in medium_octants(octants, entries.medium[i], I[4], I[1:3])
            lo, hi = octant_box(grid, cell, half)
            append!(here, ((c, share * volume) for (c, share) in cells_in_box(cells, lo, hi)))
        end
        total = sum(last, here; init = 0.0)
        for (c, volume) in merged(here)
            # poles.q is an energy per volume of the site
            push!(shares, CellShare(1, entries.entry[i], c, volume / total * V / fill[entries.entry[i]], volume / total * V / 3))
        end
    end
    return VolumeEnergyMap(shares, cells, N, (poles.q,), (nothing,), ctx; ranks = ranks_of(grid))
end

# Nodal DGTD: the items are the pairs of an element (or a film element) and a cell. After every step the
# power that the poles take from the field in an element, exact with its mass matrix as in the
# EnergyLedger, is shared out in proportion to γ/S |J|² at points of the element, and integrated in
# time as there.

"""
    ElementHeat

The power that the poles take in a list of elements or film elements, shared among the cells they reach
into. A pair stands for an element and one of its cells: the pairs `first[e]:first[e + 1] - 1` belong to item e
of the list, and row i of `points` has the volumes of the points of pair i. Large elements are few and hold thousands of
points, so one kernel goes over the points (`density!`), the next adds them up in each pair (`add!`), and the last
one goes over the elements (`power!`).
"""
struct ElementHeat{S,A,W,B,V,C,M,P,Z,L,G,K}
    state::S                         # of the poles, or of the film
    items::A                         # places of the elements in the lists of the state
    first::A
    points::W                        # SparseRows, pairs × points
    place::A                         # of the element of each point, in the lists of the state
    node::A                          # of each point in the rule of its element
    basis::B                         # nodes of the element × those of the rule
    ζ::V                             # of the nodes of the rule, across a film
    loss::V                          # γ/S of each pole
    critical::C                      # Val(true) for a medium with a critical point
    mass::M
    area::V                          # of the film elements
    density::V                       # Σ γ/S |J|² at each point
    sample::V                        # and its integral over each pair
    integral::P
    sizes::Z
    density!::L
    add!::G
    power!::K
end

"""
    cell_pairs(points, cells) -> (first, cell, rows, volume)

The pairs of the elements of a list and the cells they reach into: the first pair of each element, and the cell, the points and
the volume of each pair. The points in a cell stand for the volume of the element there; a corner of a cell that
no point has met takes the nearest one.
"""
function cell_pairs(points::VolumePoints, cells::MagneticCells)
    first, cell, rows, volume = [1], Int[], Vector{Tuple{Int,Float64}}[], Float64[]
    for k in axes(points.volume, 2)
        at = [cell_at(cells, position_of(points, q, k)) for q in axes(points.volume, 1)]
        order, v = sortperm(at), points.volume[:, k]
        sorted, total = at[order], sum(v)
        for (c, share) in cell_shares(points, k, cells)
            inside = order[searchsorted(sorted, c)]
            isempty(inside) && push!(inside, nearest_point(points, k, cells, c))
            scale = share * total / sum(@view v[inside])
            push!(rows, [(q, scale * v[q]) for q in inside])
            push!(cell, c)
            push!(volume, share * total)
        end
        push!(first, length(cell) + 1)
    end
    return first, cell, SparseRows(rows), volume
end

"The point of element k of the list that lies nearest to the centre of a cell."
function nearest_point(points::VolumePoints, k, cells, number)
    centre = cell_centre(cells, number)
    return argmin(axes(points.volume, 1)) do q
        r = position_of(points, q, k)
        sum(a -> (near_magnet(cells, a, r[a]) - centre[a])^2, eachindex(r))
    end
end

function ElementHeat(state, poles, items, points::VolumePoints, first, rows, mass, area, sizes, density!, power!, ctx)
    T, Tacc, backend = field_type(ctx.precision), accum_type(ctx.precision), ctx.backend
    dev(x) = to_device(backend, T.(x))
    index(x) = to_device(backend, Int32.(x))
    place = [items[e] for e in eachindex(items) for i in first[e]:first[e + 1]-1 for _ in rows.first[i]:rows.first[i + 1]-1]
    each = SparseRows(rows.first, collect(eachindex(place)), rows.weight)
    # The power of a critical point has no sign: then |E|² tells where the light is absorbed.
    critical = any(p -> !iszero(p.S₁), poles)
    loss = critical ? [1.0] : [p.γ / p.S for p in poles]
    return ElementHeat(state, index(items), index(first), on_device(each, backend, T), index(place), index(rows.col),
                       dev(permutedims(points.basis)), dev(points.ζ), dev(loss), Val(critical), mass, dev(area),
                       device_zeros(backend, T, length(place)), device_zeros(backend, T, nrows(rows)),
                       PowerIntegral(nrows(rows), Tacc, backend), sizes, density!, collect_energy!(backend), power!)
end

function VolumeEnergyMap(cells::MagneticCells, medium::Medium, m::AbstractDGMesh{D}, ctx) where {D}
    T, backend, units = field_type(ctx.precision), ctx.backend, ctx.units
    poles, film = ctx.providers[:pole_currents], film_part(ctx.states)
    shares, meters = CellShare[], ElementHeat[]
    function add_kind!(state, poles, items, points, mass, area, sizes, kernels...)
        first, cell, rows, volume = cell_pairs(points, cells)
        push!(meters, ElementHeat(state, poles, items, points, first, rows, mass, area, sizes, kernels..., ctx))
        append!(shares, (CellShare(length(meters), i, cell[i], 1.0, volume[i]) for i in eachindex(cell)))
        return nothing
    end
    elements = Int.(Array(poles.elements))
    items = [d for (d, k) in enumerate(elements) if m.media[m.medium[k]] == medium]
    if !isempty(items)
        add_kind!(poles, medium_poles(poles, items[1]), items, VolumePoints(m, elements[items], cells.width, units),
                  ElementMass(m, elements[items], T, backend), Float64[], (Val(D), Val(nnodes(m))),
                  element_density!(backend), element_power!(backend, element_group(backend)))
    end
    if film !== nothing
        f = m.film
        items = [e for e in 1:length(f) if f.media[f.medium[e]] == medium]
        isempty(items) || add_kind!(film, medium_poles(film.film, items[1]), items, film_points(m, items, cells.width, units),
                                    to_device(backend, T.(f.ref.mass)), f.area[items], (Val(nface_nodes(m.ref)),),
                                    film_density!(backend), film_power!(backend, element_group(backend)))
    end
    return VolumeEnergyMap(shares, cells, D, map(p -> p.integral.work, meters), meters, ctx; copies = ncopies(m), ranks = ranks_of(m))
end

"The coefficients of the poles in element d of a list."
function medium_poles(s, d)
    md = Array(s.medium)[d]
    return Array(s.coeff)[1:Array(s.npoles)[md], md]
end

"Give each pair of item e of the list its share of the `power` of the item: its `sample` over that of all pairs."
@inline function share_power!(integral, sample, first, e, power, rule)
    @inbounds begin
        pairs, total = first[e]:first[e + 1]-1, zero(eltype(sample))
        for i in pairs
            total += sample[i]
        end
        for i in pairs
            add_power!(integral, i, total > 0 ? power * sample[i] / total : zero(total), rule)
        end
    end
    return nothing
end

# Σ γ/S |J|² of the poles at point r, or |E|² in a medium with a critical point.
@kernel function element_density!(density, @Const(q), @Const(J), @Const(place), @Const(node), @Const(elements), @Const(basis), @Const(loss),
                                  ::Val{critical}, vd::Val{D}, ::Val{N}) where {critical,D,N}
    r = @index(Global)
    @inbounds begin
        d, x, total = Int(place[r]), Int(node[r]), zero(eltype(density))
        k = Int(elements[d])
        for p in eachindex(loss), c in 1:D
            f = zero(total)
            for n in 1:N
                f = muladd(basis[n, x], critical ? q[n, c, k] : pole_value(J, n, d, c, p, vd), f)
            end
            total += loss[p] * f^2
        end
        density[r] = total
    end
end

@kernel function element_power!(integral, @Const(sample), @Const(q), @Const(J), @Const(items), @Const(elements), @Const(medium),
                                @Const(npoles), @Const(coeff), mass, @Const(first), rule, vd, vn)
    e = @index(Global)
    @inbounds begin
        d = Int(items[e])
        md = Int(medium[d])
        power = element_pole_power(q, J, Int(elements[d]), d, e, mass, coeff, md, Int(npoles[md]), vd, vn)
        share_power!(integral, sample, first, e, power, rule)
    end
end

# The current in a film is J̄ + ζ J′ with ζ from −½ to ½ across it (terms/sheet_film.jl).
@kernel function film_density!(density, fields, @Const(place), @Const(node), @Const(basis), @Const(ζ), @Const(loss),
                               ::Val{critical}, ::Val{N}) where {critical,N}
    r = @index(Global)
    @inbounds begin
        (; u, J) = fields
        e, x, F, total = Int(place[r]), Int(node[r]), size(u, 3) ÷ 2, zero(eltype(density))
        for p in eachindex(loss), c in 1:3
            f = zero(total)
            for n in 1:N
                f = muladd(basis[n, x], critical ? u[n, c, e] + ζ[x] * u[n, c, e + F] : J[n, c, p, e] + ζ[x] * J[n, c, p, e + F], f)
            end
            total += loss[p] * f^2
        end
        density[r] = total
    end
end

@kernel function film_power!(integral, @Const(sample), fields, film, @Const(items), @Const(mass), @Const(area), @Const(first), rule, vf)
    j = @index(Global)
    @inbounds begin
        (; u, J) = fields
        T, F, e = eltype(u), size(u, 3) ÷ 2, Int(items[j])
        md = Int(film.medium[e])
        np, power = Int(film.npoles[md]), zero(T)
        for part in 0:1, p in 1:np, c in 1:3
            k, d = e + part * F, part == 0 ? 1 / film.slab[1, e] : film.slab[2, e]             # d or d/12
            pole = film.coeff[p, md]
            y = i -> @inbounds J[i, c, p, k]
            if iszero(pole.S₁)
                power += area[j] * d * pole.γ / pole.S * mass_product(y, mass, y, vf)
            else
                E = i -> @inbounds u[i, c, k]
                power += area[j] * d * mass_product(E, mass, i -> y(i) + pole.S₁ * E(i), vf)
            end
        end
        share_power!(integral, sample, first, j, power, rule)
    end
end

sample_power!(h::ElementHeat, ws, rule) = sample_heat!(h, h.state, ws, rule)
function sample_heat!(h::ElementHeat, s, ws, rule)
    h.density!(h.density, sampled_fields(ws), s.J, h.place, h.node, s.elements, h.basis, h.loss, h.critical, h.sizes...; ndrange = length(h.place))
    h.add!(h.sample, h.points, h.density, false; ndrange = length(h.sample))
    h.power!(h.integral, h.sample, sampled_fields(ws), s.J, h.items, s.elements, s.medium, s.npoles, s.coeff, h.mass, h.first, rule, h.sizes...; ndrange = length(h.items))
    return nothing
end
function sample_heat!(h::ElementHeat, s::SheetFilmState, ws, rule)
    h.critical isa Val{true} && set_slopes!(s, ws.q)
    h.density!(h.density, s.fields, h.place, h.node, h.basis, h.ζ, h.loss, h.critical, h.sizes...; ndrange = length(h.place))
    h.add!(h.sample, h.points, h.density, false; ndrange = length(h.sample))
    h.power!(h.integral, h.sample, s.fields, s.film, h.items, h.mass, h.area, h.first, rule, h.sizes...; ndrange = length(h.items))
    return nothing
end
