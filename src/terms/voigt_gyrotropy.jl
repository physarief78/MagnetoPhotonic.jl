@doc raw"""
    VoigtGyrotropy(; magnetization = nothing)

The magneto-optic response of a magnetized medium. The magnetization m rotates the current
of every [`Drude`](@ref) and [`Lorentz`](@ref) pole that has an `omega_c` about itself,

```math
∂_t P = J, \qquad ∂_t J = S E - ω_0^2 P - γ J + ω_c\, m × J .
```

Since m × J does no work, the energy and the loss of the poles are the same as without it
([`DispersivePoles`](@ref)), and no choice of `omega_c` allows a medium to supply energy to
the field. In the plane normal to a unit vector m = ẑ, the circular components
``E_± = E_x ± i E_y`` of fields varying as ``e^{-iωt}`` experience
``χ_± = S / (ω_0^2 - ω^2 - iγω ∓ ω ω_c)``. The complete tensor is given by
[`permittivity`](@ref)`(medium, ω, m)`.

`magnetization` is expressed in units of the magnetization to which `omega_c` refers. It is
one of the following:

- `(mˣ, mʸ, mᶻ)`, the same everywhere;
- a function of the position (m, one argument for each axis of the scene) that returns such a tuple;
- a [`MagneticState`](@ref) or [`SpinState`](@ref) from a previous run, held fixed;
- `nothing`: the changing magnetization of the term that provides it, [`FourTemperatureLLB`](@ref) or [`DynamicLLG`](@ref).

On a Yee grid, the components of J are located at different positions. Each octant of a cell therefore
rotates the currents of the three sites whose boxes contain it, which conserves the energy
``\sum f J^2/2S`` of the whole grid to rounding error. In each element of a [`NodalDGTD`](@ref) mesh, m
is the quadratic polynomial nearest to the given one, and it rotates the currents at the points of a
quadrature rule, which also conserves the energy. In 2D, m has to point along z.
"""
struct VoigtGyrotropy{M} <: AbstractTerm
    magnetization::M
    function VoigtGyrotropy(; magnetization = nothing)
        m = checked_magnetization(magnetization)
        return new{typeof(m)}(m)
    end
end

checked_magnetization(m) = m
function checked_magnetization(m::Union{Tuple,AbstractVector})
    length(m) == 3 && all(x -> x isa Real && isfinite(x), m) ||
        throw(ArgumentError("magnetization needs three finite components (mˣ, mʸ, mᶻ); got $m"))
    return Tuple(Float64.(m))
end

const UniformGyrotropy = VoigtGyrotropy{NTuple{3,Float64}}
const LiveGyrotropy = VoigtGyrotropy{Nothing}

acts_on(::VoigtGyrotropy) = (EStep(), EndStep())
needs(::VoigtGyrotropy) = (:pole_currents,)
needs(::LiveGyrotropy) = (:pole_currents, :magnetization)
runs_in_stages(::VoigtGyrotropy) = false

function validate_gyrotropy(t::VoigtGyrotropy, model, media)
    count(x -> x isa VoigtGyrotropy, all_terms(model)) == 1 || throw(ArgumentError("a model takes one VoigtGyrotropy"))
    any(is_gyrotropic, media) || throw(ArgumentError(
        "no medium of the scene has a pole with omega_c for VoigtGyrotropy to act on; give one to Drude or Lorentz"))
    return nothing
end

validate_term(t::VoigtGyrotropy, model, ::YeeGrid) = validate_gyrotropy(t, model, scene_media(model.scene))

function validate_term(t::VoigtGyrotropy, model, m::AbstractDGMesh{D}) where {D}
    D == 3 || !(t isa UniformGyrotropy) || check_out_of_plane(t.magnetization)
    return validate_gyrotropy(t, model, mesh_media(m))
end

check_out_of_plane(m) = iszero(m[1]) && iszero(m[2]) || throw(ArgumentError(
    "a 2D NodalDGTD mesh holds Eˣ and Eʸ only: the magnetization of VoigtGyrotropy must point along z; got $m"))

is_gyrotropic(m::Medium) = any(p -> !iszero(gyration(p)), m.poles)

"The [`VoigtGyrotropy`](@ref) among the terms, or nothing."
function gyrotropy(terms)
    i = findfirst(t -> t isa VoigtGyrotropy, terms)
    return i === nothing ? nothing : terms[i]
end

"The largest |m| that the gyrotropy of a model reaches on a mesh, or nothing without one."
function largest_magnetization(model, m::AbstractDGMesh, units)
    t = gyrotropy(all_terms(model))
    return t === nothing ? nothing : largest_magnetization(t, model, m, units)
end
largest_magnetization(t::UniformGyrotropy, model, m, units) = norm(t.magnetization)
largest_magnetization(::LiveGyrotropy, model, m, units) = live_bound(model)
largest_magnetization(t::VoigtGyrotropy, model, m, units) =
    maximum(r -> norm(checked_magnetization(t.magnetization(r...))), zip((x .* unit_scale(units, Length()) for x in coordinates(m))...))

"The largest |m| that a term providing `:magnetization` can reach."
function magnetization_bound end
live_bound(model) = magnetization_bound(only(t for t in all_terms(model) if :magnetization in provides(t)))

"""
    port_magnetization(model, media, port) -> (mˣ, mʸ, mᶻ)

The magnetization in the `media` that a port cuts. It must be the same everywhere there.
"""
function port_magnetization(model, media, port)
    t = gyrotropy(all_terms(model))
    t === nothing && return (0.0, 0.0, 0.0)
    t isa UniformGyrotropy && return t.magnetization
    any(is_gyrotropic, media) && throw(ArgumentError(
        "the $port cuts a magnet whose magnetization changes in space or time: move the port out of it"))
    return (0.0, 0.0, 0.0)
end

"ω_c of every pole in internal units, poles × media."
function gyration_rates(media, units)
    rate = zeros(max(1, maximum(md -> length(md.poles), media; init = 0)), length(media))
    for (id, md) in enumerate(media), (p, law) in enumerate(md.poles)
        rate[p, id] = gyration(law) * unit_scale(units, Time())
    end
    return rate
end

# ---------------------------------------------------------------------------------------
# Where m comes from: the columns of a 3 × n matrix, and the columns that a part of space reads.

"One column, the same everywhere."
struct UniformColumns
    m::NTuple{3,Float64}
end

"A column for each point asked, filled with the function `f` of its position (m)."
struct PointColumns{F}
    f::F
    m::Vector{NTuple{3,Float64}}
end

"A column for each cell of a magnet that holds some of it."
struct CellColumns{M}
    cells::MagneticCells
    column::Dict{Int,Int}                   # of the cells, by their numbers
    medium::Medium
    m::M                                    # their values, or nothing if a term changes them
end

"The column at the point r (m)."
column_at(::UniformColumns, r) = 1
column_at(p::PointColumns, r) = (push!(p.m, checked_magnetization(p.f(r...))); length(p.m))
column_at(c::CellColumns, r) = c.column[cell_at(c.cells, r)]

"The medium of the magnet that the columns belong to, or nothing if they belong to every magnet."
magnet_medium(source) = nothing
magnet_medium(c::CellColumns) = c.medium

"The size (m) of the cells behind the columns, infinite without cells."
cell_width(source) = (Inf, Inf, Inf)
cell_width(c::CellColumns) = c.cells.width

"The columns that the box [lo, hi] (m) reads, as (column, share) pairs."
columns(source, lo, hi) = ((column_at(source, (lo .+ hi) ./ 2), 1.0),)
columns(c::CellColumns, lo, hi) = [(c.column[number], share) for (number, share) in cells_in_box(c.cells, lo, hi)]

"The values of the columns, 3 × n on the host."
column_values(c::UniformColumns) = reshape(collect(c.m), 3, 1)
column_values(p::PointColumns) = reshape(collect(reinterpret(Float64, p.m)), 3, :)
column_values(c::CellColumns) = c.m

"The columns for a term, and its provider: the state of the term that changes them, or nothing."
magnetization_columns(t::UniformGyrotropy, ctx) = UniformColumns(t.magnetization), nothing
magnetization_columns(t::VoigtGyrotropy, ctx) = PointColumns(t.magnetization, NTuple{3,Float64}[]), nothing
function magnetization_columns(::LiveGyrotropy, ctx)
    provider = ctx.providers[:magnetization]
    return magnet_columns(provider), provider
end

"The gyrotropic media (ids in `media`). A magnet with its own cells is the only one."
function gyrotropic_media(media, source)
    ids, magnet = findall(is_gyrotropic, media), magnet_medium(source)
    magnet === nothing || for id in ids
        media[id] == magnet || throw(ArgumentError(
            "$(media[id]) has poles with omega_c, but the magnetization belongs to $magnet: only one magnet can have cells"))
    end
    return ids
end

"y = W x for each of the rows y[c, :] = Σ weight x[c′, col], with c′ = c moved by `shift` places in cyclic order."
@kernel function sparse_product!(y, @Const(first), @Const(col), @Const(weight), @Const(x), shift)
    c, r = @index(Global, NTuple)
    @inbounds begin
        c′, total = mod1(c + shift, size(x, 1)), zero(eltype(y))
        for k in first[r]:first[r + 1]-1
            total += weight[k] * x[c′, col[k]]
        end
        y[c, r] = total
    end
end

# =======================================================================================
# Yee grid. After each step of the poles the currents turn by the angle that belongs to Δt,
#
#     J ← exp(Δt K) J,        (K J)ᵃ = ω_c Σ ε_{adb} m_d Jᵇ,
#
# with the sum over the octants in the box of the site of Jᵃ: each reads Jᵇ from the site whose
# box holds it (fdtd/octants.jl). An octant gives the product Jᵃ (K J)ᵃ and Jᵇ (K J)ᵇ the same
# volume and opposite signs, so K keeps Σ f V J²/2S, the energy of the currents. For E this split
# step equals the symmetric one, half a turn before and half a turn after the poles: second order in Δt.

"The number of terms of the series of exp(iθ) that keeps |exp(iθ)|² = 1 to `tol`, at least 2."
function series_terms(θ, tol)
    for n in 2:30
        s = sum((im * big(θ))^k / factorial(big(k)) for k in 0:n)
        abs(abs2(s) - 1) ≤ tol && return n
    end
    throw(ArgumentError("the magnetization turns the pole currents by $θ rad in one time step: use a smaller step"))
end

struct VoigtGyrotropyYeeState{I,V,A,R,W,M,P,KF,KN,KW,H,B}
    entry::I                              # the pole entry of each row
    medium::I                             # its medium
    first::I                              # the pairs of row r: first[r]:first[r + 1] - 1
    partner::I                            # the row of the other component
    value::V                              # Σ ε_{adb} m_d × share of the volume, 1 × pairs
    rate::R                               # ω_c Δt, poles × media
    nterms::Int                           # terms of the series
    y::NTuple{2,A}                        # the last two of them, poles × rows
    weights::W                            # SparseRows: value = weights × vec(m), or nothing for a constant m
    m::M                                  # the magnetization, as one row
    provider::P
    place::Vector{NTuple{4,Int}}          # (i, j, k, component) of each row (host)
    first_turn!::KF
    next_turn!::KN
    set_values!::KW
    halo::H                               # EntryHalo of the currents J (1) and of y (2) with partners on other ranks, or nothing
    backend::B
end

function instantiate_term(t::VoigtGyrotropy, grid::YeeGrid, ctx)
    F, T, backend = field_number(ctx), field_type(ctx.precision), ctx.backend
    r = ctx.raster
    source, provider = magnetization_columns(t, ctx)
    entries = PoleEntries(ctx.providers[:pole_currents], r, gyrotropic_media(r.media, source))
    octants = OctantMedia(ctx.model.scene, grid, r)
    first, partner, weights = turning_pairs(entries, octants, source, F)

    rate = gyration_rates(r.media, ctx.units) .* grid.dt
    largest = provider === nothing ? -least(ranks_of(grid), -largest_magnetization(source)) : live_bound(ctx.model)
    nterms = series_terms(maximum(abs, rate) * largest, max(1e-16, eps(T) / 1000))
    device(x) = to_device(backend, x)
    scratch() = device_zeros(backend, F, size(rate, 1), length(entries.entry))
    if provider === nothing
        m = vec(column_values(source))
        value = [sum(weights.weight[k] * F(m[weights.col[k]]) for k in weights.first[p]:weights.first[p + 1]-1) for _ in 1:1, p in eachindex(partner)]
        weights = live = nothing
    else
        value = zeros(F, 1, length(partner))
        weights = SparseRows(device(weights.first), device(weights.col), device(weights.weight))
        live = reshape(ctx.coupling[:magnetization], 1, :)
    end
    s = VoigtGyrotropyYeeState(device(Int32.(entries.entry)), device(Int32.(entries.medium)), device(first), device(partner),
                               device(value), device(T.(rate)), nterms, (scratch(), scratch()), weights, live, provider,
                               entries.place, first_turn!(backend), next_turn!(backend), sparse_product!(backend),
                               turn_halo(ranks_of(grid), grid, entries, size(rate, 1), F, backend), backend)
    set_values!(s)
    return s
end

"The exchange of the currents that turn together with those of another rank."
turn_halo(::Nothing, grid, entries, poles, F, backend) = nothing
function turn_halo(ranks::Ranks, grid, entries::PoleEntries, poles, F, backend)
    at = [(J = whole_index(grid, I[1:3]); (J[1], I[4], J[2])) for I in entries.place]
    owned = Bool[owns(grid, :E, I[4], I[1:3]) for I in entries.place]
    return entry_halo(ranks, [(J..., c, id) for ((J, c, _), id) in zip(at, entries.medium)], owned, Int[owner_of(grid.part, J) for (J, _, _) in at],
                     ComplexF64[φ for (_, _, φ) in at], [entries.entry, collect(eachindex(entries.entry))], poles, F, backend)
end

"""
    turning_pairs(entries, octants, source, F) -> (first, partner, weights)

The pairs of entries that turn into each other: row i has the partners `first[i]:first[i + 1] - 1`.
The turn from a partner is `weights` times m, taken as one long column.
"""
function turning_pairs(entries::PoleEntries, octants::OctantMedia, source, ::Type{F}) where {F}
    grid, index = octants.grid, LinearIndices(octants.raster.pure)
    first, partner = Int32[1], Int32[]
    value_first, col, weight = Int32[1], Int32[], F[]
    found = Tuple{Int,Int,ComplexF64}[]                 # partner, element of m, weight
    for i in eachindex(entries.entry)
        I, id = entries.place[i], entries.medium[i]
        a = I[4]
        empty!(found)
        for (cell, half, volume) in medium_octants(octants, id, a, I[1:3])
            φ = octant_site(grid, a, cell, half)[2]
            here = columns(source, octant_box(grid, cell, half)...)
            for b in 1:3
                b == a && continue
                J, φ_b = octant_site(grid, b, cell, half)
                j = get(entries.at, (index[J..., b], id), 0)
                j == 0 && continue                      # Jᵇ = 0 on a conducting wall
                d = 6 - a - b
                ε = mod1(d - a, 3) == 1 ? 1.0 : -1.0
                for (c, share) in here
                    push!(found, (j, d + 3 * (c - 1), ε * share * volume / entries.volume[i] * φ_b * conj(φ)))
                end
            end
        end
        sort!(found; by = f -> (f[1], f[2]))
        for (n, (j, k, w)) in enumerate(found)
            new_pair = n == 1 || found[n - 1][1] != j
            if !new_pair && found[n - 1][2] == k
                weight[end] += number(F, w)
                continue
            end
            if new_pair
                push!(partner, j)
                push!(value_first, value_first[end])
            end
            push!(col, k)
            push!(weight, number(F, w))
            value_first[end] += 1
        end
        push!(first, length(partner) + 1)
    end
    return first, partner, SparseRows(value_first, col, weight)
end

"A complex number as an element of the fields: its real part for real ones."
number(::Type{T}, z) where {T<:Real} = T(real(z))
number(::Type{T}, z) where {T<:Complex} = T(z)

"The largest |m| that the columns can hold."
largest_magnetization(c::UniformColumns) = norm(c.m)
largest_magnetization(c::PointColumns) = maximum(norm, c.m; init = 0.0)
largest_magnetization(c::CellColumns) = maximum(norm, eachcol(c.m))

set_values!(s::VoigtGyrotropyYeeState{I,V,A,R,Nothing}) where {I,V,A,R} = nothing
function set_values!(s::VoigtGyrotropyYeeState)
    isempty(s.partner) && return nothing
    s.set_values!(s.value, s.weights.first, s.weights.col, s.weights.weight, s.m, 0; ndrange = size(s.value))
    return nothing
end

runs_at(s::VoigtGyrotropyYeeState, ::EStep) = true
runs_at(s::VoigtGyrotropyYeeState, phase) = false
runs_at(s::VoigtGyrotropyYeeState, ::EndStep) = s.provider !== nothing

# The first term of the series, y = Δt K J.
@kernel function first_turn!(y, @Const(J), @Const(entry), @Const(medium), @Const(first), @Const(partner), @Const(value), @Const(rate))
    r = @index(Global)
    @inbounds for p in axes(rate, 1)
        ω = rate[p, medium[r]]
        iszero(ω) && continue
        total = zero(eltype(y))
        for k in first[r]:first[r + 1]-1
            total += value[k] * J[p, entry[partner[k]]]
        end
        y[p, r] = ω * total
    end
end

# Add the term y⁻ to J. The next one is y = (Δt / n) K y⁻; the last one goes straight to J.
@kernel function next_turn!(y, J, @Const(y⁻), @Const(entry), @Const(medium), @Const(first), @Const(partner), @Const(value), @Const(rate), n, last)
    r = @index(Global)
    @inbounds for p in axes(rate, 1)
        ω = rate[p, medium[r]]
        iszero(ω) && continue
        total = zero(eltype(y))
        for k in first[r]:first[r + 1]-1
            total += value[k] * y⁻[p, partner[k]]
        end
        next = ω / n * total
        J[p, entry[r]] += last ? y⁻[p, r] + next : y⁻[p, r]
        last || (y[p, r] = next)
    end
end

apply_term!(s::VoigtGyrotropyYeeState, ws, ::EStep, info) = turn_currents!(s, pole_currents(ws), s.rate)

"Turn the currents J, poles × entries, by the angles `rate`, poles × media."
function turn_currents!(s::VoigtGyrotropyYeeState, J, rate)
    rows, T = length(s.entry), eltype(rate)
    exchange_columns!(s.halo, J, 1, s.backend)
    rows == 0 && s.halo === nothing && return nothing
    s.first_turn!(s.y[1], J, s.entry, s.medium, s.first, s.partner, s.value, rate; ndrange = rows)
    for n in 2:s.nterms
        old, new = isodd(n) ? (s.y[2], s.y[1]) : (s.y[1], s.y[2])
        exchange_columns!(s.halo, old, 2, s.backend)
        s.next_turn!(new, J, old, s.entry, s.medium, s.first, s.partner, s.value, rate, T(n), n == s.nterms; ndrange = rows)
    end
    return nothing
end

function apply_term!(s::VoigtGyrotropyYeeState, ws, ::EndStep, info)
    just_updated(s.provider, info) && set_values!(s)
    return nothing
end

"The pole currents of a workspace, poles × entries."
pole_currents(ws) = getfield(ws.coupling, :pole_currents)

# The turn moves energy between the components at neighbouring sites. A balance box keeps count of
# it where all of them have the same weight.
function changes_inside(s::VoigtGyrotropyYeeState, box::BalanceBox)
    box = all_sites(box)
    weight(r) = (I = s.place[r]; box_weight(box, :E, I[4], I[1:3]))
    first, partner = Array(s.first), Array(s.partner)
    return any(r -> any(k -> weight(r) != weight(partner[k]), first[r]:first[r + 1]-1), eachindex(s.place))
end
box_hint(::VoigtGyrotropyYeeState, grid, units) =
    ": a face of the box cuts the magnetized medium. Move the face out of it, or let the box cover the scene along the medium"

# =======================================================================================
# Nodal DGTD. The poles of an element turn their currents themselves, so the term changes no field; it sets
# the m of each element. The rates of J at the nodes gain the Galerkin projection of ω_c m × J,
#
#     G = M⁻¹ Σ_q w_q φ(x_q) ω_c m(x_q) × J(x_q),
#
# over the points x_q of a quadrature rule. J · (m × J) vanishes at each of them, so G does no work, Σ_c J_cᵀ M G_c = 0,
# however m varies in the element. For a constant m, G = ω_c m × J at every node.

"""
    ElementGyration

How a magnetization that varies in space turns the currents of a list of elements:

- `rate`: ω_c of each pole, poles × media;
- `m`: the magnetization at the points x_q of the rule, points × 3 × elements;
- `to_points`, `to_nodes`: φ(x_q) and M⁻¹ φ(x_q) w_q, nodes × points, the latter for the straight elements and then for
  each curved one;
- `shape`: which of them belongs to each element.
"""
struct ElementGyration{R,A,B,I}
    rate::R
    m::B
    to_points::A
    to_nodes::B
    shape::I
end
Adapt.@adapt_structure ElementGyration

"The arrays `to_points`, `to_nodes` and `shape` for a list of elements."
function turning_rule(m::AbstractDGMesh{D}, elements) where {D}
    ref, Np = m.ref, nnodes(m)
    λ, w = product_rule(Val(D), ref.N)
    φ = permutedims(basis_at(ref, λ))
    curved = findall(k -> m.curved_id[k] > 0 && is_gyrotropic(m.media[m.medium[k]]), elements)
    to_nodes, shape = zeros(m.npad, length(w), 1 + length(curved)), ones(Int, length(elements))
    to_nodes[1:Np, :, 1] = back_to_nodes(φ, w)
    for (c, d) in enumerate(curved)
        k, whole = elements[d], sum(volume_rule(ref)[2])                                       # of the reference element
        to_nodes[1:Np, :, 1 + c] = mass_matrix(m, k) \ (φ * Diagonal(whole .* w .* vec(jacobians(m, [k], φ'))))
        shape[d] = 1 + c
    end
    return padded(φ, m.npad), to_nodes, shape
end

"The same for the elements of a film in the mesh."
function turning_rule(m::AbstractDGMesh{D}, film::FilmMesh) where {D}
    λ, w = product_rule(Val(D - 1), m.ref.N)
    φ = permutedims(face_basis_at(m.ref, λ))
    return φ, back_to_nodes(φ, w)[:, :, :], ones(Int, length(film))
end
back_to_nodes(φ, w) = (φ * Diagonal(w) * φ') \ (φ * Diagonal(w))

"""
    gyration_of(media, ctx, rule; axis = 1) -> table, `ElementGyration` or nothing

How the poles of the `media` turn in the frame (axis, axis + 1, axis + 2), on the device: ω_c m
for a uniform m, as a table of tuples, poles × media. For any other an [`ElementGyration`](@ref) with the
`rule()` of a list of elements, whose m the term [`VoigtGyrotropy`](@ref) sets. `nothing` without that term.
"""
function gyration_of(media, ctx, rule::F; axis = 1) where {F}
    T, t = field_type(ctx.precision), gyrotropy(ctx.terms)
    t === nothing && return nothing
    rate = gyration_rates(media, ctx.units)
    if t isa UniformGyrotropy
        m = ntuple(c -> t.magnetization[mod1(axis + c - 1, 3)], 3)
        return to_device(ctx.backend, [map(x -> T(ω * x), m) for ω in rate])
    end
    to_points, to_nodes, shape = rule()
    dev(x) = to_device(ctx.backend, T.(x))
    return ElementGyration(dev(rate), device_zeros(ctx.backend, T, size(to_points, 2), 3, length(shape)),
                           dev(to_points), dev(to_nodes), to_device(ctx.backend, Int32.(shape)))
end

"ω_c m at point q of the rule in element d of the list, for a pole with the rate ω."
@inline gyration_at(g::ElementGyration, ω, q, d) = @inbounds (ω * g.m[q, 1, d], ω * g.m[q, 2, d], ω * g.m[q, 3, d])

"""
    turning(gyration, p, md, k, J, Val(N)) -> G
    turning_at_node(gyration, p, md, k, J) -> G

How the magnetization turns the current of pole p of the medium md in element k of the list: `turned(∂J, G, i, c)` adds the
component c at node i to ∂ₜJ. The first is for a kernel that takes all the nodes i = 1…N, with the currents J(i), and the
second for one that takes a node at a time, with its current J. Without a magnetization `gyration` and G are `nothing`. A
sheet film lists the mean currents of its elements and then their slopes, which turn alike.
"""
@inline turning(::Nothing, p, md, k, J::F, ::Val{N}) where {F<:Function,N} = nothing
@inline function turning(table::AbstractMatrix, p, md, k, J::F, ::Val{N}) where {F<:Function,N}
    ω = @inbounds table[p, md]
    G = WorkMatrix{N,3,eltype(ω)}(undef)
    @inbounds @simd ivdep for i in 1:N
        G[i, 1], G[i, 2], G[i, 3] = cross3(ω, J(i))
    end
    return G
end
@inline function turning(g::ElementGyration, p, md, k, J::F, ::Val{N}) where {F<:Function,N}
    @inbounds begin
        ω, d = g.rate[p, md], in_list(k, length(g.shape))
        G, shape = zero(WorkMatrix{N,3,typeof(ω)}), Int(g.shape[d])
        iszero(ω) && return G
        for q in axes(g.to_points, 2)
            J₁ = J₂ = J₃ = zero(ω)
            @simd for i in 1:N
                φ, j = g.to_points[i, q], J(i)
                J₁, J₂, J₃ = muladd(φ, j[1], J₁), muladd(φ, j[2], J₂), muladd(φ, j[3], J₃)
            end
            R₁, R₂, R₃ = cross3(gyration_at(g, ω, q, d), (J₁, J₂, J₃))
            @simd ivdep for i in 1:N
                w = g.to_nodes[i, q, shape]
                G[i, 1] = muladd(w, R₁, G[i, 1])
                G[i, 2] = muladd(w, R₂, G[i, 2])
                G[i, 3] = muladd(w, R₃, G[i, 3])
            end
        end
        return G
    end
end

"The element that item k of a list belongs to, which may go through the n elements twice."
@inline in_list(k, n) = ifelse(k > n, k - n, k)

@inline turned(∂J, ::Nothing, i, c) = ∂J
@inline turned(∂J, G::WorkMatrix, i, c) = ∂J + @inbounds G[i, c]

@inline turning_at_node(::Nothing, p, md, k, J) = nothing
@inline turning_at_node(table::AbstractMatrix, p, md, k, J) = cross3(@inbounds(table[p, md]), J)
@inline turning_at_node(G::WorkMatrix, p, md, k, J) = G
@inline turned(∂J, G::Tuple, i, c) = ∂J + @inbounds G[c]

"What a kernel that takes all nodes of an element, but one at a time, passes on to `turning_at_node`."
@inline for_nodes(gyration, args...) = gyration
@inline for_nodes(g::ElementGyration, args...) = turning(g, args...)

"""
    TurnedCurrents

An [`ElementGyration`](@ref) on a GPU, where small kernels work out its G for all nodes before the poles change J
([`turned_currents!`](@ref)): `value` holds it, nodes × 3 × poles × elements, and `at_points` the ω_c m × J at the points of the
rule. The kernels of the poles read a column of it, a `TurnedColumn`.
"""
struct TurnedCurrents{G,A,KP,KN,S}
    gyration::G
    at_points::A
    value::A
    at_points!::KP
    to_nodes!::KN
    sizes::S                     # Val(D) of the layout of J, its components and nodes
end
struct TurnedColumn{A}
    value::A
    p::Int
    k::Int
end
@inline turning_at_node(value::AbstractArray{<:Any,4}, p, md, k, J) = TurnedColumn(value, p, k)
@inline turned(∂J, G::TurnedColumn, i, c) = ∂J + @inbounds G.value[i, c, G.p, G.k]

"""
    gyration_for(layout, gyration, D, components, lists = 1)

A gyration in the form that the kernels of a `layout` take. The currents of the elements stand in `lists` lists, one after the
other, and [`pole_value`](@ref) reads their `components` as in D dimensions.
"""
gyration_for(layout, gyration, D, components, lists = 1) = gyration
function gyration_for(::NodeKernels, g::ElementGyration, D, components, lists = 1)
    backend, npoles, count, N = get_backend(g.m), size(g.rate, 1), lists * length(g.shape), size(g.to_points, 1)
    zeros(n) = device_zeros(backend, eltype(g.m), n, 3, npoles, count)
    to_points = PermutedDimsArray(permutedims(g.to_points), (2, 1))                  # neighbouring points in neighbouring lanes
    g = ElementGyration(g.rate, g.m, to_points, g.to_nodes, g.shape)
    return TurnedCurrents(g, zeros(size(to_points, 2)), zeros(N), turn_at_points!(backend), take_to_nodes!(backend),
                          (Val(D), Val(components), Val(N)))
end

"What the kernels of the poles read of a gyration."
kernel_gyration(gyration) = gyration
kernel_gyration(t::TurnedCurrents) = t.value

"The same, for the currents J as they are now."
turned_currents!(gyration, J, medium) = gyration
function turned_currents!(t::TurnedCurrents, J, medium)
    each(x) = (size(x, 1), size(x, 3), size(x, 4))
    t.at_points!(t.at_points, J, t.gyration, medium, t.sizes...; ndrange = each(t.at_points))
    t.to_nodes!(t.value, t.at_points, t.gyration, medium; ndrange = each(t.value))
    return t.value
end

@kernel function turn_at_points!(R, @Const(J), g, @Const(medium), vd, ::Val{C}, ::Val{N}) where {C,N}
    q, p, k = @index(Global, NTuple)
    @inbounds begin
        d = in_list(k, length(g.shape))
        ω = g.rate[p, Int(medium[d])]
        if !iszero(ω)
            J₁ = J₂ = J₃ = zero(ω)
            for i in 1:N                                     # reading J through a function, as `turning` does, is much slower on a GPU
                φ = g.to_points[i, q]
                J₁ = muladd(φ, pole_value(J, i, k, 1, p, vd), J₁)
                J₂ = muladd(φ, pole_value(J, i, k, 2, p, vd), J₂)
                C == 3 && (J₃ = muladd(φ, pole_value(J, i, k, 3, p, vd), J₃))
            end
            R[q, 1, p, k], R[q, 2, p, k], R[q, 3, p, k] = cross3(gyration_at(g, ω, q, d), (J₁, J₂, J₃))
        end
    end
end
@kernel function take_to_nodes!(G, @Const(R), g, @Const(medium))
    i, p, k = @index(Global, NTuple)
    @inbounds begin
        d = in_list(k, length(g.shape))
        if !iszero(g.rate[p, Int(medium[d])])
            G₁ = G₂ = G₃ = zero(eltype(G))
            shape = Int(g.shape[d])
            for q in axes(R, 1)
                w = g.to_nodes[i, q, shape]
                G₁, G₂, G₃ = muladd(w, R[q, 1, p, k], G₁), muladd(w, R[q, 2, p, k], G₂), muladd(w, R[q, 3, p, k], G₃)
            end
            G[i, 1, p, k], G[i, 2, p, k], G[i, 3, p, k] = G₁, G₂, G₃
        end
    end
end

"""
    GyrationMatrices

An [`ElementGyration`](@ref) for the Taylor series of [`ADER_LTS`](@ref), which turn the currents of an element again and again. The points
of the rule are summed once after each change of m,

    K[i, j, a, s] = Σ_q M⁻¹ φᵢ(x_q) w_q m_a(x_q) φⱼ(x_q),

and the currents Jⱼ of a pole then turn at the rate ω_c Σⱼ K[i, j, :, s] × Jⱼ. The kernels read `matrices`, a [`TurningMatrices`](@ref).
"""
struct GyrationMatrices{G<:ElementGyration,M,I,KF}
    gyration::G
    matrices::M
    elements::I                  # the magnetic ones of the list, in the order of s
    fill!::KF
end
"`rate`: ω_c of each pole, poles × media; `K` as in [`GyrationMatrices`](@ref); `slot`: the s of each element of the list, or 0."
struct TurningMatrices{R,A,I}
    rate::R
    K::A
    slot::I
end
Adapt.@adapt_structure TurningMatrices

"A gyration in the form that the series of the elements of a list take, where `magnetic` tells which of them turn the currents."
gyration_in_series(gyration, magnetic) = gyration
function gyration_in_series(g::ElementGyration, magnetic)
    backend, N, elements, slot = get_backend(g.m), size(g.to_points, 1), findall(magnetic), zeros(Int32, length(magnetic))
    slot[elements] = eachindex(elements)
    K = device_zeros(backend, eltype(g.m), N, N, 3, length(elements))
    return GyrationMatrices(g, TurningMatrices(g.rate, K, to_device(backend, slot)), to_device(backend, Int32.(elements)), gyration_matrices!(backend))
end
kernel_gyration(t::GyrationMatrices) = t.matrices

@kernel function gyration_matrices!(K, g, @Const(elements))
    i, j, a, s = @index(Global, NTuple)
    @inbounds begin
        d, total = Int(elements[s]), zero(eltype(K))
        shape = Int(g.shape[d])
        for q in axes(g.m, 1)
            total = muladd(g.to_nodes[i, q, shape] * g.m[q, a, d], g.to_points[j, q], total)
        end
        K[i, j, a, s] = total
    end
end

"What follows from the magnetization at the points after it has changed."
refresh_gyration!(gyration) = nothing
function refresh_gyration!(t::GyrationMatrices)
    K = t.matrices.K
    isempty(K) || t.fill!(K, t.gyration, t.elements; ndrange = size(K))
    return nothing
end

"The magnetization at the points of the elements that a gyration belongs to."
point_magnetization(g::ElementGyration) = g.m
point_magnetization(t::Union{TurnedCurrents,GyrationMatrices}) = t.gyration.m

"""
    column_shares(points, source) -> SparseRows

The magnetization in a list of elements from its columns: the quadratic polynomial nearest to it in each element, one row for
each Bernstein coefficient, those of one element after the other.
"""
function column_shares(p::VolumePoints{D,K}, source) where {D,K}
    exact, rows = inv(quadratic_gram(K)), Vector{Tuple{Int,Float64}}[]
    for k in axes(p.volume, 2)
        parts = element_columns(p, k, source)
        moments = stack(x for (_, x) in parts)                                      # polynomials × columns
        weights = (source isa CellColumns && !p.curved[k] ? exact : inv(point_gram(p, k))) * moments
        append!(rows, [[(column, weights[l, n]) for (n, (column, _)) in enumerate(parts)] for l in axes(weights, 1)])
    end
    return SparseRows(rows)
end

"The moments of the part of element k of the list that reads each column."
element_columns(p::VolumePoints, k, source) = point_moments(p, k, r -> column_at(source, r))
element_columns(p::VolumePoints, k, c::CellColumns) = [(c.column[number], moments) for (number, moments) in cell_moments(p, k, c.cells)]

"""
    ElementMagnetization

The part of a [`VoigtGyrotropy`](@ref) that sets the magnetization of one list of elements. In an element it is a quadratic
polynomial: its Bernstein coefficients `c` (3 × (polynomials × elements)) are `shares` of the columns, whose components
are moved by `shift` to the frame of a film, and `quadratic` (polynomials × points) gives the values at the points of the rule
of the `gyration`.
"""
struct ElementMagnetization{C,W,A,G}
    c::C
    shares::W
    shift::Int
    quadratic::A
    gyration::G
end

@kernel function polynomials_at_points!(m, @Const(c), @Const(quadratic))
    q, a, d = @index(Global, NTuple)
    @inbounds begin
        L, total = size(quadratic, 1), zero(eltype(m))
        for l in 1:L
            total = muladd(quadratic[l, q], c[a, l + L * (d - 1)], total)
        end
        m[q, a, d] = total
    end
end

struct VoigtGyrotropyDGState{E<:Tuple,M,P,K}
    parts::E                          # an ElementMagnetization for the elements and one for the film
    m::M                              # the columns, 3 × n
    provider::P
    kernels::K
end

function instantiate_term(t::VoigtGyrotropy, m::AbstractDGMesh{D}, ctx) where {D}
    T, backend, units = field_type(ctx.precision), ctx.backend, ctx.units
    t isa UniformGyrotropy && return VoigtGyrotropyDGState((), nothing, nothing, nothing)
    source, provider = magnetization_columns(t, ctx)
    gyrotropic_media(mesh_media(m), source)
    poles, film = ctx.providers[:pole_currents], film_part(ctx.states)
    width = cell_width(source)
    parts = ElementMagnetization[]
    function add_part!(gyration, medium, media, points, corners, shift)
        magnetic = findall(i -> is_gyrotropic(media[medium[i]]), eachindex(medium))
        isempty(magnetic) && return nothing
        shares, λ = column_shares(points(magnetic), source), first(product_rule(Val(corners - 1), m.ref.N))
        quadratic = reduce(hcat, collect.(quadratic_values.(barycentric(λ, Val(corners)))))
        L = size(quadratic, 1)
        rows = fill(Tuple{Int,Float64}[], L * length(medium))
        for (n, i) in enumerate(magnetic), l in 1:L
            r = l + L * (n - 1)
            rows[l + L * (i - 1)] = [(shares.col[k], shares.weight[k]) for k in shares.first[r]:shares.first[r + 1]-1]
        end
        push!(parts, ElementMagnetization(device_zeros(backend, T, 3, length(rows)), on_device(SparseRows(rows), backend, T), shift,
                                          to_device(backend, T.(quadratic)), gyration))
        return nothing
    end
    elements = Int.(Array(poles.elements))
    add_part!(poles.gyration, m.medium[elements], m.media, i -> VolumePoints(m, elements[i], width, units), D + 1, 0)
    film === nothing || add_part!(film.gyration, m.film.medium, m.film.media, i -> film_points(m, i, width, units), D, m.film.axis - 1)
    columns = provider === nothing ? to_device(backend, T.(column_values(source))) : ctx.coupling[:magnetization]
    D == 3 || provider !== nothing || foreach(check_out_of_plane, eachcol(column_values(source)))
    s = VoigtGyrotropyDGState(Tuple(parts), columns, provider, (sparse_product!(backend), polynomials_at_points!(backend)))
    set_values!(s)
    return s
end

changes_inside(::VoigtGyrotropyDGState, box) = false
runs_at(::VoigtGyrotropyDGState, phase) = false
runs_at(s::VoigtGyrotropyDGState, ::EndStep) = s.provider !== nothing

function set_values!(s::VoigtGyrotropyDGState)
    coefficients!, at_points! = s.kernels
    foreach(s.parts) do p
        coefficients!(p.c, p.shares.first, p.shares.col, p.shares.weight, s.m, p.shift; ndrange = size(p.c))
        m = point_magnetization(p.gyration)
        at_points!(m, p.c, p.quadratic; ndrange = size(m))
        refresh_gyration!(p.gyration)
    end
    return nothing
end

function apply_term!(s::VoigtGyrotropyDGState, ws, ::EndStep, info)
    just_updated(s.provider, info) && set_values!(s)
    return nothing
end
