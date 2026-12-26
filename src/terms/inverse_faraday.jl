@doc raw"""
    InverseFaradayTorque(medium; strength, wavelength)

The inverse Faraday effect: circularly polarized light acts on the magnetization of `medium` like a magnetic field along its
spin,

```math
B_\mathrm{opt} = β\, c_0 ε_0\, \frac{E × ∂_t E}{ω_0} ,
```

with the field E in the magnet and ω₀ of the `wavelength` (m) in vacuum. For ``E = \mathrm{Re}(\tilde E e^{-iω_0 t})`` this is
``β c_0 ε_0\, \mathrm{Im}(\tilde E^* × \tilde E)/2``: it follows the envelope of the pulse without a ripple, changes its sign with the
helicity and vanishes for linear polarization. `strength` is β in T m²/W, the field that a circular wave with an intensity of
1 W/m² in vacuum would make. For β > 0 it points along the angular momentum of the light: along the wavevector for a field
that turns counterclockwise to someone who sees the wave coming.

The field acts on the magnet of the [`FourTemperatureLLB`](@ref), on both sublattices alike, or of the [`DynamicLLG`](@ref) in the same
model, as its mean over each magnetic cell. β has to come from an experiment or a microscopic theory. The thermodynamic
argument of Pershan (1963) relates it to the Faraday effect of a medium without loss, but in metals the measured fields are often
far larger. The energy that the light gives to the magnet in this way is a tiny part of its own, and the light does not feel it.
"""
struct InverseFaradayTorque <: AbstractTerm
    medium::Medium
    strength::Float64                # T m²/W
    wavelength::Float64
end

function InverseFaradayTorque(medium::Medium; strength, wavelength)
    β, λ = finite(Float64(strength), "the strength of an InverseFaradayTorque"), to_si(wavelength, Length())
    isfinite(λ) && λ > 0 || throw(ArgumentError("the wavelength of an InverseFaradayTorque must be positive; got $wavelength"))
    return InverseFaradayTorque(medium, β, λ)
end

acts_on(::InverseFaradayTorque) = (EndStep(),)
runs_in_stages(::InverseFaradayTorque) = false
provides(::InverseFaradayTorque) = (:optomagnetic_field,)
supports_dg(::InverseFaradayTorque) = true

function validate_term(t::InverseFaradayTorque, model, grid)
    any(b -> b isa BlochPeriodic, model.boundaries) &&
        throw(ArgumentError("InverseFaradayTorque needs real fields: use Periodic in place of BlochPeriodic"))
    magnet_of_light(t, model)
    return nothing
end

"The magnet of the model that the light acts on."
function magnet_of_light(t::InverseFaradayTorque, model)
    i = findfirst(x -> x isa Union{FourTemperatureLLB,DynamicLLG}, all_terms(model))
    i === nothing && throw(ArgumentError("an InverseFaradayTorque needs a FourTemperatureLLB or a DynamicLLG in terms to act on"))
    magnet = all_terms(model)[i]
    magnet.medium == t.medium || throw(ArgumentError("the InverseFaradayTorque acts on $(t.medium), but the magnet of the model is $(magnet.medium)"))
    return magnet
end

"How many steps of the light one step of the magnet takes."
light_steps(t::FourTemperatureLLB) = t.every
light_steps(::DynamicLLG) = 1

# With E at two times τ apart, E(t − τ) × E(t) = (E × ∂ₜE)/ω₀ · sin ω₀τ for light of the frequency ω₀, at any phase of the wave.
# So one step Δt of the solver is enough, and the result needs no average over a period.

"""
    LightSpin

What gives the field in the cells of a magnet for one kind of places (sites of a grid, elements or film elements of a mesh): `rows`
(cells × entries) holds the shares of the entries in the mean of `product` = E(t − Δt) × E(t) over each cell.
"""
struct LightSpin{W,P,M}
    rows::W
    product::P                       # 3 × entries
    meter::M                         # what fills `product` after every step
end

struct InverseFaradayState{S<:Tuple,M,KA}
    number::Vector{Int}              # of the cells
    field::M                         # B_opt in them (T), 3 × cells: the mean over the steps of the light in one step of the magnet
    parts::S
    scale::Float64                   # β c₀ ε₀ E₀², T
    ω₀::Float64                      # internal units
    every::Int
    average!::KA
end

provided(s::InverseFaradayState) = (; optomagnetic_field = s.field)
changes_inside(::InverseFaradayState, box) = false

@kernel function average_product!(field, rows, @Const(product), old, scale)
    c = @index(Global)
    @inbounds begin
        x = y = z = zero(eltype(product))
        for k in rows.first[c]:rows.first[c + 1]-1
            n, w = Int(rows.col[k]), rows.weight[k]
            x, y, z = muladd(w, product[1, n], x), muladd(w, product[2, n], y), muladd(w, product[3, n], z)
        end
        field[1, c] = old * field[1, c] + scale * x
        field[2, c] = old * field[2, c] + scale * y
        field[3, c] = old * field[3, c] + scale * z
    end
end

function apply_term!(s::InverseFaradayState, ws, ::EndStep, info)
    T = eltype(s.field)
    scale = T(s.scale / (sin(s.ω₀ * info.dt) * s.every))
    average_parts!(s, s.parts, ws, T(info.n % s.every != 0), scale)          # a new mean starts after each step of the magnet
    return nothing
end
average_parts!(s, ::Tuple{}, ws, old, scale) = nothing
function average_parts!(s, parts::Tuple, ws, old, scale)
    p = first(parts)
    multiply_fields!(p.meter, p.product, ws)
    s.average!(s.field, p.rows, p.product, old, scale; ndrange = length(s.number))
    return average_parts!(s, Base.tail(parts), ws, one(old), scale)
end

refresh_term!(s::InverseFaradayState, ws) = foreach(p -> keep_fields!(p.meter, ws), s.parts)

function instantiate_term(t::InverseFaradayTorque, grid, ctx)
    (; backend, model, units) = ctx
    N, T, magnet = length(model.scene.size), field_type(ctx.precision), magnet_of_light(t, model)
    periodic = periodic_axes(model, Val(N))
    cells = MagneticCells(model.scene, t.medium, magnet.cell, ntuple(a -> a ≤ N && periodic[a], 3))
    shares, meters, sizes = light_places(cells, t.medium, grid, ctx)
    isempty(shares) && throw(ArgumentError("the magnet has no volume on this grid or mesh"))
    volume = Dict{Int,Float64}()
    for s in shares
        volume[s.cell] = get(volume, s.cell, 0.0) + s.volume
    end
    number = sort!(collect(keys(volume)))
    row = Dict(c => i for (i, c) in enumerate(number))
    parts = map(eachindex(meters)) do kind
        rows = [Tuple{Int,Float64}[] for _ in number]
        for s in shares
            s.kind == kind && push!(rows[row[s.cell]], (s.item, s.volume / volume[s.cell]))
        end
        LightSpin(on_device(SparseRows(map(merged, rows)), backend, T), device_zeros(backend, T, 3, sizes[kind]), meters[kind])
    end
    return InverseFaradayState(number, device_zeros(backend, T, 3, length(number)), Tuple(parts),
                               t.strength * c₀ * ε₀ * unit_scale(units, ElectricField())^2, 2π * internal(units, c₀ / t.wavelength, Rate()),
                               light_steps(magnet), average_product!(backend))
end

"The field (T) of an InverseFaradayTorque on cell c along the axes of the scene, zero without one."
@inline optical_field(::Nothing, c) = (0.0, 0.0, 0.0)
@inline optical_field(B::AbstractMatrix, c) = @inbounds (Float64(B[1, c]), Float64(B[2, c]), Float64(B[3, c]))

"The field of the light in the cells `number` of a magnet: their columns in `state`, or nothing without an [`InverseFaradayTorque`](@ref)."
function optical_field_for(number, ctx)
    haskey(ctx.coupling, :optomagnetic_field) || return nothing
    state = ctx.providers[:optomagnetic_field]
    state.number == number || error("the magnet and its InverseFaradayTorque have different cells")
    return state.field
end

# Yee grid. An entry is an octant of a cell of the grid (fdtd/octants.jl): the three sites of E whose boxes hold it give the
# components of E there.
struct OctantLight{I,A,C,KP,KS}
    site::I                          # the sites of E in the magnet
    last::A                          # E there after the previous step
    corner::C                        # positions in `site` of the three sites of each octant, 3 × octants, 0 for a site on a wall
    product!::KP
    keep!::KS
end

function light_places(cells::MagneticCells, medium::Medium, grid::YeeGrid{N}, ctx) where {N}
    octants, ids = OctantMedia(ctx.model.scene, grid, ctx.raster), findall(==(medium), ctx.raster.media)
    index = LinearIndices((array_size(grid)..., 3))
    at, site, corner, shares = Dict{Int,Int}(), Int[], NTuple{3,Int}[], CellShare[]
    halves = Iterators.product(ntuple(a -> a ≤ N ? (0, 1) : (0,), 3)...)
    for I in Iterators.product(ntuple(a -> cells_beside(grid, cells, a), 3)...), half in halves
        volume = sum(id -> octant_fraction(octants, UInt8(id), I, half), ids) * octant_volume(grid, I)
        volume > 0 || continue
        push!(corner, ntuple(3) do c
            J, _ = octant_site(grid, c, I, half)
            is_active_E(c, J, ncells(grid), periodic_axes(grid)) || return 0
            get!(at, index[J..., c]) do
                push!(site, index[J..., c])
                length(site)
            end
        end)
        for (c, share) in cells_in_box(cells, octant_box(grid, I, half)...)
            push!(shares, CellShare(1, length(corner), c, share, share * volume))
        end
    end
    backend, T = ctx.backend, field_type(ctx.precision)
    meter = OctantLight(to_device(backend, Int32.(site)), device_zeros(backend, T, length(site)), to_device(backend, Int32[c[a] for a in 1:3, c in corner]),
                        octant_product!(backend), keep_sites!(backend))
    return shares, (meter,), (length(corner),)
end

@kernel function octant_product!(product, @Const(E), @Const(last), @Const(site), @Const(corner))
    n = @index(Global)
    @inbounds begin
        i, j, k = Int(corner[1, n]), Int(corner[2, n]), Int(corner[3, n])
        now = (value_at(E, site, i), value_at(E, site, j), value_at(E, site, k))
        before = (i > 0 ? last[i] : zero(eltype(last)), j > 0 ? last[j] : zero(eltype(last)), k > 0 ? last[k] : zero(eltype(last)))
        product[1, n], product[2, n], product[3, n] = cross3(before, now)
    end
end
@inline value_at(E, site, i) = @inbounds i > 0 ? E[site[i]] : zero(eltype(E))

@kernel function keep_sites!(last, @Const(E), @Const(site))
    s = @index(Global)
    @inbounds last[s] = E[site[s]]
end

function multiply_fields!(m::OctantLight, product, ws)
    m.product!(product, ws.E, m.last, m.site, m.corner; ndrange = size(product, 2))
    keep_fields!(m, ws)
    return nothing
end
keep_fields!(m::OctantLight, ws) = (m.keep!(m.last, ws.E, m.site; ndrange = length(m.site)); nothing)

# Nodal DGTD: an entry is a point of an element, or of a film element, with the field of its polynomials there.
struct PointLight{D,I,A,B,V,KP,KS}
    elements::I                      # of the mesh, or of the film
    last::A                          # E at their nodes after the previous step, nodes × components × elements (twice as many for a film)
    place::I                         # of the element of each point in that list
    node::I                          # of each point in the rule of its element
    basis::B                         # nodes × points of the rule
    ζ::V                             # of the points across a film
    axis::Int                        # the normal of the film, or 0 for elements
    sizes::D                         # Val(number of components), Val(nodes)
    product!::KP
    keep!::KS
end

function light_places(cells::MagneticCells, medium::Medium, m::AbstractDGMesh{D}, ctx) where {D}
    T, backend, units, film = field_type(ctx.precision), ctx.backend, ctx.units, film_part(ctx.states)
    shares, meters, sizes = CellShare[], PointLight[], Int[]
    index(x) = to_device(backend, Int32.(x))
    function add_kind!(elements, points, axis, C, Np, product!, keep!)
        first, cell, rows, _ = cell_pairs(points, cells)
        place = [e for e in eachindex(elements) for i in first[e]:first[e + 1]-1 for _ in rows.first[i]:rows.first[i + 1]-1]
        push!(meters, PointLight(index(elements), device_zeros(backend, T, Np, C, (axis > 0 ? 2 : 1) * length(elements)), index(place), index(rows.col),
                                 to_device(backend, T.(permutedims(points.basis))), to_device(backend, T.(points.ζ)), axis, (Val(C), Val(Np)), product!, keep!))
        append!(shares, (CellShare(length(meters), r, cell[i], 1.0, rows.weight[r]) for i in eachindex(cell) for r in rows.first[i]:rows.first[i + 1]-1))
        push!(sizes, length(place))
        return nothing
    end
    elements = findall(k -> m.media[m.medium[k]] == medium, 1:nelements(m))
    isempty(elements) || add_kind!(elements, VolumePoints(m, elements, cells.width, units), 0, D, nnodes(m),
                                   element_product!(backend), keep_elements!(backend))
    if film !== nothing
        sheets = m.film::FilmMesh
        items = [e for e in 1:length(sheets) if sheets.media[sheets.medium[e]] == medium]
        isempty(items) || add_kind!(items, film_points(m, items, cells.width, units), sheets.axis, 3, nface_nodes(m.ref),
                                    film_product!(backend), keep_films!(backend))
    end
    return shares, meters, sizes
end

@kernel function element_product!(product, @Const(q), @Const(last), @Const(elements), @Const(place), @Const(node), @Const(basis), ::Val{C}, ::Val{N}) where {C,N}
    r = @index(Global)
    @inbounds begin
        e, x = Int(place[r]), Int(node[r])
        k, T = Int(elements[e]), eltype(q)
        a₁ = a₂ = a₃ = b₁ = b₂ = b₃ = zero(T)
        for n in 1:N
            φ = basis[n, x]
            a₁, a₂ = muladd(φ, last[n, 1, e], a₁), muladd(φ, last[n, 2, e], a₂)
            b₁, b₂ = muladd(φ, q[n, 1, k], b₁), muladd(φ, q[n, 2, k], b₂)
            C == 3 && ((a₃, b₃) = (muladd(φ, last[n, 3, e], a₃), muladd(φ, q[n, 3, k], b₃)))
        end
        product[1, r], product[2, r], product[3, r] = cross3((a₁, a₂, a₃), (b₁, b₂, b₃))
    end
end

@kernel function keep_elements!(last, @Const(q), @Const(elements))
    n, c, e = @index(Global, NTuple)
    @inbounds last[n, c, e] = q[n, c, Int(elements[e])]
end

# The field in a film is Ē + ζ E′ (terms/sheet_film.jl), in the frame (axis, axis + 1, axis + 2). `u` lists the means and then the slopes.
@kernel function film_product!(product, @Const(u), @Const(last), @Const(elements), @Const(place), @Const(node), @Const(basis), @Const(ζ), axis, ::Val{N}) where {N}
    r = @index(Global)
    @inbounds begin
        j, x = Int(place[r]), Int(node[r])
        e, F, L, T = Int(elements[j]), size(u, 3) ÷ 2, length(elements), eltype(u)
        a₁ = a₂ = a₃ = b₁ = b₂ = b₃ = zero(T)
        for n in 1:N
            φ, z = basis[n, x], ζ[x]
            a₁ = muladd(φ, last[n, 1, j] + z * last[n, 1, j + L], a₁)
            a₂ = muladd(φ, last[n, 2, j] + z * last[n, 2, j + L], a₂)
            a₃ = muladd(φ, last[n, 3, j] + z * last[n, 3, j + L], a₃)
            b₁ = muladd(φ, u[n, 1, e] + z * u[n, 1, e + F], b₁)
            b₂ = muladd(φ, u[n, 2, e] + z * u[n, 2, e + F], b₂)
            b₃ = muladd(φ, u[n, 3, e] + z * u[n, 3, e + F], b₃)
        end
        P = cross3((a₁, a₂, a₃), (b₁, b₂, b₃))
        for c in 1:3
            product[mod1(axis + c - 1, 3), r] = P[c]
        end
    end
end

@kernel function keep_films!(last, @Const(u), @Const(elements))
    n, c, j = @index(Global, NTuple)
    @inbounds begin
        L, F = length(elements), size(u, 3) ÷ 2
        last[n, c, j] = u[n, c, j > L ? Int(elements[j - L]) + F : Int(elements[j])]
    end
end

function multiply_fields!(m::PointLight, product, ws)
    vc, vn = m.sizes
    if m.axis == 0
        m.product!(product, sampled_fields(ws), m.last, m.elements, m.place, m.node, m.basis, vc, vn; ndrange = size(product, 2))
    else
        m.product!(product, film_part(ws.states).fields.u, m.last, m.elements, m.place, m.node, m.basis, m.ζ, m.axis, vn; ndrange = size(product, 2))
    end
    keep_fields!(m, ws)
    return nothing
end
function keep_fields!(m::PointLight, ws)
    m.keep!(m.last, m.axis == 0 ? sampled_fields(ws) : film_part(ws.states).fields.u, m.elements; ndrange = size(m.last))
    return nothing
end
