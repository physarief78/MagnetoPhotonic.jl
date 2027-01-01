@doc raw"""
    InverseFaradayTorque(medium; strength, wavelength)

The inverse Faraday effect: circularly polarized light acts on the magnetization of `medium` like a magnetic field along its
spin,

```math
B_\mathrm{opt} = β\, c_0 ε_0\, \frac{E × ∂_t E}{ω_0} ,
```

with the field E in the magnet and ω₀ of the `wavelength` (m) in vacuum. For ``E = \mathrm{Re}(\tilde E e^{-iω_0 t})`` this is
``β c_0 ε_0\, \mathrm{Im}(\tilde E^* × \tilde E)/2``. The field follows the envelope of the pulse without a ripple, changes its sign
with the helicity and vanishes for linear polarization. `strength` is β in T m²/W, the field that a circularly polarized wave with an
intensity of 1 W/m² in vacuum would produce. For β > 0 it points along the angular momentum of the light, which is along the
wavevector if the field rotates counterclockwise for an observer facing the incoming wave.

The field acts on the magnet of the [`FourTemperatureLLB`](@ref), equally on both sublattices, or on that of the [`DynamicLLG`](@ref)
in the same model, as its mean over each magnetic cell. β has to be obtained from an experiment or a microscopic theory. The
thermodynamic argument of Pershan (1963) relates it to the Faraday effect of a lossless medium, but the fields measured in metals are
often far larger. The energy that the light transfers to the magnet in this way is a minute fraction of its own, and the effect on the
light is neglected.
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

struct InverseFaradayState{S<:Tuple,M,KA,T}
    number::Vector{Int}              # of the cells
    field::M                         # B_opt in them (T), 3 × cells: the mean over the steps of the light in one step of the magnet
    own::M                           # what this rank has added to it so far; without ranks the same array
    parts::S
    scale::Float64                   # β c₀ ε₀ E₀², T
    ω₀::Float64                      # internal units
    every::Int
    average!::KA
    total::T                         # RankSum, or nothing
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
    # A new mean starts after each step of the magnet, also on a rank without a part of it, which may hold the sum of a restart file.
    isempty(s.parts) && info.n % s.every == 0 && fill!(s.own, zero(T))
    average_parts!(s, s.parts, ws, T(info.n % s.every != 0), scale)
    s.total === nothing || (info.n + 1) % s.every != 0 || sum_on_ranks!(s.total, copyto!(s.field, s.own))
    return nothing
end
average_parts!(s, ::Tuple{}, ws, old, scale) = nothing
function average_parts!(s, parts::Tuple, ws, old, scale)
    p = first(parts)
    average_part!(s, p.meter, p, ws, old, scale)
    return average_parts!(s, Base.tail(parts), ws, one(old), scale)
end

function average_part!(s, meter, p, ws, old, scale)
    multiply_fields!(meter, p.product, ws)
    s.average!(s.own, p.rows, p.product, old, scale; ndrange = length(s.number))
    return nothing
end

refresh_term!(s::InverseFaradayState, ws) = foreach(p -> keep_fields!(p.meter, ws), s.parts)

function instantiate_term(t::InverseFaradayTorque, grid, ctx)
    (; backend, model, units) = ctx
    N, T, magnet = length(model.scene.size), field_type(ctx.precision), magnet_of_light(t, model)
    periodic = periodic_axes(model, Val(N))
    cells = MagneticCells(model.scene, t.medium, magnet.cell, ntuple(a -> a ≤ N && periodic[a], 3))
    shares, meters, sizes = light_places(cells, t.medium, grid, ctx)
    ranks = ranks_of(grid)
    volume = cell_volumes(shares, ranks)
    number = sort!(collect(keys(volume)))
    row = Dict(c => i for (i, c) in enumerate(number))
    wg = gpu_linear_group(backend)
    parts = map(eachindex(meters)) do kind
        rows = [Tuple{Int,Float64}[] for _ in number]
        for s in shares
            s.kind == kind && push!(rows[row[s.cell]], (s.item, s.volume / volume[s.cell]))
        end
        m = meters[kind]
        if m isa OctantLight
            uni = detect_uniform_ife_box(grid, cells, number, volume, m)
            m = OctantLight(m.site, m.last, m.corner, uni,
                            KernelOps(device_view(backend, (; site = m.site, last = m.last, corner = m.corner))),
                            m.product!, m.fused!, m.uniform_avg!, m.keep!)
            # Fused OctantLight evaluates octant cross-products on the fly without staging p.product.
            LightSpin(on_device(SparseRows(map(merged, rows)), backend, T), device_zeros(backend, T, 3, 0), m)
        else
            LightSpin(on_device(SparseRows(map(merged, rows)), backend, T), device_zeros(backend, T, 3, sizes[kind]), m)
        end
    end
    field = device_zeros(backend, T, 3, length(number))
    return InverseFaradayState(number, field, ranks === nothing ? field : zero(field), Tuple(parts),
                               t.strength * c₀ * ε₀ * unit_scale(units, ElectricField())^2, 2π * internal(units, c₀ / t.wavelength, Rate()),
                               light_steps(magnet), make_kernel(average_product!, backend, wg), rank_sum(ranks, field, backend))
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

# Uniform rectilinear 3D Yee fast path for InverseFaradayTorque: uses the exact algebraic
# factored 8-octant identity per Yee cell without reading SparseRows or corner tables.
struct UniformIFEBox
    origin::NTuple{3,Int}
    ratio::NTuple{3,Int}
    count::NTuple{3,Int}
    ngrid::NTuple{3,Int}
    periodic::NTuple{3,Bool}
    lo_e::NTuple{3,NTuple{3,Int}}
    dims_e::NTuple{3,NTuple{3,Int}}
    off_e::NTuple{3,Int}
    inv_octants::Float64                   # 1 / (8 * rx * ry * rz)
end

# Yee grid. An entry is an octant of a cell of the grid (fdtd/octants.jl): the three sites of E whose boxes hold it give the
# components of E there.
struct OctantLight{I,A,C,U,DO,KP,KF,KU,KS}
    site::I                          # the sites of E in the magnet (sorted by linear index)
    last::A                          # E there after the previous step
    corner::C                        # positions in `site` of the three sites of each octant, 3 × octants, 0 for a site on a wall
    uniform::U                       # UniformIFEBox fast path, or nothing
    dev_ops::DO                      # KernelOps: pre-adapted device views
    product!::KP
    fused!::KF
    uniform_avg!::KU
    keep!::KS
end

function light_places(cells::MagneticCells, medium::Medium, grid::YeeGrid{N}, ctx) where {N}
    octants, ids = OctantMedia(ctx.model.scene, grid, ctx.raster), findall(==(medium), ctx.raster.media)
    index = LinearIndices((array_size(grid)..., 3))
    at, site, corner, shares = Dict{Int,Int}(), Int[], NTuple{3,Int}[], CellShare[]
    halves = Iterators.product(ntuple(a -> a ≤ N ? (0, 1) : (0,), 3)...)
    own, ends, joined = owned_cells(grid), ncells(whole(grid)), periodic_axes(whole(grid))
    for I in Iterators.product(ntuple(a -> intersect(cells_beside(grid, cells, a), own[a]), 3)...), half in halves
        volume = sum(id -> octant_fraction(octants, UInt8(id), I, half), ids) * octant_volume(grid, I)
        volume > 0 || continue
        push!(corner, ntuple(3) do c
            J, _ = octant_site(grid, c, I, half)
            is_active_E(c, first(whole_index(grid, J)), ends, joined) || return 0
            get!(at, index[J..., c]) do
                push!(site, index[J..., c])
                length(site)
            end
        end)
        for (c, share) in cells_in_box(cells, octant_box(grid, I, half)...)
            push!(shares, CellShare(1, length(corner), c, share, share * volume))
        end
    end
    # Sort E sites by linear index for coalesced reads and direct 3D uniform-box indexing.
    perm = sortperm(site)
    invp = invperm(perm)
    site_sorted = site[perm]
    corner_mat = Matrix{Int32}(undef, 3, length(corner))
    for (n, c) in enumerate(corner), a in 1:3
        corner_mat[a, n] = c[a] > 0 ? Int32(invp[c[a]]) : Int32(0)
    end
    backend, T = ctx.backend, field_type(ctx.precision)
    wg = gpu_linear_group(backend)
    site_d = to_device(backend, Int32.(site_sorted))
    last_d = device_zeros(backend, T, length(site_sorted))
    corner_d = to_device(backend, corner_mat)
    meter = OctantLight(site_d, last_d, corner_d, nothing, KernelOps(nothing),
                        make_kernel(octant_product!, backend, wg),
                        make_kernel(average_octants_fused!, backend, wg),
                        make_kernel(uniform_ife_average!, backend, wg),
                        make_kernel(keep_sites!, backend, wg))
    return shares, (meter,), (length(corner),)
end

function detect_uniform_ife_box(grid, cells::MagneticCells, number::Vector{Int}, volume::Dict{Int,Float64}, m::OctantLight)
    grid isa YeeGrid{3} && grid.part === nothing || return nothing
    nc = prod(cells.count)
    length(number) == nc || return nothing
    for i in 1:nc
        number[i] == i || return nothing
    end
    ng = ncells(grid)
    per = periodic_axes(grid)
    dx_si = ntuple(3) do a
        x = grid.axes[a].nodes_si
        d = x[2] - x[1]
        for i in 1:ng[a]
            abs((x[i + 1] - x[i]) - d) ≤ 1e-9 * d || return NaN
        end
        return d
    end
    all(isfinite, dx_si) || return nothing
    ratio = ntuple(a -> round(Int, cells.width[a] / dx_si[a]), 3)
    all(a -> ratio[a] ≥ 1 && abs(cells.width[a] - ratio[a] * dx_si[a]) ≤ 1e-9 * dx_si[a], 1:3) || return nothing
    origin = ntuple(a -> round(Int, (cells.lo[a] - grid.axes[a].nodes_si[1]) / dx_si[a]) + 1, 3)
    span = ntuple(a -> ratio[a] * cells.count[a], 3)
    all(a -> 1 ≤ origin[a] && origin[a] + span[a] - 1 ≤ ng[a] &&
             abs(cells.lo[a] - grid.axes[a].nodes_si[origin[a]]) ≤ 1e-9 * dx_si[a], 1:3) || return nothing
    exp_vol = prod(a -> ratio[a] * grid.axes[a].widths[origin[a]], 1:3)
    all(c -> abs(volume[c] - exp_vol) ≤ 1e-9 * exp_vol, number) || return nothing
    # No octant corner may lie on an inactive PEC wall.
    all(>(0), Array(m.corner)) || return nothing
    # Build contiguous E-site boxes for components c = 1, 2, 3 and verify 1-to-1 match against m.site.
    lo_e = ntuple(3) do c
        ntuple(3) do b
            (b != c && per[b] && span[b] == ng[b]) ? 1 : origin[b]
        end
    end
    hi_e = ntuple(3) do c
        ntuple(3) do b
            if b == c
                return origin[b] + span[b] - 1
            elseif per[b] && span[b] == ng[b]
                return ng[b]
            elseif per[b] && origin[b] + span[b] > ng[b]
                return -1
            else
                return origin[b] + span[b]
            end
        end
    end
    any(c -> any(b -> hi_e[c][b] < 0, 1:3), 1:3) && return nothing
    dims_e = ntuple(c -> ntuple(b -> hi_e[c][b] - lo_e[c][b] + 1, 3), 3)
    n1, n2, n3 = prod(dims_e[1]), prod(dims_e[2]), prod(dims_e[3])
    site_host = Int.(Array(m.site))
    length(site_host) == n1 + n2 + n3 || return nothing
    off_e = (1, 1 + n1, 1 + n1 + n2)
    linear = LinearIndices((array_size(grid)..., 3))
    s = 1
    for c in 1:3, k in lo_e[c][3]:hi_e[c][3], j in lo_e[c][2]:hi_e[c][2], i in lo_e[c][1]:hi_e[c][1]
        site_host[s] == linear[i, j, k, c] || return nothing
        s += 1
    end
    return UniformIFEBox(origin, ratio, cells.count, ng, per, lo_e, dims_e, off_e, 1.0 / (8.0 * prod(ratio)))
end

@inline function _uniform_e_slot(box::UniformIFEBox, c::Int, i::Int, j::Int, k::Int)
    lo = box.lo_e[c]
    dm = box.dims_e[c]
    return box.off_e[c] + (i - lo[1]) + dm[1] * ((j - lo[2]) + dm[2] * (k - lo[3]))
end

@kernel function uniform_ife_average!(field, @Const(E), @Const(last), box::UniformIFEBox, old, scale)
    c = @index(Global)
    @inbounds begin
        T = eltype(field)
        nx, ny = box.count[1], box.count[2]
        t = c - 1
        mx = t % nx
        t = t ÷ nx
        my = t % ny
        mz = t ÷ ny
        rx, ry, rz = box.ratio
        i0 = box.origin[1] + mx * rx
        j0 = box.origin[2] + my * ry
        k0 = box.origin[3] + mz * rz
        ng = box.ngrid
        per = box.periodic
        sx = sy = sz = zero(T)
        for dk in 0:rz-1
            k = k0 + dk
            kp = (per[3] && k == ng[3]) ? 1 : k + 1
            for dj in 0:ry-1
                j = j0 + dj
                jp = (per[2] && j == ng[2]) ? 1 : j + 1
                for di in 0:rx-1
                    i = i0 + di
                    ip = (per[1] && i == ng[1]) ? 1 : i + 1
                    # 4 Ex edges around cell (i, j, k)
                    ex00 = E[i, j, k, 1];  ex10 = E[i, jp, k, 1];  ex01 = E[i, j, kp, 1];  ex11 = E[i, jp, kp, 1]
                    lx00 = last[_uniform_e_slot(box, 1, i, j, k)]
                    lx10 = last[_uniform_e_slot(box, 1, i, jp, k)]
                    lx01 = last[_uniform_e_slot(box, 1, i, j, kp)]
                    lx11 = last[_uniform_e_slot(box, 1, i, jp, kp)]
                    # 4 Ey edges around cell (i, j, k)
                    ey00 = E[i, j, k, 2];  ey10 = E[ip, j, k, 2];  ey01 = E[i, j, kp, 2];  ey11 = E[ip, j, kp, 2]
                    ly00 = last[_uniform_e_slot(box, 2, i, j, k)]
                    ly10 = last[_uniform_e_slot(box, 2, ip, j, k)]
                    ly01 = last[_uniform_e_slot(box, 2, i, j, kp)]
                    ly11 = last[_uniform_e_slot(box, 2, ip, j, kp)]
                    # 4 Ez edges around cell (i, j, k)
                    ez00 = E[i, j, k, 3];  ez10 = E[ip, j, k, 3];  ez01 = E[i, jp, k, 3];  ez11 = E[ip, jp, k, 3]
                    lz00 = last[_uniform_e_slot(box, 3, i, j, k)]
                    lz10 = last[_uniform_e_slot(box, 3, ip, j, k)]
                    lz01 = last[_uniform_e_slot(box, 3, i, jp, k)]
                    lz11 = last[_uniform_e_slot(box, 3, ip, jp, k)]
                    # Exact factored sum of (last × E) over all 8 octants of Yee cell (i, j, k):
                    sx += (ly00 + ly01) * (ez00 + ez01) - (lz00 + lz01) * (ey00 + ey01) +
                          (ly10 + ly11) * (ez10 + ez11) - (lz10 + lz11) * (ey10 + ey11)
                    sy += (lz00 + lz10) * (ex00 + ex01) - (lx00 + lx01) * (ez00 + ez10) +
                          (lz01 + lz11) * (ex10 + ex11) - (lx10 + lx11) * (ez01 + ez11)
                    sz += (lx00 + lx10) * (ey00 + ey10) - (ly00 + ly10) * (ex00 + ex10) +
                          (lx01 + lx11) * (ey01 + ey11) - (ly01 + ly11) * (ex01 + ex11)
                end
            end
        end
        sc = scale * T(box.inv_octants)
        field[1, c] = muladd(old, field[1, c], sc * sx)
        field[2, c] = muladd(old, field[2, c], sc * sy)
        field[3, c] = muladd(old, field[3, c], sc * sz)
    end
end

@kernel function average_octants_fused!(field, rows, @Const(E), @Const(last), @Const(site), @Const(corner), old, scale)
    c = @index(Global)
    @inbounds begin
        T = eltype(field)
        x = y = z = zero(T)
        for k in rows.first[c]:rows.first[c + 1]-1
            n, w = Int(rows.col[k]), rows.weight[k]
            i, j, l = Int(corner[1, n]), Int(corner[2, n]), Int(corner[3, n])
            now = (value_at(E, site, i), value_at(E, site, j), value_at(E, site, l))
            before = (i > 0 ? last[i] : zero(T), j > 0 ? last[j] : zero(T), l > 0 ? last[l] : zero(T))
            px, py, pz = cross3(before, now)
            x, y, z = muladd(w, px, x), muladd(w, py, y), muladd(w, pz, z)
        end
        field[1, c] = muladd(old, field[1, c], scale * x)
        field[2, c] = muladd(old, field[2, c], scale * y)
        field[3, c] = muladd(old, field[3, c], scale * z)
    end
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

function average_part!(s, m::OctantLight, p, ws, old, scale)
    dm = m.dev_ops.data
    GC.@preserve s m p ws begin
        if m.uniform !== nothing
            m.uniform_avg!(s.own, ws.E, dm.last, m.uniform, old, scale; ndrange = length(s.number))
        else
            m.fused!(s.own, p.rows, ws.E, dm.last, dm.site, dm.corner, old, scale; ndrange = length(s.number))
        end
        m.keep!(dm.last, ws.E, dm.site; ndrange = length(m.site))
    end
    return nothing
end

function multiply_fields!(m::OctantLight, product, ws)
    m.product!(product, ws.E, m.last, m.site, m.corner; ndrange = size(product, 2))
    keep_fields!(m, ws)
    return nothing
end
function keep_fields!(m::OctantLight, ws)
    dm = m.dev_ops.data
    GC.@preserve m ws begin
        m.keep!(dm.last, ws.E, dm.site; ndrange = length(m.site))
    end
    return nothing
end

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
