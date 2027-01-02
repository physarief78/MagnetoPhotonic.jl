@doc raw"""
    DynamicLLG(medium; saturation, damping, cell, energies = (), initial = (0, 0, 1), demagnetization = (0, 0, 0),
               temperature = 0, gyromagnetic_ratio = 1.76085963023e11, seed = 1)

The magnetization M of a ferromagnet, which evolves in the field of the simulation and acts back on it. The unit
vector ``m = M/M_s`` obeys the Landau–Lifshitz–Gilbert (LLG) equation

```math
∂_t m = -γ\, m × B + α\, m × ∂_t m, \qquad B = μ_0 H - \frac{1}{M_s} \frac{∂F}{∂m} ,
```

and its change drives the field through Maxwell's equations,

```math
μ_0\, ∂_t H = -∇ × E - μ_0\, ∂_t M .
```

- `saturation`: ``M_s`` (A/m). `damping`: α. `gyromagnetic_ratio`: γ in rad/(s T), by default that of the electron.
- `cell`: the size (m, one number or three) of the boxes that divide the magnet, the same for every grid and mesh. M is constant
  in each of them.
- `energies`: a tuple of the energies F of the magnet, such as `(Zeeman((0, 0, 0.1)), Exchange(1.3e-11))`.
  [`MagneticEnergy`](@ref) lists the available energies and explains how new ones are defined.
- `initial`: the direction of M at the start, given by three numbers, by a function of the position (m) that returns them, or by
  a [`SpinState`](@ref) from a previous run.
- `demagnetization`: the demagnetizing factors (Nˣ, Nʸ, Nᶻ) of the magnet. The field H of a simulation starts at zero and
  therefore contains only the stray field of the *change* of M. The stray field of the initial magnetization M₀ is static, and
  the term adds it as −N M₀, where N = 1 along the normal of a wide film, 1/3 along each axis of a sphere, and 0 along an axis
  on which the magnet fills the scene.
- `temperature` (K): for T > 0, a random field acts on every cell, with the strength at which the magnet reaches thermal
  equilibrium. Its values are determined by the `seed`, the cell and the step, on every backend.

Each step rotates m by the implicit midpoint rule, whose equation has an exact solution (a Cayley transform).
Consequently |m| = 1 to rounding error, and the energy dissipated by the damping in a step is exactly ``α M_s |Δm|^2/(γ Δt) ≥ 0``. A cell uses the mean of B over its own volume and returns its M to the same positions of H. The magnet and the field
therefore exchange energy without loss, which the [`EnergyLedger`](@ref) confirms.

The term provides the magnetization for a [`VoigtGyrotropy`](@ref)`()` and responds to the field of an
[`InverseFaradayTorque`](@ref) of the same medium. [`magnetic_state`](@ref) returns the state of the magnet, and the
monitor [`MagnetTrace`](@ref) records its history.

It is available on Yee grids in 1D, 2D and 3D and on 3D meshes of [`NodalDGTD`](@ref). A 2D mesh contains only Eˣ, Eʸ and Hᶻ,
which is insufficient for the precession. A [`BlochPeriodic`](@ref) is not supported, since its fields are complex.

On a Yee grid the magnet may extend through a [`CPML`](@ref). In a long run, slow waves of a strong magnet can grow there. A
shift above their frequencies, such as `CPML(thickness = d, alpha_max = 1e13)`, prevents this growth. On a mesh, magnets have to
remain outside the layers.
"""
struct DynamicLLG{L,I} <: AbstractTerm
    medium::Medium
    law::L                           # a SpinLaw
    cell::NTuple{3,Float64}
    initial::I
    seed::UInt64
end

"""
    SpinLaw

The parameters of the LLG equation: the magnet of a [`DynamicLLG`](@ref) apart from its place in the scene.
"""
struct SpinLaw{E<:Tuple}
    saturation::Float64              # M_s, A/m
    damping::Float64                 # α
    gyromagnetic_ratio::Float64      # γ, rad/(s T)
    demagnetization::NTuple{3,Float64}
    temperature::Float64             # K
    energies::E
end

function SpinLaw(; saturation, damping, energies = (), demagnetization = (0.0, 0.0, 0.0), temperature = 0.0, gyromagnetic_ratio = γ_e)
    M_s, α, γ, T = to_si(saturation, MagneticField()), Float64(damping), Float64(gyromagnetic_ratio), Float64(temperature)
    isfinite(M_s) && M_s > 0 || throw(ArgumentError("the saturation of a DynamicLLG must be positive (A/m); got $saturation"))
    isfinite(α) && α ≥ 0 || throw(ArgumentError("the damping of a DynamicLLG must not be negative; got $damping"))
    isfinite(γ) && γ > 0 || throw(ArgumentError("the gyromagnetic_ratio of a DynamicLLG must be positive (rad/(s T)); got $gyromagnetic_ratio"))
    isfinite(T) && T ≥ 0 || throw(ArgumentError("the temperature of a DynamicLLG must not be negative (K); got $temperature"))
    T == 0 || α > 0 || throw(ArgumentError("a DynamicLLG with a temperature needs damping > 0: heat enters where energy leaves"))
    N = length(demagnetization) == 3 ? Tuple(Float64.(demagnetization)) : (NaN, NaN, NaN)
    all(n -> 0 ≤ n ≤ 1, N) && sum(N) ≤ 1 + 1e-9 || throw(ArgumentError(
        "demagnetization needs three factors from 0 to 1 with a sum of at most 1; got $demagnetization"))
    all_energies = energies isa MagneticEnergy ? (energies,) : Tuple(energies)
    for e in all_energies
        e isa MagneticEnergy || throw(ArgumentError("$e is not a MagneticEnergy"))
        isbits(e) || throw(ArgumentError("the energy $(nameof(typeof(e))) must hold numbers and tuples of numbers only"))
    end
    return SpinLaw(M_s, α, γ, N, T, all_energies)
end

function DynamicLLG(medium::Medium; cell, initial = (0, 0, 1), seed::Integer = 1, law...)
    checked = check_direction(initial)
    return DynamicLLG(medium, SpinLaw(; law...), cell_widths(cell, "DynamicLLG"), checked, UInt64(seed))
end

function cell_widths(cell, name)
    width = cell isa Tuple ? map(w -> to_si(w, Length()), cell) : ntuple(_ -> to_si(cell, Length()), 3)
    length(width) == 3 && all(w -> isfinite(w) && w > 0, width) || throw(ArgumentError("the cell of a $name has one size or three; got $cell"))
    return width
end

check_direction(v) = v
check_direction(v::Union{Tuple,AbstractVector}) = direction(v, "the initial magnetization")

acts_on(::DynamicLLG) = (HStep(), EndStep())
runs_in_stages(::DynamicLLG) = false
provides(::DynamicLLG) = (:magnetization,)
uses(::DynamicLLG) = (:optomagnetic_field,)
reports_energy(::DynamicLLG) = true
supports_dg(::DynamicLLG) = true
magnetization_bound(::DynamicLLG) = 1.0

function validate_term(t::DynamicLLG, model, grid)
    t.medium == model.scene.background || any(s -> s.medium == t.medium, model.scene.shapes) ||
        throw(ArgumentError("the scene has no shape of the magnet $(t.medium) of the DynamicLLG"))
    any(b -> b isa BlochPeriodic, model.boundaries) && throw(ArgumentError(
        "DynamicLLG needs real fields: use Periodic in place of BlochPeriodic"))
    return check_magnetic_mesh(t, grid)
end
check_magnetic_mesh(::DynamicLLG, ::YeeGrid) = nothing
function check_magnetic_mesh(t::DynamicLLG, m::AbstractDGMesh{D}) where {D}
    D == 3 || throw(ArgumentError("a 2D NodalDGTD mesh holds Eˣ, Eʸ and Hᶻ, too few for the precession of a DynamicLLG: use YeeFDTD or a 3D mesh"))
    m.film !== nothing && t.medium in m.film.media && throw(ArgumentError(
        "the film of $(t.medium) is a sheet, which holds no field of its own magnetization: use film = VolumetricFilm()"))
    return nothing
end

# ---------------------------------------------------------------------------------------
# Physics of one cell, in SI units.

"""
    llg_step(m, B, α, γΔt) -> m⁺

One step of ∂ₜm = −γ m × B + α m × ∂ₜm by the implicit midpoint rule,

    m⁺ − m = −½ (m + m⁺) × (γΔt B) + α m × m⁺ = −½ (m + m⁺) × (γΔt B + 2α m),

in the field B (T) in the middle of the step. Its solution is a rotation of m, so |m⁺| = |m|, and
γΔt B · (m⁺ − m) = α |m⁺ − m|².
"""
@inline function llg_step(m, B, α, γΔt)
    w = (γΔt / 2) .* B .+ α .* m
    square = dot3(w, w)
    return ((1 - square) .* m .- 2 .* cross3(m, w) .+ (2 * dot3(w, m)) .* w) ./ (1 + square)
end

"The energy (J/m³) that the damping takes in a step from m to m⁺."
@inline gilbert_loss(law, m, m⁺, dt) = (δ = m⁺ .- m; law.damping * law.saturation * dot3(δ, δ) / (law.gyromagnetic_ratio * dt))

"""
    thermal_field(law, V, dt, ξ) -> B

The random field (T) of a cell with the volume V (m³) in a step dt, from three normal numbers ξ. Its variance 2α k_B T/(γ M_s V dt) balances
the damping, so the cells reach the distribution exp(−V F/k_B T).
"""
@inline function thermal_field(law::SpinLaw, V, dt, ξ)
    σ = sqrt(2 * law.damping * k_B * law.temperature / (law.gyromagnetic_ratio * law.saturation * V * dt))
    return (σ * ξ[1], σ * ξ[2], σ * ξ[3])
end

"The stray field (T) of the magnetization m of a cell from the demagnetizing factors of the magnet."
@inline stray_field(law::SpinLaw, m) = (-μ₀ * law.saturation) .* law.demagnetization .* m

"""
    CellLinks

The neighbours of the cells of a magnet: `cell[c, j]` lies along axis (j + 1) ÷ 2, below the cell c for odd j and above it for even
j, or is 0 where there is none. `share[c, j]` is the volume that the pair stands for, the area of the face between them times the distance of
their centres, over that of the magnet in c; `width` is that distance along each axis (m).
Stored `(ncells, 6)` so adjacent GPU threads read stride-1 coalesced neighbour links.
"""
struct CellLinks{I,W}
    cell::I
    share::W
    width::NTuple{3,Float64}
end
Adapt.@adapt_structure CellLinks

"The way from a cell to its neighbour j (m)."
@inline function link(links::CellLinks, j)
    a = (j + 1) ÷ 2
    x = isodd(j) ? -links.width[a] : links.width[a]
    return (ifelse(a == 1, x, 0.0), ifelse(a == 2, x, 0.0), ifelse(a == 3, x, 0.0))
end

"The field (T) of all energies on cell c, for the magnetizations m of the cells."
@inline energy_field(law, ::Nothing, m, c) = @inbounds local_field(law.energies, m[c], law.saturation)
@inline function energy_field(law, links::CellLinks, m, c)
    @inbounds begin
        here = m[c]
        B = local_field(law.energies, here, law.saturation)
        for j in 1:6
            n = Int(links.cell[c, j])
            n > 0 && (B = B .+ links.share[c, j] .* joint_field(law.energies, here, m[n], link(links, j), law.saturation))
        end
        return B
    end
end

"What the energies of cell c hold (J/m³). Each of two neighbours counts half of the energy that joins them."
function cell_energy(law, links, m, c)
    F = local_energy(law.energies, m[c], law.saturation)
    links === nothing && return F
    for j in 1:6
        n = Int(links.cell[c, j])
        n > 0 && (F += links.share[c, j] * joint_energy(law.energies, m[c], m[n], link(links, j), law.saturation) / 2)
    end
    return F
end

# The stray field of a cell that the field of the simulation lacks. Without a simulation it is the whole one, of the present
# magnetization.
struct WholeStrayField end
@inline stray_field(law, ::WholeStrayField, m, c) = stray_field(law, @inbounds m[c])
struct StaticStrayField{V,R}
    field::V                         # of the initial magnetization (T)
    own::V                           # the shares of M that a cell adds for itself along x, y and z (see `MagnetCoupling`)
    reaction::R                      # what the turning of the cells takes from H there
end
Adapt.@adapt_structure StaticStrayField
@inline stray_field(law, s::StaticStrayField, m, c) = @inbounds s.field[c] .+ (μ₀ * law.saturation) .* s.own[c] .* m[c]

@inline noise_of(::Val{false}, law, V, number, dt, step, seed) = (0.0, 0.0, 0.0)
@inline noise_of(::Val{true}, law, V, number, dt, step, seed) = thermal_field(law, V, dt, normals(seed, number, step))

# Two passes over the cells make a step. The first estimates m in the middle of it, with the field of the energies at its start.
# The second takes that field in the middle, where the neighbours are known now, and turns m.
@kernel function estimate_middle!(middle, field, @Const(m), light, law, links, stray, optical, @Const(volume), @Const(number), dt, step, seed, noise)
    c = @index(Global)
    @inbounds begin
        applied = mean_field_of(light, c) .+ optical_field(optical, c) .+ noise_of(noise, law, volume[c], number[c], dt, step, seed)
        field[c] = applied
        B = applied .+ stray_field(law, stray, m, c) .+ energy_field(law, links, m, c)
        middle[c] = (m[c] .+ llg_step(m[c], B, law.damping, law.gyromagnetic_ratio * dt)) ./ 2
    end
end

# In between, at the surface of the magnet: as m turns, the components of H along the surface give up the mean of ΔM (see
# `MagnetCoupling`), of which one half has happened in the middle of the step.
@kernel function react_to_turn!(field, @Const(m), @Const(middle), rows, M_s)
    c = @index(Global)
    ΔM = (given_up(rows, m, middle, c, 1), given_up(rows, m, middle, c, 2), given_up(rows, m, middle, c, 3))
    @inbounds field[c] = field[c] .- (μ₀ * M_s) .* ΔM
end
@inline function given_up(rows, m, middle, c, a)
    x, r = 0.0, a + 3 * (c - 1)
    @inbounds for k in rows.first[r]:rows.first[r + 1]-1
        n = Int(rows.col[k])
        x += rows.weight[k] * (middle[n][a] - m[n][a])
    end
    return x
end

@kernel function turn_cells!(m, lost, shown, @Const(middle), @Const(field), law, links, stray, optical, @Const(volume), @Const(number), dt, step, seed, noise)
    c = @index(Global)
    @inbounds begin
        m₀ = m[c]
        B = field[c] .+ stray_field(law, stray, middle, c) .+ energy_field(law, links, middle, c)
        m⁺ = llg_step(m₀, B, law.damping, law.gyromagnetic_ratio * dt)
        # The fields of the light and of the heat bath do work on the magnet: energy that enters.
        driven = optical_field(optical, c) .+ noise_of(noise, law, volume[c], number[c], dt, step, seed)
        lost[c] += gilbert_loss(law, m₀, m⁺, dt) - law.saturation * dot3(m⁺ .- m₀, driven)
        m[c] = m⁺
        for a in 1:3
            shown[a, c] = m⁺[a]
        end
    end
end

# ---------------------------------------------------------------------------------------
# The magnet and the field H, in internal units with B = H + M. Only the curl of E changes B, so while m turns, B stays and H = B − M.
# The values of H that a grid or mesh holds belong to boxes or polynomials, and they see the mean ⟨M⟩ of M there. M itself is constant in
# each cell and jumps at the surface of the magnet, where
#
# - the component of B normal to the surface is continuous: in the magnet H = B − M, and B is the mean ⟨H⟩ + ⟨M⟩;
# - the components of H along the surface are continuous: in the magnet H is the mean ⟨H⟩.
#
# A cell feels m × H, to which a term along M adds nothing. So it is enough to take B = ⟨H⟩ + ⟨M⟩ in the first case, which stays while m
# turns, and ⟨H⟩ + M in the second, with M of the cell itself, where both parts change. A value whose box the surface cuts counts to the first
# case with the share n², where n is the component of the normal along its axis. Every other value belongs to the first case, so that jumps of M
# between the cells make no field either.

"""
    MagnetCoupling

How the cells of a magnet and the values of H share space. Value s has the index `site[s]` in the field array and belongs to the component
`axis[s]`. Row a + 3 (c − 1) of `gather` holds the weights of the values in the mean of component a over the cell c, and row s of `spread` the
weights of the cells in the magnetization at value s. `normal[s]` is the share of value s in the first of the two cases above, and `own[c]` the
share of cell c in the second one, for each component. Row a + 3 (c − 1) of `reaction` holds the weights of the cells in the mean of M that
the second case adds up over cell c. `number` lists the cells that hold some of the magnet, and `volume` how much (internal units).
"""
struct MagnetCoupling{I,V,G,R}
    number::Vector{Int}
    volume::Vector{Float64}
    site::I
    axis::I
    normal::V
    own::Vector{NTuple{3,Float64}}
    gather::G
    spread::G
    reaction::G
    ranks::R                         # that share the values, or nothing: `gather` has only those which this rank owns
end

"What one cell and one value of H have to do with each other: the weight of the value in the integral over the cell, and that of the cell in the value."
struct CouplingEntry
    site::Int
    axis::Int
    cell::Int
    gather::Float64
    spread::Float64
end

function MagnetCoupling(entries::Vector{CouplingEntry}, volumes::Dict{Int,Float64}, normals::Dict{Int,Float64}, backend; ranks = nothing, owned = site -> true)
    volumes = join_sums(ranks, volumes)
    isempty(volumes) && throw(ArgumentError("the magnet has no volume on this grid or mesh"))
    number = sort!(collect(keys(volumes)))
    volume = [volumes[c] for c in number]
    row = Dict(c => i for (i, c) in enumerate(number))
    sort!(entries; by = e -> (e.site, e.cell))
    gather, spread = [Tuple{Int,Float64}[] for _ in 1:3length(number)], Vector{Tuple{Int,Float64}}[]
    site, axis = Int[], Int[]
    for e in entries
        if isempty(site) || site[end] != e.site
            push!(site, e.site)
            push!(axis, e.axis)
            push!(spread, Tuple{Int,Float64}[])
        end
        c = row[e.cell]
        owned(e.site) && push!(gather[e.axis + 3 * (c - 1)], (length(site), e.gather / volume[c]))
        push!(spread[end], (c, e.spread))
    end
    normal = [get(normals, s, 1.0) for s in site]
    seen = all_sum(ranks, Float64[sum(w * normal[s] for (s, w) in row; init = 0.0) for row in gather])
    own = [ntuple(a -> 1 - seen[a + 3 * (c - 1)], 3) for c in eachindex(number)]
    reaction = map(row -> merged(Tuple{Int,Float64}[(c, w * (1 - normal[s]) * f) for (s, w) in row if normal[s] < 1 for (c, f) in spread[s]]), gather)
    ranks === nothing || (reaction = map((rows...) -> merged(reduce(vcat, rows)), share_objects(ranks, reaction)...))
    index(x) = to_device(backend, Int32.(x))
    rows(lists) = on_device(SparseRows(lists), backend, Float64)
    return MagnetCoupling(number, volume, index(site), index(axis), to_device(backend, normal), map(o -> ifelse.(abs.(o) .< 1e-12, 0.0, o), own),
                          rows(gather), rows(spread), rows(reaction), ranks)
end

# Yee grid. Component a of H sits at the node of axis a, and the two half cells beside the node have B in common. Each octant of a cell
# (fdtd/octants.jl) belongs to one site of each component.
"The index of the H site of component a whose box holds an octant."
function octant_H_site(grid::YeeGrid, a, cell, half)
    J = ntuple(t -> t == a ? cell[t] + half[t] : cell[t], 3)
    return grid.axes[a].periodic && J[a] > ncells(grid.axes[a]) ? Base.setindex(J, 1, a) : J
end

"The cells of a grid along axis a that a magnet can reach."
function cells_beside(grid::YeeGrid{N}, cells::MagneticCells, a::Int) where {N}
    n = ncells(grid.axes[a])
    (a > N || isfinite(cells.period[a])) && return 1:n
    x, lo, hi = grid.axes[a].nodes_si, cells.lo[a], cells.lo[a] + cells.count[a] * cells.width[a]
    return max(1, searchsortedlast(x, lo) - 1):min(n, searchsortedfirst(x, hi) + 1)
end

function MagnetCoupling(cells::MagneticCells, medium::Medium, grid::YeeGrid{N}, ctx) where {N}
    octants, ids = OctantMedia(ctx.model.scene, grid, ctx.raster), findall(==(medium), ctx.raster.media)
    index, own = LinearIndices((array_size(grid)..., 3)), owned_cells(grid)
    shares, volumes = Dict{NTuple{2,Int},Float64}(), Dict{Int,Float64}()
    halves = Iterators.product(ntuple(a -> a ≤ N ? (0, 1) : (0,), 3)...)
    for I in Iterators.product(ntuple(a -> cells_beside(grid, cells, a), 3)...), half in halves
        volume = sum(id -> octant_fraction(octants, UInt8(id), I, half), ids) * octant_volume(grid, I)
        volume > 0 || continue
        sites = ntuple(a -> index[octant_H_site(grid, a, I, half)..., a], 3)
        for (c, share) in cells_in_box(cells, octant_box(grid, I, half)...)
            all(I .∈ own) && (volumes[c] = get(volumes, c, 0.0) + share * volume)
            for site in sites
                shares[(site, c)] = get(shares, (site, c), 0.0) + share * volume
            end
        end
    end
    warn_in_layers(cells, keys(volumes), medium, grid, ctx.model)
    place = CartesianIndices(index)
    fill, normals = Dict{Int,Float64}(), Dict{Int,Float64}()
    entries = map(collect(shares)) do ((site, c), volume)
        I = Tuple(place[site])
        V = site_volume(grid, :H, I[4], I[1:3])
        fill[site] = get(fill, site, 0.0) + volume / V
        CouplingEntry(site, I[4], c, volume, volume / V)
    end
    for (site, f) in fill
        f > 1 - 1e-6 && continue
        I = Tuple(place[site])
        n = nearest_normal(octants, H_site_box(grid, I[4], I[1:3])...)
        all(iszero, n) || (normals[site] = n[I[4]]^2)
    end
    return MagnetCoupling(entries, volumes, normals, ctx.backend; ranks = ranks_of(grid),
                          owned = site -> (I = Tuple(place[site]); owns(grid, :H, I[4], I[1:3])))
end

"Warn about cells of a magnet in an absorbing layer without a shift, where slow waves can grow."
function warn_in_layers(cells::MagneticCells, numbers, medium, grid::YeeGrid{N}, model) where {N}
    any(t -> t isa CPML && iszero(t.alpha_max), all_terms(model)) || return nothing
    inside(c) = (x = cell_centre(cells, c); any(a -> inside_cpml(model, grid, a, x[a]), 1:N))
    any(inside, numbers) && @warn "The magnet $medium reaches into an absorbing layer, where its slow waves can grow in a long run. " *
        "Give the layer a shift above their frequencies, such as CPML(thickness = …, alpha_max = 1e13), or end the magnet in front of it."
    return nothing
end

"The corners lo and hi (m) of the box of the H site of component c at the index J, one coordinate for each axis of the scene."
function H_site_box(grid::YeeGrid{N}, c, J) where {N}
    ends = ntuple(N) do a
        x, n, i = grid.axes[a].nodes_si, ncells(grid.axes[a]), J[a]
        a == c || return x[i], x[i + 1]
        below = i > 1 ? x[i] - x[i - 1] : grid.axes[a].periodic ? x[n + 1] - x[n] : 0.0
        above = i ≤ n ? x[i + 1] - x[i] : 0.0
        return x[i] - below / 2, x[i] + above / 2
    end
    return first.(ends), last.(ends)
end

"The normal of the surface nearest to the centre of the box [lo, hi], of the shapes that reach into it; zero without one. A DesignRegion has no sharp surface."
function nearest_normal(octants::OctantMedia, lo, hi)
    centre, nearest, normal = (lo .+ hi) ./ 2, Inf, (0.0, 0.0, 0.0)
    for (shape, (from, to)) in zip(octants.painted, octants.bounds)
        is_opaque(shape) && all(overlap.(from, to, lo, hi) .> 0) || continue
        distance, n = surface_normal(shape, centre)
        abs(distance) < nearest && ((nearest, normal) = (abs(distance), pad3(n)))
    end
    return normal
end

# Nodal DGTD in 3D. With ∫φₙ over the part of an element in a cell, taken at points of the element (`cell_pairs`), the mean of B over the cell is
# Σ Bₙ ∫φₙ/V, and the projection of M onto the polynomials of the element is M⁻¹∫φ, with its mass matrix M.
function MagnetCoupling(cells::MagneticCells, medium::Medium, m::AbstractDGMesh{3}, ctx)
    elements, all_of_it = findall(k -> m.media[m.medium[k]] == medium, 1:nelements(m)), whole(m)
    in_magnet = findall(k -> m.media[all_of_it.medium[k]] == medium, 1:nelements(all_of_it))
    isempty(in_magnet) && throw(ArgumentError("the mesh has no element of the magnet $medium"))
    any(k -> inside_layer(ctx.model, all_of_it, k, ctx.units), in_magnet) && throw(ArgumentError(
        "the magnet $medium reaches into an absorbing layer; NodalDGTD keeps magnets out of the layers so far"))
    points = VolumePoints(m, elements, cells.width, ctx.units)
    first, cell, rows, volume = cell_pairs(points, cells)
    straight, index = inv(m.ref.mass), LinearIndices((m.npad, ncomponents(m), nelements(m)))
    entries, volumes = CouplingEntry[], Dict{Int,Float64}()
    for (e, k) in enumerate(elements)
        inverse = m.curved_id[k] > 0 ? inv(mass_matrix(m, k)) : straight ./ m.J[k]
        for i in first[e]:first[e + 1]-1
            part = rows.first[i]:rows.first[i + 1]-1
            integral = points.basis[rows.col[part], :]' * rows.weight[part]
            projection = inverse * integral
            volumes[cell[i]] = get(volumes, cell[i], 0.0) + volume[i]
            for a in 1:3, n in 1:nnodes(m)
                push!(entries, CouplingEntry(index[n, 3 + a, k], a, cell[i], integral[n], projection[n]))
            end
        end
    end
    return MagnetCoupling(entries, volumes, Dict{Int,Float64}(), ctx.backend; ranks = ranks_of(m))      # no element crosses the surface of the magnet
end

"""
    LightField

What the first pass over the cells reads of the light: the values of `H`, the magnetization `carried` that they see, with the share `normal` of it
([`MagnetCoupling`](@ref)), and `last`, what they were before the curl of E of this step, or nothing. The mean of H before and after it is
that in the middle of the step.
"""
struct LightField{H,C,L,I,G}
    H::H
    carried::C
    normal::C
    last::L
    site::I
    gather::G
    tesla::Float64                   # the flux density of one internal unit (T)
end
Adapt.@adapt_structure LightField

@inline middle_value(H, ::Nothing, site, s) = @inbounds Float64(H[site])
@inline middle_value(H, last, site, s) = @inbounds (Float64(H[site]) + Float64(last[s])) / 2

"The means of B (T) over the cells, 3 × cells, from the values of H on all ranks."
struct MeanField{B}
    B::B
end
Adapt.@adapt_structure MeanField
@inline mean_field_of(f::MeanField, c) = @inbounds (f.B[1, c], f.B[2, c], f.B[3, c])

@kernel function mean_fields!(B, light)
    a, c = @index(Global, NTuple)
    @inbounds B[a, c] = mean_field_of(light, c, a)
end

"What a rank needs to find a `MeanField` together with the others."
struct FieldMeans{A,S,K}
    B::A
    total::S
    mean!::K
end
FieldMeans(::Nothing, n, backend) = nothing
function FieldMeans(ranks::Ranks, n, backend)
    B = device_zeros(backend, Float64, 3, n)
    return FieldMeans(B, rank_sum(ranks, B, backend), mean_fields!(backend))
end
means_on_ranks(::Nothing, light, backend) = light
function means_on_ranks(s::FieldMeans, light, backend)
    s.mean!(s.B, light; ndrange = size(s.B))
    sum_on_ranks!(s.total, s.B)
    return MeanField(device_view(backend, s.B))
end

"The mean of B (T) over cell c in the middle of a step."
@inline mean_field_of(::Nothing, c) = (0.0, 0.0, 0.0)
@inline mean_field_of(f::LightField, c) = (mean_field_of(f, c, 1), mean_field_of(f, c, 2), mean_field_of(f, c, 3))
@inline function mean_field_of(f::LightField, c, a)
    B, r = 0.0, a + 3 * (c - 1)
    @inbounds for k in f.gather.first[r]:f.gather.first[r + 1]-1
        s = Int(f.gather.col[k])
        B += f.gather.weight[k] * (middle_value(f.H, f.last, Int(f.site[s]), s) + f.normal[s] * f.carried[s])
    end
    return B * f.tesla
end

# H = B − M at the values of the magnet. `carried` counts what H has really given up, so the rounding of a Float32 field does not add up.
@kernel function follow_magnetization!(H, carried, last, @Const(m), @Const(site), @Const(axis), spread, M_s)
    s = @index(Global)
    @inbounds begin
        M, a = 0.0, Int(axis[s])
        for k in spread.first[s]:spread.first[s + 1]-1
            M += spread.weight[k] * m[spread.col[k]][a]
        end
        i = Int(site[s])
        h = H[i]
        h⁺ = eltype(H)(h - (M_s * M - carried[s]))
        H[i] = h⁺
        carried[s] += Float64(h) - Float64(h⁺)
        keep_value!(last, s, h⁺)
    end
end
@inline keep_value!(::Nothing, s, h) = nothing
@inline keep_value!(last, s, h) = (@inbounds last[s] = h; nothing)

"M at the values of the magnet, without a change of H: at the start."
@kernel function carried_magnetization!(carried, @Const(m), @Const(axis), spread, M_s)
    s = @index(Global)
    @inbounds begin
        M, a = 0.0, Int(axis[s])
        for k in spread.first[s]:spread.first[s + 1]-1
            M += spread.weight[k] * m[spread.col[k]][a]
        end
        carried[s] = M_s * M
    end
end

@kernel function remember_values!(last, @Const(H), @Const(site))
    s = @index(Global)
    @inbounds last[s] = H[site[s]]
end

# Uniform rectilinear 3D Yee fast path for DynamicLLG: avoids CSR gather/spread indirection
# when the magnet fills an exact contiguous block of uniform Yee cells with normal == 1.
struct UniformYeeMagnet
    origin::NTuple{3,Int}                  # first Yee cell (i0, j0, k0)
    ratio::NTuple{3,Int}                   # Yee cells per magnetic cell (rx, ry, rz)
    count::NTuple{3,Int}                   # magnetic cells (nx, ny, nz)
    ngrid::NTuple{3,Int}                   # Yee grid ncells
    periodic::NTuple{3,Bool}
    lo_h::NTuple{3,NTuple{3,Int}}          # start (i, j, k) of H sites for components 1, 2, 3
    dims_h::NTuple{3,NTuple{3,Int}}        # counts (ni, nj, nk) of H sites for components 1, 2, 3
    off_h::NTuple{3,Int}                   # 1-based starting offsets in coupling.site / carried / last
    inv_ratio_vol::Float64                 # 1 / (rx * ry * rz)
end

struct UniformLightField{H,C,L}
    H::H
    carried::C
    last::L
    box::UniformYeeMagnet
    tesla::Float64
end
Adapt.@adapt_structure UniformLightField

@inline function _uniform_h_slot(box::UniformYeeMagnet, a::Int, i::Int, j::Int, k::Int)
    lo = box.lo_h[a]
    dm = box.dims_h[a]
    return box.off_h[a] + (i - lo[1]) + dm[1] * ((j - lo[2]) + dm[2] * (k - lo[3]))
end

@inline mean_field_of(f::UniformLightField, c) = (mean_field_of(f, c, 1), mean_field_of(f, c, 2), mean_field_of(f, c, 3))
@inline function mean_field_of(f::UniformLightField, c, a::Int)
    box = f.box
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
    nx_u = a == 1 ? rx : rx - 1
    ny_u = a == 2 ? ry : ry - 1
    nz_u = a == 3 ? rz : rz - 1
    B = 0.0
    @inbounds for dk in 0:nz_u
        k = k0 + dk
        (a == 3 && per[3] && k > ng[3]) && (k = 1)
        wk = (a == 3 && (dk == 0 || dk == rz)) ? 0.5 : 1.0
        for dj in 0:ny_u
            j = j0 + dj
            (a == 2 && per[2] && j > ng[2]) && (j = 1)
            wj = wk * ((a == 2 && (dj == 0 || dj == ry)) ? 0.5 : 1.0)
            for di in 0:nx_u
                i = i0 + di
                (a == 1 && per[1] && i > ng[1]) && (i = 1)
                w = wj * ((a == 1 && (di == 0 || di == rx)) ? 0.5 : 1.0)
                s = _uniform_h_slot(box, a, i, j, k)
                B += w * (0.5 * (Float64(f.H[i, j, k, a]) + Float64(f.last[s])) + f.carried[s])
            end
        end
    end
    return B * box.inv_ratio_vol * f.tesla
end

@kernel function follow_magnetization_uniform!(H, carried, last, @Const(m), box::UniformYeeMagnet, M_s)
    s = @index(Global)
    @inbounds begin
        a = s < box.off_h[2] ? 1 : (s < box.off_h[3] ? 2 : 3)
        t = s - box.off_h[a]
        dm = box.dims_h[a]
        lo = box.lo_h[a]
        i = lo[1] + t % dm[1]
        t = t ÷ dm[1]
        j = lo[2] + t % dm[2]
        k = lo[3] + t ÷ dm[2]
        o1, o2, o3 = box.origin
        r1, r2, r3 = box.ratio
        n1, n2, n3 = box.count
        ng = box.ngrid
        per = box.periodic
        M = 0.0
        if a == 1
            my = (j - o2) ÷ r2
            mz = (k - o3) ÷ r3
            base = n1 * (my + n2 * mz) + 1
            wh = (i ≤ ng[1] && (i > 1 || per[1])) ? 0.5 : 1.0
            ihi = i
            if o1 ≤ ihi && ihi < o1 + r1 * n1
                M += wh * m[base + (ihi - o1) ÷ r1][1]
            end
            ilo = i == 1 ? (per[1] ? ng[1] : 0) : i - 1
            if o1 ≤ ilo && ilo < o1 + r1 * n1
                M += wh * m[base + (ilo - o1) ÷ r1][1]
            end
        elseif a == 2
            mx = (i - o1) ÷ r1
            mz = (k - o3) ÷ r3
            base = mx + 1 + n1 * n2 * mz
            wh = (j ≤ ng[2] && (j > 1 || per[2])) ? 0.5 : 1.0
            jhi = j
            if o2 ≤ jhi && jhi < o2 + r2 * n2
                M += wh * m[base + n1 * ((jhi - o2) ÷ r2)][2]
            end
            jlo = j == 1 ? (per[2] ? ng[2] : 0) : j - 1
            if o2 ≤ jlo && jlo < o2 + r2 * n2
                M += wh * m[base + n1 * ((jlo - o2) ÷ r2)][2]
            end
        else
            mx = (i - o1) ÷ r1
            my = (j - o2) ÷ r2
            base = mx + 1 + n1 * my
            wh = (k ≤ ng[3] && (k > 1 || per[3])) ? 0.5 : 1.0
            khi = k
            if o3 ≤ khi && khi < o3 + r3 * n3
                M += wh * m[base + n1 * n2 * ((khi - o3) ÷ r3)][3]
            end
            klo = k == 1 ? (per[3] ? ng[3] : 0) : k - 1
            if o3 ≤ klo && klo < o3 + r3 * n3
                M += wh * m[base + n1 * n2 * ((klo - o3) ÷ r3)][3]
            end
        end
        h = H[i, j, k, a]
        h⁺ = eltype(H)(h - (M_s * M - carried[s]))
        H[i, j, k, a] = h⁺
        carried[s] += Float64(h) - Float64(h⁺)
        last[s] = h⁺
    end
end

function detect_uniform_yee_magnet(grid, cells::MagneticCells, coupling::MagnetCoupling)
    grid isa YeeGrid{3} && grid.part === nothing || return nothing
    isempty(coupling.reaction.col) || return nothing
    normal_host = Array(coupling.normal)
    all(==(1.0), normal_host) || return nothing
    nc = prod(cells.count)
    length(coupling.number) == nc || return nothing
    for i in 1:nc
        coupling.number[i] == i || return nothing
    end
    ng = ncells(grid)
    per = periodic_axes(grid)
    # Check uniform grid spacing and integer cell alignment along every axis.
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
    # Every cell must have exact full box volume (pure medium, no curved cuts).
    exp_vol = prod(a -> ratio[a] * grid.axes[a].widths[origin[a]], 1:3)
    all(v -> abs(v - exp_vol) ≤ 1e-9 * exp_vol, coupling.volume) || return nothing
    # Build contiguous H-site boxes and verify 1-to-1 match against coupling.site.
    lo_h = ntuple(3) do a
        ntuple(3) do b
            (b == a && per[a] && span[a] == ng[a]) ? 1 : origin[b]
        end
    end
    hi_h = ntuple(3) do a
        ntuple(3) do b
            if b != a
                return origin[b] + span[b] - 1
            elseif per[a] && span[a] == ng[a]
                return ng[a]
            elseif per[a] && origin[a] + span[a] > ng[a]
                return -1 # wrapped non-contiguous range -> use general path
            else
                return origin[a] + span[a]
            end
        end
    end
    any(a -> hi_h[a][a] < 0, 1:3) && return nothing
    dims_h = ntuple(a -> ntuple(b -> hi_h[a][b] - lo_h[a][b] + 1, 3), 3)
    n1, n2, n3 = prod(dims_h[1]), prod(dims_h[2]), prod(dims_h[3])
    site_host = Int.(Array(coupling.site))
    length(site_host) == n1 + n2 + n3 || return nothing
    off_h = (1, 1 + n1, 1 + n1 + n2)
    linear = LinearIndices((array_size(grid)..., 3))
    s = 1
    for a in 1:3, k in lo_h[a][3]:hi_h[a][3], j in lo_h[a][2]:hi_h[a][2], i in lo_h[a][1]:hi_h[a][1]
        site_host[s] == linear[i, j, k, a] || return nothing
        s += 1
    end
    return UniformYeeMagnet(origin, ratio, cells.count, ng, per, lo_h, dims_h, off_h, 1.0 / prod(ratio))
end

# ---------------------------------------------------------------------------------------
# The term, the same on a grid and on a mesh.

"""
    SpinCells

The cells of a ferromagnet on a device: the unit vectors `m`, their estimate for the `middle` of a step, the applied `field` (T), the energy
`lost` to the damping (J/m³), and `shown`, m as a matrix for other terms. `advance!(cells, …)` moves them by one step.
"""
struct SpinCells{L,V,F,M,I,K,Z,O,KM,KR,KT}
    law::L
    m::V
    middle::V
    field::V
    lost::F
    shown::M
    volume::F                        # m³
    number::I
    links::K                         # CellLinks, or nothing without an energy that joins cells
    noise::Z                         # Val(true) at a temperature above zero
    seed::UInt64
    dev_ops::O                       # KernelOps: pre-adapted SpinCells views
    estimate!::KM
    react!::KR
    turn!::KT
end

function SpinCells(law::SpinLaw, m::Vector{NTuple{3,Float64}}, grid::MagneticCells, number, volume, seed, ::Type{T}, backend) where {T}
    n, device = length(number), x -> to_device(backend, x)
    links = any(couples_cells, law.energies) ? cell_links(grid, number, volume, backend) : nothing
    empty() = device(fill((0.0, 0.0, 0.0), n))
    m_d, mid_d, fld_d = device(m), empty(), empty()
    lost_d = device_zeros(backend, Float64, n)
    shown_d = device(T[v[a] for a in 1:3, v in m])
    vol_d, num_d = device(volume), device(Int32.(number))
    dev_ops = KernelOps(device_view(backend, (; m = m_d, middle = mid_d, field = fld_d, lost = lost_d,
                                              shown = shown_d, volume = vol_d, number = num_d, links)))
    wg = gpu_linear_group(backend)
    return SpinCells(law, m_d, mid_d, fld_d, lost_d, shown_d, vol_d, num_d, links, Val(law.temperature > 0), seed,
                     dev_ops, make_kernel(estimate_middle!, backend, wg), make_kernel(react_to_turn!, backend, wg),
                     make_kernel(turn_cells!, backend, wg))
end

"The neighbours of the cells `number`, which hold the volumes `volume` (m³) of the magnet."
function cell_links(grid::MagneticCells, number, volume, backend)
    at, n = Dict(c => i for (i, c) in enumerate(number)), length(number)
    cell, share = zeros(Int32, n, 6), zeros(n, 6)
    for (i, c) in enumerate(number), a in 1:3, side in 0:1
        I = Tuple(CartesianIndices(grid.count)[c])
        next = I[a] + (side == 0 ? -1 : 1)
        if !(1 ≤ next ≤ grid.count[a])
            around = isfinite(grid.period[a]) && abs(grid.count[a] * grid.width[a] - grid.period[a]) ≤ 1e-9 * grid.period[a]
            around && grid.count[a] > 1 || continue
            next = mod1(next, grid.count[a])
        end
        j = get(at, cell_number(grid, Base.setindex(I, next, a)), 0)
        j == 0 && continue
        cell[i, 2a - 1 + side] = j
        share[i, 2a - 1 + side] = min(volume[i], volume[j]) / volume[i]
    end
    return CellLinks(to_device(backend, cell), to_device(backend, share), grid.width)
end

"Advance the cells by the step `step` of length dt (s) in the field of the light, the stray field and the `optical` field."
function advance!(s::SpinCells, light, stray, optical, dt, step)
    n = length(s.m)
    d = s.dev_ops.data
    GC.@preserve s light stray optical begin
        s.estimate!(d.middle, d.field, d.m, light, s.law, d.links, stray, optical, d.volume, d.number, dt, step, s.seed, s.noise; ndrange = n)
        react!(s, stray)
        s.turn!(d.m, d.lost, d.shown, d.middle, d.field, s.law, d.links, stray, optical, d.volume, d.number, dt, step, s.seed, s.noise; ndrange = n)
    end
    return nothing
end
react!(::SpinCells, ::WholeStrayField) = nothing
function react!(s::SpinCells, stray::StaticStrayField)
    isempty(stray.reaction.col) && return nothing
    d = s.dev_ops.data
    GC.@preserve s stray begin
        s.react!(d.field, d.m, d.middle, stray.reaction, s.law.saturation; ndrange = length(s.m))
    end
    return nothing
end

"""
    check_turn(law, grid, joined, dt)

Throw an error if the energies can turn m by more than half a radian in a step dt (s), which is too much for accurate steps. `joined` tells
whether an energy joins the cells of the `grid`.
"""
function check_turn(law::SpinLaw, grid::MagneticCells, joined, dt)
    axes = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (0.6, 0.8, 0.0), (0.0, 0.6, 0.8), (0.8, 0.0, 0.6))
    B = maximum(m -> norm(local_field(law.energies, m, law.saturation)), axes)
    if joined
        links = CellLinks(nothing, nothing, grid.width)
        along(a) = maximum(m -> norm(joint_field(law.energies, m, .-m, link(links, 2a), law.saturation)), axes)
        B += sum(a -> grid.count[a] > 1 ? 2 * along(a) : 0.0, 1:3)
    end
    angle = law.gyromagnetic_ratio * B * dt
    angle < 0.5 || throw(ArgumentError(
        "the energies of the magnet turn its cells by up to $(round(angle; sigdigits = 2)) rad in a step of $(format_time(dt)): take a smaller step" *
        (joined ? ", or larger cells, whose exchange field is weaker" : "")))
    return nothing
end

mutable struct DynamicLLGState{L<:DynamicLLG,S<:SpinCells,C,F,A,B,O,U,DO,KF,KFU,KR,FM}
    const term::L
    const grid::MagneticCells
    const spins::S
    const coupling::C                # MagnetCoupling
    const carried::F                 # the magnetization at the values of H (internal units)
    const last::A                    # H there after the previous step, or nothing on a mesh
    const stray::B                   # the StaticStrayField of the initial magnetization
    const optical::O                 # of an InverseFaradayTorque, or nothing
    const uniform::U                 # UniformYeeMagnet fast path, or nothing
    const dev_ops::DO                # KernelOps: pre-adapted device views
    const volume::Vector{Float64}    # of the magnet in each cell (m³)
    const M_s::Float64               # internal units
    const follow!::KF
    const follow_uniform!::KFU
    const remember!::KR
    const means::FM                  # FieldMeans on several ranks, or nothing
    steps::Int                       # so far, with those of an earlier run
end

function instantiate_term(t::DynamicLLG, grid, ctx)
    (; backend, model, units) = ctx
    N, T = length(model.scene.size), field_type(ctx.precision)
    periodic = periodic_axes(model, Val(N))
    cells = MagneticCells(model.scene, t.medium, t.cell, ntuple(a -> a ≤ N && periodic[a], 3))
    coupling = MagnetCoupling(cells, t.medium, grid, ctx)
    (; number) = coupling
    volume = coupling.volume .* prod(ntuple(a -> a > N ? cells.width[a] : unit_scale(units, Length()), 3))
    start = first_directions(t, cells, number, N)
    spins = SpinCells(t.law, start, cells, number, volume, t.seed, T, backend)
    n = length(coupling.site)
    wg = gpu_linear_group(backend)
    carried, M_s, carry! = device_zeros(backend, Float64, n), internal(units, t.law.saturation, MagneticField()), make_kernel(carried_magnetization!, backend, wg)
    carry!(carried, spins.m, coupling.axis, coupling.spread, M_s; ndrange = n)
    # The field of the simulation starts at zero. So at the start B lacks (1 − N) M₀, less what the sum above already finds there.
    seen, tesla = seen_magnetization(coupling, Array(carried)), unit_scale(units, FluxDensity())
    static = [stray_field(t.law, m) .+ (μ₀ * t.law.saturation) .* (1 .- own) .* m .- tesla .* B for (m, own, B) in zip(start, coupling.own, seen)]
    stray = StaticStrayField(to_device(backend, static), to_device(backend, coupling.own), coupling.reaction)
    last_d = grid isa YeeGrid ? device_zeros(backend, T, n) : nothing
    opt_d = optical_field_for(number, ctx)
    uniform = detect_uniform_yee_magnet(grid, cells, coupling)
    dev_ops = KernelOps(device_view(backend, (; carried, last = last_d, normal = coupling.normal, site = coupling.site,
                                              axis = coupling.axis, gather = coupling.gather, spread = coupling.spread,
                                              stray, optical = opt_d)))
    return DynamicLLGState(t, cells, spins, coupling, carried, last_d, stray,
                           opt_d, uniform, dev_ops, volume, M_s,
                           make_kernel(follow_magnetization!, backend, wg),
                           make_kernel(follow_magnetization_uniform!, backend, wg),
                           make_kernel(remember_values!, backend, wg),
                           FieldMeans(coupling.ranks, length(number), backend),
                           t.initial isa SpinState ? t.initial.steps : 0)
end

"The mean over each cell of the magnetization `carried` (on the host) that counts as part of B."
function seen_magnetization(c::MagnetCoupling, carried)
    first, col, weight, normal = Array(c.gather.first), Array(c.gather.col), Array(c.gather.weight), Array(c.normal)
    mean(r) = sum(weight[k] * normal[col[k]] * carried[col[k]] for k in first[r]:first[r + 1]-1; init = 0.0)
    means = all_sum(c.ranks, [mean(r) for r in 1:length(first)-1])
    return [ntuple(a -> means[a + 3 * (i - 1)], 3) for i in eachindex(c.number)]
end

check_time_step(s::DynamicLLGState, ws) =
    check_turn(s.term.law, s.grid, s.spins.links !== nothing, si(ws.units, time_step(ws), Time()))

"The directions of m at the start, in the order of the cells `number`."
function first_directions(t::DynamicLLG, grid::MagneticCells, number, N)
    t.initial isa NTuple{3,Float64} && return fill(t.initial, length(number))
    t.initial isa SpinState && return directions_from(t.initial, t.medium, grid, number)
    return [direction(t.initial(cell_centre(grid, c)[1:N]...), "the initial magnetization") for c in number]
end

provided(s::DynamicLLGState) = (; magnetization = s.spins.shown)
magnet_columns(s::DynamicLLGState) = CellColumns(s.grid, Dict(c => i for (i, c) in enumerate(s.coupling.number)), s.term.medium, nothing)

# On a Yee grid H and m are known half a step before and after E, and the term completes the step of H. On a mesh it follows the Runge–Kutta
# stages, in which m rests.
runs_at(s::DynamicLLGState, ::HStep) = s.last !== nothing
runs_at(s::DynamicLLGState, ::EndStep) = s.last === nothing

apply_term!(s::DynamicLLGState, ws, ::HStep, info) = turn_with_field!(s, ws, ws.H, ws.H, info.dt)
function apply_term!(s::DynamicLLGState, ws, ::EndStep, info)
    turn_with_field!(s, ws, sampled_fields(ws), ws.q, info.dt)
    ws.steps === nothing && fill_halo!(ws)                            # the elements of other ranks see the new H; ADER_LTS gets it for its next step
    forget_sample!(ws)
    return nothing
end

"A step of m in the field `seen`, and the new m into the `H` of the simulation."
function turn_with_field!(s::DynamicLLGState, ws, seen, H, dt)
    d = s.dev_ops.data
    tesla = unit_scale(ws.units, FluxDensity())
    s.steps += 1
    GC.@preserve s ws seen H begin
        if s.uniform !== nothing
            light = UniformLightField(device_view(ws.backend, seen), d.carried, d.last, s.uniform, tesla)
            advance!(s.spins, light, d.stray, d.optical, si(ws.units, dt, Time()), s.steps)
            s.follow_uniform!(H, d.carried, d.last, s.spins.dev_ops.data.m, s.uniform, s.M_s; ndrange = length(s.coupling.site))
        else
            light = LightField(device_view(ws.backend, seen), d.carried, d.normal, d.last, d.site, d.gather, tesla)
            advance!(s.spins, means_on_ranks(s.means, light, ws.backend), d.stray, d.optical, si(ws.units, dt, Time()), s.steps)
            s.follow!(H, d.carried, d.last, s.spins.dev_ops.data.m, d.site, d.axis, d.spread, s.M_s; ndrange = length(s.coupling.site))
        end
    end
    return nothing
end

refresh_term!(s::DynamicLLGState, ws) = remember_field!(s, ws)
remember_field!(s::DynamicLLGState, ws::YeeWorkspace) = (s.remember!(s.last, ws.H, s.coupling.site; ndrange = length(s.last)); nothing)
remember_field!(s::DynamicLLGState, ws) = nothing

"""
The energy of the magnet: that of its `energies` and of its static stray field, and what the field in the magnet holds more than the values of H show,
½ ∫ (M² − M·⟨M⟩) dV for the components in the first case of [`MagnetCoupling`](@ref). What the light and the heat bath give to
the magnet through their fields counts as negative dissipation.
"""
function term_energetics(s::DynamicLLGState, ws, box)
    inside = magnet_inside(s, ws, box)                                # all ranks have the whole magnet, and the first one reports it
    inside || return (; stored = 0.0, dissipated = 0.0)
    (; law) = s.term
    V, unit = s.coupling.volume, unit_scale(ws.units, EnergyDensity())
    seen, stored = seen_magnetization(s.coupling, Array(s.carried)), 0.0
    is_first(s.coupling.ranks) || return (; stored = 0.0, dissipated = 0.0)
    m, stray, lost, links = Array(s.spins.m), Array(s.stray.field), Array(s.spins.lost), host_links(s.spins.links)
    for c in eachindex(m)
        F = cell_energy(law, links, m, c) - law.saturation * dot3(m[c], stray[c])
        stored += V[c] * (F / unit + s.M_s * dot3(m[c], s.M_s .* (1 .- s.coupling.own[c]) .* m[c] .- seen[c]) / 2)
    end
    return (; stored, dissipated = sum(V .* lost) / unit)
end
host_links(::Nothing) = nothing
host_links(l::CellLinks) = CellLinks(Array(l.cell), Array(l.share), l.width)

"Whether the region of a balance holds the whole magnet (true) or none of it (false)."
function magnet_inside(s::DynamicLLGState, ws, box)
    weights, ranks = site_weights(s, ws, box), s.coupling.ranks
    all_ranks(ranks, all(==(1), weights)) && return true
    all_ranks(ranks, all(==(0), weights)) && return false
    throw(ArgumentError("the region of an EnergyLedger cuts the magnet of the DynamicLLG: take all of it, with a cell around it, or leave it out"))
end
function site_weights(s, ws::YeeWorkspace, box)
    place, box = CartesianIndices(ws.H), all_sites(box)
    return [(I = Tuple(place[i]); box_weight(box, :H, I[4], I[1:3])) for i in Array(s.coupling.site)]
end
function site_weights(s, ws, region)
    place = CartesianIndices(ws.q)
    return [region.inside[Tuple(place[i])[3]] ? 1 : 0 for i in Array(s.coupling.site)]
end
