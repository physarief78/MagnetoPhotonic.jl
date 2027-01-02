# Ports on a Yee grid (ports/guided_modes.jl).
#
# Along its axis a, with cells of the width Δ, a guide does not change. Its modes at the angular
# frequency ω are solutions of the grid's own equations that gain the factor λ = e^{iβΔ} from
# one cell to the next. With Ω = 2 sin(ωΔt/2)/Δt and the differences of the grid in ∇ they satisfy
#
#     ∇ × E = iΩ H,    ∇ × H = −iΩ ε E,    so    ∇ × ∇ × E − Ω² ε E = 0 .
#
# Only the differences along a join a cell to the next and to the last one. That leaves a
# quadratic eigenvalue problem, (A₋/λ + A₀ + A₊λ) E = 0, for the values of E in one cell. The
# trapezoidal rule gives the poles the response that they have in the continuum at the frequency
# W = 2 tan(ωΔt/2)/Δt, so ε = ε∞ + Σ f χ(W).
#
# A magnetization turns the currents of the poles after each step (terms/voigt_gyrotropy.jl). They join
# the unknowns: with K w = ω_c m × w on the octants of the cells and w the current halfway through the turn,
#
#     ∇ × H = −iΩ [ε E + Σ f (i/W) J],          J = (1 + iW (Δt/2)² K) w,
#     (γ + iω₀²/W) J − (iW + K) w = (S − iW S₁) E .
#
# This takes tan(θ/2) = θ/2 for the angle θ = ω_c |m| Δt of one step. All else is exact for the scheme,
# so a mode that enters a uniform guide leaves nothing behind it.
#
# In the grid too the sum of (E × H′ − E′ × H) · â over the sites of a plane, with E at its nodes and H
# at the half nodes on one side, does not depend on the plane (H′, E′: a solution for −m). It
# measures the amplitude of one mode in any field.

"""
    PortTurn

A pole current in a port that the magnetization turns: `site`, the unknown of E at its place, the
`fill` of its medium there, the `pole` of the medium, and its `partners` as (current, cells along the axis, factor):
(K w)ᵢ = ω_c Σ factor × w of the partner.
"""
struct PortTurn
    site::Int
    fill::Float64
    pole::NamedTuple{(:S, :S₁, :ω₀², :γ, :ω_c),NTuple{5,Float64}}
    partners::Vector{Tuple{Int,Int,Float64}}
end

"""
    YeePortSection

A port on a Yee grid. The nodes of its plane are `range[1]` × `range[2]` along the axes `across`, N in all,
and every field is kept as N × 3 values at the places of the components with these indices.

- `node`: the plane of the port along its axis; `Δ`: the width of the cells there;
- `closed`: whether E along the port vanishes at the ends of each range, or the range goes around a periodic axis;
  `open`: which of these ends have no conductor of the scene;
- `site`: the place among the N × 3 values of each unknown value of E;
- `curl`: C₀ and C₁ of ∇ × E = (C₀ + C₁λ) E; `curlcurl`: the parts of ∇ × ∇ × with 1/λ, 1 and λ. At
  the sites that the subpixel smoothing couples, the latter holds ε̃∞⁻¹ ∇ × ∇ ×;
- `eps_inf`: ε∞ at each unknown; `fill`: the fractions of the media there, for their poles;
- `turns`: the [`PortTurn`](@ref)s, if the medium is magnetized;
- `area`: that of each site of E across the guide, with the H next to it.
"""
struct YeePortSection <: PortSection
    port::ModePort
    node::Int
    across::NTuple{2,Int}
    range::NTuple{2,UnitRange{Int}}
    closed::NTuple{2,Bool}
    open::NTuple{2,NTuple{2,Bool}}
    Δ::Float64
    dt::Float64
    site::Vector{Int}
    curl::NTuple{2,SparseMatrixCSC{Float64,Int}}
    curlcurl::NTuple{3,SparseMatrixCSC{Float64,Int}}
    eps_inf::Vector{Float64}
    fill::SparseMatrixCSC{Float64,Int}
    turns::Vector{PortTurn}
    area::Matrix{Float64}
    place::NTuple{2,NTuple{2,Vector{Float64}}}      # of the half nodes and the nodes along the axes across
    media::Vector{Medium}
    used::Vector{Int}
    magnetization::NTuple{3,Float64}
    units::OpticalUnits
end

used_media(s::YeePortSection) = s.used

"Which of the two axes across the guide t is."
place_across(s::YeePortSection, t) = t == s.across[1] ? 1 : 2

"""
    port_context(port, grid, ctx) -> ctx

The scene around the plane of a port on a grid that holds the whole plane. A rank paints the cells next to the plane once more, since its own part
of the grid may hold only some of them.
"""
function port_context(port::ModePort, grid::YeeGrid, ctx)
    grid.part === nothing && return merge((; ctx...), (; grid))
    D, a, subpixel = dimension(grid), port.axis, grid.part.settings.subpixel
    layer = a ≤ D ? layer_grid(grid, a, nearest_node(whole(grid).axes[a], port.position)) : grid
    raster = rasterize(ctx.model.scene, layer; normals = subpixel isa AnisotropicSubpixel)
    return merge((; ctx...), (; grid = layer, raster, material = YeeMaterial(raster, layer, CPU(), Float64, subpixel)))
end

YeePortSection(port::ModePort, grid::YeeGrid, ctx) = YeePortSection(port, port_context(port, grid, ctx))

function YeePortSection(port::ModePort, ctx)
    (; raster, material, units, model) = ctx
    layer, grid = ctx.grid, whole(ctx.grid)
    D = dimension(grid)
    check_port(port, model, grid, ntuple(t -> grid.axes[t].periodic, D))
    a, across = port.axis, ((2, 3), (1, 3), (1, 2))[port.axis]
    ax, axes_across = grid.axes[a], map(t -> grid.axes[t], across)
    g = nearest_node(ax, port.position)
    all(i -> 2 ≤ i ≤ ncells(ax) && !inside_cpml(model, grid, a, ax.nodes_si[i]), (g - 1, g + 1)) || throw(ArgumentError(
        "the $port touches an absorbing layer or the end of the scene: keep it at least two cells away"))
    Δ = ax.widths[g]
    isapprox(ax.widths[g - 1], Δ; rtol = 1e-9) || throw(ArgumentError("the $port needs cells of the same width along the guide on its two sides"))
    ends = map(t -> port_range(port, model, grid, t), across)
    range, closed, open = map(first, ends), map(e -> e[2], ends), map(last, ends)
    N = map(length, range)

    # The unknowns: E at the sites that are not on a wall or at the edge of the port. Site k of the port, `shift`
    # cells further along the guide, has the place `index(k, shift)` in the grid.
    inner(c, J) = all(i -> !closed[i] || (across[i] == c || J[i] > 1) && J[i] < N[i], 1:2)
    places = [(u, v, c) for c in 1:3 for v in 1:N[2] for u in 1:N[1] if inner(c, (u, v))]
    site = [LinearIndices((N..., 3))[J...] for J in places]
    here = g - offset_of(layer)[a]
    index(k, shift = 0) = ((u, v, c) = places[k]; (place(a, here + shift, range[1][u], range[2][v])..., c))
    fills = port_fills(port, raster, index, eachindex(site))
    used = sort!(unique(Int(id) for f in fills for (id, _) in f))

    # The curl in one cell, (∇ × F)_c = Σ ε_{ctm} ∂ₜF_m, from the matrices of ∂ₜ. Along the guide the values in the
    # next (last) cell are λ (1/λ) times those in this one.
    one_, none = sparse(1.0I, prod(N), prod(N)), spzeros(prod(N), prod(N))
    chosen = sparse(eachindex(site), site, 1.0, length(site), 3prod(N))
    curl(∂) = reduce(vcat, reduce(hcat, c == m ? none : levi_civita(c, 6 - c - m, m) .* ∂[6 - c - m] for m in 1:3) for c in 1:3)
    ∂(along, in_port) = [t == a ? along .* one_ : in_port[t == across[1] ? 1 : 2] for t in 1:3]
    (up₁, down₁), (up₂, down₂) = map(port_differences, axes_across, range, closed)
    in_plane(∂₁, ∂₂) = (kron(sparse(1.0I, N[2], N[2]), ∂₁), kron(∂₂, sparse(1.0I, N[1], N[1])))
    C₀, C₁ = curl(∂(-1 / Δ, in_plane(up₁, up₂))) * chosen', curl(∂(1 / Δ, (none, none))) * chosen'
    D₀, D₋ = chosen * curl(∂(1 / Δ, in_plane(down₁, down₂))), chosen * curl(∂(-1 / Δ, (none, none)))
    smooth = smoothing_rows(material.tensor, raster, [index(k) for k in eachindex(site)])
    curlcurl = map(m -> dropzeros!(smooth * m), (D₋ * C₀, D₀ * C₀ + D₋ * C₁, D₀ * C₁))

    class = Array(material.class[place(a, here:here, range...)..., :])
    eps_inf = [material.eps_inf[class[place(a, 1, u, v)..., c]] for (u, v, c) in places]
    poles = [(k, id, f) for (k, list) in enumerate(fills) for (id, f) in list if is_dispersive(raster.media[id])]
    fill = sparse_matrix(poles, length(site), length(raster.media))

    half = map((x, r) -> [i ≤ ncells(x) ? x.widths[i] : 0.0 for i in r], axes_across, range)
    node = map((x, r) -> [dual_width(x, i) for i in r], axes_across, range)
    area = zeros(prod(N), 3)
    area[:, across[1]], area[:, across[2]] = kron(node[2], half[1]), kron(half[2], node[1])
    at = map((x, r) -> ([half_node(x, min(i, ncells(x))) for i in r], x.nodes[r]), axes_across, range)

    s = YeePortSection(port, g, across, range, closed, open, Δ, grid.dt, site, (C₀, C₁), curlcurl, eps_inf, fill, PortTurn[], area, at,
                       raster.media, used, port_magnetization(model, raster.media[used], port), units)
    is_reciprocal(s) || append!(s.turns, port_turns(s, layer, ctx, index, fills))
    return s
end

"The n × m matrix of numbers T with the entries (row, column, value) of a list; equal places add up."
sparse_matrix(list, n, m, T = Float64) = sparse(Int[e[1] for e in list], Int[e[2] for e in list], T[e[3] for e in list], n, m)

"""
    port_range(port, model, grid, t) -> (range, closed, open)

The nodes of a port along the axis t across the guide; whether they are `closed`, so that E along the port vanishes
at both ends, or go around a periodic axis; and which of the two ends of a closed range are `open`: no conductor
of the scene lies there.
"""
function port_range(port::ModePort, model, grid::YeeGrid{D}, t::Int) where {D}
    ax = grid.axes[t]
    x, n = ax.nodes_si, ncells(ax)
    t > D && return 1:n, false, (false, false)
    i = count(!=(port.axis), 1:t)
    from, to = port.window === nothing ? (0.0, x[end]) : (port.window[1][i], port.window[2][i])
    ax.periodic && from ≤ 0 && to ≥ x[end] && return 1:n, false, (false, false)
    lo, hi = argmin(abs.(x .- from)), min(argmin(abs.(x .- to)), nsites(ax))
    while lo < hi && inside_cpml(model, grid, t, x[lo])
        lo += 1
    end
    while lo < hi && inside_cpml(model, grid, t, x[hi])
        hi -= 1
    end
    hi - lo ≥ 2 || throw(ArgumentError("the $port is thinner than two cells along :$(AXIS_NAMES[t])"))
    return lo:hi, true, (ax.periodic || lo > 1, ax.periodic || hi ≤ n)
end

"""
    port_differences(ax, r, closed) -> (up, down)

∂ₜ along an axis across the guide, at the nodes r of a port: `up` at the half nodes from values at the nodes, and
`down` at the nodes from values at the half nodes. Around a periodic axis the first node follows the last one.
"""
function port_differences(ax::YeeAxis, r, closed)
    n = length(r)
    steps = [(i, i < n ? i + 1 : 1) for i in 1:(closed ? n - 1 : n)]                # from node i to the next one
    up = [(i, j, sign / ax.widths[r[i]]) for (i, next) in steps for (j, sign) in ((next, 1.0), (i, -1.0))]
    down = [(next, j, sign / dual_width(ax, r[next])) for (i, next) in steps for (j, sign) in ((next, 1.0), (i, -1.0))]
    return sparse_matrix(up, n, n), sparse_matrix(down, n, n)
end

"""
    port_fills(port, raster, index, unknowns) -> Vector

The media at each unknown of a port, as `site_fills` gives them. `index(k, shift)` is the site of
unknown k, `shift` cells further along the guide. Throws an `ArgumentError` where the guide changes there.
"""
function port_fills(port, raster::Raster, index, unknowns)
    linear = LinearIndices(raster.pure)
    name(fills) = join((raster.media[id].name for (id, _) in fills), " and ")
    return map(unknowns) do k
        here = linear[index(k)...]
        fills = site_fills(raster, here)
        for shift in (index(k)[4] == port.axis ? (-1,) : (-1, 1))
            s = linear[index(k, shift)...]
            raster.pure[s] == raster.pure[here] != 0 && continue
            other = site_fills(raster, s)
            length(other) == length(fills) && all(((x, y),) -> x[1] == y[1] && abs(x[2] - y[2]) < 1e-9, zip(fills, other)) || throw(ArgumentError(
                "the guide changes at the $port: $(name(shift < 0 ? other : fills)) lies on one side and $(name(shift < 0 ? fills : other)) on the other"))
        end
        fills
    end
end

"The rows that multiply ∇ × ∇ × in a port: ε̃∞⁻¹ at the sites of a [`SubpixelTensor`](@ref), 1 elsewhere."
smoothing_rows(::Nothing, raster, sites) = sparse(1.0I, length(sites), length(sites))
function smoothing_rows(t::SubpixelTensor, raster, sites)
    linear, h = LinearIndices(raster.pure), t.host
    unknown = Dict(linear[I...] => k for (k, I) in enumerate(sites))
    entries = Tuple{Int,Int,Float64}[]
    for (k, I) in enumerate(sites)
        i = searchsortedfirst(h.site, linear[I...])
        i ≤ length(h.site) && h.site[i] == linear[I...] || (push!(entries, (k, k, 1.0)); continue)
        push!(entries, (k, k, h.diag[i]))
        for e in h.first[i]:h.first[i + 1]-1
            j = get(unknown, h.site[h.col[e]], 0)
            j == 0 || push!(entries, (k, j, real(h.value[e])))
        end
    end
    return sparse_matrix(entries, length(sites), length(sites))
end

"The pole currents of a port that the magnetization turns."
function port_turns(s::YeePortSection, grid::YeeGrid, ctx, index, fills)
    (; raster, units, model) = ctx
    T₀, linear = unit_scale(units, Time()), LinearIndices(raster.pure)
    # The entries of the magnets at the sites of the port, and of the same sites one cell further on both sides.
    list = [(k, shift, id, f) for shift in (0, -1, 1) for (k, fill) in enumerate(fills) for (id, f) in fill if is_gyrotropic(raster.media[id])]
    places = [index(k, shift) for (k, shift, _, _) in list]
    entries = PoleEntries(collect(eachindex(list)), [Int(id) for (_, _, id, _) in list], places,
                          [f * site_volume(grid, :E, I[4], I[1:3]) for ((_, _, _, f), I) in zip(list, places)],
                          Dict((linear[I...], Int(id)) => i for (i, ((_, _, id, _), I)) in enumerate(zip(list, places))))
    first, partner, weights = turning_pairs(entries, OctantMedia(model.scene, grid, raster), UniformColumns(s.magnetization), Float64)
    value(p) = sum(weights.weight[k] * s.magnetization[weights.col[k]] for k in weights.first[p]:weights.first[p + 1]-1)
    # Each pole of each entry of this cell is an unknown.
    here = count(l -> l[2] == 0, list)
    poles = [[(; S = p.S * T₀^2, S₁ = p.S₁ * T₀, ω₀² = p.ω₀² * T₀^2, γ = p.γ * T₀, ω_c = gyration(law) * T₀)
              for law in raster.media[id].poles if !iszero(gyration(law)) for p in (pole_parameters(law),)] for (_, _, id, _) in list[1:here]]
    before = cumsum([0; length.(poles)])
    return [PortTurn(list[i][1], list[i][4], pole, [(before[mod1(partner[p], here)] + j, list[partner[p]][2], value(p)) for p in first[i]:first[i + 1]-1])
            for i in 1:here for (j, pole) in enumerate(poles[i])]
end

"The frequencies that the differences in time make of ω: Ω in Maxwell's equations and W in the poles."
grid_frequencies(dt::Real, ω) = 2 * sin(ω * dt / 2) / dt, 2 * tan(ω * dt / 2) / dt
grid_frequencies(s::YeePortSection, ω) = grid_frequencies(s.dt, ω)

"ε at each unknown of a port for the frequency W of the poles, without those poles for which `skip(pole)`."
function port_permittivity(s::YeePortSection, W; skip = _ -> false)
    χ(law) = skip(law) ? 0.0im : susceptibility(law, W * unit_scale(s.units, Rate()))
    return s.eps_inf .+ s.fill * [sum(χ, md.poles; init = 0.0im) for md in s.media]
end

"""
    port_pencil(s, ω, sense) -> (A₋, A₀, A₊)

The matrices of (A₋/λ + A₀ + A₊λ) x = 0 at the frequency ω, for the magnetization times `sense` = ±1. The
unknowns x are the values of E, then the turning currents w.
"""
function port_pencil(s::YeePortSection, ω, sense)
    (Ω, W), h, n = grid_frequencies(s, ω), s.dt / 2, length(s.site)
    ε = port_permittivity(s, W; skip = law -> !isempty(s.turns) && !iszero(gyration(law)))
    entries = ntuple(_ -> Tuple{Int,Int,ComplexF64}[], 3)                      # of A₋, A₀ and A₊
    append!(entries[2], ((k, k, -Ω^2 * ε[k]) for k in 1:n))
    for (i, t) in enumerate(s.turns)
        (; S, S₁, ω₀², γ, ω_c) = t.pole
        loss = γ + im * ω₀² / W
        push!(entries[2], (t.site, n + i, -Ω^2 * t.fill * im / W), (n + i, n + i, loss - im * W), (n + i, t.site, -(S - im * W * S₁)))
        for (j, shift, factor) in t.partners
            K = sense * ω_c * factor
            push!(entries[2 + shift], (t.site, n + j, Ω^2 * t.fill * h^2 * K), (n + i, n + j, (loss * im * W * h^2 - 1) * K))
        end
    end
    total = n + length(s.turns)
    return map((list, m) -> sparse_matrix(list, total, total, ComplexF64) + sparse(findnz(m)..., total, total), entries, s.curlcurl)
end

"""
    even_pencil(s, ω) -> (M₀, M₂)

The matrices of (M₀ + K² M₂) x = 0 at the frequency ω, with K = 2 sin(βΔ/2)/Δ. Without a magnetization β and −β
belong together, and with the fields taken to the plane of the port the differences along the guide are iK.
The unknowns x are E across the guide and E along it divided by iK. Without loss the matrices are real.
"""
function even_pencil(s::YeePortSection, ω)
    (Ω, W), Δ = grid_frequencies(s, ω), s.Δ
    ε = port_permittivity(s, W)
    along = Diagonal([cld(l, size(s.area, 1)) == s.port.axis ? 1.0 : 0.0 for l in s.site])
    across, (_, C₀, C₊) = I - along, s.curlcurl
    M₀ = across * (C₀ + 2C₊) * across + Δ * along * C₊ * across + along * C₀ * along
    M₂ = -Δ^2 * across * C₊ * across - Δ * across * C₀ * along
    E² = sparse(Diagonal(Ω^2 .* (all(isreal, ε) ? real(ε) : ε)))
    return dropzeros!(M₀ - E²), dropzeros!(eltype(E²).(M₂))
end

"Whether two ports cut the same guide and look for the same modes: at the frequency ω they have the same matrices."
function same_guide(s::YeePortSection, t::YeePortSection, ω)
    key(p) = (p.port.axis, p.port.modes, p.port.index, p.closed, p.site)
    return key(s) == key(t) && s.area[s.site] ≈ t.area[t.site] && all(((A, B),) -> isapprox(A, B; rtol = 1e-12), zip(port_pencil(s, ω, 1), port_pencil(t, ω, 1)))
end

"The wavenumber on cells of the width Δ of a wave with K = 2 sin(βΔ/2)/Δ."
function grid_wavenumber(s::YeePortSection, K)
    abs(K) * s.Δ < 2 || throw(ArgumentError("the grid is too coarse for the $(s.port): it needs more than three cells per wavelength in the medium"))
    return 2 * asin(K * s.Δ / 2) / s.Δ
end

function mode_solutions(s::YeePortSection, ω, direction, near)
    Ω = first(grid_frequencies(s, ω))
    ε = [permittivity(s.media[i], ω * unit_scale(s.units, Rate())) for i in s.used]
    index = s.port.index
    index === nothing && (index = core_index(s.port, ε))
    # A little beyond the target, where the matrix is regular even if the target is the β of a mode.
    σ = (1 + 1e-3) * (near === nothing ? direction * grid_wavenumber(s, index * Ω) : near)
    # Each value of E across the guide belongs to one wave in each direction.
    waves = count(>(0), view(vec(s.area), s.site))
    if is_reciprocal(s)
        # The mirror images of the modes are their duals.
        a, modes = s.port.axis, even_solver(s, ω, σ)
        return wanted -> (found = modes(wanted); (found, [(β, mirrored(E, a), mirrored(H, a, -1), e) for (β, E, H, e) in found])), waves
    end
    # The duals are the modes that run the other way for the magnetization −m.
    forward, backward = mode_solver(s, ω, σ, 1), mode_solver(s, ω, -σ, -1)
    return wanted -> (forward(wanted), [(-β, E, H, e) for (β, E, H, e) in backward(wanted)]), 2waves
end

"The function that finds the solutions with β nearest to σ, as (β, E, H, 0), for the magnetization times `sense`."
function mode_solver(s::YeePortSection, ω, σ, sense)
    λ₀, (A₋, A₀, A₊) = exp(im * σ * s.Δ), port_pencil(s, ω, sense)
    Q₂ = λ₀ .* A₊
    Q₀, Q₁ = lu(A₋ ./ λ₀ .+ A₀ .+ Q₂), A₀ .+ 2 .* Q₂                          # for λ = λ₀ (1 + δ)
    return function (wanted)
        δ, U = nearest_modes(x -> Q₀ \ x, Q₁, Q₂, wanted)
        return map(eachindex(δ)) do j
            β = σ - im * log(1 + δ[j]) / s.Δ
            (β, port_field(s, U[eachindex(s.site), j], β, first(grid_frequencies(s, ω)))..., 0.0)
        end
    end
end

"The same without a magnetization, from the [`even_pencil`](@ref)."
function even_solver(s::YeePortSection, ω, σ)
    M₀, M₂ = even_pencil(s, ω)
    K₀² = (2 * sin(σ * s.Δ / 2) / s.Δ)^2
    eltype(M₀) <: Real && (K₀² = real(K₀²))
    Q₀ = lu(M₀ + K₀² * M₂)
    along = cld.(s.site, size(s.area, 1)) .== s.port.axis
    return function (wanted)
        δ, U = nearest_modes(x -> Q₀ \ x, M₂, wanted)
        return map(eachindex(δ)) do j
            β = 2 * asin(sqrt(complex(K₀² + δ[j])) * s.Δ / 2) / s.Δ
            abs(β + σ) < abs(β - σ) && (β = -β)
            x = complex(U[:, j])
            x[along] .*= 2im * sin(β * s.Δ / 2) / s.Δ * exp(im * β * s.Δ / 2)      # E along the guide at its own places
            (β, port_field(s, x, β, first(grid_frequencies(s, ω)))..., 0.0)
        end
    end
end

"E and H of a mode, N × 3 × 1, taken to the plane of the port, from the unknown values of E."
function port_field(s::YeePortSection, x, β, Ω)
    N, back = size(s.area, 1), exp(-im * β * s.Δ / 2)                          # from the half nodes to the plane
    E, H = zeros(ComplexF64, N, 3, 1), zeros(ComplexF64, N, 3, 1)
    E[s.site] = x
    H .= reshape((s.curl[1] * x .+ exp(im * β * s.Δ) .* (s.curl[2] * x)) ./ (im * Ω), N, 3, 1)
    E[:, s.port.axis, 1] .*= back
    foreach(t -> H[:, t, 1] .*= back, s.across)
    return E, H
end

# A port sees the fields just outside the device: H at the half nodes next to its plane, and E at the nodes
# behind them. There a wave e^{iβx} has the factors p and p² with p = `outside(s, β)`.
outside(s::YeePortSection, β) = exp(-im * β * s.port.direction * s.Δ / 2)

"Σ (E × H) · â over the sites of a port, or the given parts of it."
function port_sum(s::YeePortSection, E, H; pairs = ((1, 2, 1), (2, 1, -1)))
    along(i) = mod1(s.port.axis + i, 3)
    return sum(sign * sum(s.area[l, along(c)] * E[l, along(c), 1] * H[l, along(d), 1] for l in axes(s.area, 1)) for (c, d, sign) in pairs)
end

reaction(s::YeePortSection, (β, E, H, _), (β′, E′, H′, _); kwargs...) =
    port_sum(s, E, H′; kwargs...) / outside(s, β′) - port_sum(s, E′, H; kwargs...) * outside(s, β)

"The amplitude of a mode in E at the nodes one cell outside the plane of a port and H at the half nodes between."
function amplitude(s::YeePortSection, m::GuidedMode, E, H)
    w = amplitude_weights(s, m)
    return sum(w.E .* E) + sum(w.H .* H)
end

"The N × 3 weights of E and H in the amplitude of a mode: [(E, H′)/p − (E′, H)/p²] / own, with the sums of `port_sum`."
function amplitude_weights(s::YeePortSection, m::GuidedMode)
    p, along = outside(s, m.β), i -> mod1(s.port.axis + i, 3)
    own = port_sum(s, m.E, m.H′) * p - port_sum(s, m.E′, m.H) / p
    E, H = zeros(ComplexF64, size(s.area)), zeros(ComplexF64, size(s.area))
    for (c, d, sign) in ((1, 2, 1), (2, 1, -1)), l in axes(s.area, 1)
        E[l, along(c)] = sign * s.area[l, along(c)] * m.H′[l, along(d), 1] / (p * own)
        H[l, along(d)] = -sign * s.area[l, along(c)] * m.E′[l, along(c), 1] / (p^2 * own)
    end
    return (; E, H)
end

# Both modes with all their fields in the plane, so that the phase does not depend on the direction of the port.
overlap(s::YeePortSection, m::GuidedMode, x::GuidedMode) =
    (port_sum(s, x.E, m.H′) - port_sum(s, m.E′, x.H)) / (port_sum(s, m.E, m.H′) - port_sum(s, m.E′, m.H))

"The power that an [`EnergyLedger`](@ref) counts: E × H* with H from both sides of the plane, and E at the times of H."
mode_power(s::YeePortSection, m::GuidedMode, ω) = real(port_sum(s, m.E, conj.(m.H)) * conj(cos(m.β * s.Δ / 2))) * cos(ω * s.dt / 2) / 2

port_area(s::YeePortSection) = sum(s.area) / 2

function peak_value(s::YeePortSection, m::GuidedMode)
    E = [m.E[l, t, 1] for l in axes(m.E, 1), t in s.across]
    # Of several places with the same field, take the first one along the axes across.
    J = CartesianIndices(length.(s.range))
    where_(I) = ntuple(i -> round(s.place[i][i == I[2] ? 1 : 2][J[I[1]][i]]; digits = 6), 2)
    return E[argmin(where_, findall(>(0.999 * maximum(abs, E)), abs.(E)))]
end

function edge_part(s::YeePortSection, m::GuidedMode)
    N = length.(s.range)
    ends = [(i, k) for i in 1:2 for (side, k) in ((1, 1:2), (2, N[i]-1:N[i])) if s.open[i][side]]
    return maximum((m.E, m.H)) do F
        strength = reshape(sqrt.(sum(abs2, view(F, :, :, 1); dims = 2)), N)
        maximum(maximum(selectdim(strength, i, k)) for (i, k) in ends; init = 0.0) / maximum(strength)
    end
end

function port_modes(ws::YeeWorkspace, port::ModePort, λ, direction)
    units, grid = ws.units, whole(ws.grid)
    s = YeePortSection(port, ws.grid, (; ws.raster, ws.material, units, ws.model))
    ω, D, N = 2π / internal(units, λ, Length()), dimension(grid), length.(s.range)
    scale_E, scale_H = mode_units(units, D)
    node(t, J) = grid.axes[t].nodes_si[t == port.axis ? s.node : (i = place_across(s, t); s.range[i][J[i]])]
    position = [node(t, Tuple(J)) for J in vec(CartesianIndices(N)), t in 1:D, _ in 1:1]
    return map(guided_modes(s, ω, direction; count = port.modes)) do m
        warn_unconfined(s, m)
        (; index = direction * m.β / ω, E = scale_E .* at_nodes(s, grid, m.E, :E), H = scale_H .* at_nodes(s, grid, m.H, :H), position)
    end
end

"The components of a field of a port, taken from the half nodes across the guide to the nodes. At a conductor they keep the value next to it."
function at_nodes(s::YeePortSection, grid::YeeGrid, F, field)
    N, out = length.(s.range), copy(F)
    for c in 1:3, (i, t) in enumerate(s.across)
        (field === :E) == (t == c) || continue
        ax, r = grid.axes[t], s.range[i]
        joined = !s.closed[i]
        values = reshape(out[:, c, 1], N)
        new = similar(values)
        for k in 1:N[i]
            j = k > 1 ? k - 1 : joined ? N[i] : 1
            k′ = joined ? k : min(k, N[i] - 1)
            Δ, Δ′ = ax.widths[r[j]], ax.widths[r[k′]]
            selectdim(new, i, k) .= (Δ′ .* selectdim(values, i, j) .+ Δ .* selectdim(values, i, k′)) ./ (Δ + Δ′)
        end
        out[:, c, 1] = vec(new)
    end
    return out
end
