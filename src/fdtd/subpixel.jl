# Anisotropic subpixel smoothing of ε∞: A. Farjadpour et al., Opt. Lett. 31, 2972 (2006);
# C. Kottke, A. Farjadpour and S. G. Johnson, Phys. Rev. E 77, 036611 (2008).

"""
    smoothed_inverse(ε₁, ε₂, f₁, n) -> K

The smoothed ε∞⁻¹ of a box holding the fraction f₁ of ε₁ and the rest of ε₂, with the unit
interface normal n (a 3-tuple):

    K = ⟨ε⁻¹⟩ n nᵀ + ⟨ε⟩⁻¹ (I − n nᵀ),

so E across the interface sees the harmonic mean of ε and E along it the arithmetic mean.
K is returned as a 3-tuple of rows.
"""
function smoothed_inverse(ε₁, ε₂, f₁, n)
    across = f₁ / ε₁ + (1 - f₁) / ε₂             # ⟨ε⁻¹⟩
    along = 1 / (f₁ * ε₁ + (1 - f₁) * ε₂)        # ⟨ε⟩⁻¹
    return ntuple(c -> ntuple(d -> (c == d ? along : 0.0) + (across - along) * n[c] * n[d], 3), 3)
end

"Off-diagonal parts of ε̃∞⁻¹ smaller than this are rounding and are dropped."
const TENSOR_TOL = 1e-12

"""
    SubpixelTensor

ε̃∞⁻¹ at the E sites where the anisotropic smoothing couples field components. At such a
site the curl update and the terms that change it (sources, boundaries) work with
ε∞⁻¹ = 1, so they add Δt(∇×H − J) to D = ε̃∞ E; at the end of the step
[`LinearMaxwell`](@ref) sets

    Eᵢ = Kᵢᵢ Dᵢ + Σⱼ Kᵢⱼ Dⱼ,

where j runs over the four nearest sites of each other component. A site i of component c
and a neighbour j of component d share kᵢⱼ = (Kᵢ[c, d] + Kⱼ[d, c]) / 2, and
Kᵢⱼ = kᵢⱼ (Vᵢ + Vⱼ) / 8Vᵢ with V the site volumes: Kᵢⱼ Vᵢ = Kⱼᵢ Vⱼ, so the scheme keeps the
exact energy Σ E·D V/2 at these sites. On a uniform grid Kᵢⱼ = kᵢⱼ / 4, Meep's average
of the four neighbours. Between the ends of a [`BlochPeriodic`](@ref) axis kᵢⱼ takes the phase of
the fields, e^{±ikL}, and kⱼᵢ = kᵢⱼ*.
"""
struct SubpixelTensor{I,A,V,W,S}
    site::I               # linear E index of each tensor site, increasing (device)
    diag::A               # Kᵢᵢ (device)
    first::I              # off-diagonal entries of site t: first[t]:first[t+1]-1 (device)
    col::I                # tensor site j of each entry (device)
    value::V              # Kᵢⱼ (device)
    host::@NamedTuple{site::Vector{Int}, diag::Vector{Float64}, first::Vector{Int}, col::Vector{Int},
                      value::Vector{W}, volume::Vector{Float64}}
    diagonal_sites::Int   # interface sites whose ε̃∞⁻¹ is diagonal: their class holds it
    shared::S             # with several ranks, what the products of the host need from the others
end

"The tensor sites of a rank: those it owns, with weight 1, and the exchange of values at the others."
struct SharedTensor{H}
    owned::Vector{Bool}
    halo::H
end
SharedTensor(::Nothing, grid, args...) = nothing
function SharedTensor(ranks::Ranks, grid, host, ::Type{W}) where {W}
    keys, _ = whole_sites(grid, host.site)
    owned = collect(Bool, owned_sites(grid, :E, host.site))
    needed = copy(owned)                                     # sites that an own one is coupled with
    for i in eachindex(owned), k in host.first[i]:host.first[i + 1]-1
        owned[i] && (needed[host.col[k]] = true)
    end
    place = CartesianIndices((array_size(whole(grid))..., 3))
    owner = [needed[i] ? owner_of(grid.part, Tuple(place[k])[1:3]) : 0 for (i, k) in enumerate(keys)]
    # The values at the ghost sites are those of the fields there, so they take the Bloch phase of the site.
    _, factor = whole_sites(grid, host.site)
    return SharedTensor(owned, entry_halo(ranks, keys, owned, owner, factor, [collect(eachindex(keys))], 1, W, CPU()))
end

ntensor(t::SubpixelTensor) = length(t.host.site)

"""
    YeeMaterial(raster, grid, backend, T, AnisotropicSubpixel())

Classes and tensor sites for the anisotropic smoothing. A mixed site of two non-dispersive
media with an interface normal gets ε̃∞⁻¹ from [`smoothed_inverse`](@ref). Where its
off-diagonal parts couple it to neighbours, it joins the [`SubpixelTensor`](@ref), with its
neighbours, in the class ε∞ = 1; where ε̃∞⁻¹ is diagonal (a flat interface along the grid),
its class holds 1/Kᵢᵢ. Sites holding a dispersive medium keep the volume average and never
join the tensor, so their pole currents stay local. The same holds for the sites of a
[`DesignRegion`](@ref), whose ε then follows from the density at the site alone.
"""
function YeeMaterial(r::Raster, grid::YeeGrid, backend, ::Type{T}, ::AnisotropicSubpixel) where {T}
    eps = [m.eps_inf for m in r.media]
    index = Dict{Float64,Int}()
    class_of(ε) = get!(index, ε) do
        push!(eps, ε)
        length(eps)
    end
    dispersive = [is_dispersive(m) for m in r.media]
    place, linear = CartesianIndices(r.pure), LinearIndices(r.pure)
    n, periodic = ncells(grid), periodic_axes(grid)

    # Sites that stay out of the tensor; isotropic classes; the tensor of each plain two-media interface site.
    separate = falses(size(r.pure))
    separate[r.design_site] .= true
    for s in eachindex(r.pure)
        id = r.pure[s]
        id != 0 && dispersive[id] && (separate[s] = true)
    end
    mixed_class = zeros(Int, length(r.mixed_site))
    tensor = Dict{Int,NTuple{3,NTuple{3,Float64}}}()
    for (m, s) in enumerate(r.mixed_site)
        entries = r.mixed_first[m]:r.mixed_first[m + 1]-1
        has_poles = any(dispersive[r.mixed_id[e]] for e in entries)
        has_poles && (separate[s] = true)
        if has_poles || r.mixed_normal[m] == (0.0, 0.0, 0.0)
            mixed_class[m] = class_of(sum(r.mixed_fill[e] * r.media[r.mixed_id[e]].eps_inf for e in entries))
        else
            ε₁, ε₂ = (r.media[r.mixed_id[e]].eps_inf for e in entries)
            tensor[s] = smoothed_inverse(ε₁, ε₂, r.mixed_plane_fill[m], r.mixed_normal[m])
        end
    end

    # Couplings between E_c at a tensor site and E_d at the four nearest sites of each
    # other component d: along c the nodes on both sides, along d the half nodes on both.
    pair = Dict{Tuple{Int,Int},all(ax -> ax.wrap == 1, grid.axes) ? Float64 : ComplexF64}()
    tensor_sites = sort!(collect(keys(tensor)))
    for s in tensor_sites
        I = place[s]
        c, J₀ = I[4], Tuple(I)[1:3]
        is_active_E(c, J₀, n, periodic) || continue
        for d in 1:3
            d == c && continue
            k = tensor[s][c][d]
            abs(k) > TENSOR_TOL || continue
            Nc, Nd = nsites(grid.axes[c]), nsites(grid.axes[d])
            for jc in (J₀[c], next_index(J₀[c], Nc)), jd in (prev_index(J₀[d], Nd), J₀[d])
                J = Base.setindex(Base.setindex(J₀, jc, c), jd, d)
                is_active_E(d, J, n, periodic) || continue
                j = linear[J..., d]
                separate[j] && continue
                w = (jc < J₀[c] ? grid.axes[c].wrap : 1) * (jd > J₀[d] ? conj(grid.axes[d].wrap) : 1)   # across the ends
                kw = valtype(pair)(k / 2 * w)
                key, kw = s < j ? ((s, j), kw) : ((j, s), conj(kw))
                pair[key] = get(pair, key, zero(kw)) + kw
            end
        end
    end
    filter!(p -> abs(last(p)) > TENSOR_TOL, pair)

    sites = sort!(unique!([s for key in keys(pair) for s in key]))
    position = Dict(s => t for (t, s) in enumerate(sites))
    volume = [(I = place[s]; site_volume(grid, :E, I[4], Tuple(I)[1:3])) for s in sites]
    rows = [Tuple{Int,valtype(pair)}[] for _ in sites]
    for ((i, j), k) in pair
        ti, tj = position[i], position[j]
        A = (volume[ti] + volume[tj]) / 8
        push!(rows[ti], (tj, k * A / volume[ti]))
        push!(rows[tj], (ti, conj(k) * A / volume[tj]))
    end
    foreach(row -> sort!(row; by = first), rows)

    # Classes: pure media, isotropic averages, diagonal tensors, and ε∞ = 1 for tensor sites.
    # Numbered in 32 bits and stored in 16 when they fit, since the E sweep reads the table at
    # every site.
    class = UInt32.(r.pure)
    for (m, s) in enumerate(r.mixed_site)
        mixed_class[m] > 0 && (class[s] = mixed_class[m])
    end
    in_tensor = falses(size(r.pure))
    in_tensor[sites] .= true
    diagonal_sites = 0
    for s in tensor_sites
        in_tensor[s] && continue
        class[s] = class_of(1 / tensor[s][place[s][4]][place[s][4]])
        diagonal_sites += 1
    end
    diag = [haskey(tensor, s) ? tensor[s][place[s][4]][place[s][4]] : 1 / eps[class[s]] for s in sites]
    unit = class_of(1.0)
    class[sites] .= unit
    stored_class = length(eps) ≤ typemax(UInt16) ? UInt16.(class) : class

    host = (site = sites, diag = diag, first = cumsum([1; length.(rows)]),
            col = [j for row in rows for (j, _) in row], value = valtype(pair)[v for row in rows for (_, v) in row], volume = volume)
    number = valtype(pair) <: Complex ? Complex{T} : T
    ranks = ranks_of(grid)
    t = !any_rank(ranks, !isempty(sites)) ? nothing :
        SubpixelTensor(to_device(backend, Int32.(host.site)), to_device(backend, T.(host.diag)),
                       to_device(backend, Int32.(host.first)), to_device(backend, Int32.(host.col)),
                       to_device(backend, number.(host.value)), host, diagonal_sites,
                       SharedTensor(ranks, grid, host, any(ax -> ax.wrap != 1, whole(grid).axes) ? ComplexF64 : Float64))
    return YeeMaterial(to_device(backend, stored_class), to_device(backend, T.(1 ./ eps)), eps, t)
end

# Dot products of vectors at the tensor sites, and the values at the sites of other ranks.
tensor_dot(::Nothing, a, b) = sum(real.(conj.(a) .* b))
tensor_dot(s::SharedTensor, a, b) = all_sum(s.halo.ranks, Float64(sum(real.(conj.(a) .* b) .* s.owned; init = 0.0)))
from_owners!(::Nothing, x) = x
from_owners!(s::SharedTensor, x) = (exchange_columns!(s.halo, reshape(x, 1, :), 1, CPU()); x)

# Products with the tensor, on the host in Float64: K x, and S x with the symmetric
# S = V^½ K V^-½, which has the eigenvalues of K.
function tensor_times(h, x; symmetric = false)
    return map(eachindex(h.site)) do i
        y = h.diag[i] * x[i]
        for k in h.first[i]:h.first[i + 1]-1
            j = h.col[k]
            y += h.value[k] * (symmetric ? sqrt(h.volume[i] / h.volume[j]) : 1.0) * x[j]
        end
        y
    end
end

"""
    tensor_spectrum(t; iterations = 400) -> (λmin, λmax)

The extreme eigenvalues of ε̃∞⁻¹ over the tensor sites, by power iteration (λmax) and power
iteration on λmax − K (λmin). The scheme is stable when λmin > 0 and courant ≤ 1/√λmax.
"""
function tensor_spectrum(t::SubpixelTensor; iterations = 400)
    h, shared = t.host, t.shared
    dot(a, b) = tensor_dot(shared, a, b)
    function largest(apply)
        x = number_type(shared, Float64)[1.0 + 0.1 * sin(i) for i in eachindex(h.site)]
        λ = 0.0
        for _ in 1:iterations
            y = apply(from_owners!(shared, x))
            λ = dot(x, y) / dot(x, x)
            x = y ./ sqrt(dot(y, y))
        end
        return λ
    end
    λmax = largest(x -> tensor_times(h, x; symmetric = true))
    λmin = λmax - largest(x -> λmax .* x .- tensor_times(h, x; symmetric = true))
    return λmin, λmax
end

"""
    tensor_solve(t, E) -> D

D with ε̃∞⁻¹ D = E at the tensor sites: conjugate gradients on the symmetric system
V K D = V E, preconditioned by its diagonal, to a relative residual of 10⁻¹⁴.
"""
function tensor_solve(t::SubpixelTensor, E::Vector)
    h, shared = t.host, t.shared
    b = h.volume .* E
    iszero(tensor_dot(shared, b, b)) && return zero(E)
    dot(a, c) = tensor_dot(shared, a, c)
    M(x) = h.volume .* tensor_times(h, from_owners!(shared, x))
    P = 1 ./ (h.volume .* h.diag)
    x = E ./ h.diag
    r = b .- M(x)
    z = P .* r
    p = copy(z)
    rz = dot(r, z)
    for _ in 1:10_000
        sqrt(dot(r, r)) ≤ 1e-14 * sqrt(dot(b, b)) && break
        q = M(p)
        α = rz / dot(p, q)
        x .+= α .* p
        r .-= α .* q
        z = P .* r
        rz, rz_old = dot(r, z), rz
        p = z .+ (rz / rz_old) .* p
    end
    return from_owners!(shared, x)
end
number_type(::Nothing, T) = T
number_type(s::SharedTensor, T) = eltype(eltype(s.halo.sent)) <: Complex ? Complex{T} : T

"""
    check_tensor_box(t, box, grid, units)

Throw an `ArgumentError` if a balance box weighs two coupled tensor sites differently: the
energy Σ E·D V/2 of a box is exact only when its faces keep clear of the couplings.
"""
function check_tensor_box(t::SubpixelTensor, box::BalanceBox, grid::YeeGrid{N}, units) where {N}
    h, box, ranks = t.host, all_sites(box), ranks_of(grid)
    place = CartesianIndices((array_size(grid)..., 3))
    weight(s) = (I = place[s]; box_weight(box, :E, I[4], Tuple(I)[1:3]))
    cut = findfirst(i -> any(k -> weight(h.site[i]) != weight(h.site[h.col[k]]), h.first[i]:h.first[i + 1]-1), eachindex(h.site))
    any_rank(ranks, cut !== nothing) && cut === nothing &&
        throw(ArgumentError("EnergyLedger: a face of the box cuts the smoothed sites of an interface; move the face at least one cell away from the interface"))
    if cut !== nothing
        I = place[h.site[cut]]
        r = site_position(grid, :E, I[4], Tuple(I)[1:3])
        where_ = join((string(AXIS_NAMES[a], " = ", format_length(si(units, r[a], Length()))) for a in 1:N), ", ")
        throw(ArgumentError("EnergyLedger: a face of the box cuts the smoothed sites of an interface near " *
                            "$where_; move the face at least one cell away from the interface"))
    end
    return nothing
end
check_tensor_box(::Nothing, box, grid, units) = nothing
