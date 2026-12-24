@doc raw"""
    NearToFarMonitor(; box, wavelengths, directions, field_domain = :total)
    NearToFarMonitor(; sphere, wavelengths, directions, field_domain = :total)
    NearToFarMonitor(; position, axis = :x, wavelengths, orders = nothing, field_domain = :total)

The light that leaves a structure, seen from far away. The spectra of the fields along a surface with
the outward normal **n**, taken as a [`FluxSpectrum`](@ref) takes them, are equivalent currents. Their
radiation integrals (J. A. Stratton and L. J. Chu, Phys. Rev. 56, 99 (1939)),

```math
\mathbf N = \oint \mathbf n × \tilde{\mathbf H}\, e^{-i \mathbf k·\mathbf r'} dA, \qquad
\mathbf L = -\oint \mathbf n × \tilde{\mathbf E}\, e^{-i \mathbf k·\mathbf r'} dA, \qquad \mathbf k = \frac{nω}{c_0} \hat{\mathbf d},
```

give the far field in the direction **d̂**. The medium on the surface, without poles, is taken to fill
everything outside it.

**A closed surface**, a `box = (from, to)` or with [`NodalDGTD`](@ref) a `sphere = (center, radius)`, around
all that radiates or scatters. With Z = Z₀/n,

```math
\tilde{\mathbf E}(r\hat{\mathbf d}) → \frac{e^{ikr}}{r} \mathbf f(\hat{\mathbf d}), \qquad
\mathbf f = \frac{ik}{4π} \left[ Z (\mathbf N - \hat{\mathbf d}\, \hat{\mathbf d}·\mathbf N) - \hat{\mathbf d} × \mathbf L \right],
```

in 3D, and e^{ikr}/√r with ik e^{iπ/4}/√(8πk) in place of ik/4π in 2D. `directions` is an array of vectors
**d̂** of any length, for example `[(sind(θ) * cosd(φ), sind(θ) * sind(φ), cosd(θ)) for θ in 0:180, φ in 0:5:355]`.
The result has

- `E`: **f** (V s in 3D, V s/√m in 2D), of the size (3, size of `directions`..., wavelengths);
- `intensity`: n|**f**|²/Z₀, the energy per unit solid angle in 3D and per unit angle in 2D, in the
  units of `FluxSpectrum`. Divided by the [`incident_spectrum`](@ref) of a wave it is a differential
  cross section, which takes `field_domain = :scattered`;
- `flux`: the energy through the surface, which is the integral of the `intensity` over all directions.

**A plane** at `position` on `axis`, across a cell with [`Periodic`](@ref) or [`BlochPeriodic`](@ref) boundaries
along all other axes. There the far field consists of the diffraction orders: plane waves with the
wavevectors k_a + 2πm_a/L_a along the periodic axes. `orders` lists the integers m, `[0, -1, 1]` in 2D and
`[(0, 0), (1, 0)]` in 3D; by default all that travel at any of the wavelengths. Order 0 leaves a flat
structure as the reflected or the transmitted wave. The result has the `orders`, the `flux` through the
plane, `forward`, the waves that travel towards +`axis`, and `backward`, each with

- `E`: the complex amplitudes at the origin of the scene (V s/m), of the size (3, orders, wavelengths);
- `flux`: the energy per cell in each order, of the size (orders, wavelengths);
- `directions`: **d̂**, of the size of `E`; NaN, with a zero `E` and `flux`, where an order does not travel.

The ratios of the components of `E` in order 0 are the Faraday and Kerr rotations.
"""
struct NearToFarMonitor{A<:Union{Nothing,AbstractArray{NTuple{3,Float64}}}} <: AbstractMonitor
    near::FluxSpectrum
    directions::A                                       # unit vectors, for a closed surface
    orders::Union{Nothing,Vector{NTuple{2,Int}}}        # for a plane
end

function NearToFarMonitor(; directions = nothing, orders = nothing, position = nothing, box = nothing, sphere = nothing, kw...)
    near = FluxSpectrum(; position, box, sphere, kw...)
    if position === nothing
        orders === nothing || throw(ArgumentError("orders belong to the plane of a NearToFarMonitor; a closed surface takes directions"))
        directions === nothing && throw(ArgumentError(
            "give a NearToFarMonitor the directions to look from, for example directions = [(cosd(φ), sind(φ)) for φ in 0:5:355]"))
        directions = map(unit_direction, directions isa Union{Tuple{Vararg{Real}},Symbol} ? [directions] : collect(directions))
        isempty(directions) && throw(ArgumentError("a NearToFarMonitor needs at least one direction"))
    else
        directions === nothing || throw(ArgumentError(
            "the plane of a NearToFarMonitor crosses a periodic cell, whose light leaves in diffraction orders: give orders, or a box around the structure"))
        near.include_layers && throw(ArgumentError("a NearToFarMonitor does not take include_layers"))
        orders === nothing || (orders = NTuple{2,Int}[(m..., 0, 0)[1:2] for m in orders])
    end
    return NearToFarMonitor(near, directions, orders)
end

function validate_monitor(m::NearToFarMonitor, model, grid)
    D, periodic = dimension(grid), periodic_axes(grid)
    validate_monitor(m.near, model, grid)
    if m.directions !== nothing
        D ≥ 2 || throw(ArgumentError("a NearToFarMonitor in 1D takes the position of a plane"))
        a = findfirst(periodic[1:D])
        a === nothing || throw(ArgumentError(
            "nothing is far away from a scene that repeats along :$(AXIS_NAMES[a]): give the NearToFarMonitor a position for the diffraction orders"))
        D == 3 || all(d -> abs(d[3]) < 1e-12, m.directions) || throw(ArgumentError("the directions of a NearToFarMonitor in 2D lie in the plane"))
    else
        periodic[m.near.axis] && throw(ArgumentError(
            "nothing is far away from a scene that repeats along :$(AXIS_NAMES[m.near.axis]): the plane of a NearToFarMonitor lies across an axis with a CPML"))
        a = findfirst(b -> b != m.near.axis && !periodic[b], 1:D)
        a === nothing || throw(ArgumentError(
            "the plane of a NearToFarMonitor crosses a periodic cell, but the scene ends along :$(AXIS_NAMES[a]): give a box around the structure"))
        m.orders === nothing || D == 3 || all(o -> o[2] == 0 && (D == 2 || o[1] == 0), m.orders) || throw(ArgumentError(
            "a cell in $(D)D has $(D == 2 ? "one integer per diffraction order" : "the diffraction order 0 only")"))
    end
    return nothing
end

struct NearToFarState{S,M<:NearToFarMonitor}
    monitor::M
    near::S                                     # of the FluxSpectrum along the surface
    index::Float64                              # refractive index around it
end

function instantiate_monitor(m::NearToFarMonitor, grid, ctx)
    media = surface_media(m.near, grid, ctx)
    length(media) == 1 && !is_dispersive(only(media)) || throw(ArgumentError(
        "the surface of the NearToFarMonitor at $(flux_surface(m.near)) lies in $(join((x.name for x in media), ", ", " and ")); " *
        "it must lie in one medium without poles, which reaches from there to infinity"))
    return NearToFarState(m, instantiate_monitor(m.near, grid, ctx), sqrt(only(media).eps_inf))
end

sample!(s::NearToFarState, ws) = sample!(s.near, ws)

# ---------------------------------------------------------------------------------------
# The equivalent currents at one frequency, in internal units and times the area of each point.

struct SurfaceCurrents
    r::Matrix{Float64}                          # 3 × points
    J::Matrix{ComplexF64}                       #  n × H
    M::Matrix{ComplexF64}                       # −n × E
end

"The integrals N and L of the currents for the wavevector K."
function radiation_integrals(s::SurfaceCurrents, K)
    N, L = zero(ComplexF64) .* K, zero(ComplexF64) .* K
    @inbounds for p in axes(s.r, 2)
        w = cis(-(K[1] * s.r[1, p] + K[2] * s.r[2, p] + K[3] * s.r[3, p]))
        N = N .+ w .* (s.J[1, p], s.J[2, p], s.J[3, p])
        L = L .+ w .* (s.M[1, p], s.M[2, p], s.M[3, p])
    end
    return N, L
end

"Z(N − d̂ d̂·N) − d̂ × L, the E of the wave along d̂ but for a factor."
function radiated(s::SurfaceCurrents, k, d, Z)
    N, L = radiation_integrals(s, k .* d)
    return Z .* (N .- dot3(d, N) .* d) .- cross3(d, L)
end

function result(s::NearToFarState, ws)
    (; near, index, monitor) = s
    u, D, ω = ws.units, dimension(ws), Array(near.ω)
    (; wavelength, flux) = result(near, ws)
    currents = [surface_currents(near, ws, w) for w in eachindex(ω)]
    weight = sqrt(spectral_weight(ws.model))                    # of complex fields
    volts = unit_scale(u, ElectricField()) * unit_scale(u, Time())
    monitor.directions === nothing && return (; wavelength, diffraction_orders(monitor, currents, index .* ω, index, ws, weight, volts)..., flux)

    directions, k = monitor.directions, index .* ω
    f = zeros(ComplexF64, 3, length(directions), length(ω))
    factor(k) = D == 3 ? im * k / 4π : im * k * cispi(1 / 4) / sqrt(8π * k)
    Threads.@threads for i in eachindex(directions)
        for w in eachindex(ω)
            f[:, i, w] .= weight * factor(k[w]) .* radiated(currents[w], k[w], directions[i], 1 / index)
        end
    end
    E = reshape(f, 3, size(directions)..., length(ω))
    intensity = dropdims(sum(abs2, E; dims = 1); dims = 1) .* (index * flux_scale(u, D))
    return (; wavelength, directions, E = E .* (volts * unit_scale(u, Length())^((D - 1) / 2)), intensity, flux)
end

"The waves of the diffraction orders on the two sides of a plane in a periodic cell."
function diffraction_orders(m::NearToFarMonitor, currents, k, index, ws, weight, volts)
    u, D, a = ws.units, dimension(ws), m.near.axis
    size = map(l -> internal(u, l, Length()), ws.model.scene.size)
    across = [b for b in 1:D if b != a]
    bloch, area = bloch_vector(ws.model, u), prod(size[across])
    # The part of the wavevector along the periodic axes.
    along(o) = ntuple(b -> (i = findfirst(==(b), across); i === nothing ? 0.0 : bloch[b] + 2π * o[i] / size[b]), 3)
    travels(o, k) = length3(along(o)) < k * (1 - 1e-9)
    orders = m.orders === nothing ? travelling_orders(size[across], bloch[across], o -> travels(o, maximum(k))) : m.orders
    sides = map((1.0, -1.0)) do side
        E, d = zeros(ComplexF64, 3, length(orders), length(k)), fill(NaN, 3, length(orders), length(k))
        flux = zeros(length(orders), length(k))
        for w in eachindex(k), (i, o) in enumerate(orders)
            travels(o, k[w]) || continue
            K = along(o)
            κ = sqrt(k[w]^2 - sum(abs2, K))
            d̂ = ntuple(b -> b == a ? side * κ : K[b], 3) ./ k[w]
            e = (-weight * side * k[w] / (2κ * area)) .* radiated(currents[w], k[w], d̂, 1 / index)
            E[:, i, w] .= e .* volts
            d[:, i, w] .= d̂
            flux[i, w] = index * sum(abs2, e) * area * κ / k[w] * flux_scale(u, D)
        end
        (; directions = d, E, flux)
    end
    return (; orders = D == 3 ? orders : first.(orders), forward = sides[1], backward = sides[2])
end

"All orders (m₁, m₂) of a cell with the given sizes for which `travels` holds, from the lowest."
function travelling_orders(size, bloch, travels)
    found, M = NTuple{2,Int}[], 0
    while M ≤ 1000                                              # shells max(|m₁|, |m₂|) = M, until one far enough out is empty
        shell = [(i, j) for i in -M:M for j in (length(size) == 2 ? (-M:M) : (0:0)) if max(abs(i), abs(j)) == M && (length(size) ≥ 1 || i == 0)]
        new = filter(travels, shell)
        append!(found, sort!(new; by = o -> (sum(abs2, o), o)))
        isempty(new) && all(b -> 2π * M / size[b] > abs(bloch[b]), eachindex(size)) && M > 0 && break
        M += 1
    end
    return found
end

# ---------------------------------------------------------------------------------------
# Yee grid: with the normal ±â and the cyclic axes (a, b, c), E_b and the mean H_c of the two sides sit
# at the same places of a plane, and E_c and H_b at others.

function surface_media(m::FluxSpectrum, grid::YeeGrid{N}, ctx) where {N}
    scene, media = with_images(ctx.model.scene, periodic_axes(grid)[1:N]), Medium[]
    for (_, _, _, lo, hi) in flux_planes(m, grid)
        x(a, i) = (ax = grid.axes[a]; ax.nodes_si[clamp(i, 1, length(ax.nodes_si))])
        union!(media, media_in(scene, ntuple(a -> x(a, lo[a] - 1), N), ntuple(a -> x(a, hi[a] + 1), N)))
    end
    return media
end

function surface_currents(s::FluxSpectrumState, ws, w)
    grid = ws.grid
    points = sum(p -> 2length(p.weight_bc), s.planes)
    out = SurfaceCurrents(zeros(3, points), zeros(ComplexF64, 3, points), zeros(ComplexF64, 3, points))
    j = 0
    for p in s.planes
        a, b, c = p.axis, mod1(p.axis + 1, 3), mod1(p.axis + 2, 3)
        Eb, Ec, Hb, Hc = (Array(view(F, w, :, :)) for F in (p.Eb, p.Ec, p.Hb, p.Hc))
        for v in axes(Eb, 2), u in axes(Eb, 1)
            I = place(a, p.node, u + p.offset[1], v + p.offset[2])
            for (comp, area, E, H, sign) in ((b, p.weight_bc[u, v], Eb[u, v], Hc[u, v], -p.sign), (c, p.weight_cb[u, v], Ec[u, v], Hb[u, v], p.sign))
                iszero(area) && continue                        # outside the plane, or the padding of a field array
                j += 1
                out.r[:, j] .= site_position(grid, :E, comp, I)
                out.M[b + c - comp, j] = sign * area * E
                out.J[comp, j] = sign * area * H
            end
        end
    end
    return SurfaceCurrents(out.r[:, 1:j], out.J[:, 1:j], out.M[:, 1:j])
end

# =======================================================================================
# Nodal DGTD: the fields of the upwind flux on straight faces of elements, at the points of the face rule.

function surface_media(m::FluxSpectrum, mesh::AbstractDGMesh, ctx)
    isempty(flux_edges(m, mesh, ctx)) || throw(ArgumentError("the surface of the NearToFarMonitor crosses a film; move it off"))
    elements = Int[]
    for (k, f) in flux_faces(m, mesh, ctx)
        push!(elements, k)
        neighbour(mesh, k, f) > 0 && push!(elements, neighbour(mesh, k, f))
    end
    return unique(mesh.media[mesh.medium[elements]])
end

function surface_currents(s::FluxSpectrumDGState, ws, w)
    m, surface = ws.mesh, only(s.surfaces)
    D, ref, U = dimension(m), m.ref, surface_spectra(surface, ncopies(m), w)
    element, face, frame = (Array(getfield(surface.faces, name)) for name in (:element, :face, :frame))
    weights, Q, F = face_weights(ref), Base.size(ref.Vf, 1), Base.size(U, 2)
    out = SurfaceCurrents(zeros(3, Q * F), zeros(ComplexF64, 3, Q * F), zeros(ComplexF64, 3, Q * F))
    for j in 1:F
        points, nodes = (j - 1) * Q + 1:j * Q, ref.face_nodes[:, face[j]]
        for (a, x) in enumerate(coordinates(m))
            out.r[a, points] .= ref.Vf * x[nodes, element[j]]
        end
        u = ref.Vf * U[:, j, :] .* (weights .* surface.sJ[j])   # E·t₁, H·t₂ and in 3D E·t₂, H·t₁
        t₁, t₂ = Float64.(frame[:, 2, j]), Float64.(frame[:, 3, j])
        for (q, p) in enumerate(points)
            out.J[:, p] .= (D == 3 ? u[q, 4] : 0.0) .* t₂ .- u[q, 2] .* t₁
            out.M[:, p] .= (D == 3 ? u[q, 3] : 0.0) .* t₁ .- u[q, 1] .* t₂
        end
    end
    return out
end
