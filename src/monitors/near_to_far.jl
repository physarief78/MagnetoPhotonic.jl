@doc raw"""
    NearToFarMonitor(; box, wavelengths, directions, field_domain = :total)
    NearToFarMonitor(; sphere, wavelengths, directions, field_domain = :total)
    NearToFarMonitor(; position, axis = :x, wavelengths, orders = nothing, field_domain = :total)

The far field of the light that leaves a structure. The spectra of the fields along a surface with the
outward normal **n**, recorded as in a [`FluxSpectrum`](@ref), are equivalent currents. Their
radiation integrals (J. A. Stratton and L. J. Chu, Phys. Rev. 56, 99 (1939)),

```math
\mathbf N = \oint \mathbf n × \tilde{\mathbf H}\, e^{-i \mathbf k·\mathbf r'} dA, \qquad
\mathbf L = -\oint \mathbf n × \tilde{\mathbf E}\, e^{-i \mathbf k·\mathbf r'} dA, \qquad \mathbf k = \frac{nω}{c_0} \hat{\mathbf d},
```

determine the far field in the direction **d̂**. The medium on the surface, which has to be free of
poles, is assumed to fill the entire space outside it.

**A closed surface**, which is a `box = (from, to)` or, with [`NodalDGTD`](@ref), a
`sphere = (center, radius)`, has to enclose everything that radiates or scatters. With Z = Z₀/n,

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

**A plane** at `position` on `axis` spans a cell with [`Periodic`](@ref) or [`BlochPeriodic`](@ref) boundaries
along all other axes. In this case the far field consists of the diffraction orders, which are plane waves with
the wavevectors ``k_a + 2πm_a/L_a`` along the periodic axes. `orders` lists the integers m, `[0, -1, 1]` in 2D and
`[(0, 0), (1, 0)]` in 3D; by default, all orders that propagate at any of the wavelengths are included. Order 0
leaves a flat structure as the reflected or the transmitted wave. The result contains the `orders`, the `flux`
through the plane, `forward`, the waves that travel towards +`axis`, and `backward`, each with

- `E`: the complex amplitudes at the origin of the scene (V s/m), of the size (3, orders, wavelengths);
- `flux`: the energy per cell in each order, of the size (orders, wavelengths);
- `directions`: **d̂**, of the size of `E`; NaN, with a zero `E` and `flux`, where an order does not
  propagate.

The ratios of the components of `E` in order 0 yield the Faraday and Kerr rotations.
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

"""
A wave far from a surface: its direction d̂ and the factor of its E (V s, V s/√m or V s/m) over that of [`radiated`](@ref). A
diffraction order that does not travel has NaN and 0.
"""
struct FarWave
    d::NTuple{3,Float64}
    factor::ComplexF64
end

"The far waves at each frequency (waves × frequencies): in the directions of a monitor, or the orders of the two sides of its plane."
function far_waves(s::NearToFarState, model, u)
    (; monitor, index) = s
    D, k = dimension(model.scene), index .* Vector{Float64}(Array(s.near.ω))
    volts = sqrt(spectral_weight(model)) * unit_scale(u, ElectricField()) * unit_scale(u, Time())             # for complex fields too
    if monitor.directions !== nothing
        factor(k) = D == 3 ? im * k / 4π : im * k * cispi(1 / 4) / sqrt(8π * k)
        return (; far = [FarWave(d, volts * unit_scale(u, Length())^((D - 1) / 2) * factor(κ)) for d in vec(monitor.directions), κ in k])
    end
    a, size, bloch = monitor.near.axis, map(l -> internal(u, l, Length()), model.scene.size), bloch_vector(model, u)
    wave(o, k, side) = begin
        K = along_plane(o, a, size, bloch)
        length3(K) < k * (1 - 1e-9) || return FarWave((NaN, NaN, NaN), 0.0)
        κ = sqrt(k^2 - sum(abs2, K))
        FarWave(Base.setindex(K, side * κ, a) ./ k, -volts * side * k / (2κ * cell_area(a, size)))
    end
    orders = diffraction_orders(monitor, size, bloch, maximum(k))
    return (; forward = [wave(o, κ, 1.0) for o in orders, κ in k], backward = [wave(o, κ, -1.0) for o in orders, κ in k])
end

"The part along the periodic axes of the wavevector of the diffraction order o behind a plane across axis a."
function along_plane(o, a, size, bloch)
    across = [b for b in eachindex(size) if b != a]
    return ntuple(b -> (i = findfirst(==(b), across); i === nothing ? 0.0 : bloch[b] + 2π * o[i] / size[b]), 3)
end
cell_area(a, size) = prod((size[b] for b in eachindex(size) if b != a); init = 1.0)

"The diffraction orders of a monitor: those asked for, or all that travel for wavenumbers up to k."
function diffraction_orders(m::NearToFarMonitor, size, bloch, k)
    m.orders === nothing || return m.orders
    across = [b for b in eachindex(size) if b != m.near.axis]
    return travelling_orders(size[across], bloch[across], o -> length3(along_plane(o, m.near.axis, size, bloch)) < k * (1 - 1e-9))
end

"The energy per solid angle (3D) or angle (2D) in far waves with the amplitudes E (3 × directions… × frequencies)."
function far_intensity(s::NearToFarState, model, u, E)
    D = dimension(model.scene)
    volts = unit_scale(u, ElectricField()) * unit_scale(u, Time()) * unit_scale(u, Length())^((D - 1) / 2)
    return dropdims(sum(abs2, E; dims = 1); dims = 1) .* (s.index * flux_scale(u, D) / volts^2)
end

"The energy per cell in diffraction orders with the directions d and the amplitudes E, both 3 × orders × frequencies."
function order_flux(s::NearToFarState, model, u, d, E)
    a, size = s.monitor.near.axis, map(l -> internal(u, l, Length()), model.scene.size)
    scale = s.index * cell_area(a, size) * flux_scale(u, dimension(model.scene)) / (unit_scale(u, ElectricField()) * unit_scale(u, Time()))^2
    slant = map(x -> isnan(x) ? 0.0 : abs(x), d[a, :, :])
    return dropdims(sum(abs2, E; dims = 1); dims = 1) .* slant .* scale
end

"The amplitudes E (3 × waves × frequencies) of far waves of the `currents` on the surface, which are given for each frequency."
function far_amplitudes(waves, currents, ω, index)
    E = zeros(ComplexF64, 3, size(waves)...)
    Threads.@threads for i in axes(waves, 1)
        for w in eachindex(ω)
            (; d, factor) = waves[i, w]
            iszero(factor) || (E[:, i, w] .= factor .* radiated(currents[w], index * ω[w], d, 1 / index))
        end
    end
    return E
end

function result(s::NearToFarState, ws, offset = ())
    (; near, index, monitor) = s
    u, ω, model = ws.units, Array(near.ω), ws.model
    (; wavelength, flux) = result(near, ws)
    currents, waves = [surface_currents(near, ws, w) for w in eachindex(ω)], far_waves(s, model, u)
    # DG patch coordinates are local. The radiation phase uses the scene origin.
    for surface in currents, a in eachindex(offset)
        surface.r[a, :] .+= offset[a]
    end
    if monitor.directions !== nothing
        E = reshape(all_sum(ranks_of(ws), far_amplitudes(waves.far, currents, ω, index)), 3, size(monitor.directions)..., length(ω))
        return (; wavelength, monitor.directions, E, intensity = far_intensity(s, model, u, E), flux)
    end
    sides = map(waves) do side
        directions, E = [w.d[c] for c in 1:3, w in side], all_sum(ranks_of(ws), far_amplitudes(side, currents, ω, index))
        (; directions, E, flux = order_flux(s, model, u, directions, E))
    end
    orders = diffraction_orders(monitor, map(l -> internal(u, l, Length()), model.scene.size), bloch_vector(model, u), index * maximum(ω))
    return (; wavelength, orders = dimension(ws) == 3 ? orders : first.(orders), sides..., flux)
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

function surface_media(m::FluxSpectrum, part::YeeGrid{N}, ctx) where {N}
    grid = whole(part)
    scene, media = with_images(ctx.model.scene, periodic_axes(grid)[1:N]), Medium[]
    for (_, _, _, lo, hi) in flux_planes(m, grid)
        x(a, i) = (ax = grid.axes[a]; ax.nodes_si[clamp(i, 1, length(ax.nodes_si))])
        union!(media, media_in(scene, ntuple(a -> x(a, lo[a] - 1), N), ntuple(a -> x(a, hi[a] + 1), N)))
    end
    return media
end

function surface_currents(s::FluxSpectrumState, ws, w)
    points = sum(p -> 2length(p.weight_bc), s.planes; init = 0)
    out = SurfaceCurrents(zeros(3, points), zeros(ComplexF64, 3, points), zeros(ComplexF64, 3, points))
    j = 0
    for p in s.planes
        b = mod1(p.axis + 1, 3)
        Eb, Ec, Hb, Hc = (Array(view(F, w, :, :)) for F in (p.Eb, p.Ec, p.Hb, p.Hc))
        plane_points(p) do u, v, e, h, area
            j += 1
            out.r[:, j] .= site_position(ws.grid, :E, e, place(p.axis, p.node, u + p.offset[1], v + p.offset[2]))
            out.M[h, j] = -area * (e == b ? Eb : Ec)[u, v]
            out.J[e, j] = -area * (h == b ? Hb : Hc)[u, v]
        end
    end
    return SurfaceCurrents(out.r[:, 1:j], out.J[:, 1:j], out.M[:, 1:j])
end

# =======================================================================================
# Nodal DGTD: the fields of the upwind flux on straight faces of elements, at the points of the face rule.

function surface_media(m::FluxSpectrum, part::AbstractDGMesh, ctx)
    mesh = whole(part)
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
