"Samples per period of the shortest wavelength that a FluxSpectrum takes on a DG mesh."
const FLUX_SAMPLES = 40

@doc raw"""
    FluxSpectrum(; position, wavelengths, axis = :x, field_domain = :total, include_layers = false)
    FluxSpectrum(; box, wavelengths, field_domain = :total)
    FluxSpectrum(; sphere, wavelengths, field_domain = :total)

The spectrum of the energy flow at the given `wavelengths` (m) through one surface:

- a plane at `position` (m) on `axis`, inside the scene or wrapped on a periodic axis. By
  default, its aperture excludes transverse CPML layers; `include_layers = true` selects the
  full plane. The power inside the absorbing layers depends on their parameters. The plane
  itself has to lie outside the layers along its normal.
- a `box = (from, to)`: two opposite corners (m) with one coordinate per axis of the scene.
  Along a periodic axis the box may span the scene;
- with [`NodalDGTD`](@ref), a `sphere = (center, radius)` (m), in 2D a circle.

For a surface with the normal n,

```math
F(ω) = \int \mathrm{Re}\left[\tilde{\mathbf E}(ω) × \tilde{\mathbf H}(ω)^*\right] · \mathbf n \, dA , \qquad
\tilde E(ω) = \sum_n E(t_n)\, e^{+iω t_n}\, Δt ,
```

for fields varying as e^(−iωt). F > 0 flows towards +`axis`, or out of the box or sphere. In the scattered
field, F is the scattered energy, and in the total field, −F is the absorbed energy. The unit is V A
s² in 3D, per unit length (m⁻¹) in 2D and per unit area (m⁻²) in 1D. Division by the incident energy per
unit area, ``|\tilde E_\mathrm{inc}|^2/Z_0`` ([`incident_spectrum`](@ref)), yields a cross section, and division by the
[`dipole_spectrum`](@ref) of the source a Purcell factor.

`field_domain` states which field the surface records: `:total`, or `:scattered` in the scattered-field
region of a [`HuygensSurfaceSource`](@ref) or a [`PlaneWavePulse`](@ref), or behind the port of a
[`ModeSource`](@ref). An incorrect setting, or a surface that crosses the boundary between the two
regions, results in an error.

On a Yee grid, the surface is moved to the nearest nodes. H is averaged from the two half
nodes around it and transformed at its own times t − Δt/2. On a DG mesh, the surface
consists of the faces between the elements whose centres lie on either side of it, with the
fields of the upwind flux. [`GmshMesher`](@ref) places element faces on the surface, and
these faces have to be straight. Yee weights clip the staggered cells at the CPML boundary,
whereas DG counts whole faces, so an exact aperture requires a mesh aligned with that
boundary. Where the surface crosses a film of [`SheetFilmGSTC`](@ref), it includes the flow
along the film. It cannot pass between the two sides of a film. Since the time steps of a DG
mesh are much shorter than a period, the sum uses only 40 samples per period of the shortest
wavelength, and Δt is then the time between two samples.
"""
struct FluxSpectrum <: AbstractMonitor
    position::Union{Nothing,Float64}
    wavelengths::Vector{Float64}
    axis::Int
    field_domain::Symbol
    box::Union{Nothing,NTuple{2,Vector{Float64}}}
    sphere::Union{Nothing,Tuple{Vector{Float64},Float64}}
    include_layers::Bool
end

function FluxSpectrum(; position = nothing, box = nothing, sphere = nothing, wavelengths, axis::Symbol = :x,
                      field_domain::Symbol = :total, include_layers::Bool = false)
    field_domain in (:total, :scattered) ||
        throw(ArgumentError("field_domain must be :total or :scattered, got :$field_domain"))
    count(!isnothing, (position, box, sphere)) == 1 ||
        throw(ArgumentError("give a FluxSpectrum one surface: a position, a box or a sphere"))
    isempty(wavelengths) && throw(ArgumentError("a FluxSpectrum needs at least one wavelength"))
    include_layers && position === nothing && throw(ArgumentError("include_layers applies only to a FluxSpectrum plane"))
    x = position === nothing ? nothing : to_si(position, Length())
    x === nothing || isfinite(x) || throw(ArgumentError("FluxSpectrum position must be finite"))
    return FluxSpectrum(x, [to_si(λ, Length()) for λ in wavelengths], axis_index(axis),
                        field_domain, box_si(box), sphere_si(sphere), include_layers)
end

"Where the surface of a flux monitor lies, for messages."
flux_surface(m::FluxSpectrum) = m.position === nothing ? describe_region(m) : "$(AXIS_NAMES[m.axis]) = $(format_length(m.position))"

function flux_position(m::FluxSpectrum, L, periodic)
    x = something(m.position)
    periodic && return mod(x, L)
    0 < x < L || throw(ArgumentError("the FluxSpectrum at $(flux_surface(m)) must lie inside the nonperiodic axis"))
    return x
end

function flux_node(m::FluxSpectrum, grid::YeeGrid)
    ax = grid.axes[m.axis]
    x = flux_position(m, last(ax.nodes_si), ax.periodic)
    i = nearest_node(ax, x)
    return ax.periodic && last(ax.nodes_si) - x < abs(ax.nodes_si[i] - x) ? 1 : i
end

"""
    field_domain(source, grid, lo, hi) -> :total, :scattered or :mixed

Which field of the source the nodes lo[a]:hi[a] hold, with the half nodes next to them.
"""
function field_domain(p::PlaneWavePulse, grid::YeeGrid, lo, hi)
    if p.box === nothing
        i0 = boundary_node(p, grid)
        return lo[p.axis] > i0 ? :total : hi[p.axis] < i0 ? :scattered : :mixed
    end
    return field_domain(total_field_box(p, grid), lo, hi)
end
field_domain(p::HuygensSurfaceSource, grid::YeeGrid, lo, hi) = field_domain(total_field_box(p, grid), lo, hi)

function field_domain(b::BalanceBox, lo, hi)
    past(a) = b.walls[a][1] || b.lo[a] < lo[a]                     # the low face; nothing lies beyond a wall
    before(a) = b.walls[a][2] || hi[a] < b.hi[a]
    all(a -> b.spans[a] || (past(a) && before(a)), 1:3) && return :total
    out(a) = (!b.walls[a][1] && hi[a] < b.lo[a]) || (!b.walls[a][2] && lo[a] > b.hi[a])
    return any(a -> !b.spans[a] && out(a), 1:3) ? :scattered : :mixed
end

"""
The same for a guided mode: the total field lies on the side of the device, and only what comes
back crosses the window of the port behind it. There is no incident field beside the window, so
nodes there belong to `:both`.
"""
function field_domain(p::ModeSource, grid::YeeGrid{N}, lo, hi) where {N}
    (; axis, position, direction, window) = p.port
    across = [grid.axes[t].nodes_si[[lo[t], hi[t]]] for t in 1:N if t != axis]
    window !== nothing && any(((x, from, to),) -> x[2] ≤ from || x[1] ≥ to, zip(across, window...)) && return :both
    g = nearest_node(grid.axes[axis], position)
    lo[axis] ≤ g ≤ hi[axis] && return :mixed
    return (lo[axis] > g) == (direction > 0) ? :total : :scattered
end

"Check the declared field domain of a flux monitor against those of its surfaces; `:both` fits either."
function check_field_domain(m::FluxSpectrum, domains)
    :mixed in domains && throw(ArgumentError(
        "the FluxSpectrum at $(flux_surface(m)) touches the boundary between total and scattered field of the source; move it away"))
    seen = :scattered in domains ? :scattered : :total
    seen == :scattered && :total in domains && throw(ArgumentError(
        "the FluxSpectrum at $(flux_surface(m)) sees the total field in one part and the scattered field in another"))
    seen == m.field_domain || throw(ArgumentError(
        "the FluxSpectrum at $(flux_surface(m)) sees the $seen field; declare field_domain = :$seen"))
    return nothing
end

"The surfaces of a flux monitor on the grid, as (axis, node, sign, first and last node of each axis)."
function flux_planes(m::FluxSpectrum, grid::YeeGrid)
    all_lo, all_hi = (1, 1, 1), map(nsites, grid.axes)
    if m.box === nothing
        i = flux_node(m, grid)
        return [(m.axis, i, 1.0, Base.setindex(all_lo, i, m.axis), Base.setindex(all_hi, i, m.axis))]
    end
    b = balance_box(grid, m.box...)
    return [(a, g, sign, Base.setindex(b.lo, g, a), Base.setindex(b.hi, g, a)) for (a, g, sign) in flux_faces(b)]
end

function validate_monitor(m::FluxSpectrum, model, grid::YeeGrid{N}) where {N}
    m.sphere === nothing || throw(ArgumentError("YeeFDTD does not take a FluxSpectrum sphere; use box = (from, to)"))
    if m.box === nothing
        a = m.axis
        a ≤ N || throw(ArgumentError("a FluxSpectrum along :$(AXIS_NAMES[a]) needs a scene with that axis"))
        ax = grid.axes[a]
        (ax.periodic || 2 ≤ flux_node(m, grid) ≤ ncells(ax)) || throw(ArgumentError(
            "the FluxSpectrum at $(flux_surface(m)) is outside the grid's interior"))
        inside_cpml(model, grid, a, m.position) && throw(ArgumentError(
            "the FluxSpectrum at $(flux_surface(m)) lies inside a CPML layer; move it out"))
    else
        length(m.box[1]) == length(m.box[2]) == N || throw(ArgumentError(
            "the corners of a FluxSpectrum box in a $(N)D scene need $N coordinates each"))
        b = balance_box(grid, m.box...)
        isempty(flux_faces(b)) && throw(ArgumentError("the FluxSpectrum box covers the whole scene, so nothing can leave it"))
        for a in 1:N, i in (b.lo[a], b.hi[a])
            b.spans[a] || !inside_cpml(model, grid, a, grid.axes[a].nodes_si[i]) || throw(ArgumentError(
                "the FluxSpectrum at $(flux_surface(m)) reaches into the CPML along :$(AXIS_NAMES[a]); make it smaller"))
        end
    end
    check_field_domain(m, [field_domain(p, grid, lo, hi) for p in model.sources if p isa Union{PlaneWavePulse,HuygensSurfaceSource,ModeSource}
                           for (_, _, _, lo, hi) in flux_planes(m, grid)])
    return nothing
end

"One plane of a flux monitor: a rectangle of nodes normal to `axis`, and the DFTs of the fields on it."
struct FluxPlane{C}
    axis::Int
    node::Int
    sign::Float64                # +1 for the normal along +axis
    offset::NTuple{2,Int}        # index of the first site along the two other axes, minus 1
    Eb::C                        # running DFTs, frequencies × the two other axes
    Ec::C
    Hb::C
    Hc::C
    weight_bc::Matrix{Float64}   # area of each (E_b, H_c) site on the plane (host)
    weight_cb::Matrix{Float64}
    number::Int                  # which of the monitor's planes this is, and where the part of a rank begins in it
    start::NTuple{2,Int}
end

"""
    plane_points(f, p::FluxPlane)

Calls `f(u, v, e, h, area)` for each point (u, v) of a plane and each pair of components E_e and H_h there. The sum of `area` × E_e H_h over all
of them is the flux of E × H through the plane, towards the side of its normal.
"""
function plane_points(f, p::FluxPlane)
    b, c = mod1(p.axis + 1, 3), mod1(p.axis + 2, 3)
    for v in axes(p.weight_bc, 2), u in axes(p.weight_bc, 1)
        iszero(p.weight_bc[u, v]) || f(u, v, b, c, p.sign * p.weight_bc[u, v])             # not outside the plane, nor the padding of a field array
        iszero(p.weight_cb[u, v]) || f(u, v, c, b, -p.sign * p.weight_cb[u, v])
    end
    return nothing
end

struct FluxSpectrumState{V,P<:Tuple,K}
    ω::V                         # internal angular frequencies
    planes::P
    accumulate!::K
end

# Exact intersection of a staggered integration cell with the physical aperture.
# Node sites span two adjacent half cells, even when their widths differ.
function aperture_width(ax::YeeAxis, i, half, margin)
    n = ncells(ax)
    if iszero(margin)
        return half ? (i ≤ n ? ax.widths[i] : 0.0) : dual_width(ax, i)
    end
    half && i > n && return 0.0
    lo = half || i == 1 ? ax.nodes[i] : half_node(ax, i - 1)
    hi = half ? ax.nodes[i + 1] : i > n ? ax.nodes[i] : half_node(ax, i)
    return overlap(lo, hi, margin, last(ax.nodes) - margin)
end

function plane_margins(m, grid, ctx)
    margins = zeros(3)
    if !m.include_layers
        for p in all_terms(ctx.model)
            p isa CPML || continue
            for a in covered_axes(p, grid)
                margins[a] = internal(ctx.units, p.thickness, Length())
            end
        end
    end
    return Tuple(margins)
end

function instantiate_monitor(m::FluxSpectrum, grid::YeeGrid, ctx)
    Tacc, backend = accum_type(ctx.precision), ctx.backend
    ω = [2π / internal(ctx.units, λ, Length()) for λ in m.wavelengths]
    part, offset, own = grid, offset_of(grid), owned_nodes_whole(grid)
    grid = whole(part)
    box = m.box === nothing ? nothing : balance_box(grid, m.box...)
    margins = plane_margins(m, grid, ctx)
    held = [(i, p) for (i, p) in enumerate(flux_planes(m, grid)) if part.part === nothing || p[2] in own[p[1]]]
    planes = map(held) do (number, (a, node, sign, lo, hi))
        across = Tuple(t for t in 1:3 if t != a)               # the plane's axes, in index order
        start = map(t -> lo[t], across)
        part.part === nothing || ((lo, hi) = (max.(lo, Base.first.(own)), min.(hi, last.(own))))      # what the rank owns of it
        first = map(t -> lo[t], across)
        sizes = map(t -> max(hi[t] - lo[t] + 1, 0), across)
        # E_b sits at half nodes along b and at nodes along c; E_c the other way round.
        function weight(comp, u, v)
            I = place(a, node, u + first[1] - 1, v + first[2] - 1)
            box === nothing || return face_weight(grid, box, a, comp, I)
            return prod(aperture_width(grid.axes[t], I[t], t == comp, margins[t]) for t in across)
        end
        area(comp) = [weight(comp, u, v) for u in 1:sizes[1], v in 1:sizes[2]]
        dft() = device_zeros(backend, Complex{Tacc}, length(ω), sizes...)
        FluxPlane(a, node - offset[a], sign, first .- 1 .- map(t -> offset[t], across), dft(), dft(), dft(), dft(),
                  area(mod1(a + 1, 3)), area(mod1(a + 2, 3)), number, first .- start)
    end
    return FluxSpectrumState(to_device(backend, Tacc.(ω)), Tuple(planes), plane_dft!(backend))
end

@kernel function plane_dft!(Ẽb, Ẽc, H̃b, H̃c, @Const(ω), @Const(E), @Const(H), a, i, i⁻, back, offset, t, dt)
    f, u, v = @index(Global, NTuple)
    b, c = mod1(a + 1, 3), mod1(a + 2, 3)
    I = place(a, i, u + offset[1], v + offset[2])
    I⁻ = place(a, i⁻, u + offset[1], v + offset[2])
    @inbounds begin
        e_phase = cis(ω[f] * t) * dt
        h_phase = cis(ω[f] * (t - dt / 2)) * dt
        Ẽb[f, u, v] += E[I..., b] * e_phase
        Ẽc[f, u, v] += E[I..., c] * e_phase
        H̃b[f, u, v] += (shifted(H[I⁻..., b], back) + H[I..., b]) / 2 * h_phase
        H̃c[f, u, v] += (shifted(H[I⁻..., c], back) + H[I..., c]) / 2 * h_phase
    end
end

function sample!(s::FluxSpectrumState, ws)
    foreach(s.planes) do p
        isempty(p.Eb) || s.accumulate!(p.Eb, p.Ec, p.Hb, p.Hc, s.ω, ws.E, ws.H, p.axis, p.node, prev_index(p.node, size(ws.H, p.axis)),
                      phase_before(ws.grid, p.axis, p.node), p.offset, ws.t, ws.grid.dt; ndrange = size(p.Eb))
    end
    return nothing
end

"The factor from internal units to V A s² per m^(3 − N) for the flux spectra of an N-dimensional scene."
function flux_scale(u::OpticalUnits, N)
    T₀ = unit_scale(u, Time())
    return unit_scale(u, ElectricField()) * T₀ * unit_scale(u, MagneticField()) * T₀ * unit_scale(u, Length())^(N - 1)
end

# The physical field of a model with complex ones is their real part, (E + E*)/2. Its spectrum at the
# positive frequencies, and at the wavevector k, is half that of E.
"The factor from products of the spectra of a model's fields to those of the physical ones."
spectral_weight(model) = bloch_term(model) === nothing ? 1.0 : 0.25

"The flux through a plane at each frequency (internal units)."
function plane_flux(p::FluxPlane)
    Eb, Ec, Hb, Hc = Array(p.Eb), Array(p.Ec), Array(p.Hb), Array(p.Hc)
    return map(axes(Eb, 1)) do f
        F = 0.0
        for v in axes(Eb, 3), w in axes(Eb, 2)
            F += real(Eb[f, w, v] * conj(Hc[f, w, v])) * p.weight_bc[w, v] -
                 real(Ec[f, w, v] * conj(Hb[f, w, v])) * p.weight_cb[w, v]
        end
        p.sign * F
    end
end

plane_fluxes(s, ::Nothing) = sum(plane_flux, s.planes)
plane_fluxes(s, ranks) = all_sum(ranks, sum(plane_flux, s.planes; init = zeros(length(s.ω))))

function result(s::FluxSpectrumState, ws::YeeWorkspace{N}) where {N}
    u = ws.units
    flux = plane_fluxes(s, ranks_of(ws.grid)) .* (spectral_weight(ws.model) * flux_scale(u, N))
    λ = [si(u, 2π / ω, Length()) for ω in Array(s.ω)]
    return (; wavelength = λ, flux)
end

# =======================================================================================
# Nodal DGTD: the element faces between the two sides of the surface, each seen from the
# element inside it, or before the plane. The tangential fields of the upwind flux have one
# value on a face, so what leaves one element enters the next: every surface around a
# scatterer in a lossless medium gives the same flux.

function validate_monitor(m::FluxSpectrum, model, mesh::AbstractDGMesh{D}) where {D}
    m.position === nothing || m.axis ≤ D || throw(ArgumentError(
        "a FluxSpectrum along :$(AXIS_NAMES[m.axis]) needs a scene with that axis"))
    if m.position !== nothing
        x = flux_position(m, model.scene.size[m.axis], mesh.periodic[m.axis])
        inside_cpml(model, mesh, m.axis, x) && throw(ArgumentError(
            "the FluxSpectrum at $(flux_surface(m)) lies inside a CPML layer; move it out"))
        m.include_layers && any(t -> t isa SphericalPML, all_terms(model)) && throw(ArgumentError(
            "include_layers supports transverse CPML layers only"))
    end
    check_region(m, D)
    return nothing
end

"The faces (element, face) of the surface of a flux monitor, checked against the model."
function flux_faces(m::FluxSpectrum, mesh::AbstractDGMesh, ctx)
    (; model, units) = ctx
    (; box, sphere, position) = m
    in_layer(k) = !m.include_layers && inside_layer(model, mesh, k, units)
    position === nothing || (position = flux_position(m, model.scene.size[m.axis], mesh.periodic[m.axis]))
    all_faces = position !== nothing ?
                plane_faces(mesh, m.axis, internal(units, position, Length()), internal(units, model.scene.size[m.axis], Length())) :
                surface_faces(mesh, box !== nothing ? inside_box(mesh, units, box) : inside_sphere(mesh, units, something(sphere)))
    isempty(all_faces) && throw(ArgumentError("the FluxSpectrum at $(flux_surface(m)) has no element on one of its sides"))
    # A plane crosses the layers along the other axes; what flows there is not the flux of the scene.
    faces = filter(all_faces) do (k, f)
        k2 = neighbour(mesh, k, f)
        !(in_layer(k) && (k2 ≤ 0 || in_layer(k2)))
    end
    (isempty(faces) || (position === nothing && length(faces) < length(all_faces))) && throw(ArgumentError(
        "the FluxSpectrum at $(flux_surface(m)) reaches into an absorbing layer; move it out"))
    any(((k, f),) -> straight_face(mesh, k, f) === nothing, faces) && throw(ArgumentError(
        "the FluxSpectrum at $(flux_surface(m)) follows a curved interface; move it off the interface"))
    check_field_domain(m, reduce(vcat, (field_domain(p, mesh, faces, units) for p in model.sources if p isa Union{PlaneWavePulse,HuygensSurfaceSource,ModeSource});
                                 init = Symbol[]))
    return faces
end

"Which field of the source each of the faces sees: :total, :scattered, or :mixed on the boundary between them."
function field_domain(p::Union{PlaneWavePulse,HuygensSurfaceSource}, mesh::AbstractDGMesh, faces, units)
    total = total_field_elements(p, mesh, units)
    return map(faces) do (k, f)
        k2 = neighbour(mesh, k, f)
        k2 > 0 && total[k2] != total[k] ? :mixed : total[k] ? :total : :scattered
    end
end

"""
The same for a guided mode. There is no incident field beside the window of the port, so faces there
belong to `:both`.
"""
function field_domain(p::ModeSource, mesh::AbstractDGMesh, faces, units)
    function side(k)
        x = map(c -> si(units, c, Length()), element_centre(mesh, k))
        in_window(p.port, x) || return :both
        return p.port.direction * (x[p.port.axis] - p.port.position) > 0 ? :total : :scattered
    end
    return map(faces) do (k, f)
        k2 = neighbour(mesh, k, f)
        a, b = side(k), k2 > 0 ? side(k2) : :both
        a == :both ? b : b == :both || a == b ? a : :mixed
    end
end

"""
    flux_edges(m, mesh, ctx) -> Vector{(film element, edge)}

The edges of film elements on the surface of a flux monitor. Those of a box that spans the
scene along the film end at a conductor or at the other end of a periodic axis.
"""
function flux_edges(m::FluxSpectrum, mesh::AbstractDGMesh, ctx)
    (; units, model) = ctx
    (; box, sphere, position) = m
    film = mesh.film
    film === nothing && return NTuple{2,Int}[]
    if position !== nothing
        L = model.scene.size[m.axis]
        x = flux_position(m, L, mesh.periodic[m.axis])
        mask = m.include_layers ? falses(length(film)) : films_in_layer(model, mesh, units)
        return plane_edges(mesh, m.axis, internal(units, x, Length()), internal(units, L, Length()), mask)
    end
    region = box !== nothing ? inside_box(mesh, units, box) : inside_sphere(mesh, units, something(sphere))
    return surface_edges(film, films_inside(mesh, region, "the FluxSpectrum at $(flux_surface(m))"))
end

"The faces of one kind on the surface of a flux monitor, and the running DFTs of the fields along them."
struct FluxSurface{Q,F,A,D,V}
    q::Q                     # the fields of the film elements for the edges of films; `nothing` for faces of elements
    faces::F
    u::A                     # tangential fields at the current sample, nodes × faces × (2 or 4)
    dft::D                   # running DFTs of u, frequencies × length(u)
    mass::Matrix{Float64}    # mass matrix of the reference face (host)
    sJ::Vector{Float64}      # size of each face over that of the reference face (host)
    dim::V                   # Val(2) or Val(3)
end

function FluxSurface(q, faces::FaceSet, mass, sJ, D, frequencies, T, Tacc, backend)
    u = device_zeros(backend, T, size(mass, 1), length(faces), D == 2 ? 2 : 4)
    return FluxSurface(q, faces, u, device_zeros(backend, Complex{Tacc}, frequencies, length(u)), mass, sJ, Val(D))
end

struct FluxSpectrumDGState{V,C,S<:Tuple,K1,K2,K3}
    ω::V                     # internal angular frequencies
    period::Float64          # of the highest one
    phase::C                 # e^{+iωt} Δt of the current sample
    surfaces::S              # the faces of elements, and the edges of films if the surface crosses one
    face_fields!::K1
    phases!::K2
    accumulate!::K3
end

function instantiate_monitor(m::FluxSpectrum, mesh::AbstractDGMesh{D}, ctx) where {D}
    T, Tacc, backend = field_type(ctx.precision), accum_type(ctx.precision), ctx.backend
    ω = [2π / internal(ctx.units, λ, Length()) for λ in m.wavelengths]
    surface(q, faces, mass, sJ, D) = FluxSurface(q, faces, mass, sJ, D, length(ω), T, Tacc, backend)
    edges, faces = flux_edges(m, mesh, ctx), own_faces(mesh, flux_faces(m, whole(mesh), ctx))
    elements = surface(nothing, FaceSet(mesh, faces, T, backend), face_mass(mesh.ref),
                       Float64[something(straight_face(mesh, k, f))[2] for (k, f) in faces], D)
    films = isempty(edges) ? () : (surface(only(s for s in ctx.states if s isa SheetFilmState).fields.u,
                                           FaceSet(mesh.film, edges, T, backend), mesh.film.ref.edge_mass,
                                           [edge_area(mesh.film, e, s, part) for part in 0:1 for (e, s) in edges], 3),)
    return FluxSpectrumDGState(to_device(backend, Tacc.(ω)), 2π / maximum(ω), device_zeros(backend, Complex{Tacc}, length(ω)),
                               (elements, films...), dg_face_fields!(backend), dft_phases!(backend), add_to_dft!(backend))
end

@kernel function dft_phases!(phase, @Const(ω), t, dt)
    w = @index(Global)
    @inbounds phase[w] = cis(ω[w] * t) * dt
end

@kernel function add_to_dft!(dft, @Const(phase), @Const(u))
    w, i = @index(Global, NTuple)
    @inbounds dft[w, i] += phase[w] * u[i]
end

"Steps between two samples of a flux monitor on a DG mesh."
sample_interval(s::FluxSpectrumDGState, ws) = max(1, floor(Int, s.period / (FLUX_SAMPLES * ws.mesh.dt)))

function sample!(s::FluxSpectrumDGState, ws)
    every = sample_interval(s, ws)
    ws.n % every == 0 || return nothing
    s.phases!(s.phase, s.ω, ws.t, every * ws.mesh.dt; ndrange = length(s.phase))
    foreach(surface -> sample_surface!(surface, s, ws), s.surfaces)
    return nothing
end

function sample_surface!(surface::FluxSurface, s, ws)
    (; q, faces, u, dft, dim) = surface
    s.face_fields!(u, q === nothing ? sampled_fields(ws) : q, faces, dim; ndrange = (size(u, 1), size(u, 2)))
    s.accumulate!(dft, s.phase, u; ndrange = size(dft))
    return nothing
end

"""
The spectra of a [`FluxSurface`](@ref) at the frequency number w, nodes × faces × components. With two
`copies` of the scene, the second half of the faces has the imaginary part of the fields.
"""
function surface_spectra(s::FluxSurface, copies, w)
    U = reshape(ComplexF64.(Array(view(s.dft, w, :))), size(s.u))
    copies == 1 && return U
    n = size(U, 2) ÷ 2
    return U[:, 1:n, :] .+ im .* U[:, n+1:2n, :]
end

"The flux through a [`FluxSurface`](@ref) at each frequency (internal units)."
function surface_flux(s::FluxSurface, copies = 1)
    return map(axes(s.dft, 1)) do w
        U = surface_spectra(s, copies, w)
        sum(sign * s.sJ[j] * real(dot(view(U, :, j, b), s.mass, view(U, :, j, a))) for (a, b, sign) in poynting_products(s.dim), j in axes(U, 2); init = 0.0)
    end
end

function result(s::FluxSpectrumDGState, ws::DGWorkspace)
    λ = [si(ws.units, 2π / ω, Length()) for ω in Array(s.ω)]
    flux = all_sum(ranks_of(ws), sum(surface -> surface_flux(surface, ncopies(ws.mesh)), s.surfaces))
    return (; wavelength = λ, flux = flux .* (spectral_weight(ws.model) * flux_scale(ws.units, dimension(ws))))
end
