@doc raw"""
    PlaneWavePulse(; wavelength, duration, position, axis = :x, polarization = :y,
                   amplitude = 1.0, delay = 6duration, box = nothing, sphere = nothing)

A Gaussian plane-wave pulse that travels towards +`axis` with E along `polarization`. It is
injected at the boundary between a total-field region, which contains the incident and the
scattered field, and the remainder, which contains only the scattered field. The incident
field is

```math
E_\mathrm{inc}(x, t) = A\, e^{-τ^2 / 2σ^2} \cos(ω_0 τ), \qquad
τ = t - t_0 - (x - x_0)/c_0, \qquad \mathbf H_\mathrm{inc} = \hat{\mathbf a} × \mathbf E_\mathrm{inc} / Z_0 ,
```

with x the coordinate along `axis`, ω₀ = 2πc₀/`wavelength`, σ = `duration`/(2√ln 2)
(`duration` is the full width at half maximum of the intensity), A = `amplitude` (V/m), x₀ =
`position` and t₀ = `delay` (s). The pulse reports the work that it performs on the field,
which an [`EnergyLedger`](@ref) includes in its balance. The total-field region is one of
the following:

- **From a plane on** (the default). The plane at `position` spans the whole scene across
  `axis`, so the other axes of the scene have to be periodic.
- **A box** `(from, to)` (m), two opposite corners with one coordinate per axis of the scene.
  Along a periodic axis the box may span the scene. `position` then only fixes x₀.
- **A sphere** `(center, radius)` (m), with [`NodalDGTD`](@ref) in 3D.

The boundary has to lie in vacuum, outside any [`CPML`](@ref) or [`SphericalPML`](@ref). On
a Yee grid it is moved to the nearest nodes, and a box obtains its incident field from a
plane wave of the grid itself, so nothing leaks out of an empty box beyond rounding errors.
On a DG mesh the region consists of the elements whose centres lie in it, and its faces have
to be straight.
"""
struct PlaneWavePulse <: AbstractTerm
    wavelength::Float64
    duration::Float64
    position::Float64
    axis::Int
    polarization::Int
    amplitude::Float64
    delay::Float64
    box::Union{Nothing,NTuple{2,Vector{Float64}}}
    sphere::Union{Nothing,Tuple{NTuple{3,Float64},Float64}}
end

function PlaneWavePulse(; wavelength, duration, position, axis::Symbol = :x, polarization::Symbol = :y,
                        amplitude = 1.0, delay = nothing, box = nothing, sphere = nothing)
    a, p = axis_index(axis), axis_index(polarization)
    a != p || throw(ArgumentError("a plane wave cannot be polarized along its own axis :$axis"))
    box !== nothing && sphere !== nothing &&
        throw(ArgumentError("give either box or sphere for PlaneWavePulse, not both"))
    τ = to_si(duration, Time())
    t₀ = delay === nothing ? 6τ : to_si(delay, Time())
    corners = box === nothing ? nothing :
              (Float64[to_si(v, Length()) for v in box[1]], Float64[to_si(v, Length()) for v in box[2]])
    sph = if sphere === nothing
        nothing
    else
        length(sphere) == 2 && length(sphere[1]) == 3 ||
            throw(ArgumentError("PlaneWavePulse sphere must be (center, radius) with a 3D center"))
        c = (to_si(sphere[1][1], Length()), to_si(sphere[1][2], Length()), to_si(sphere[1][3], Length()))
        r = to_si(sphere[2], Length())
        r > 0 || throw(ArgumentError("PlaneWavePulse sphere radius must be positive"))
        (c, r)
    end
    return PlaneWavePulse(to_si(wavelength, Length()), τ, to_si(position, Length()), a, p,
                          to_si(amplitude, ElectricField()), t₀, corners, sph)
end

acts_on(::PlaneWavePulse) = (HStep(), EStep(), EndStep())
reports_energy(::PlaneWavePulse) = true

"Index of the first total-field node of a pulse on the grid."
boundary_node(p::PlaneWavePulse, grid::YeeGrid) = nearest_node(grid.axes[p.axis], p.position)

function validate_term(p::PlaneWavePulse, model, grid::YeeGrid{N}) where {N}
    scene, a = model.scene, p.axis
    p.sphere === nothing || throw(ArgumentError("YeeFDTD does not take a PlaneWavePulse sphere; use box = (from, to)"))
    p.box === nothing || return validate_total_field_box(p, model, grid)
    a ≤ N || throw(ArgumentError("a PlaneWavePulse along :$(AXIS_NAMES[a]) needs a scene with that axis"))
    check_unbounded(p, periodic_axes(grid))
    inside_cpml(model, grid, a, p.position) && throw(ArgumentError(
        "PlaneWavePulse at $(AXIS_NAMES[a]) = $(p.position) m lies inside a CPML layer; move it out"))
    ax = grid.axes[a]
    i0 = boundary_node(p, grid)
    2 < i0 ≤ ncells(ax) - 1 || throw(ArgumentError(
        "PlaneWavePulse at $(AXIS_NAMES[a]) = $(p.position) m is too close to the end of the scene"))
    x = ax.nodes_si
    lo = ntuple(b -> b == a ? x[i0 - 1] - (x[i0] - x[i0 - 1]) / 2 : 0.0, N)
    hi = ntuple(b -> b == a ? (x[i0] + x[i0 + 1]) / 2 : scene.size[b], N)
    for m in media_in(scene, lo, hi)
        is_vacuum(m) || throw(ArgumentError(
            "PlaneWavePulse at $(AXIS_NAMES[a]) = $(p.position) m must sit in vacuum; move it away from the $m"))
    end
    return nothing
end

"A pulse that enters at a plane fills the scene across its axis: the other axes must be periodic."
function check_unbounded(p::PlaneWavePulse, periodic)
    for b in eachindex(periodic)
        b == p.axis || periodic[b] || throw(ArgumentError(
            "a PlaneWavePulse along :$(AXIS_NAMES[p.axis]) needs periodic boundaries along :$(AXIS_NAMES[b]); add Periodic(:$(AXIS_NAMES[b])) or give box = (from, to)"))
    end
end

struct PlaneWavePulseState{T,A,Acc,K,KW}
    axis::Int        # a: propagation axis
    e::Int           # p: component of E
    h::Int           # q: component of H, a × p
    active::Bool     # whether this rank holds both planes
    i0::Int          # first total-field node along the axis, in its grid
    x0::Float64      # its position
    x_half::Float64  # position of the scattered-field half node i0 − ½
    sign_H::Float64  # ε_{qap}: H_inc,q = sign_H E_inc
    A::Float64       # amplitude
    ω₀::Float64
    σ::Float64
    t₀::Float64
    cH::T            # Δt/Δ of the cell before the plane
    cE::T            # Δt/Δ* at the plane
    H_prev::A        # Hᑫ on the H plane and Eᵖ on the E plane at the start of the step
    E_prev::A
    work::Acc        # work done on each site of the two planes so far, per unit volume
    add!::K
    account!::KW
end

"The Levi-Civita symbol ε_{ijk}."
levi_civita(i, j, k) = (i, j, k) in ((1, 2, 3), (2, 3, 1), (3, 1, 2)) ? 1 :
                       (i, j, k) in ((3, 2, 1), (1, 3, 2), (2, 1, 3)) ? -1 : 0

function instantiate_term(p::PlaneWavePulse, grid::YeeGrid, ctx)
    p.box === nothing || return instantiate_total_field_box(p, grid, ctx)
    u, a, e = ctx.units, p.axis, p.polarization
    h = 6 - a - e
    ax = whole(grid).axes[a]
    i0 = boundary_node(p, whole(grid))
    here = i0 - offset_of(grid)[a]
    active = here ≥ 2 && here ≤ nsites(grid.axes[a])
    T, Tacc, backend = field_type(ctx.precision), accum_type(ctx.precision), ctx.backend
    across = plane_size(map(nsites, grid.axes), a)
    return PlaneWavePulseState(a, e, h, active, here, ax.nodes[i0], half_node(ax, i0 - 1), Float64(levi_civita(h, a, e)),
                               internal(u, p.amplitude, ElectricField()), 2π / internal(u, p.wavelength, Length()),
                               internal(u, p.duration, Time()) / (2 * sqrt(log(2))), internal(u, p.delay, Time()),
                               T(grid.dt / ax.widths[i0 - 1]), T(grid.dt / dual_width(ax, i0)),
                               device_zeros(backend, T, across...), device_zeros(backend, T, across...),
                               device_zeros(backend, Tacc, across..., 2), add_on_plane!(backend), plane_work!(backend))
end

"Incident E (internal units) at the coordinate x along the axis and the time t."
@inline function incident(s::PlaneWavePulseState, x, t)
    τ = t - s.t₀ - (x - s.x0)
    return s.A * exp(-τ^2 / (2 * s.σ^2)) * cos(s.ω₀ * τ)
end

"Add `v` to component `c` of F on the plane where the index along `axis` is `i`."
@kernel function add_on_plane!(F, v, axis, i, c)
    u, w = @index(Global, NTuple)
    @inbounds F[place(axis, i, u, w)..., c] += v
end

"The sizes along the two axes other than `axis`, in order, of an array or a size tuple."
plane_size(dims::Tuple, axis) = axis == 1 ? (dims[2], dims[3]) : axis == 2 ? (dims[1], dims[3]) : (dims[1], dims[2])
plane_size(F::AbstractArray, axis) = plane_size(size(F), axis)

# The H sites just before the plane are scattered field: their curl update used the total
# E at the plane, so remove its incident part, E_inc(x0, t).
H_correction(s::PlaneWavePulseState, info) = s.sign_H * s.cH * incident(s, s.x0, info.t)

# The E sites on the plane are total field: their curl update used the scattered H just
# before it, so add the incident part, H_inc(x0 − Δ/2, t + Δt/2). The medium is vacuum.
E_correction(s::PlaneWavePulseState, info) = s.cE * incident(s, s.x_half, info.t + info.dt / 2)

function apply_term!(s::PlaneWavePulseState, ws, ::HStep, info)
    s.active && s.add!(ws.H, H_correction(s, info), s.axis, s.i0 - 1, s.h; ndrange = plane_size(ws.H, s.axis))
    return nothing
end

function apply_term!(s::PlaneWavePulseState, ws, ::EStep, info)
    s.active && s.add!(ws.E, E_correction(s, info), s.axis, s.i0, s.e; ndrange = plane_size(ws.E, s.axis))
    return nothing
end

# The work of the corrections δH and δE over the step, per unit volume and exact for the
# Yee energy: δH (H⁻ + H⁺)/2 on the H plane and δE (E⁻ + E⁺)/2 on the E plane (ε∞ = 1),
# with ⁻ and ⁺ the values at the start and the end of the step. The end values then
# become the start values of the next step.
@kernel function plane_work!(work, H_prev, E_prev, @Const(H), @Const(E), axis, iH, iE, h, e, δH, δE)
    u, w = @index(Global, NTuple)
    IH, IE = place(axis, iH, u, w), place(axis, iE, u, w)
    @inbounds begin
        H⁺, E⁺ = H[IH..., h], E[IE..., e]
        work[u, w, 1] += δH * (H_prev[u, w] + H⁺) / 2
        work[u, w, 2] += δE * (E_prev[u, w] + E⁺) / 2
        H_prev[u, w], E_prev[u, w] = H⁺, E⁺
    end
end

function apply_term!(s::PlaneWavePulseState, ws, ::EndStep, info)
    s.active || return nothing
    s.account!(s.work, s.H_prev, s.E_prev, ws.H, ws.E, s.axis, s.i0 - 1, s.i0, s.h, s.e,
               H_correction(s, info), E_correction(s, info); ndrange = size(s.H_prev))
    return nothing
end

# The fields were set by hand: they are the start values of the next step.
function refresh_term!(s::PlaneWavePulseState, ws)
    s.active || return nothing
    s.account!(s.work, s.H_prev, s.E_prev, ws.H, ws.E, s.axis, s.i0 - 1, s.i0, s.h, s.e, 0.0, 0.0;
               ndrange = size(s.H_prev))
    return nothing
end

# The work done on the field counts as negative dissipation.
function term_energetics(s::PlaneWavePulseState, ws, box)
    s.active || return (; stored = 0.0, dissipated = 0.0)
    g, work = ws.grid, Array(s.work)
    injected = 0.0
    for J in CartesianIndices(size(s.H_prev))
        u, w = Tuple(J)
        IH = place(s.axis, s.i0 - 1, u, w)
        IE = place(s.axis, s.i0, u, w)
        injected += box_weight(box, :H, s.h, IH) * site_volume(g, :H, s.h, IH) * work[u, w, 1]
        injected += box_weight(box, :E, s.e, IE) * site_volume(g, :E, s.e, IE) * work[u, w, 2]
    end
    return (; stored = 0.0, dissipated = -injected)
end

# =======================================================================================
# Nodal DGTD: the total-field elements are those whose centre lies in the box or the sphere,
# or beyond the plane. The flux at a face between a total-field element and a scattered-field
# one uses the stored exterior value, so the term adds the flux of the incident field, lifted
# into each element: +U_inc on the total-field side (its exterior lacks the incident field)
# and −U_inc on the scattered-field side.

function validate_term(p::PlaneWavePulse, model, m::AbstractDGMesh{D}) where {D}
    p.axis ≤ D || throw(ArgumentError("a PlaneWavePulse along :$(AXIS_NAMES[p.axis]) needs a scene with that axis"))
    D == 3 || p.polarization ≤ 2 || throw(ArgumentError(
        "NodalDGTD in 2D holds Eˣ, Eʸ and Hᶻ: polarize the PlaneWavePulse in the plane"))
    D == 3 || p.sphere === nothing || throw(ArgumentError("PlaneWavePulse sphere is 3D only; use box on 2D triangles"))
    if p.box !== nothing
        all(length(c) == D for c in p.box) || throw(ArgumentError(
            "the corners of the total-field box of a PlaneWavePulse in a $(D)D scene need $D coordinates each"))
    elseif p.sphere === nothing
        check_unbounded(p, m.periodic)
        m.periodic[p.axis] && throw(ArgumentError(
            "the PlaneWavePulse travels along the periodic axis :$(AXIS_NAMES[p.axis]); end that axis with a CPML or give box = (from, to)"))
    end
    return nothing
end

"Which elements hold the total field of a pulse."
function total_field_elements(p::PlaneWavePulse, m::AbstractDGMesh, units)
    p.box === nothing || return inside_box(m, units, p.box)
    p.sphere === nothing || return inside_sphere(m, units, p.sphere)
    x₀ = internal(units, p.position, Length())
    return [element_centre(m, k)[p.axis] > x₀ for k in 1:held_elements(m)]
end

"Throw if the total field of a source, in the elements marked `inside`, ends within a film layer of the mesh."
function check_films(p::AbstractTerm, m::AbstractDGMesh, inside)
    f, boundary = m.film, "the boundary of the total field of the $(term_name(p))"
    f === nothing && return nothing
    films = films_inside(m, inside, boundary)
    any(((e, s),) -> neighbour(f, e, s) > 0, surface_edges(f, films)) && throw(ArgumentError(
        "$boundary crosses a film layer. SheetFilmGSTC cannot do that: the layer, " *
        "which reaches across the whole scene, must lie on one side of it"))
    return nothing
end

"Check a medium at the boundary of the total field of a source."
check_boundary_medium(::PlaneWavePulse, m::Medium) = is_vacuum(m) || throw(ArgumentError(
    "the boundary of the total field of the PlaneWavePulse crosses the $m; it must lie in vacuum"))

"""
    total_field_sides(p, m, k, inside, ctx) -> Vector{Int8}

For each face of element k: +1 (−1) where the total field ends, seen from the total-field
(scattered-field) side, and 0 elsewhere. `inside` marks the total-field elements.
"""
function total_field_sides(p::AbstractTerm, m::AbstractDGMesh{D}, k, inside, ctx) where {D}
    sides, boundary = zeros(Int8, D + 1), "the boundary of the total field of the $(term_name(p))"
    for f in 1:D+1
        k2 = neighbour(m, k, f)
        k2 > 0 && inside[k] != inside[k2] || continue
        for kk in (k, k2)
            check_boundary_medium(p, m.media[m.medium[kk]])
            m.curved_id[kk] == 0 || throw(ArgumentError("$boundary touches a curved element; move it away"))
        end
        for n in @view m.ref.face_nodes[:, f]
            inside_layer(ctx.model, m, map(x -> si(ctx.units, x[n, k], Length()), coordinates(m))) && throw(ArgumentError(
                "$boundary reaches into an absorbing layer; move it out"))
        end
        sides[f] = inside[k] ? 1 : -1
    end
    return sides
end

"Check the start of a pulse that enters a DG mesh through faces at the coordinates x along its axis."
warn_early_pulse(p::PlaneWavePulse, x, u) =
    warn_early_pulse((internal(u, p.delay, Time()) + minimum(x) - internal(u, p.position, Length())) /
                     (internal(u, p.duration, Time()) / (2 * sqrt(log(2)))))

struct PlaneWavePulseDGState{L,T,I,Ib,Fa,F,M,K}
    layout::L
    elements::I         # the elements with a face on the boundary of the box
    slot::I             # position of each element among them, or 0
    side::Ib            # 3 × elements: +1 on the total-field side, −1 on the scattered-field side, 0 elsewhere
    face::Fa            # nₓ, n_y, sJ/J of each face, 3 × 3 × elements
    coordinate::F       # coordinate along the axis of each face node, Nfp × 3 × elements (Float64)
    lift::M
    polarization::Int
    sign_H::T           # Hᶻ_inc = sign_H E_inc
    A::Float64
    x0::Float64
    ω₀::Float64
    σ::Float64
    t₀::Float64
    add!::K
end

function instantiate_term(p::PlaneWavePulse, part::DGMesh, ctx)
    T, backend, u, m = field_type(ctx.precision), ctx.backend, ctx.units, whole(part)
    ref, Nfp = m.ref, nface_nodes(m.ref)
    npad = m.npad
    inside = total_field_elements(p, m, u)
    check_films(p, m, inside)
    elements, side, face, coordinate = Int32[], Int8[], Float64[], Float64[]
    for k in 1:nelements(m)
        sides = total_field_sides(p, m, k, inside, ctx)
        any(!iszero, sides) || continue
        push!(elements, k)
        append!(side, sides)
        for f in 1:3
            append!(face, (m.nx[f, k], m.ny[f, k], m.fscale[f, k]))
        end
        for f in 1:3
            append!(coordinate, (p.axis == 1 ? m.x : m.y)[ref.face_nodes[:, f], k])
        end
    end
    isempty(elements) && throw(ArgumentError("the total-field region of the PlaneWavePulse holds no element, or all of them"))
    side, face, coordinate = reshape(side, 3, :), reshape(face, 3, 3, :), reshape(coordinate, Nfp, 3, :)
    warn_early_pulse(p, coordinate[:, side .!= 0], u)
    own, elements = own_places(part, elements), Int32.(own_elements(part, elements))
    layout = dg_layout(backend)
    slot = zeros(Int32, nelements(part))
    slot[elements] = eachindex(elements)
    return PlaneWavePulseDGState(layout, to_device(backend, elements), to_device(backend, slot), to_device(backend, side[:, own]),
                                 to_device(backend, T.(face[:, :, own])), to_device(backend, coordinate[:, :, own]),
                                 to_device(backend, T.(padded(ref.lift, npad))), p.polarization, T(levi_civita(3, p.axis, p.polarization)),
                                 internal(u, p.amplitude, ElectricField()), internal(u, p.position, Length()),
                                 2π / internal(u, p.wavelength, Length()), internal(u, p.duration, Time()) / (2 * sqrt(log(2))),
                                 internal(u, p.delay, Time()), dg_incident_flux!(backend))
end

"E_inc at the coordinate x along the axis of the pulse at the time t."
@inline function incident_pulse(x, A, x0, ω₀, σ, t₀, t)
    τ = t - t₀ - (x - x0)
    return A * exp(-τ^2 / (2σ^2)) * cos(ω₀ * τ)
end

"""
    incident_correction(side, nx, ny, fscale, x, polarization, sign_H, A, x0, ω₀, σ, t₀, t) -> c

The upwind correction (times sJ/J) of the jump ±U_inc at a face node at the coordinate x
along the axis, at the time t: the pulse E_inc = A e^{−τ²/2σ²} cos(ω₀τ), τ = t − t₀ − (x − x₀).
"""
@inline function incident_correction(side, nx, ny, fscale, x, polarization, sign_H, A, x0, ω₀, σ, t₀, t)
    E = oftype(nx, side * incident_pulse(x, A, x0, ω₀, σ, t₀, t))
    Ex, Ey = polarization == 1 ? (E, zero(E)) : (zero(E), E)
    half = one(E) / 2                        # upwind_weights(1, 1): both sides are vacuum
    return fscale * upwind_correction(nx, ny, Ex, Ey, sign_H * E, half, half)
end

# CPU: the element kernels of LinearMaxwell add the incident corrections of their element.
struct IncidentLocal{T,I,Ib,Fa,F,M}
    slot::I
    side::Ib
    face::Fa
    coordinate::F
    lift::M
    polarization::Int
    sign_H::T
    A::Float64
    x0::Float64
    ω₀::Float64
    σ::Float64
    t₀::Float64
end
Adapt.@adapt_structure IncidentLocal

dg_local(s::PlaneWavePulseDGState{ElementKernels}) = incident_view(s)
incident_view(s::PlaneWavePulseDGState) =
    IncidentLocal(s.slot, s.side, s.face, s.coordinate, s.lift, s.polarization, s.sign_H, s.A, s.x0, s.ω₀, s.σ, s.t₀)

@inline function local_rates!(v::IncidentLocal, fx, fy, fH, q, k, ie, a, b, dt, t, ::Val{NP}) where {NP}
    @inbounds begin
        e = Int(v.slot[k])
        e == 0 && return nothing
        Nfp = size(v.coordinate, 1)
        for f in 1:3
            v.side[f, e] == 0 && continue
            nx, ny, fscale = v.face[1, f, e], v.face[2, f, e], v.face[3, f, e]
            for l in 1:Nfp
                c = incident_correction(v.side[f, e], nx, ny, fscale, v.coordinate[l, f, e], v.polarization, v.sign_H,
                                        v.A, v.x0, v.ω₀, v.σ, v.t₀, t)
                p = (f - 1) * Nfp + l
                @simd ivdep for i in 1:NP
                    w = v.lift[i, p] * c
                    fx[i] += ie * ny * w
                    fy[i] -= ie * nx * w
                    fH[i] += w
                end
            end
        end
    end
    return nothing
end

# GPU: one work-item per node.
@kernel function dg_incident_flux!(res, @Const(elements), @Const(side), @Const(face), @Const(coordinate), @Const(lift),
                                   polarization, sign_H, A, x0, ω₀, σ, t₀, t, dt)
    i, e = @index(Global, NTuple)
    @inbounds begin
        k = Int(elements[e])
        Nfp = size(coordinate, 1)
        for f in 1:3
            side[f, e] == 0 && continue
            nx, ny, fscale = face[1, f, e], face[2, f, e], face[3, f, e]
            w = zero(nx)
            for l in 1:Nfp
                c = incident_correction(side[f, e], nx, ny, fscale, coordinate[l, f, e], polarization, sign_H, A, x0, ω₀, σ, t₀, t)
                w += lift[i, (f - 1) * Nfp + l] * c
            end
            res[i, 1, k] += dt * ny * w
            res[i, 2, k] -= dt * nx * w
            res[i, 3, k] += dt * w
        end
    end
end

function apply_term!(s::PlaneWavePulseDGState{NodeKernels}, ws, ::RKStage, info)
    T = eltype(ws.q)
    s.add!(ws.res, s.elements, s.side, s.face, s.coordinate, s.lift, s.polarization, s.sign_H, s.A, s.x0, s.ω₀, s.σ,
           s.t₀, info.t, T(info.dt); ndrange = (size(ws.q, 1), length(s.elements)))
    return nothing
end

# 3D Nodal DGTD: the same on tetrahedra.

struct PlaneWavePulseDG3DState{L,S,T,I,Ib,Fa,F,M,K}
    layout::L
    sizes::S            # (Val(npad), Val(Nfp), Val(NB_src))
    elements::I
    elements_host::Vector{Int32}
    slot::I
    side::Ib            # 4 × elements: +1 on TF side, −1 on SF side, 0 elsewhere
    face::Fa            # 4 × 4 × elements: nx, ny, nz, sJ/J
    coordinate::F       # Nfp × 4 × elements: coordinate along propagation axis (Float64 on CPU, T on GPU)
    lift::M
    e_axis::Int
    h_axis::Int
    sign_H::T
    A::Float64
    x0::Float64
    ω₀::Float64
    σ::Float64
    t₀::Float64
    starts_stage::Base.RefValue{Bool}
    add!::K
end

dg_active_elements(s::PlaneWavePulseDG3DState, K::Int) = s.elements_host
supports_starts_stage(::PlaneWavePulseDG3DState) = true
set_starts_stage!(s::PlaneWavePulseDG3DState, flag::Bool) = (s.starts_stage[] = flag; nothing)

function instantiate_term(p::PlaneWavePulse, part::DGMesh3D, ctx)
    T, backend, u, m = field_type(ctx.precision), ctx.backend, ctx.units, whole(part)
    ref, Nfp = m.ref, nface_nodes(m.ref)
    npad = m.npad
    inside = total_field_elements(p, m, u)
    check_films(p, m, inside)
    coord_arr = p.axis == 1 ? m.x : p.axis == 2 ? m.y : m.z
    elements, side, face, coordinate = Int32[], Int8[], Float64[], Float64[]
    for k in 1:nelements(m)
        sides = total_field_sides(p, m, k, inside, ctx)
        any(!iszero, sides) || continue
        push!(elements, Int32(k))
        append!(side, sides)
        for f in 1:4
            append!(face, (m.face_n[1, f, k], m.face_n[2, f, k], m.face_n[3, f, k], m.fscale[f, k]))
        end
        for f in 1:4
            append!(coordinate, @view(coord_arr[ref.face_nodes[:, f], k]))
        end
    end
    isempty(elements) && throw(ArgumentError("the total-field region of the PlaneWavePulse holds no element, or all of them"))
    side, face, coordinate = reshape(side, 4, :), reshape(face, 4, 4, :), reshape(coordinate, Nfp, 4, :)
    warn_early_pulse(p, coordinate[:, side .!= 0], u)
    own, elements = own_places(part, elements), Int32.(own_elements(part, elements))
    slot = zeros(Int32, nelements(part))
    for (e, k) in enumerate(elements)
        slot[k] = Int32(e)
    end
    h_axis = 6 - p.axis - p.polarization
    layout = dg_layout(backend)
    coord_mat = coordinate[:, :, own]
    coord_dev = layout isa NodeKernels ? to_device(backend, T.(coord_mat)) : to_device(backend, coord_mat)
    nb_src = max(1, 256 ÷ npad)
    return PlaneWavePulseDG3DState(
        layout, (Val(npad), Val(Nfp), Val(nb_src)), to_device(backend, elements), elements, to_device(backend, slot),
        to_device(backend, side[:, own]), to_device(backend, T.(face[:, :, own])),
        coord_dev, to_device(backend, T.(padded(ref.lift, npad))),
        p.polarization, h_axis, T(levi_civita(h_axis, p.axis, p.polarization)),
        internal(u, p.amplitude, ElectricField()), internal(u, p.position, Length()),
        2π / internal(u, p.wavelength, Length()), internal(u, p.duration, Time()) / (2 * sqrt(log(2))),
        internal(u, p.delay, Time()), Ref(false), dg3d_incident_flux!(backend, npad * nb_src))
end

@inline function incident_flux_3d(side, nx, ny, nz, fscale, x, e_axis, h_axis, sign_H, A, x0, ω₀, σ, t₀, t)
    E = oftype(nx, side * incident_pulse(x, A, x0, ω₀, σ, t₀, t))
    H = sign_H * E
    z = zero(E)
    dE1 = e_axis == 1 ? E : z
    dE2 = e_axis == 2 ? E : z
    dE3 = e_axis == 3 ? E : z
    dH1 = h_axis == 1 ? H : z
    dH2 = h_axis == 2 ? H : z
    dH3 = h_axis == 3 ? H : z
    return upwind_3d(nx, ny, nz, fscale * oftype(nx, 0.5), one(E), one(E), dE1, dE2, dE3, dH1, dH2, dH3)
end

struct IncidentLocal3D{T,I,Ib,Fa,F,M}
    slot::I
    side::Ib
    face::Fa
    coordinate::F
    lift::M
    e_axis::Int
    h_axis::Int
    sign_H::T
    A::Float64
    x0::Float64
    ω₀::Float64
    σ::Float64
    t₀::Float64
end
Adapt.@adapt_structure IncidentLocal3D

dg_local(s::PlaneWavePulseDG3DState{ElementKernels}) = incident_view(s)
incident_view(s::PlaneWavePulseDG3DState) =
    IncidentLocal3D(s.slot, s.side, s.face, s.coordinate, s.lift, s.e_axis, s.h_axis, s.sign_H, s.A, s.x0, s.ω₀, s.σ, s.t₀)

@inline function local_rates_3d!(v::IncidentLocal3D, f1, f2, f3, f4, f5, f6, q, k, ie, a, b, dt, t, ::Val{NP}) where {NP}
    @inbounds begin
        e = Int(v.slot[k])
        e == 0 && return nothing
        Nfp = size(v.coordinate, 1)
        for f in 1:4
            sd = v.side[f, e]
            sd == 0 && continue
            nx, ny, nz, fscale = v.face[1, f, e], v.face[2, f, e], v.face[3, f, e], v.face[4, f, e]
            for l in 1:Nfp
                fe1, fe2, fe3, fh1, fh2, fh3 = incident_flux_3d(
                    sd, nx, ny, nz, fscale, v.coordinate[l, f, e], v.e_axis, v.h_axis, v.sign_H,
                    v.A, v.x0, v.ω₀, v.σ, v.t₀, t)
                p = (f - 1) * Nfp + l
                @simd ivdep for i in 1:NP
                    L = v.lift[i, p]
                    f1[i] = muladd(L, fe1, f1[i])
                    f2[i] = muladd(L, fe2, f2[i])
                    f3[i] = muladd(L, fe3, f3[i])
                    f4[i] = muladd(L, fh1, f4[i])
                    f5[i] = muladd(L, fh2, f5[i])
                    f6[i] = muladd(L, fh3, f6[i])
                end
            end
        end
    end
    return nothing
end

@kernel unsafe_indices = true function dg3d_incident_flux!(res, @Const(elements), @Const(side), @Const(face),
                                                           @Const(coordinate), @Const(lift),
                                                           e_axis, h_axis, sign_H, A, x0, ω₀, inv_2σ², t_shift,
                                                           a_res, dt, ne, ::Val{NP}, ::Val{NF}, ::Val{NB}) where {NP,NF,NB}
    # 1D coalesced over NP * ne nodes (no 8-barrier loop over inactive faces; 15 FP32 evals per active face).
    idx = @index(Global, Linear)
    Ntot = NP * ne
    @inbounds if idx ≤ Ntot
        e = (idx - 1) ÷ NP + 1
        i = idx - (e - 1) * NP
        k = Int(elements[e])
        r1 = r2 = r3 = r4 = r5 = r6 = zero(dt)
        for f in 1:4
            sd = side[f, e]
            sd == 0 && continue
            nx, ny, nz, fscale = face[1, f, e], face[2, f, e], face[3, f, e], face[4, f, e]
            base = (f - 1) * NF
            for m in 1:NF
                τ = t_shift - (coordinate[m, f, e] - x0)
                E = sd * A * exp(-τ * τ * inv_2σ²) * cos(ω₀ * τ)
                H = sign_H * E
                z = zero(E)
                dE1 = e_axis == 1 ? E : z; dE2 = e_axis == 2 ? E : z; dE3 = e_axis == 3 ? E : z
                dH1 = h_axis == 1 ? H : z; dH2 = h_axis == 2 ? H : z; dH3 = h_axis == 3 ? H : z
                fe1, fe2, fe3, fh1, fh2, fh3 = upwind_3d(nx, ny, nz, fscale * oftype(E, 0.5), one(E), one(E),
                                                         dE1, dE2, dE3, dH1, dH2, dH3)
                L = lift[i, base + m]
                r1 = muladd(L, fe1, r1); r2 = muladd(L, fe2, r2); r3 = muladd(L, fe3, r3)
                r4 = muladd(L, fh1, r4); r5 = muladd(L, fh2, r5); r6 = muladd(L, fh3, r6)
            end
        end
        z = zero(a_res)
        if a_res == z
            res[i, 1, k] = dt * r1; res[i, 2, k] = dt * r2; res[i, 3, k] = dt * r3
            res[i, 4, k] = dt * r4; res[i, 5, k] = dt * r5; res[i, 6, k] = dt * r6
        else
            res[i, 1, k] = muladd(a_res, res[i, 1, k], dt * r1)
            res[i, 2, k] = muladd(a_res, res[i, 2, k], dt * r2)
            res[i, 3, k] = muladd(a_res, res[i, 3, k], dt * r3)
            res[i, 4, k] = muladd(a_res, res[i, 4, k], dt * r4)
            res[i, 5, k] = muladd(a_res, res[i, 5, k], dt * r5)
            res[i, 6, k] = muladd(a_res, res[i, 6, k], dt * r6)
        end
    end
end

function apply_term!(s::PlaneWavePulseDG3DState{NodeKernels}, ws, ::RKStage, info)
    T = eltype(ws.q)
    a_res = s.starts_stage[] ? T(info.a) : one(T)
    vnp, vnf, vnb = s.sizes
    Np, NB = _val_int(vnp), _val_int(vnb)
    ne = length(s.elements)
    s.add!(ws.res, s.elements, s.side, s.face, s.coordinate, s.lift, s.e_axis, s.h_axis, s.sign_H,
           T(s.A), T(s.x0), T(s.ω₀), T(1 / (2 * s.σ^2)), T(info.t - s.t₀), a_res, T(info.dt), ne, vnp, vnf, vnb;
           ndrange = Np * NB * cld(ne, NB))
    return nothing
end

"""
    incident_jump(v, k, f, l, t) -> NTuple{6}

What a pulse adds to the jump of the six field components at node l of face f of element k:
±U_inc on the boundary of its total field, zero elsewhere.
"""
@inline function incident_jump(v::Union{IncidentLocal,IncidentLocal3D}, k, f, l, t)
    z = zero(v.sign_H)
    @inbounds begin
        e = Int(v.slot[k])
        (e == 0 || v.side[f, e] == 0) && return (z, z, z, z, z, z)
        E = oftype(z, v.side[f, e] * incident_pulse(v.coordinate[l, f, e], v.A, v.x0, v.ω₀, v.σ, v.t₀, t))
    end
    e_axis, h_axis = field_axes(v)
    at(value, a, b) = ifelse(a == b, value, z)
    H = v.sign_H * E
    return (at(E, e_axis, 1), at(E, e_axis, 2), at(E, e_axis, 3), at(H, h_axis, 1), at(H, h_axis, 2), at(H, h_axis, 3))
end
@inline field_axes(v::IncidentLocal) = (v.polarization, 3)
@inline field_axes(v::IncidentLocal3D) = (v.e_axis, v.h_axis)

"The sum of `incident_jump` over the pulses of a model, as numbers of type T."
@inline incident_jumps(::Tuple{}, k, f, l, t, ::Type{T}) where {T} = (z = zero(T); (z, z, z, z, z, z))
@inline incident_jumps(v::Tuple, k, f, l, t, ::Type{T}) where {T} =
    incident_jump(first(v), k, f, l, t) .+ incident_jumps(Base.tail(v), k, f, l, t, T)
