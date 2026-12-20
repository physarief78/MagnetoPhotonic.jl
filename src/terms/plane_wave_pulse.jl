@doc raw"""
    PlaneWavePulse(; wavelength, duration, position, axis = :x, polarization = :y,
                   amplitude = 1.0, delay = 6duration, box = nothing)

A Gaussian plane-wave pulse travelling towards +`axis` with E along `polarization`,
injected through a total-field/scattered-field plane at `position` (m) on that axis: the
grid holds the total field from the plane on and only the scattered field before it.
The incident field is

```math
E_\mathrm{inc}(x, t) = A\, e^{-τ^2 / 2σ^2} \cos(ω_0 τ), \qquad
τ = t - t_0 - (x - x_0)/c_0, \qquad \mathbf H_\mathrm{inc} = \hat{\mathbf a} × \mathbf E_\mathrm{inc} / Z_0 ,
```

with x the coordinate along `axis`, ω₀ = 2πc₀/`wavelength`, σ = `duration`/(2√ln 2)
(`duration` is the full width at half maximum of the intensity), A = `amplitude` (V/m),
x₀ = `position` and t₀ = `delay` (s). The plane moves to the nearest node. It spans the
whole scene across `axis`, so the other axes of the scene must be periodic; the medium on
both sides of the plane must be vacuum. The pulse reports the work its two corrections do
on the field, so an [`EnergyLedger`](@ref) can follow it.

With [`NodalDGTD`](@ref) the total field fills a box instead, `box = (from, to)` (m): the
elements whose centre lies in it. `position` then only fixes x₀, and the faces around the
box must be straight and in vacuum, outside any CPML. YeeFDTD does not take a box yet.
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
end

function PlaneWavePulse(; wavelength, duration, position, axis::Symbol = :x, polarization::Symbol = :y,
                        amplitude = 1.0, delay = nothing, box = nothing)
    a, p = axis_index(axis), axis_index(polarization)
    a != p || throw(ArgumentError("a plane wave cannot be polarized along its own axis :$axis"))
    τ = to_si(duration, Time())
    t₀ = delay === nothing ? 6τ : to_si(delay, Time())
    corners = box === nothing ? nothing :
              (Float64[to_si(v, Length()) for v in box[1]], Float64[to_si(v, Length()) for v in box[2]])
    return PlaneWavePulse(to_si(wavelength, Length()), τ, to_si(position, Length()), a, p,
                          to_si(amplitude, ElectricField()), t₀, corners)
end

acts_on(::PlaneWavePulse) = (HStep(), EStep(), EndStep())
reports_energy(::PlaneWavePulse) = true

"Index of the first total-field node of a pulse on the grid."
boundary_node(p::PlaneWavePulse, grid::YeeGrid) = nearest_node(grid.axes[p.axis], p.position)

function validate_term(p::PlaneWavePulse, model, grid::YeeGrid{N}) where {N}
    scene, a = model.scene, p.axis
    p.box === nothing || throw(ArgumentError("YeeFDTD does not take a PlaneWavePulse box yet; leave box = nothing"))
    a ≤ N || throw(ArgumentError("a PlaneWavePulse along :$(AXIS_NAMES[a]) needs a scene with that axis"))
    for b in 1:N
        b == a || grid.axes[b].periodic || throw(ArgumentError(
            "a PlaneWavePulse along :$(AXIS_NAMES[a]) needs periodic boundaries along :$(AXIS_NAMES[b]); add Periodic(:$(AXIS_NAMES[b]))"))
    end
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

struct PlaneWavePulseState{T,A,Acc,K,KW}
    axis::Int        # a: propagation axis
    e::Int           # p: component of E
    h::Int           # q: component of H, a × p
    i0::Int          # first total-field node along the axis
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
    u, a, e = ctx.units, p.axis, p.polarization
    h = 6 - a - e
    ax = grid.axes[a]
    i0 = boundary_node(p, grid)
    T, Tacc, backend = field_type(ctx.precision), accum_type(ctx.precision), ctx.backend
    across = plane_size(map(nsites, grid.axes), a)
    return PlaneWavePulseState(a, e, h, i0, ax.nodes[i0], half_node(ax, i0 - 1), Float64(levi_civita(h, a, e)),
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
    s.add!(ws.H, H_correction(s, info), s.axis, s.i0 - 1, s.h; ndrange = plane_size(ws.H, s.axis))
    return nothing
end

function apply_term!(s::PlaneWavePulseState, ws, ::EStep, info)
    s.add!(ws.E, E_correction(s, info), s.axis, s.i0, s.e; ndrange = plane_size(ws.E, s.axis))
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
    s.account!(s.work, s.H_prev, s.E_prev, ws.H, ws.E, s.axis, s.i0 - 1, s.i0, s.h, s.e,
               H_correction(s, info), E_correction(s, info); ndrange = size(s.H_prev))
    return nothing
end

# The fields were set by hand: they are the start values of the next step.
function refresh_term!(s::PlaneWavePulseState, ws)
    s.account!(s.work, s.H_prev, s.E_prev, ws.H, ws.E, s.axis, s.i0 - 1, s.i0, s.h, s.e, 0.0, 0.0;
               ndrange = size(s.H_prev))
    return nothing
end

# The work done on the field counts as negative dissipation.
function term_energetics(s::PlaneWavePulseState, ws, box)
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
# Nodal DGTD: a total-field box. The flux at a face between a total-field element and a
# scattered-field one uses the stored exterior value, so the term adds the flux of the
# incident field, lifted into each element: +U_inc on the total-field side (its exterior
# lacks the incident field) and −U_inc on the scattered-field side.

function validate_term(p::PlaneWavePulse, model, m::DGMesh)
    p.box === nothing && throw(ArgumentError("with NodalDGTD a PlaneWavePulse needs a total-field box = (from, to)"))
    p.axis ≤ 2 || throw(ArgumentError("a PlaneWavePulse along :$(AXIS_NAMES[p.axis]) needs a scene with that axis"))
    p.polarization ≤ 2 || throw(ArgumentError(
        "NodalDGTD in 2D holds Eˣ, Eʸ and Hᶻ: polarize the PlaneWavePulse in the plane"))
    all(length(c) == 2 for c in p.box) || throw(ArgumentError("the box of a PlaneWavePulse in 2D has two coordinates per corner"))
    return nothing
end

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

function instantiate_term(p::PlaneWavePulse, m::DGMesh, ctx)
    T, backend, u = field_type(ctx.precision), ctx.backend, ctx.units
    ref, Np, Nfp = m.ref, nnodes(m), nface_nodes(m.ref)
    npad = m.npad
    lo, hi = (internal.(Ref(u), c, Ref(Length())) for c in p.box)
    inside = [lo[1] < sum(m.x[:, k]) / Np < hi[1] && lo[2] < sum(m.y[:, k]) / Np < hi[2] for k in 1:nelements(m)]
    elements, side, face, coordinate = Int32[], Int8[], Float64[], Float64[]
    for k in 1:nelements(m)
        sides = zeros(Int8, 3)
        for f in 1:3
            e = m.exterior[(f-1)*Nfp+1, k]
            e == 0 && continue
            k2 = (e - 1) ÷ (3npad) + 1
            inside[k] == inside[k2] && continue
            for kk in (k, k2)
                md = m.media[m.medium[kk]]
                is_vacuum(md) || throw(ArgumentError("the total-field box of the PlaneWavePulse crosses the $md; it must lie in vacuum"))
                m.curved_id[kk] == 0 || throw(ArgumentError("the total-field box of the PlaneWavePulse touches a curved triangle; make it larger or smaller"))
            end
            for n in ref.face_nodes[:, f], a in 1:2
                inside_cpml(ctx.model, m, a, si(u, (a == 1 ? m.x : m.y)[n, k], Length())) &&
                    throw(ArgumentError("the total-field box of the PlaneWavePulse reaches into the CPML"))
            end
            sides[f] = inside[k] ? 1 : -1
        end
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
    isempty(elements) && throw(ArgumentError("the total-field box of the PlaneWavePulse holds no element, or all of them"))
    ne = length(elements)
    layout = dg_layout(backend)
    slot = zeros(Int32, nelements(m))
    slot[elements] = eachindex(elements)
    return PlaneWavePulseDGState(layout, to_device(backend, elements), to_device(backend, slot), to_device(backend, reshape(side, 3, ne)),
                                 to_device(backend, T.(reshape(face, 3, 3, ne))), to_device(backend, reshape(coordinate, Nfp, 3, ne)),
                                 to_device(backend, T.(padded(ref.lift, npad))), p.polarization, T(levi_civita(3, p.axis, p.polarization)),
                                 internal(u, p.amplitude, ElectricField()), internal(u, p.position, Length()),
                                 2π / internal(u, p.wavelength, Length()), internal(u, p.duration, Time()) / (2 * sqrt(log(2))),
                                 internal(u, p.delay, Time()), dg_incident_flux!(backend))
end

"""
    incident_correction(side, nx, ny, fscale, x, polarization, sign_H, A, x0, ω₀, σ, t₀, t) -> c

The upwind correction (times sJ/J) of the jump ±U_inc at a face node at the coordinate x
along the axis, at the time t: the pulse E_inc = A e^{−τ²/2σ²} cos(ω₀τ), τ = t − t₀ − (x − x₀).
"""
@inline function incident_correction(side, nx, ny, fscale, x, polarization, sign_H, A, x0, ω₀, σ, t₀, t)
    τ = t - t₀ - (x - x0)
    E = oftype(nx, side * A * exp(-τ^2 / (2σ^2)) * cos(ω₀ * τ))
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

dg_local(s::PlaneWavePulseDGState{ElementKernels}) =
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
