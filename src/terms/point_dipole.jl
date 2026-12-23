@doc raw"""
    PointDipole(; position, polarization = :z, wavelength, duration, moment, delay = 6duration)

A point electric dipole at `position` (m), oriented along `polarization`, with the moment

```math
p(t) = p_0\, e^{-τ^2 / 2σ^2} \cos(ω_0 τ), \qquad τ = t - t_0 ,
```

where p₀ = `moment` (C m in 3D; per unit length, C, in 2D; per unit area, C/m, in 1D),
ω₀ = 2πc₀/`wavelength`, σ = `duration`/(2√ln 2) and t₀ = `delay` (s). On a Yee grid its
current J = ṗ / V is placed on the E site nearest to `position`, of volume V; on a DG mesh
it is a point source inside one element. As p returns to zero, no static charge is left
behind. The dipole reports the energy it puts into the field, so an [`EnergyLedger`](@ref)
can follow it.

On a DG mesh the upwind flux also takes energy from the near field, which no mesh resolves
at the dipole itself, and the more the finer the mesh. The dipole has to supply it. Take the
power that a dipole radiates from a [`FluxSpectrum`](@ref) around it, two or more elements
away, or from the outflow of a ledger, and not from the energy it puts in.
"""
struct PointDipole <: AbstractTerm
    position::Vector{Float64}
    polarization::Int
    wavelength::Float64
    duration::Float64
    moment::Float64
    delay::Float64
end

function PointDipole(; position, polarization::Symbol = :z, wavelength, duration, moment, delay = nothing)
    τ = to_si(duration, Time())
    t₀ = delay === nothing ? 6τ : to_si(delay, Time())
    return PointDipole(point_si(position), axis_index(polarization), to_si(wavelength, Length()), τ, to_si(moment, DipoleMoment()), t₀)
end

acts_on(::PointDipole) = (HStep(), EStep(), EndStep())
reports_energy(::PointDipole) = true

"Array index of the E site of the dipole."
function dipole_site(d::PointDipole, grid::YeeGrid{N}) where {N}
    c = d.polarization
    return ntuple(3) do a
        a > N && return 1
        a == c ? nearest_half_node(grid.axes[a], d.position[a]) : nearest_node(grid.axes[a], d.position[a])
    end
end

function validate_term(d::PointDipole, model, grid::YeeGrid{N}) where {N}
    length(d.position) == N || throw(ArgumentError("a PointDipole in a $(N)D scene needs $N coordinates"))
    all(0 .≤ d.position .≤ model.scene.size) || throw(ArgumentError("the PointDipole at $(d.position) m is outside the scene"))
    is_active_E(d.polarization, dipole_site(d, grid), ncells(grid), periodic_axes(grid)) || throw(ArgumentError(
        "the PointDipole at $(d.position) m sits on a perfectly conducting wall"))
    return nothing
end

struct PointDipoleState{A,K1,K2,K3}
    site::Int          # linear index into E
    p₀::Float64        # moment over the site volume (internal units)
    volume::Float64
    inv_eps::Float64
    ω₀::Float64
    σ::Float64
    t₀::Float64
    E_before::A        # E at the site at the start of the step
    injected::A        # energy put into the field so far, per unit volume (Taccum)
    save!::K1
    add!::K2
    account!::K3
end

function instantiate_term(d::PointDipole, grid::YeeGrid{N}, ctx) where {N}
    u, backend = ctx.units, ctx.backend
    I = dipole_site(d, grid)
    site = LinearIndices((array_size(grid)..., 3))[I..., d.polarization]
    V = site_volume(grid, :E, d.polarization, I)
    # A moment per unit length or area in 2D or 1D: one m less per absent axis.
    p = internal(u, d.moment, DipoleMoment()) * unit_scale(u, Length())^(3 - N)
    Tacc = accum_type(ctx.precision)
    return PointDipoleState(site, p / V, V, 1 / site_class_eps(ctx.material, site),
                            2π / internal(u, d.wavelength, Length()), internal(u, d.duration, Time()) / (2 * sqrt(log(2))),
                            internal(u, d.delay, Time()), device_zeros(backend, Tacc, 1), device_zeros(backend, Tacc, 1),
                            copy_site!(backend), add_at!(backend), dipole_injection!(backend))
end

"The current ṗ at the time t (internal units); on a Yee grid p₀ is the moment per volume of the site."
@inline function dipole_current(s, t)
    τ = t - s.t₀
    g = exp(-τ^2 / (2 * s.σ^2))
    return s.p₀ * g * (-τ / s.σ^2 * cos(s.ω₀ * τ) - s.ω₀ * sin(s.ω₀ * τ))
end

@kernel function copy_site!(dest, @Const(F), i)
    @inbounds dest[1] = F[i]
end

@kernel function add_at!(F, i, v)
    @inbounds F[i] += v
end

# Energy that J puts into the field over the step: −Δt J (E⁻ + E⁺)/2 per unit volume,
# exact for the Yee energy.
@kernel function dipole_injection!(injected, @Const(E), @Const(E_before), i, J, dt)
    @inbounds injected[1] -= dt * J * (E_before[1] + E[i]) / 2
end

function apply_term!(s::PointDipoleState, ws, ::HStep, info)
    s.save!(s.E_before, ws.E, s.site; ndrange = 1)
    return nothing
end

# ε∞ ∂ₜE = ∇×H − J, with J at t + Δt/2.
function apply_term!(s::PointDipoleState, ws, ::EStep, info)
    J = dipole_current(s, info.t + info.dt / 2)
    s.add!(ws.E, s.site, -info.dt * s.inv_eps * J; ndrange = 1)
    return nothing
end

function apply_term!(s::PointDipoleState, ws, ::EndStep, info)
    J = dipole_current(s, info.t + info.dt / 2)
    s.account!(s.injected, ws.E, s.E_before, s.site, J, info.dt; ndrange = 1)
    return nothing
end

# The energy the dipole put in counts as negative dissipation.
function term_energetics(s::PointDipoleState, ws, box)
    I = CartesianIndices(size(ws.E))[s.site]
    V = box_weight(box, :E, I[4], Tuple(I)[1:3]) * s.volume
    return (; stored = 0.0, dissipated = V > 0 ? -Float64(Array(s.injected)[1]) * V : 0.0)
end

# =======================================================================================
# Nodal DGTD: a point source in the element that holds the position r₀,
#
#     ε∞ Mₖ ∂ₜE = … − φ(r₀) ṗ,
#
# with φ the nodal basis and Mₖ the mass matrix of the element. The dipole then puts the power
# −E(r₀) · ṗ into the discrete energy, with E(r₀) the value of the element's own polynomial.

function validate_term(d::PointDipole, model, m::AbstractDGMesh{D}) where {D}
    length(d.position) == D || throw(ArgumentError("a PointDipole in a $(D)D scene needs $D coordinates"))
    d.polarization ≤ D || throw(ArgumentError("NodalDGTD in 2D holds Eˣ, Eʸ and Hᶻ: polarize the PointDipole in the plane"))
    return nothing
end

struct PointDipoleDGState{D,L,I,A,K}
    layout::L
    element::Int
    component::Int
    p₀::Float64             # moment (internal units)
    ω₀::Float64
    σ::Float64
    t₀::Float64
    basis::A                # φ(r₀) at the npad nodes of the element
    rate::A                 # ε∞⁻¹ Mₖ⁻¹ φ(r₀)
    elements_host::I
    starts_stage::Base.RefValue{Bool}
    add!::K
end

function instantiate_term(d::PointDipole, m::AbstractDGMesh{D}, ctx) where {D}
    T, backend, u = field_type(ctx.precision), ctx.backend, ctx.units
    place = "the PointDipole at ($(join(format_length.(d.position), ", ")))"
    check_film_gap(m, u, d.position, "the PointDipole")
    found = locate(m, [internal(u, x, Length()) for x in d.position])
    found === nothing && throw(ArgumentError("$place lies outside the mesh"))
    k, φ = found
    inside_layer(ctx.model, m, k, u) && throw(ArgumentError("$place lies in an absorbing layer; move it out"))
    column(v) = to_device(backend, T.(vec(padded(reshape(v, :, 1), m.npad))))
    p = internal(u, d.moment, DipoleMoment()) * unit_scale(u, Length())^(3 - D)
    layout, kernel = dg_layout(backend), dg_dipole!(backend)
    return PointDipoleDGState{D,typeof(layout),Vector{Int32},typeof(column(φ)),typeof(kernel)}(
        layout, k, d.polarization, p, 2π / internal(u, d.wavelength, Length()), internal(u, d.duration, Time()) / (2 * sqrt(log(2))),
        internal(u, d.delay, Time()), column(φ), column(mass_matrix(m, k) \ φ ./ m.media[m.medium[k]].eps_inf), Int32[k], Ref(false), kernel)
end

dg_active_elements(s::PointDipoleDGState, K::Int) = s.elements_host
dg_started_mask(::PointDipoleDGState) = 0x02                # it starts the register of E only
supports_starts_stage(::PointDipoleDGState) = true
set_starts_stage!(s::PointDipoleDGState, flag::Bool) = (s.starts_stage[] = flag; nothing)

# CPU: the element kernels of LinearMaxwell add the source to its element.
struct DipoleLocal{A}
    element::Int
    component::Int
    p₀::Float64
    ω₀::Float64
    σ::Float64
    t₀::Float64
    rate::A
end
Adapt.@adapt_structure DipoleLocal

dg_local(s::PointDipoleDGState{D,ElementKernels}) where {D} =
    DipoleLocal(s.element, s.component, s.p₀, s.ω₀, s.σ, s.t₀, s.rate)

@inline function dipole_rate!(f, v::DipoleLocal, t, ::Val{NP}) where {NP}
    J = eltype(f)(dipole_current(v, t))
    @inbounds @simd ivdep for i in 1:NP
        f[i] -= J * v.rate[i]
    end
    return nothing
end

# One branch per component: choosing among the work arrays first would put them on the heap,
# which a kernel cannot do.
@inline function local_rates!(v::DipoleLocal, fx, fy, fH, q, k, ie, a, b, dt, t, vnp)
    k == v.element || return nothing
    v.component == 1 && dipole_rate!(fx, v, t, vnp)
    v.component == 2 && dipole_rate!(fy, v, t, vnp)
    return nothing
end

@inline function local_rates_3d!(v::DipoleLocal, f1, f2, f3, f4, f5, f6, q, k, ie, a, b, dt, t, vnp)
    k == v.element || return nothing
    v.component == 1 && dipole_rate!(f1, v, t, vnp)
    v.component == 2 && dipole_rate!(f2, v, t, vnp)
    v.component == 3 && dipole_rate!(f3, v, t, vnp)
    return nothing
end

# GPU: one work-item per node. With `a` ≠ 1 the source also advances the register of E, of
# which LinearMaxwell then only finishes the stage.
@kernel function dg_dipole!(res, @Const(rate), k, component, a, J)
    i, c = @index(Global, NTuple)
    @inbounds begin
        r = iszero(a) ? zero(a) : a * res[i, c, k]
        res[i, c, k] = c == component ? r - J * rate[i] : r
    end
end

function apply_term!(s::PointDipoleDGState{D,NodeKernels}, ws, ::RKStage, info) where {D}
    T = eltype(ws.q)
    a = s.starts_stage[] ? T(info.a) : one(T)
    s.add!(ws.res, s.rate, s.element, s.component, a, T(info.dt * dipole_current(s, info.t)); ndrange = (size(ws.q, 1), D))
    return nothing
end
