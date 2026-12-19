@doc raw"""
    PointDipole(; position, polarization = :z, wavelength, duration, moment, delay = 6duration)

A point electric dipole at `position` (m), oriented along `polarization`, with the moment

```math
p(t) = p_0\, e^{-τ^2 / 2σ^2} \cos(ω_0 τ), \qquad τ = t - t_0 ,
```

where p₀ = `moment` (C m in 3D; per unit length, C, in 2D; per unit area, C/m, in 1D),
ω₀ = 2πc₀/`wavelength`, σ = `duration`/(2√ln 2) and t₀ = `delay` (s). Its current
J = ṗ / V is placed on the E site nearest to `position`, of volume V. As p returns to
zero, no static charge is left behind. The dipole reports the energy it puts into the
field, so an [`EnergyLedger`](@ref) can follow it.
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
    r = Float64[to_si(x, Length()) for x in (position isa Tuple || position isa AbstractVector ? position : (position,))]
    return PointDipole(r, axis_index(polarization), to_si(wavelength, Length()), τ, to_si(moment, DipoleMoment()), t₀)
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

"The current density J = ṗ/V at the time t (internal units)."
@inline function dipole_current(s::PointDipoleState, t)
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
