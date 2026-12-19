@doc raw"""
    PlaneWavePulse(; wavelength, duration, position, amplitude = 1.0, delay = 6duration)

A Gaussian plane-wave pulse travelling towards +x with E along y, injected through a
total-field/scattered-field boundary at `position` (m): the grid holds the total field for
x ≥ `position` and only the scattered field for x < `position`. The incident field is

```math
E^y_\mathrm{inc}(x, t) = A\, e^{-τ^2 / 2σ^2} \cos(ω_0 τ), \qquad
τ = t - t_0 - (x - x_0)/c_0, \qquad H^z_\mathrm{inc} = E^y_\mathrm{inc} / Z_0 ,
```

with ω₀ = 2πc₀/`wavelength`, σ = `duration`/(2√ln 2) (`duration` is the full width at half
maximum of the intensity), A = `amplitude` (V/m), x₀ = `position` and t₀ = `delay` (s).
The boundary moves to the nearest E node; the medium on both sides of it must be vacuum.
"""
struct PlaneWavePulse <: AbstractTerm
    wavelength::Float64
    duration::Float64
    position::Float64
    amplitude::Float64
    delay::Float64
end

function PlaneWavePulse(; wavelength, duration, position, amplitude = 1.0, delay = nothing)
    τ = to_si(duration, Time())
    t₀ = delay === nothing ? 6τ : to_si(delay, Time())
    return PlaneWavePulse(to_si(wavelength, Length()), τ, to_si(position, Length()),
                          to_si(amplitude, ElectricField()), t₀)
end

acts_on(::PlaneWavePulse) = (HStep(), EStep())

"The first total-field E node of a pulse on a grid with spacing `dx` (both SI)."
boundary_node(p::PlaneWavePulse, dx) = round(Int, p.position / dx) + 1

function validate_term(p::PlaneWavePulse, model, settings::YeeFDTD)
    scene = model.scene
    i0 = boundary_node(p, settings.dx)
    nx = round(Int, scene.length / settings.dx)
    2 < i0 ≤ nx - 1 || throw(ArgumentError(
        "PlaneWavePulse at x = $(p.position) m is too close to the end of the scene"))
    x0 = (i0 - 1) * settings.dx
    for m in media_between(scene, x0 - 1.5settings.dx, x0 + 0.5settings.dx)
        is_vacuum(m) || throw(ArgumentError(
            "PlaneWavePulse at x = $(p.position) m must sit in vacuum; move it away from the $m"))
    end
    return nothing
end

struct PlaneWavePulseState{T,K}
    i0::Int          # first total-field E node
    x0::Float64      # its position
    A::Float64       # amplitude
    ω₀::Float64
    σ::Float64
    t₀::Float64
    dt_dx::T
    add!::K
end

function instantiate_term(p::PlaneWavePulse, grid::YeeGrid1D, ctx)
    u = ctx.units
    i0 = nearest_node(grid, internal(u, p.position, Length()))
    T = field_type(ctx.precision)
    return PlaneWavePulseState(i0, node_position(grid, i0), internal(u, p.amplitude, ElectricField()),
                               2π / internal(u, p.wavelength, Length()),
                               internal(u, p.duration, Time()) / (2 * sqrt(log(2))),
                               internal(u, p.delay, Time()), T(grid.dt / grid.dx), add_at!(ctx.backend))
end

"Incident Eʸ (equal to Hᶻ in internal units) at position x and time t."
@inline function incident(s::PlaneWavePulseState, x, t)
    τ = t - s.t₀ - (x - s.x0)
    return s.A * exp(-τ^2 / (2 * s.σ^2)) * cos(s.ω₀ * τ)
end

@kernel function add_at!(A, i, v)
    @inbounds A[i] += v
end

# The H node just left of the boundary is scattered field: its curl update used the total
# E at node i0, so remove the incident part, E_inc(x0, t).
function apply_term!(s::PlaneWavePulseState, ws, ::HStep, info)
    v = s.dt_dx * incident(s, s.x0, info.t)
    s.add!(ws.H, s.i0 - 1, v; ndrange = 1)
    return nothing
end

# The E node i0 is total field: its curl update used the scattered H at i0 − ½, so add the
# incident part, H_inc(x0 − Δx/2, t + Δt/2). The medium there is vacuum (ε∞ = 1).
function apply_term!(s::PlaneWavePulseState, ws, ::EStep, info)
    v = s.dt_dx * incident(s, s.x0 - ws.grid.dx / 2, info.t + info.dt / 2)
    s.add!(ws.E, s.i0, v; ndrange = 1)
    return nothing
end
