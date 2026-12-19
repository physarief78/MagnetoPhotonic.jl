@doc raw"""
    LinearMaxwell()

Maxwell's curl equations with the instantaneous permittivity ε∞ of each medium. In 1D,
with Eʸ and Hᶻ in internal units (``ε_0 = μ_0 = c_0 = 1``),

```math
ε_∞ ∂_t E^y = -∂_x H^z - J^y, \qquad ∂_t H^z = -∂_x E^y ,
```

where ``J^y`` gathers the currents of the other terms, which run after this one in each
half step. Field energy per unit area, exact for the Yee scheme (H taken half a step
before and after the time of E):

```math
W = \sum_i ε_{∞,i} (E^y_i)^2 \frac{Δx}{2}
  + \sum_k H^z_k(t - \tfrac{Δt}{2})\, H^z_k(t + \tfrac{Δt}{2}) \frac{Δx}{2} .
```
"""
struct LinearMaxwell <: AbstractTerm end

acts_on(::LinearMaxwell) = (HStep(), EStep())

struct LinearMaxwellState{T,A,KH,KE}
    dt_dx::T            # Δt / Δx
    dt_dx_eps::A        # Δt / (ε∞ Δx) at each E node
    eps_inf::A          # ε∞ at each E node
    update_H!::KH
    update_E!::KE
end

function instantiate_term(::LinearMaxwell, grid::YeeGrid1D, ctx)
    T = field_type(ctx.precision)
    ε∞ = ctx.raster.eps_inf
    return LinearMaxwellState(T(grid.dt / grid.dx),
                              to_device(ctx.backend, T.(grid.dt ./ (ε∞ .* grid.dx))),
                              to_device(ctx.backend, T.(ε∞)),
                              curl_update_H!(ctx.backend), curl_update_E!(ctx.backend))
end

@kernel function curl_update_H!(H, @Const(E), dt_dx)
    k = @index(Global)
    @inbounds H[k] -= dt_dx * (E[k + 1] - E[k])             # ∂ₜHᶻ = −∂ₓEʸ
end

@kernel function curl_update_E!(E, @Const(H), @Const(dt_dx_eps))
    j = @index(Global)
    i = j + 1                                                 # interior nodes only
    @inbounds E[i] -= dt_dx_eps[i] * (H[i] - H[i - 1])        # ε∞ ∂ₜEʸ = −∂ₓHᶻ
end

function apply_term!(s::LinearMaxwellState, ws, ::HStep, info)
    s.update_H!(ws.H, ws.E, s.dt_dx; ndrange = length(ws.H))
    return nothing
end

function apply_term!(s::LinearMaxwellState, ws, ::EStep, info)
    s.update_E!(ws.E, ws.H, s.dt_dx_eps; ndrange = length(ws.E) - 2)
    return nothing
end

# Evaluated after a step, with E at t and H at t − Δt/2. The H at t + Δt/2 that the
# energy needs is H − Δt ∂ₓE, so the product is H² − Δt H ∂ₓE.
function term_energetics(s::LinearMaxwellState, ws)
    E, H, nx = ws.E, ws.H, ws.grid.nx
    dx, dt = ws.grid.dx, ws.grid.dt
    W_E = lazy_sum((ε, e) -> Float64(ε) * Float64(e)^2, s.eps_inf, E)
    W_H = lazy_sum((h, e⁺, e⁻) -> Float64(h)^2 - dt / dx * Float64(h) * (Float64(e⁺) - Float64(e⁻)),
                   H, view(E, 2:nx+1), view(E, 1:nx))
    return (; stored = (W_E + W_H) * dx / 2, dissipated = 0.0)
end
