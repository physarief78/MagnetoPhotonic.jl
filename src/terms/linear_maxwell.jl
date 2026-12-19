@doc raw"""
    LinearMaxwell()

Maxwell's curl equations with the instantaneous permittivity ε∞ of each medium. In
internal units (``ε_0 = μ_0 = c_0 = 1``)

```math
ε_∞ ∂_t \mathbf E = ∇ × \mathbf H - \mathbf J , \qquad ∂_t \mathbf H = -∇ × \mathbf E ,
```

where ``\mathbf J`` gathers the currents of the other terms, which run after this one in
each half step. On the Yee grid every derivative is a difference of two neighbouring
sites over their distance: the cell width Δ for derivatives of E, the dual width Δ* for
derivatives of H. Along an axis the scene does not have, all derivatives vanish.

Field energy, exact for the Yee scheme (H taken half a step before and after E):

```math
W = \sum_{\text{E sites}} ε_∞ E^2 \frac{V}{2}
  + \sum_{\text{H sites}} H(t - \tfrac{Δt}{2})\, H(t + \tfrac{Δt}{2}) \frac{V}{2} ,
```

with V the volume of each site ([`site_volume`](@ref)).
"""
struct LinearMaxwell <: AbstractTerm end

acts_on(::LinearMaxwell) = (HStep(), EStep())
reports_energy(::LinearMaxwell) = true

struct LinearMaxwellState{A,KH,KE}
    cH::NTuple{3,A}             # Δt/Δᵢ on each axis, for the derivatives of E
    cE::NTuple{3,A}             # Δt/Δ*ⱼ on each axis, for the derivatives of H
    ncells::NTuple{3,Int}
    periodic::NTuple{3,Bool}
    update_H!::KH
    update_E!::KE
end

function instantiate_term(::LinearMaxwell, grid::YeeGrid, ctx)
    T, dt, backend = field_type(ctx.precision), grid.dt, ctx.backend
    cH = map(ax -> to_device(backend, T[i ≤ ncells(ax) ? dt / ax.widths[i] : 0 for i in 1:nsites(ax)]), grid.axes)
    cE = map(ax -> to_device(backend, T[dt / dual_width(ax, j) for j in 1:nsites(ax)]), grid.axes)
    return LinearMaxwellState(cH, cE, ncells(grid), periodic_axes(grid),
                              curl_update_H!(backend), curl_update_E!(backend))
end

# Neighbours along an axis with N entries. On a periodic axis they wrap around; on a
# bounded one the sites that would need a wrapped neighbour are never updated.
@inline next_index(i, N) = i == N ? 1 : i + 1
@inline prev_index(i, N) = i == 1 ? N : i - 1

# ∂ₜH = −∇×E. Each H component sits at the node along its own axis and at half nodes
# along the others, so its two derivatives take E at i and i + 1.
@kernel function curl_update_H!(H, @Const(E), @Const(cx), @Const(cy), @Const(cz), n)
    i, j, k = @index(Global, NTuple)
    Nx, Ny, Nz = size(E, 1), size(E, 2), size(E, 3)
    i⁺, j⁺, k⁺ = next_index(i, Nx), next_index(j, Ny), next_index(k, Nz)
    @inbounds begin
        if j ≤ n[2] && k ≤ n[3]                                     # Hˣ
            H[i, j, k, 1] -= cy[j] * (E[i, j⁺, k, 3] - E[i, j, k, 3]) - cz[k] * (E[i, j, k⁺, 2] - E[i, j, k, 2])
        end
        if i ≤ n[1] && k ≤ n[3]                                     # Hʸ
            H[i, j, k, 2] -= cz[k] * (E[i, j, k⁺, 1] - E[i, j, k, 1]) - cx[i] * (E[i⁺, j, k, 3] - E[i, j, k, 3])
        end
        if i ≤ n[1] && j ≤ n[2]                                     # Hᶻ
            H[i, j, k, 3] -= cx[i] * (E[i⁺, j, k, 2] - E[i, j, k, 2]) - cy[j] * (E[i, j⁺, k, 1] - E[i, j, k, 1])
        end
    end
end

# ε∞ ∂ₜE = ∇×H. Each E component sits at the half node along its own axis and at nodes
# along the others, so its two derivatives take H at j − 1 and j. Nodes on walls stay zero.
@kernel function curl_update_E!(E, @Const(H), @Const(cx), @Const(cy), @Const(cz),
                                @Const(class), @Const(inv_eps), n, periodic)
    i, j, k = @index(Global, NTuple)
    Nx, Ny, Nz = size(E, 1), size(E, 2), size(E, 3)
    i⁻, j⁻, k⁻ = prev_index(i, Nx), prev_index(j, Ny), prev_index(k, Nz)
    I = (i, j, k)
    @inbounds begin
        if is_active_E(1, I, n, periodic)                           # Eˣ
            E[i, j, k, 1] += inv_eps[class[i, j, k, 1]] *
                             (cy[j] * (H[i, j, k, 3] - H[i, j⁻, k, 3]) - cz[k] * (H[i, j, k, 2] - H[i, j, k⁻, 2]))
        end
        if is_active_E(2, I, n, periodic)                           # Eʸ
            E[i, j, k, 2] += inv_eps[class[i, j, k, 2]] *
                             (cz[k] * (H[i, j, k, 1] - H[i, j, k⁻, 1]) - cx[i] * (H[i, j, k, 3] - H[i⁻, j, k, 3]))
        end
        if is_active_E(3, I, n, periodic)                           # Eᶻ
            E[i, j, k, 3] += inv_eps[class[i, j, k, 3]] *
                             (cx[i] * (H[i, j, k, 2] - H[i⁻, j, k, 2]) - cy[j] * (H[i, j, k, 1] - H[i, j⁻, k, 1]))
        end
    end
end

function apply_term!(s::LinearMaxwellState, ws, ::HStep, info)
    s.update_H!(ws.H, ws.E, s.cH..., s.ncells; ndrange = size(ws.H)[1:3])
    return nothing
end

function apply_term!(s::LinearMaxwellState, ws, ::EStep, info)
    m = ws.material
    s.update_E!(ws.E, ws.H, s.cE..., m.class, m.inv_eps, s.ncells, s.periodic; ndrange = size(ws.E)[1:3])
    return nothing
end

# Evaluated after a step, with E at t and H at t − Δt/2. The H at t + Δt/2 that the
# energy needs is H − Δt ∇×E, computed here on the host; each site weighs box_weight.
function term_energetics(s::LinearMaxwellState, ws, box)
    g = ws.grid
    E, H = Float64.(Array(ws.E)), Float64.(Array(ws.H))
    class = Array(ws.material.class)
    ε = ws.material.eps_inf
    n, periodic = ncells(g), periodic_axes(g)
    dt = g.dt
    N = size(E)[1:3]
    W = 0.0
    for I in CartesianIndices(E)
        c, J = I[4], Tuple(I)[1:3]
        if is_active_E(c, J, n, periodic)
            w = box_weight(box, :E, c, J)
            w > 0 && (W += w * ε[class[I]] * E[I]^2 * site_volume(g, :E, c, J) / 2)
        end
        if is_active_H(c, J, n)
            w = box_weight(box, :H, c, J)
            w > 0 || continue
            curl = 0.0                                  # (∇×E)_c at this H site
            for (a, b, sign) in ((mod1(c + 1, 3), mod1(c + 2, 3), 1.0), (mod1(c + 2, 3), mod1(c + 1, 3), -1.0))
                J⁺ = Base.setindex(J, next_index(J[a], N[a]), a)
                curl += sign * (E[J⁺..., b] - E[J..., b]) / (J[a] ≤ n[a] ? g.axes[a].widths[J[a]] : Inf)
            end
            W += w * H[I] * (H[I] - dt * curl) * site_volume(g, :H, c, J) / 2
        end
    end
    return (; stored = W, dissipated = 0.0)
end
