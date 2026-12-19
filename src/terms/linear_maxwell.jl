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
derivatives of H. Along an axis the scene does not have, all derivatives vanish. Inside the
layers of a [`CPML`](@ref) the same sweep stretches the derivatives across the layer.

With [`AnisotropicSubpixel`](@ref), ε∞⁻¹ is a tensor ε̃∞⁻¹ at the sites next to curved or
oblique interfaces. There the E half step adds Δt(∇×H − J) to D = ε̃∞ E, and at the end of
the step this term sets E = ε̃∞⁻¹ D ([`SubpixelTensor`](@ref)); those sites count E·D V/2 in
the energy below in place of ε∞ E² V/2.

Field energy, exact for the Yee scheme (H taken half a step before and after E):

```math
W = \sum_{\text{E sites}} ε_∞ E^2 \frac{V}{2}
  + \sum_{\text{H sites}} H(t - \tfrac{Δt}{2})\, H(t + \tfrac{Δt}{2}) \frac{V}{2} ,
```

with V the volume of each site ([`site_volume`](@ref)).
"""
struct LinearMaxwell <: AbstractTerm end

acts_on(::LinearMaxwell) = (HStep(), EStep(), EndStep())
reports_energy(::LinearMaxwell) = true

struct LinearMaxwellState{A,SH,SE,KH,KE,KD,KT}
    cH::NTuple{3,A}             # Δt/Δᵢ on each axis, for the derivatives of E
    cE::NTuple{3,A}             # Δt/Δ*ⱼ on each axis, for the derivatives of H
    stretch_H::SH               # CPML stretching of each axis, see curl_stretching
    stretch_E::SE
    D::A                        # D = ε̃∞ E at the tensor sites (empty without smoothing)
    E_prev::A                   # E at the tensor sites after the previous step
    ncells::NTuple{3,Int}
    periodic::NTuple{3,Bool}
    update_H!::KH
    update_E!::KE
    add_to_D!::KD
    tensor_field!::KT
end

function instantiate_term(::LinearMaxwell, grid::YeeGrid, ctx)
    T, dt, backend = field_type(ctx.precision), grid.dt, ctx.backend
    cH = map(ax -> to_device(backend, T[i ≤ ncells(ax) ? dt / ax.widths[i] : 0 for i in 1:nsites(ax)]), grid.axes)
    cE = map(ax -> to_device(backend, T[dt / dual_width(ax, j) for j in 1:nsites(ax)]), grid.axes)
    stretch = curl_stretching(Tuple(t for t in ctx.terms if t isa CPML), grid, ctx)
    t = ctx.material.tensor
    nt = t === nothing ? 0 : ntensor(t)
    return LinearMaxwellState(cH, cE, stretch.H, stretch.E, device_zeros(backend, T, nt), device_zeros(backend, T, nt),
                              ncells(grid), periodic_axes(grid), curl_update_H!(backend), curl_update_E!(backend),
                              add_to_D!(backend), tensor_field!(backend))
end

# Neighbours along an axis with N entries. On a periodic axis they wrap around; on a
# bounded one the sites that would need a wrapped neighbour are never updated.
@inline next_index(i, N) = i == N ? 1 : i + 1
@inline prev_index(i, N) = i == 1 ? N : i - 1

"""
    stretched(∂, s, w, a, I, k)

The difference ∂ along axis `a` at the site `I`, stretched inside a CPML layer: with w the
slice of the site (`s.slot`), κ⁻¹ ∂ + ψ, where ψ ← b ψ + a ∂ is kept in `s.ψ[…, k]`.
Outside the layers (w = 0) it is ∂. Slot k is 1 for the component that follows the axis
in cyclic order (Hʸ and Eʸ along x), 2 for the other one.
"""
@inline function stretched(∂, s, w, a, I, k)
    w == 0 && return ∂
    @inbounds begin
        L = Base.setindex(I, Int(w), a)
        ψ = s.coeff[1, w] * s.ψ[L..., k] + s.coeff[2, w] * ∂
        s.ψ[L..., k] = ψ
        return s.coeff[3, w] * ∂ + ψ
    end
end

# ∂ₜH = −∇×E. Each H component sits at the node along its own axis and at half nodes
# along the others, so its two derivatives take E at i and i + 1.
@kernel function curl_update_H!(H, @Const(E), @Const(cx), @Const(cy), @Const(cz), n, sx, sy, sz)
    i, j, k = @index(Global, NTuple)
    Nx, Ny, Nz = size(E, 1), size(E, 2), size(E, 3)
    i⁺, j⁺, k⁺ = next_index(i, Nx), next_index(j, Ny), next_index(k, Nz)
    I = (i, j, k)
    @inbounds begin
        wx, wy, wz = sx.slot[i], sy.slot[j], sz.slot[k]
        if j ≤ n[2] && k ≤ n[3]                                     # Hˣ
            ∂y = cy[j] * (E[i, j⁺, k, 3] - E[i, j, k, 3])
            ∂z = cz[k] * (E[i, j, k⁺, 2] - E[i, j, k, 2])
            H[i, j, k, 1] -= stretched(∂y, sy, wy, 2, I, 2) - stretched(∂z, sz, wz, 3, I, 1)
        end
        if i ≤ n[1] && k ≤ n[3]                                     # Hʸ
            ∂z = cz[k] * (E[i, j, k⁺, 1] - E[i, j, k, 1])
            ∂x = cx[i] * (E[i⁺, j, k, 3] - E[i, j, k, 3])
            H[i, j, k, 2] -= stretched(∂z, sz, wz, 3, I, 2) - stretched(∂x, sx, wx, 1, I, 1)
        end
        if i ≤ n[1] && j ≤ n[2]                                     # Hᶻ
            ∂x = cx[i] * (E[i⁺, j, k, 2] - E[i, j, k, 2])
            ∂y = cy[j] * (E[i, j⁺, k, 1] - E[i, j, k, 1])
            H[i, j, k, 3] -= stretched(∂x, sx, wx, 1, I, 2) - stretched(∂y, sy, wy, 2, I, 1)
        end
    end
end

# ε∞ ∂ₜE = ∇×H. Each E component sits at the half node along its own axis and at nodes
# along the others, so its two derivatives take H at j − 1 and j. Nodes on walls stay zero.
@kernel function curl_update_E!(E, @Const(H), @Const(cx), @Const(cy), @Const(cz),
                                @Const(class), @Const(inv_eps), n, periodic, sx, sy, sz)
    i, j, k = @index(Global, NTuple)
    Nx, Ny, Nz = size(E, 1), size(E, 2), size(E, 3)
    i⁻, j⁻, k⁻ = prev_index(i, Nx), prev_index(j, Ny), prev_index(k, Nz)
    I = (i, j, k)
    @inbounds begin
        wx, wy, wz = sx.slot[i], sy.slot[j], sz.slot[k]
        if is_active_E(1, I, n, periodic)                           # Eˣ
            ∂y = cy[j] * (H[i, j, k, 3] - H[i, j⁻, k, 3])
            ∂z = cz[k] * (H[i, j, k, 2] - H[i, j, k⁻, 2])
            E[i, j, k, 1] += inv_eps[class[i, j, k, 1]] * (stretched(∂y, sy, wy, 2, I, 2) - stretched(∂z, sz, wz, 3, I, 1))
        end
        if is_active_E(2, I, n, periodic)                           # Eʸ
            ∂z = cz[k] * (H[i, j, k, 1] - H[i, j, k⁻, 1])
            ∂x = cx[i] * (H[i, j, k, 3] - H[i⁻, j, k, 3])
            E[i, j, k, 2] += inv_eps[class[i, j, k, 2]] * (stretched(∂z, sz, wz, 3, I, 2) - stretched(∂x, sx, wx, 1, I, 1))
        end
        if is_active_E(3, I, n, periodic)                           # Eᶻ
            ∂x = cx[i] * (H[i, j, k, 2] - H[i⁻, j, k, 2])
            ∂y = cy[j] * (H[i, j, k, 1] - H[i, j⁻, k, 1])
            E[i, j, k, 3] += inv_eps[class[i, j, k, 3]] * (stretched(∂x, sx, wx, 1, I, 2) - stretched(∂y, sy, wy, 2, I, 1))
        end
    end
end

function apply_term!(s::LinearMaxwellState, ws, ::HStep, info)
    s.update_H!(ws.H, ws.E, s.cH..., s.ncells, s.stretch_H...; ndrange = size(ws.H)[1:3])
    return nothing
end

function apply_term!(s::LinearMaxwellState, ws, ::EStep, info)
    m = ws.material
    s.update_E!(ws.E, ws.H, s.cE..., m.class, m.inv_eps, s.ncells, s.periodic, s.stretch_E...;
                ndrange = size(ws.E)[1:3])
    return nothing
end

# At a tensor site the E half step (curl, sources, boundaries, with ε∞⁻¹ = 1) has added
# ΔD = Δt(∇×H − J) to E. Move it to D.
@kernel function add_to_D!(D, @Const(E), @Const(E_prev), @Const(site))
    t = @index(Global)
    @inbounds D[t] += E[site[t]] - E_prev[t]
end

# E = ε̃∞⁻¹ D at each tensor site.
@kernel function tensor_field!(E, E_prev, @Const(D), @Const(site), @Const(diag), @Const(first),
                               @Const(col), @Const(value))
    t = @index(Global)
    @inbounds begin
        e = diag[t] * D[t]
        for k in first[t]:(first[t + 1] - 1)
            e += value[k] * D[col[k]]
        end
        E[site[t]] = e
        E_prev[t] = e
    end
end

# Completes the E half step at the tensor sites, before the end-of-step terms and monitors
# read E. Without them there is nothing to do, and the schedule leaves the end step out.
runs_at(s::LinearMaxwellState, ::EndStep) = !isempty(s.D)

function apply_term!(s::LinearMaxwellState, ws, ::EndStep, info)
    t = ws.material.tensor
    t === nothing && return nothing
    nt = length(s.D)
    s.add_to_D!(s.D, ws.E, s.E_prev, t.site; ndrange = nt)
    s.tensor_field!(ws.E, s.E_prev, s.D, t.site, t.diag, t.first, t.col, t.value; ndrange = nt)
    return nothing
end

# The fields were set by hand: D = ε̃∞ E at the tensor sites.
function refresh_term!(s::LinearMaxwellState, ws)
    t = ws.material.tensor
    t === nothing && return nothing
    E = Float64.(Array(ws.E)[t.host.site])
    copyto!(s.D, eltype(s.D).(tensor_solve(t, E)))
    copyto!(s.E_prev, eltype(s.E_prev).(E))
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
    t = ws.material.tensor                              # tensor sites: E·D, not ε∞ E² with ε∞ = 1
    if t !== nothing
        D = Float64.(Array(s.D))
        place = CartesianIndices(E)
        for (k, site) in enumerate(t.host.site)
            I = place[site]
            w = box_weight(box, :E, I[4], Tuple(I)[1:3])
            w > 0 && (W += w * (E[site] * D[k] - E[site]^2) * t.host.volume[k] / 2)
        end
    end
    return (; stored = W, dissipated = 0.0)
end
