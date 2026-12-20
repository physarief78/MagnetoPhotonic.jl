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

# =======================================================================================
# Nodal DGTD in 2D, E in the plane: (Eˣ, Eʸ, Hᶻ) on triangles.
#
#     ε∞ ∂ₜEˣ = ∂_y Hᶻ,    ε∞ ∂ₜEʸ = −∂ₓ Hᶻ,    ∂ₜHᶻ = −(∂ₓ Eʸ − ∂_y Eˣ)
#
# in the strong form: the derivatives of the element's own polynomials, plus at each face
# the upwind correction lifted into the element. On a straight element the derivatives
# use the constant metric (rₓ, sₓ, r_y, s_y). On a curved element the right-hand side is
# weight-adjusted (WADG): with J-weighted derivatives and surface terms integrated exactly
# by quadrature, f = Wₖ (Pq (J ∇× u) + Lq (sJ c)), where Wₖ = Pq diag(1/J) Vq.
#
# Two layouts of the same arithmetic (see `dg_layout`): on the CPU one work-item takes a
# whole element, with its nodes in SIMD lanes and its work arrays in registers, node-local
# terms included; on a GPU one work-item takes one node, and the other terms run as
# kernels of their own.

"""
    upwind_correction(nx, ny, ΔEx, ΔEy, ΔHz, Y, ZY) -> c

The upwind flux of the in-plane Maxwell equations at a face with outward normal n, for the
jumps Δ = (exterior − interior) and the impedances Z = 1/√ε∞ on both sides:
c = (Z⁺ ΔHᶻ − n × ΔE)/(Z⁻ + Z⁺), with the face's weights (Y, ZY) = [`upwind_weights`](@ref)(Z⁻, Z⁺).
The element adds (n_y c/ε∞, −n_x c/ε∞, Z⁻ c) to (∂ₜEˣ, ∂ₜEʸ, ∂ₜHᶻ), lifted from the face (and
scaled by sJ/J): only tangential E and Hᶻ change. It removes energy in proportion to the
squared jumps.
"""
@inline upwind_correction(nx, ny, ΔEx, ΔEy, ΔHz, Y, ZY) = ZY * ΔHz - Y * (nx * ΔEy - ny * ΔEx)

"The weights 1/(Z⁻ + Z⁺) and Z⁺/(Z⁻ + Z⁺) of a face, computed once."
upwind_weights(Z⁻, Z⁺) = (1 / (Z⁻ + Z⁺), Z⁺ / (Z⁻ + Z⁺))

"""
    face_jump(q, n, k, e, stride) -> (ΔEx, ΔEy, ΔHz)

The jump at node n of element k, whose exterior node has the linear index e in q (0 on a
perfect conductor, which mirrors the tangential E and keeps Hᶻ); `stride` = size(q, 1).
"""
@inline function face_jump(q, n, k, e, stride)
    @inbounds begin
        Ex, Ey, Hz = q[n, 1, k], q[n, 2, k], q[n, 3, k]
        e == 0 && return (-2Ex, -2Ey, zero(Hz))
        return (q[e] - Ex, q[e + stride] - Ey, q[e + 2stride] - Hz)
    end
end

"A zero-padded copy of A with `rows` rows and `cols` columns."
function padded(A::AbstractMatrix, rows, cols = size(A, 2))
    B = zeros(rows, cols)
    B[axes(A, 1), axes(A, 2)] .= A
    return B
end

struct LinearMaxwellDGState{L,S,A,M,I,IM,Ar,K}
    layout::L
    sizes::S            # Val(Npad), Val(Nq), Val(Nfp), Val(Nfq), Val(Np), for the element kernels
    Dr::M               # padded to Npad × Npad
    Ds::M
    lift::M             # Npad × 3Nfp
    face_nodes::I       # node of each face point, 3Nfp
    straight::I         # the straight elements
    metric::M           # rₓ, sₓ, r_y, s_y of each element, 4 × K
    nx::M               # outward normals and sJ/J of each face, 3 × K
    ny::M
    fscale::M
    exterior::IM        # 3Nfp × K, see DGMesh
    inv_eps::A          # 1/ε∞ of each element
    Z::A                # impedance of each element
    upwind::Ar          # upwind_weights of each face, 2 × 3 × K
    face::Ar            # ElementKernels: nₓ, n_y, and sJ/J times Y nₓ, Y n_y, ZY of each face, 5 × 3 × K
    flux::M             # NodeKernels: upwind correction at each face node, 3Nfp × K
    curved::I
    curved_id::I        # position of each element among the curved ones, or 0
    VqDr::M             # Nq × Npad
    VqDs::M
    Pq::M               # Npad × Nq
    liftq::M            # Npad × 3Nfq
    Vf::M               # Nfq × Nfp
    Gq::Ar              # Nq × 4 × Kc
    Wk::Ar              # Npad × Npad × Kc
    nq::Ar              # 2 × 3Nfq × Kc
    sJq::M              # 3Nfq × Kc
    vol::Ar             # NodeKernels: J ∇× u at the volume points, Nq × 3 × Kc
    fluxq::M            # NodeKernels: sJ c at the face points, 3Nfq × Kc
    rhsJ::Ar            # NodeKernels: projected J-weighted right-hand side, Npad × 3 × Kc
    kernels::K
end

function instantiate_term(::LinearMaxwell, m::DGMesh, ctx)
    T, backend = field_type(ctx.precision), ctx.backend
    layout = dg_layout(backend)
    ref, K, Np = m.ref, nelements(m), m.npad
    Nfp, Nq, Nfq, Kc = nface_nodes(ref), length(ref.wq), length(ref.tf), length(m.curved)
    dev(x) = to_device(backend, T.(x))
    idx(x) = to_device(backend, Int32.(x))
    ε = [m.media[i].eps_inf for i in m.medium]
    Z = 1 ./ sqrt.(ε)
    upwind, face = zeros(2, 3, K), zeros(5, 3, K)
    for k in 1:K, f in 1:3
        e = m.exterior[(f-1)*Nfp+1, k]
        Y, ZY = upwind_weights(Z[k], e == 0 ? Z[k] : Z[(e - 1) ÷ (3Np) + 1])
        upwind[:, f, k] .= (Y, ZY)
        nx, ny, sc = m.nx[f, k], m.ny[f, k], m.fscale[f, k]
        face[:, f, k] .= (nx, ny, sc * Y * nx, sc * Y * ny, sc * ZY)
    end
    straight = [k for k in 1:K if m.curved_id[k] == 0]
    Wk = zeros(Np, Np, Kc)
    Wk[1:nnodes(m), 1:nnodes(m), :] .= m.Wk
    node = layout isa NodeKernels
    kernels = node ?
        (face_flux! = dg_face_flux!(backend), straight_rhs! = dg_straight_rhs!(backend),
         curved_volume! = dg_curved_volume!(backend), curved_flux! = dg_curved_flux!(backend),
         curved_project! = dg_curved_project!(backend), curved_rhs! = dg_curved_rhs!(backend)) :
        # one element per work-group: POCL then vectorizes the node loops, not across elements
        (elements! = dg_elements!(backend, 1),)
    return LinearMaxwellDGState(
        layout, (Val(Np), Val(Nq), Val(Nfp), Val(Nfq), Val(nnodes(m))), dev(padded(ref.Dr, Np, Np)), dev(padded(ref.Ds, Np, Np)), dev(padded(ref.lift, Np)),
        idx(vec(ref.face_nodes)), idx(straight), dev(permutedims(hcat(m.rx, m.sx, m.ry, m.sy))),
        dev(m.nx), dev(m.ny), dev(m.fscale), idx(m.exterior), dev(1 ./ ε), dev(Z), dev(upwind), dev(node ? zeros(5, 3, 0) : face),
        device_zeros(backend, T, node ? 3Nfp : 0, node ? K : 0),
        idx(m.curved), idx(m.curved_id), dev(padded(ref.VqDr, Nq, Np)), dev(padded(ref.VqDs, Nq, Np)), dev(padded(ref.Pq, Np)),
        dev(padded(ref.liftq, Np)), dev(ref.Vf), dev(m.Gq), dev(Wk), dev(m.nq), dev(m.sJq),
        device_zeros(backend, T, node ? Nq : 0, 3, node ? Kc : 0), device_zeros(backend, T, node ? 3Nfq : 0, node ? Kc : 0),
        device_zeros(backend, T, node ? Np : 0, 3, node ? Kc : 0), kernels)
end

# The rates of every element: curl, fluxes and the node-local terms, into the register.
function apply_term!(s::LinearMaxwellDGState{ElementKernels}, ws, ::RKStage, info)
    T = eltype(ws.q)
    ops = (; s.face_nodes, s.exterior, s.Dr, s.Ds, s.lift, s.metric, s.face, s.inv_eps, s.Z, s.curved_id, s.VqDr, s.VqDs,
           s.Gq, s.Pq, s.liftq, s.Vf, s.nq, s.sJq, s.Wk, s.upwind)
    s.kernels.elements!(ws.res, ws.q, ops, ws.locals, T(info.a), T(info.b), T(info.dt), info.t, s.sizes...;
                        ndrange = size(ws.q, 3))
    return nothing
end

function apply_term!(s::LinearMaxwellDGState{NodeKernels}, ws, ::RKStage, info)
    T = eltype(ws.q)
    a, dt = T(info.a), T(info.dt)
    Np, Nfp = size(ws.q, 1), size(s.lift, 2) ÷ 3
    kn = s.kernels
    if !isempty(s.straight)
        kn.face_flux!(s.flux, ws.q, s.straight, s.face_nodes, s.exterior, s.nx, s.ny, s.fscale, s.Z, s.upwind, Nfp;
                      ndrange = (3Nfp, length(s.straight)))
        kn.straight_rhs!(ws.res, ws.q, s.flux, s.straight, s.Dr, s.Ds, s.lift, s.metric, s.nx, s.ny, s.inv_eps, s.Z,
                         a, dt, Nfp; ndrange = (Np, length(s.straight)))
    end
    if !isempty(s.curved)
        Kc = length(s.curved)
        kn.curved_volume!(s.vol, ws.q, s.curved, s.VqDr, s.VqDs, s.Gq; ndrange = (size(s.vol, 1), Kc))
        kn.curved_flux!(s.fluxq, ws.q, s.curved, s.face_nodes, s.exterior, s.Vf, s.nq, s.sJq, s.Z, s.upwind, Nfp;
                        ndrange = (size(s.fluxq, 1), Kc))
        kn.curved_project!(s.rhsJ, s.vol, s.fluxq, s.curved, s.Pq, s.liftq, s.nq, s.Z; ndrange = (Np, Kc))
        kn.curved_rhs!(ws.res, s.rhsJ, s.curved, s.Wk, s.inv_eps, a, dt; ndrange = (Np, Kc))
    end
    return nothing
end

term_energetics(s::LinearMaxwellDGState, ws, box) = (; stored = field_energy(ws), dissipated = 0.0)

# ---------------------------------------------------------------------------------------
# CPU: one work-item per element.

# Elements of both kinds in one launch, so the costly curved ones share the threads with the rest.
@kernel function dg_elements!(res, @Const(q), ops, locals, a, b, dt, t, vp, vq, vf, vfq, vn)
    k = @index(Global)
    c = @inbounds Int(ops.curved_id[k])
    if c == 0
        straight_element!(res, q, ops, locals, k, a, b, dt, t, vp, vf, vn)
    else
        curved_element!(res, q, ops, locals, k, c, a, b, dt, t, vp, vq, vf, vfq, vn)
    end
end

# Straight element: the curl from the derivative matrices, the upwind corrections lifted
# from the faces, and the Runge–Kutta register r ← a r + Δt f.
@inline function straight_element!(res, q, ops, locals, k, a, b, dt, t, ::Val{NP}, ::Val{NF}, ::Val{NN}) where {NP,NF,NN}
    T = typeof(a)
    (; face_nodes, exterior, Dr, Ds, lift, metric, face, inv_eps, Z) = ops
    @inbounds begin
        rx, sx, ry, sy = metric[1, k], metric[2, k], metric[3, k], metric[4, k]
        fH, hr, hs = zero(MVector{NP,T}), zero(MVector{NP,T}), zero(MVector{NP,T})
        for j in 1:NN                                   # the padded columns of Dr and Ds are zero
            Ex, Ey, Hz = q[j, 1, k], q[j, 2, k], q[j, 3, k]
            ur, us = ry * Ex - rx * Ey, sy * Ex - sx * Ey
            @simd ivdep for i in 1:NP
                dr, ds = Dr[i, j], Ds[i, j]
                fH[i] = muladd(ds, us, muladd(dr, ur, fH[i]))
                hr[i] = muladd(dr, Hz, hr[i])
                hs[i] = muladd(ds, Hz, hs[i])
            end
        end
        fx, fy = zero(MVector{NP,T}), zero(MVector{NP,T})
        @simd ivdep for i in 1:NP
            fx[i] = ry * hr[i] + sy * hs[i]
            fy[i] = -(rx * hr[i] + sx * hs[i])
        end
        Zk = Z[k]
        for f in 1:3
            w = zero(MVector{NP,T})
            ax, ay, bh = face[3, f, k], face[4, f, k], face[5, f, k]
            for l in 1:NF
                p = (f - 1) * NF + l
                ΔEx, ΔEy, ΔHz = face_jump(q, Int(face_nodes[p]), k, Int(exterior[p, k]), NP)
                c = bh * ΔHz - (ax * ΔEy - ay * ΔEx)          # sJ/J × upwind_correction
                @simd ivdep for i in 1:NP
                    w[i] = muladd(lift[i, p], c, w[i])
                end
            end
            nxf, nyf = face[1, f, k], face[2, f, k]
            @simd ivdep for i in 1:NP
                fH[i] += Zk * w[i]
                fx[i] += nyf * w[i]
                fy[i] -= nxf * w[i]
            end
        end
        finish_element!(res, q, k, fx, fy, fH, inv_eps[k], locals, a, b, dt, t, Val(NP))
    end
    return nothing
end

"""
    finish_element!(res, q, k, fx, fy, fH, ε⁻¹, locals, a, b, dt, t, Val(NP))

The end of an element's stage on the CPU: the rates of E are ε∞⁻¹ times the curl terms,
each node-local term in `locals` adds its own rates (`local_rates!`, which also advances
the term's own variables), and the register advances, r ← a r + Δt f.
"""
@inline function finish_element!(res, q, k, fx, fy, fH, ie, locals, a, b, dt, t, ::Val{NP}) where {NP}
    @inbounds begin
        @simd ivdep for i in 1:NP
            fx[i] *= ie
            fy[i] *= ie
        end
        apply_locals!(locals, fx, fy, fH, q, k, ie, a, b, dt, t, Val(NP))
        @simd ivdep for i in 1:NP
            res[i, 1, k] = a * res[i, 1, k] + dt * fx[i]
            res[i, 2, k] = a * res[i, 2, k] + dt * fy[i]
            res[i, 3, k] = a * res[i, 3, k] + dt * fH[i]
        end
    end
    return nothing
end

@inline apply_locals!(::Tuple{}, fx, fy, fH, q, k, ie, a, b, dt, t, vnp) = nothing
@inline function apply_locals!(locals::Tuple, fx, fy, fH, q, k, ie, a, b, dt, t, vnp)
    local_rates!(first(locals), fx, fy, fH, q, k, ie, a, b, dt, t, vnp)
    return apply_locals!(Base.tail(locals), fx, fy, fH, q, k, ie, a, b, dt, t, vnp)
end

# Curved element: J ∇× u at the volume points and sJ c at the face points, projected and
# lifted (Pq, Lq), then the weight-adjusted inverse mass Wₖ and the register.
@inline function curved_element!(res, q, ops, locals, k, c, a, b, dt, t, ::Val{NP}, ::Val{NQ}, ::Val{NF}, ::Val{NFQ},
                                 ::Val{NN}) where {NP,NQ,NF,NFQ,NN}
    T = typeof(a)
    (; face_nodes, exterior, VqDr, VqDs, Gq, Pq, liftq, Vf, nq, sJq, Wk, inv_eps, Z, upwind) = ops
    @inbounds begin
        xr, xs, yr, ys = zero(MVector{NQ,T}), zero(MVector{NQ,T}), zero(MVector{NQ,T}), zero(MVector{NQ,T})
        hr, hs = zero(MVector{NQ,T}), zero(MVector{NQ,T})
        for j in 1:NN                                   # the padded columns are zero
            Ex, Ey, Hz = q[j, 1, k], q[j, 2, k], q[j, 3, k]
            @simd ivdep for p in 1:NQ
                dr, ds = VqDr[p, j], VqDs[p, j]
                xr[p] = muladd(dr, Ex, xr[p])
                xs[p] = muladd(ds, Ex, xs[p])
                yr[p] = muladd(dr, Ey, yr[p])
                ys[p] = muladd(ds, Ey, ys[p])
                hr[p] = muladd(dr, Hz, hr[p])
                hs[p] = muladd(ds, Hz, hs[p])
            end
        end
        fx, fy, fH = zero(MVector{NP,T}), zero(MVector{NP,T}), zero(MVector{NP,T})
        for p in 1:NQ
            Jrx, Jsx, Jry, Jsy = Gq[p, 1, c], Gq[p, 2, c], Gq[p, 3, c], Gq[p, 4, c]
            vx = Jry * hr[p] + Jsy * hs[p]                                     # J ∂_y Hᶻ
            vy = -(Jrx * hr[p] + Jsx * hs[p])                                  # −J ∂ₓ Hᶻ
            vH = (Jry * xr[p] + Jsy * xs[p]) - (Jrx * yr[p] + Jsx * ys[p])     # −J (∂ₓEʸ − ∂_yEˣ)
            @simd ivdep for i in 1:NP
                w = Pq[i, p]
                fx[i] = muladd(w, vx, fx[i])
                fy[i] = muladd(w, vy, fy[i])
                fH[i] = muladd(w, vH, fH[i])
            end
        end
        Zk = Z[k]
        jx, jy, jh = zero(MVector{NF,T}), zero(MVector{NF,T}), zero(MVector{NF,T})
        for f in 1:3
            for l in 1:NF
                fp = (f - 1) * NF + l
                jx[l], jy[l], jh[l] = face_jump(q, Int(face_nodes[fp]), k, Int(exterior[fp, k]), NP)
            end
            for iq in 1:NFQ
                ΔEx = ΔEy = ΔHz = zero(T)
                for l in 1:NF
                    v = Vf[iq, l]
                    ΔEx, ΔEy, ΔHz = muladd(v, jx[l], ΔEx), muladd(v, jy[l], ΔEy), muladd(v, jh[l], ΔHz)
                end
                p = (f - 1) * NFQ + iq
                n1, n2 = nq[1, p, c], nq[2, p, c]
                cq = sJq[p, c] * upwind_correction(n1, n2, ΔEx, ΔEy, ΔHz, upwind[1, f, k], upwind[2, f, k])
                @simd ivdep for i in 1:NP
                    w = liftq[i, p] * cq
                    fx[i] = muladd(n2, w, fx[i])
                    fy[i] = muladd(-n1, w, fy[i])
                    fH[i] = muladd(Zk, w, fH[i])
                end
            end
        end
        gx, gy, gH = zero(MVector{NP,T}), zero(MVector{NP,T}), zero(MVector{NP,T})
        for j in 1:NN
            ux, uy, uH = fx[j], fy[j], fH[j]
            @simd ivdep for i in 1:NP
                w = Wk[i, j, c]
                gx[i] = muladd(w, ux, gx[i])
                gy[i] = muladd(w, uy, gy[i])
                gH[i] = muladd(w, uH, gH[i])
            end
        end
        finish_element!(res, q, k, gx, gy, gH, inv_eps[k], locals, a, b, dt, t, Val(NP))
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# GPU: one work-item per node.

# Straight elements, 1: the upwind correction at every face node, times sJ/J.
@kernel function dg_face_flux!(flux, @Const(q), @Const(straight), @Const(face_nodes), @Const(exterior),
                               @Const(nx), @Const(ny), @Const(fscale), @Const(Z), @Const(upwind), Nfp)
    p, e = @index(Global, NTuple)
    @inbounds begin
        k = Int(straight[e])
        f = (p - 1) ÷ Nfp + 1
        ΔEx, ΔEy, ΔHz = face_jump(q, Int(face_nodes[p]), k, Int(exterior[p, k]), size(q, 1))
        flux[p, k] = fscale[f, k] * upwind_correction(nx[f, k], ny[f, k], ΔEx, ΔEy, ΔHz, upwind[1, f, k], upwind[2, f, k])
    end
end

# Straight elements, 2: the curl, the lifted corrections and the register.
@kernel function dg_straight_rhs!(res, @Const(q), @Const(flux), @Const(straight), @Const(Dr), @Const(Ds),
                                  @Const(lift), @Const(metric), @Const(nx), @Const(ny), @Const(inv_eps), @Const(Z),
                                  a, dt, Nfp)
    i, e = @index(Global, NTuple)
    @inbounds begin
        k = Int(straight[e])
        rx, sx, ry, sy = metric[1, k], metric[2, k], metric[3, k], metric[4, k]
        curl_H = hr = hs = zero(a)
        for j in axes(Dr, 2)
            Ex, Ey, Hz = q[j, 1, k], q[j, 2, k], q[j, 3, k]
            dr, ds = Dr[i, j], Ds[i, j]
            curl_H += dr * (ry * Ex - rx * Ey) + ds * (sy * Ex - sx * Ey)
            hr += dr * Hz
            hs += ds * Hz
        end
        fH = curl_H
        fx = ry * hr + sy * hs
        fy = -(rx * hr + sx * hs)
        for f in 1:3
            w = zero(a)
            for l in 1:Nfp
                p = (f - 1) * Nfp + l
                w += lift[i, p] * flux[p, k]
            end
            fH += Z[k] * w
            fx += ny[f, k] * w
            fy -= nx[f, k] * w
        end
        res[i, 1, k] = a * res[i, 1, k] + dt * inv_eps[k] * fx
        res[i, 2, k] = a * res[i, 2, k] + dt * inv_eps[k] * fy
        res[i, 3, k] = a * res[i, 3, k] + dt * fH
    end
end

# Curved elements, 1: J ∇× u at the volume points.
@kernel function dg_curved_volume!(vol, @Const(q), @Const(curved), @Const(VqDr), @Const(VqDs), @Const(Gq))
    p, c = @index(Global, NTuple)
    @inbounds begin
        k = Int(curved[c])
        xr = xs = yr = ys = hr = hs = zero(eltype(vol))
        for j in axes(VqDr, 2)
            dr, ds = VqDr[p, j], VqDs[p, j]
            xr += dr * q[j, 1, k]
            xs += ds * q[j, 1, k]
            yr += dr * q[j, 2, k]
            ys += ds * q[j, 2, k]
            hr += dr * q[j, 3, k]
            hs += ds * q[j, 3, k]
        end
        Jrx, Jsx, Jry, Jsy = Gq[p, 1, c], Gq[p, 2, c], Gq[p, 3, c], Gq[p, 4, c]
        vol[p, 1, c] = Jry * hr + Jsy * hs
        vol[p, 2, c] = -(Jrx * hr + Jsx * hs)
        vol[p, 3, c] = (Jry * xr + Jsy * xs) - (Jrx * yr + Jsx * ys)
    end
end

# Curved elements, 2: sJ c at the face points, from the traces interpolated from the face nodes.
@kernel function dg_curved_flux!(fluxq, @Const(q), @Const(curved), @Const(face_nodes), @Const(exterior),
                                 @Const(Vf), @Const(nq), @Const(sJq), @Const(Z), @Const(upwind), Nfp)
    p, c = @index(Global, NTuple)
    @inbounds begin
        k = Int(curved[c])
        Nfq = size(Vf, 1)
        f = (p - 1) ÷ Nfq + 1
        i = p - (f - 1) * Nfq
        ΔEx = ΔEy = ΔHz = zero(eltype(fluxq))
        for l in 1:Nfp
            fp = (f - 1) * Nfp + l
            jx, jy, jh = face_jump(q, Int(face_nodes[fp]), k, Int(exterior[fp, k]), size(q, 1))
            v = Vf[i, l]
            ΔEx += v * jx
            ΔEy += v * jy
            ΔHz += v * jh
        end
        fluxq[p, c] = sJq[p, c] * upwind_correction(nq[1, p, c], nq[2, p, c], ΔEx, ΔEy, ΔHz, upwind[1, f, k], upwind[2, f, k])
    end
end

# Curved elements, 3: project the J-weighted volume terms and lift the surface terms.
@kernel function dg_curved_project!(rhsJ, @Const(vol), @Const(fluxq), @Const(curved), @Const(Pq), @Const(liftq),
                                    @Const(nq), @Const(Z))
    i, c = @index(Global, NTuple)
    @inbounds begin
        fx = fy = fH = zero(eltype(rhsJ))
        for p in axes(Pq, 2)
            w = Pq[i, p]
            fx += w * vol[p, 1, c]
            fy += w * vol[p, 2, c]
            fH += w * vol[p, 3, c]
        end
        Zk = Z[curved[c]]
        for p in axes(liftq, 2)
            w = liftq[i, p] * fluxq[p, c]
            fx += nq[2, p, c] * w
            fy -= nq[1, p, c] * w
            fH += Zk * w
        end
        rhsJ[i, 1, c], rhsJ[i, 2, c], rhsJ[i, 3, c] = fx, fy, fH
    end
end

# Curved elements, 4: the weight-adjusted inverse mass, and the register.
@kernel function dg_curved_rhs!(res, @Const(rhsJ), @Const(curved), @Const(Wk), @Const(inv_eps), a, dt)
    i, c = @index(Global, NTuple)
    @inbounds begin
        k = Int(curved[c])
        fx = fy = fH = zero(a)
        for j in axes(Wk, 2)
            w = Wk[i, j, c]
            fx += w * rhsJ[j, 1, c]
            fy += w * rhsJ[j, 2, c]
            fH += w * rhsJ[j, 3, c]
        end
        res[i, 1, k] = a * res[i, 1, k] + dt * inv_eps[k] * fx
        res[i, 2, k] = a * res[i, 2, k] + dt * inv_eps[k] * fy
        res[i, 3, k] = a * res[i, 3, k] + dt * fH
    end
end
