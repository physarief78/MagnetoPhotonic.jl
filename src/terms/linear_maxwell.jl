@doc raw"""
    LinearMaxwell()

Maxwell's curl equations with the instantaneous permittivity ε∞ of each medium. In
internal units (``ε_0 = μ_0 = c_0 = 1``)

```math
ε_∞ ∂_t \mathbf E = ∇ × \mathbf H - \mathbf J , \qquad ∂_t \mathbf H = -∇ × \mathbf E ,
```

where ``\mathbf J`` comprises the currents of the other terms, which run after this one in
each half step. On the Yee grid, every derivative is the difference of two neighbouring
sites divided by their distance, which is the cell width Δ for derivatives of E and the dual
width Δ* for derivatives of H. Along an axis that the scene does not have, all derivatives
vanish. Inside the layers of a [`CPML`](@ref), the same sweep stretches the derivatives
across the layer.

With [`AnisotropicSubpixel`](@ref), ε∞⁻¹ is a tensor ε̃∞⁻¹ at the sites next to curved or
oblique interfaces. At these sites, the E half step adds Δt(∇×H − J) to D = ε̃∞ E, and at
the end of the step this term sets E = ε̃∞⁻¹ D ([`SubpixelTensor`](@ref)). Their
contribution to the energy below is E·D V/2 in place of ε∞ E² V/2.

Field energy, exact for the Yee scheme (H taken half a step before and after E):

```math
W = \sum_{\text{E sites}} ε_∞ E^2 \frac{V}{2}
  + \sum_{\text{H sites}} H(t - \tfrac{Δt}{2})\, H(t + \tfrac{Δt}{2}) \frac{V}{2} ,
```

with V the volume of each site ([`site_volume`](@ref)).
"""
struct LinearMaxwell <: AbstractTerm end
supports_ranks(::LinearMaxwell) = true

acts_on(::LinearMaxwell) = (HStep(), EStep(), EndStep())
reports_energy(::LinearMaxwell) = true

struct LinearMaxwellState{A,F,SH,SE,OH,OE,KH,KE,KD,KT,X}
    cH::NTuple{3,A}             # Δt/Δᵢ on each axis, for the derivatives of E
    cE::NTuple{3,A}             # Δt/Δ*ⱼ on each axis, for the derivatives of H
    stretch_H::SH               # CPML stretching of each axis, see curl_stretching
    stretch_E::SE
    D::F                        # D = ε̃∞ E at the tensor sites (empty without smoothing)
    E_prev::F                   # E at the tensor sites after the previous step
    ncells::NTuple{3,Int}
    periodic::NTuple{3,Bool}
    ops_H::OH                   # KernelOps: pre-adapted device views for curl_update_H!
    ops_E::OE                   # KernelOps: pre-adapted device views for curl_update_E!
    update_H!::KH
    update_E!::KE
    add_to_D!::KD
    tensor_field!::KT
    halo::X                     # with several ranks, the exchange of E with the neighbours (HaloExchange), else nothing
end

function yee_workgroup(backend, dims, ::Type{F}) where {F}
    backend isa typeof(KernelAbstractions.CPU()) && return nothing
    dims[2] == 1 && dims[3] == 1 && return (256, 1, 1)
    # In 3D the larger Float64 stencil benefits from backend launch tuning.
    # Keep the short, contiguous rows for mixed-precision fields.
    F === Float64 && dims[3] > 1 && return nothing
    return (32, 4, 1)
end
gpu_linear_group(backend) = backend isa typeof(KernelAbstractions.CPU()) ? nothing : 256
make_kernel(f, backend, wg) = wg === nothing ? f(backend) : f(backend, wg)

function instantiate_term(::LinearMaxwell, grid::YeeGrid, ctx)
    T, F, dt, backend = field_type(ctx.precision), field_number(ctx), grid.dt, ctx.backend
    cH = map(ax -> to_device(backend, T[i ≤ ncells(ax) ? dt / ax.widths[i] : 0 for i in 1:nsites(ax)]), grid.axes)
    cE = map(ax -> to_device(backend, T[dt / dual_width(ax, j) for j in 1:nsites(ax)]), grid.axes)
    stretch = curl_stretching(Tuple(t for t in ctx.terms if t isa CPML), grid, ctx)
    t = ctx.material.tensor
    nt = t === nothing ? 0 : ntensor(t)
    dims = array_size(grid)
    wg = yee_workgroup(backend, dims, F)
    wg1 = gpu_linear_group(backend)
    ops_H = KernelOps(device_view(backend, (; cH, stretch = stretch.H)))
    ops_E = KernelOps(device_view(backend, (; cE, stretch = stretch.E, class = ctx.material.class, inv_eps = ctx.material.inv_eps)))
    return LinearMaxwellState(cH, cE, stretch.H, stretch.E, device_zeros(backend, F, nt), device_zeros(backend, F, nt),
                              ncells(grid), periodic_axes(grid), ops_H, ops_E,
                              make_kernel(curl_update_H!, backend, wg), make_kernel(curl_update_E!, backend, wg),
                              make_kernel(add_to_D!, backend, wg1), make_kernel(tensor_field!, backend, wg1),
                              HaloExchange(ranks_of(grid), grid, F, backend))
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
@kernel function curl_update_H!(H, @Const(E), ops, n)
    i, j, k = @index(Global, NTuple)
    Nx, Ny, Nz = size(E, 1), size(E, 2), size(E, 3)
    i⁺, j⁺, k⁺ = next_index(i, Nx), next_index(j, Ny), next_index(k, Nz)
    I = (i, j, k)
    cx, cy, cz = ops.cH
    sx, sy, sz = ops.stretch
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
@kernel function curl_update_E!(E, @Const(H), ops, n, periodic)
    i, j, k = @index(Global, NTuple)
    Nx, Ny, Nz = size(E, 1), size(E, 2), size(E, 3)
    i⁻, j⁻, k⁻ = prev_index(i, Nx), prev_index(j, Ny), prev_index(k, Nz)
    I = (i, j, k)
    cx, cy, cz = ops.cE
    sx, sy, sz = ops.stretch
    class, inv_eps = ops.class, ops.inv_eps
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
    GC.@preserve s ws begin
        s.update_H!(ws.H, ws.E, s.ops_H.data, s.ncells; ndrange = size(ws.H)[1:3])
    end
    return nothing
end

function apply_term!(s::LinearMaxwellState, ws, ::EStep, info)
    GC.@preserve s ws begin
        s.update_E!(ws.E, ws.H, s.ops_E.data, s.ncells, s.periodic; ndrange = size(ws.E)[1:3])
    end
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
# With several ranks E in the ghost cells comes from the neighbours here.
runs_at(s::LinearMaxwellState, ::EndStep) = !isempty(s.D) || s.halo !== nothing

function apply_term!(s::LinearMaxwellState, ws, ::EndStep, info)
    solve_tensor!(s, ws, ws.material.tensor)
    s.halo === nothing && return nothing
    exchange_fields!(s.halo, ws.E, ws.backend)
    keep_tensor_field!(s, ws, ws.material.tensor)
    return nothing
end

solve_tensor!(s, ws, ::Nothing) = nothing
function solve_tensor!(s, ws, t)
    nt = length(s.D)
    nt == 0 && return nothing
    s.add_to_D!(s.D, ws.E, s.E_prev, t.site; ndrange = nt)
    s.tensor_field!(ws.E, s.E_prev, s.D, t.site, t.diag, t.first, t.col, t.value; ndrange = nt)
    return nothing
end

# The E of a neighbour replaces that of the ghost sites, and the next step adds ΔD to it.
keep_tensor_field!(s, ws, ::Nothing) = nothing
function keep_tensor_field!(s, ws, t)
    isempty(s.D) || copy_sites!(ws.backend)(s.E_prev, ws.E, t.site; ndrange = length(s.D))
    return nothing
end
@kernel function copy_sites!(to, @Const(F), @Const(site))
    i = @index(Global)
    @inbounds to[i] = F[site[i]]
end

# The fields were set by hand: D = ε̃∞ E at the tensor sites.
function refresh_term!(s::LinearMaxwellState, ws)
    t = ws.material.tensor
    s.halo === nothing || exchange_fields!(s.halo, ws.E, ws.backend)
    t === nothing && return nothing
    E = host64(ws.E)[t.host.site]
    copyto!(s.D, eltype(s.D).(tensor_solve(t, E)))
    copyto!(s.E_prev, eltype(s.E_prev).(E))
    return nothing
end

# Evaluated after a step, with E at t and H at t − Δt/2. The H at t + Δt/2 that the
# energy needs is H − Δt ∇×E, computed here on the host; each site weighs box_weight.
function term_energetics(s::LinearMaxwellState, ws, box)
    g = ws.grid
    E, H = host64(ws.E), host64(ws.H)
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
            w > 0 && (W += w * ε[class[I]] * mean_product(E[I], E[I]) * site_volume(g, :E, c, J) / 2)
        end
        if is_active_H(c, J, n)
            w = box_weight(box, :H, c, J)
            w > 0 || continue
            curl = zero(eltype(E))                      # (∇×E)_c at this H site
            for (a, b, sign) in ((mod1(c + 1, 3), mod1(c + 2, 3), 1.0), (mod1(c + 2, 3), mod1(c + 1, 3), -1.0))
                E⁺ = E[Base.setindex(J, next_index(J[a], N[a]), a)..., b]
                J[a] == N[a] && (E⁺ = shifted(E⁺, g.axes[a].wrap))
                curl += sign * (E⁺ - E[J..., b]) / (J[a] ≤ n[a] ? g.axes[a].widths[J[a]] : Inf)
            end
            W += w * mean_product(H[I], H[I] - dt * curl) * site_volume(g, :H, c, J) / 2
        end
    end
    t = ws.material.tensor                              # tensor sites: E·D, not ε∞ E² with ε∞ = 1
    if t !== nothing
        D = host64(s.D)
        place = CartesianIndices(E)
        for (k, site) in enumerate(t.host.site)
            I = place[site]
            w = box_weight(box, :E, I[4], Tuple(I)[1:3])
            w > 0 && (W += w * (mean_product(E[site], D[k]) - mean_product(E[site], E[site])) * t.host.volume[k] / 2)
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

The jump at node n of element k, whose exterior node has the linear index e in q. On the
outer boundary e is 0 for a perfect conductor, which mirrors the tangential E and keeps Hᶻ,
and −1 for an absorbing boundary, where the field outside is zero (first-order
Silver–Müller); see [`NodalDGTD`](@ref). `stride` = size(q, 1).
"""
@inline function face_jump(q, n, k, e, stride)
    @inbounds begin
        Ex, Ey, Hz = q[n, 1, k], q[n, 2, k], q[n, 3, k]
        e == 0 && return (-2Ex, -2Ey, zero(Hz))
        e < 0 && return (-Ex, -Ey, -Hz)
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
        Y, ZY = upwind_weights(Z[k], e ≤ 0 ? Z[k] : Z[(e - 1) ÷ (3Np) + 1])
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
        dev(m.nx), dev(m.ny), dev(m.fscale), idx(exterior_nodes(m)), dev(1 ./ ε), dev(Z), dev(upwind), dev(node ? zeros(5, 3, 0) : face),
        device_zeros(backend, T, node ? 3Nfp : 0, node ? K : 0),
        idx(m.curved), idx(m.curved_id), dev(padded(ref.VqDr, Nq, Np)), dev(padded(ref.VqDs, Nq, Np)), dev(padded(ref.Pq, Np)),
        dev(padded(ref.liftq, Np)), dev(ref.Vf), dev(m.Gq), dev(Wk), dev(m.nq), dev(m.sJq),
        device_zeros(backend, T, node ? Nq : 0, 3, node ? Kc : 0), device_zeros(backend, T, node ? 3Nfq : 0, node ? Kc : 0),
        device_zeros(backend, T, node ? Np : 0, 3, node ? Kc : 0), kernels)
end

"What the element kernels read, with the nodes across the faces as `exterior` gives them."
element_operators(s::LinearMaxwellDGState, exterior = s.exterior) =
    (; s.face_nodes, exterior, s.Dr, s.Ds, s.lift, s.metric, s.face, s.inv_eps, s.Z, s.curved_id, s.VqDr, s.VqDs,
     s.Gq, s.Pq, s.liftq, s.Vf, s.nq, s.sJq, s.Wk, s.upwind)

# The rates of every element: curl, fluxes and the node-local terms, into the register.
function apply_term!(s::LinearMaxwellDGState{ElementKernels}, ws, ::RKStage, info)
    T = eltype(ws.q)
    s.kernels.elements!(ws.res, ws.q, element_operators(s), ws.locals, T(info.a), T(info.b), T(info.dt), info.t, s.sizes...;
                        ndrange = size(ws.res, 3))
    return nothing
end

function apply_term!(s::LinearMaxwellDGState{NodeKernels}, ws, ::RKStage, info)
    remaining = remaining_elements(ws.ghosts)
    return maxwell_stage!(s, ws, remaining === nothing ? s : remaining, info)
end

"The kernels of a GPU: res ← a res + Δt L(q) in the elements that `e` lists, with the arrays of its curved ones."
function maxwell_nodes!(s::LinearMaxwellDGState{NodeKernels}, res, q, exterior, e, a, dt)
    Np, Nfp = size(q, 1), size(s.lift, 2) ÷ 3
    kn = s.kernels
    if !isempty(e.straight)
        kn.face_flux!(s.flux, q, e.straight, s.face_nodes, exterior, s.nx, s.ny, s.fscale, s.Z, s.upwind, Nfp;
                      ndrange = (3Nfp, length(e.straight)))
        kn.straight_rhs!(res, q, s.flux, e.straight, s.Dr, s.Ds, s.lift, s.metric, s.nx, s.ny, s.inv_eps, s.Z,
                         a, dt, Nfp; ndrange = (Np, length(e.straight)))
    end
    if !isempty(e.curved)
        Kc = length(e.curved)
        kn.curved_volume!(s.vol, q, e.curved, s.VqDr, s.VqDs, e.Gq; ndrange = (size(s.vol, 1), Kc))
        kn.curved_flux!(s.fluxq, q, e.curved, s.face_nodes, exterior, s.Vf, e.nq, e.sJq, s.Z, s.upwind, Nfp;
                        ndrange = (size(s.fluxq, 1), Kc))
        kn.curved_project!(s.rhsJ, s.vol, s.fluxq, e.curved, s.Pq, s.liftq, e.nq, s.Z; ndrange = (Np, Kc))
        kn.curved_rhs!(res, s.rhsJ, e.curved, e.Wk, s.inv_eps, a, dt; ndrange = (Np, Kc))
    end
    return nothing
end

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
        fH, hr, hs = zero(WorkVector{NP,T}), zero(WorkVector{NP,T}), zero(WorkVector{NP,T})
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
        fx, fy = zero(WorkVector{NP,T}), zero(WorkVector{NP,T})
        @simd ivdep for i in 1:NP
            fx[i] = ry * hr[i] + sy * hs[i]
            fy[i] = -(rx * hr[i] + sx * hs[i])
        end
        Zk = Z[k]
        for f in 1:3
            w = zero(WorkVector{NP,T})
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
        xr, xs, yr, ys = zero(WorkVector{NQ,T}), zero(WorkVector{NQ,T}), zero(WorkVector{NQ,T}), zero(WorkVector{NQ,T})
        hr, hs = zero(WorkVector{NQ,T}), zero(WorkVector{NQ,T})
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
        fx, fy, fH = zero(WorkVector{NP,T}), zero(WorkVector{NP,T}), zero(WorkVector{NP,T})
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
        jx, jy, jh = zero(WorkVector{NF,T}), zero(WorkVector{NF,T}), zero(WorkVector{NF,T})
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
        gx, gy, gH = zero(WorkVector{NP,T}), zero(WorkVector{NP,T}), zero(WorkVector{NP,T})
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

# =======================================================================================
# Nodal DGTD in 3D: six-component Maxwell (Eˣ, Eʸ, Eᶻ, Hˣ, Hʸ, Hᶻ) on tetrahedra.
#
#     ε∞ ∂ₜE = ∇ × H,    ∂ₜH = −∇ × E
#
# Straight tetrahedra use the covariant curl identity ∇×u = J⁻¹ A (∇_r × (Aᵀ u)), which
# needs only 12 muladds per node pair, with upwind face fluxes lifted into the element.
# Curved tetrahedra use skew-symmetric weight-adjusted DG (WADG). The curl of each curved
# element is precomputed at setup as three Np × Np matrices (`build_curved_wadg_operators`),
#
#     D_c[:, α, :] = Wₖ M⁻¹ (½ (A_α − A_αᵀ) + ½ B_α),    Wₖ = Pq diag(1/J) Vq = M⁻¹ M_{1/J},
#
# with A_α the volume stiffness (cofactors g at the volume points) and B_α the face mass
# weighted by sJ n_α. The upwind fluxes are evaluated at the face quadrature points, lifted
# and multiplied by Wₖ at every stage. This is energy-dissipative in the norm M Wₖ⁻¹ for
# every positive curved Jacobian and keeps a constant field constant. On 3D GPUs, straight
# and curved kernels fuse into `@localmem` workgroups and write `q_next` directly for bulk
# elements with no local terms.

"""
    upwind_3d(nx, ny, nz, α, Z⁻, Z⁺, dE1, dE2, dE3, dH1, dH2, dH3) -> (fE1, fE2, fE3, fH1, fH2, fH3)

3D upwind flux corrections at a face with outward unit normal `n`, impedance weights
`α = 1 / (Z⁻ + Z⁺)`, `Z⁻`, `Z⁺`, and exterior − interior jumps `(ΔE, ΔH)`:

    f*_E = α (Z⁺ n × ΔH + ΔE_∥),    f*_H = α Z⁻ (Z⁺ ΔH_∥ − n × ΔE).
"""
@inline function upwind_3d(nx, ny, nz, α, Z⁻, Z⁺, dE1, dE2, dE3, dH1, dH2, dH3)
    ndE = nx * dE1 + ny * dE2 + nz * dE3
    ndH = nx * dH1 + ny * dH2 + nz * dH3
    nH1 = ny * dH3 - nz * dH2
    nH2 = nz * dH1 - nx * dH3
    nH3 = nx * dH2 - ny * dH1
    nE1 = ny * dE3 - nz * dE2
    nE2 = nz * dE1 - nx * dE3
    nE3 = nx * dE2 - ny * dE1
    fE1 = α * (Z⁺ * nH1 + (dE1 - ndE * nx))
    fE2 = α * (Z⁺ * nH2 + (dE2 - ndE * ny))
    fE3 = α * (Z⁺ * nH3 + (dE3 - ndE * nz))
    β = α * Z⁻
    fH1 = β * (Z⁺ * (dH1 - ndH * nx) - nE1)
    fH2 = β * (Z⁺ * (dH2 - ndH * ny) - nE2)
    fH3 = β * (Z⁺ * (dH3 - ndH * nz) - nE3)
    return (fE1, fE2, fE3, fH1, fH2, fH3)
end

"""
    face_frames(T, face) -> 2 × 4 × K

Two tangents **t**₁ and **t**₂ = **n** × **t**₁ of each flat face, with κ = α sJ/J and κ Z⁺ in the fourth places. The upwind flux of a face has two independent
numbers. Both parts are tangential, and `upwind_3d` gives **f**_H = −Z⁻ **n** × **f**_E, so with

    y₁ = **t**₁·**f**_E = κ (**t**₁·ΔE − Z⁺ **t**₂·ΔH),    y₂ = **t**₂·**f**_E = κ (**t**₂·ΔE + Z⁺ **t**₁·ΔH)

the two parts are **f**_E = y₁ **t**₁ + y₂ **t**₂ and **f**_H = Z⁻ (y₂ **t**₁ − y₁ **t**₂). On a flat face the tangents and Z⁻ are constant, so the lift needs y₁ and y₂ only.
"""
function face_frames(::Type{T}, face) where {T}
    frame = Array{Vec4{T}}(undef, 2, 4, size(face, 3))
    z = vec4(zero(T), zero(T), zero(T), zero(T))
    for k in axes(face, 3), f in 1:4
        κ = face[4, f, k]
        # Curved elements have quadrature normals only. Keep their unused slots finite
        # so the straight kernel can index the frame by global element number.
        if iszero(κ)
            frame[1, f, k] = frame[2, f, k] = z
            continue
        end
        n = SVector{3}(face[1, f, k], face[2, f, k], face[3, f, k])
        pivot = argmin(abs.(n))                    # coordinate axis farthest from n
        axis = SVector{3}(ntuple(a -> a == pivot ? 1.0 : 0.0, Val(3)))
        t₁ = normalize(cross(n, axis))
        t₂ = cross(n, t₁)
        frame[1, f, k] = vec4(T.((t₁..., κ))...)
        frame[2, f, k] = vec4(T.((t₂..., κ * face[6, f, k]))...)
    end
    return frame
end

"""
    face_jump_3d(q, n, k, e, stride) -> (ΔE1, ΔE2, ΔE3, ΔH1, ΔH2, ΔH3)

Jump `(exterior − interior)` at node `n` of tetrahedron `k`. On the outer boundary `e == 0`
is a perfect electric conductor (`ΔE = −2 E⁻`, `ΔH = 0`) and `e == −1` an absorbing boundary
with zero field outside (`ΔE = −E⁻`, `ΔH = −H⁻`). `stride = size(q, 1)`.
"""
@inline function face_jump_3d(q, n, k, e, stride)
    @inbounds begin
        E1, E2, E3 = q[n, 1, k], q[n, 2, k], q[n, 3, k]
        H1, H2, H3 = q[n, 4, k], q[n, 5, k], q[n, 6, k]
        if e == 0
            z = zero(H1)
            return (-2 * E1, -2 * E2, -2 * E3, z, z, z)
        elseif e < 0
            return (-E1, -E2, -E3, -H1, -H2, -H3)
        end
        return (q[e] - E1, q[e + stride] - E2, q[e + 2stride] - E3,
                q[e + 3stride] - H1, q[e + 4stride] - H2, q[e + 5stride] - H3)
    end
end

"Number of straight tetrahedra batched per GPU workgroup, the fastest on an RTX 3050 (at most 26 KiB of shared memory)."
function straight_batch_size(N::Int, ::Type{T}) where {T}
    N == 1 && return 32
    N == 2 && return sizeof(T) == 4 ? 12 : 16
    N == 3 && return sizeof(T) == 4 ? 12 : 8
    N == 4 && return 8
    return 4
end

"Number of curved tetrahedra batched per GPU workgroup (fits comfortably under 26 KiB shared memory)."
function curved_batch_size(N::Int, ::Type{T}) where {T}
    N == 1 && return 16
    N == 2 && return 8
    N == 3 && return sizeof(T) == 4 ? 8 : 4
    N == 4 && return sizeof(T) == 4 ? 3 : 2
    return sizeof(T) == 4 ? 2 : 1
end

struct LinearMaxwellDG3DState{L,S,GS,A,M,I,IM,U8,Ar,Ar4,V,V3,OS,OC,K}
    layout::L
    sizes::S            # CPU: (Val(Npad), Val(Nq), Val(Nfp), Val(Nfq), Val(Np))
    gpu_sizes::GS       # GPU: (Val(Npad), Val(Nq), Val(Nfp), Val(Nfq), Val(NB), Val(NBc), Val(NM))
    Dr::M               # Npad × Npad
    Ds::M
    Dt::M
    D::Ar               # Npad × Npad × 3 (packed for straight GPU kernel)
    lift::M             # Npad × 4Nfp
    face_nodes::I       # 4Nfp
    straight::I         # straight element indices
    vol::M              # 10 × K: ar, as, at, 1/J
    face::Ar            # 6 × 4 × K: nx, ny, nz, sJ/(J(Z⁻+Z⁺)), Z⁻, Z⁺
    exterior::IM        # 4Nfp × K
    inv_eps::A          # 1/ε∞ of each element
    upwind::Ar          # 3 × 4 × K: 1/(Z⁻+Z⁺), Z⁻, Z⁺ (for curved elements)
    curved::I
    curved_id::I        # position among curved elements, or 0
    Vq::M               # Nq × Npad
    Pq::M               # Npad × Nq
    Vf::M               # Nfq × Nfp
    liftq::M            # Npad × 4Nfq (CPU)
    Vlift::M            # Nq × 4Nfq: precomputed Vq * liftq (GPU)
    D_c::Ar4            # Npad × 3 × Npad × Kc: precomputed skew-symmetric WADG W_k (S_α + B_α)
    invJq::M            # Nq × Kc
    nq::Ar              # 3 × 4Nfq × Kc
    sJq::M              # 4Nfq × Kc
    D_rows::V           # Npad × Npad: (Dr, Ds, Dt, 0) of each pair of nodes (GPU from degree 2 on, with lift_rows and frame)
    lift_rows::V        # Npad × Nfp: the lift from one node of each of the four faces
    frame::V3           # 2 × 4 × K: tangents (t₁, κ) and (t₂, κ Z⁺) of each face, see face_frames
    has_local::U8       # K: 0x00 bulk, 0x01 E+H started/local, 0x02 E-only started (DispersivePoles)
    fused_local::Base.RefValue{Bool}
    dev_s::OS           # KernelOps: pre-adapted straight GPU operator bundle
    dev_c::OC           # KernelOps: pre-adapted curved GPU operator bundle
    kernels::K
end

function build_curved_wadg_operators(::Type{T}, m::DGMesh3D) where {T}
    ref, Kc = m.ref, length(m.curved)
    Np, Npad, Nfq = nnodes(m), m.npad, length(ref.wfq)
    D_c = zeros(T, Npad, 3, Npad, Kc)
    Kc == 0 && return D_c
    # Volume stiffness S_α uses degree ≥ max(2N, 3N − 3) and boundary B_α uses degree ≥ max(2N, 3N − 2)
    # so constant fields are preserved exactly (D_c * 1 = 0) while keeping algebraic skew-symmetry with W_k.
    Vq_s, VqDr_s, VqDs_s, VqDt_s, Pq_s, PqDr_s, PqDs_s, PqDt_s = skew_volume_operators(ref)
    Nqs = size(Vq_s, 1)
    Vf_full = zeros(4Nfq, Np)
    for f in 1:4
        Vf_full[(f - 1) * Nfq + 1:f * Nfq, ref.face_nodes[:, f]] .= ref.Vf
    end
    Threads.@threads for c in 1:Kc
        k = m.curved[c]
        xk, yk, zk = @view(m.x[:, k]), @view(m.y[:, k]), @view(m.z[:, k])
        xr, xs, xt = VqDr_s * xk, VqDs_s * xk, VqDt_s * xk
        yr, ys, yt = VqDr_s * yk, VqDs_s * yk, VqDt_s * yk
        zr, zs, zt = VqDr_s * zk, VqDs_s * zk, VqDt_s * zk
        Gq = Matrix{Float64}(undef, Nqs, 9)
        for q in 1:Nqs
            g, _ = jacobian_cofactors(xr[q], yr[q], zr[q], xs[q], ys[q], zs[q], xt[q], yt[q], zt[q])
            for d in 1:9
                Gq[q, d] = g[d]
            end
        end
        Wk = ref.Pq * (@view(m.invJq[:, c]) .* ref.Vq)
        for α in 1:3
            gr = @view Gq[:, α]
            gs = @view Gq[:, 3 + α]
            gt = @view Gq[:, 6 + α]
            S = 0.5 .* (Pq_s * (gr .* VqDr_s .+ gs .* VqDs_s .+ gt .* VqDt_s) .-
                        (PqDr_s .* gr' .+ PqDs_s .* gs' .+ PqDt_s .* gt') * Vq_s .+
                        ref.liftq * ((@view(m.sJq[:, c]) .* @view(m.nq[α, :, c])) .* Vf_full))
            Dα = Wk * S
            for j in 1:Np, i in 1:Np
                D_c[i, α, j, c] = T(Dα[i, j])
            end
        end
    end
    return D_c
end

function instantiate_term(::LinearMaxwell, m::DGMesh3D, ctx)
    T, backend = field_type(ctx.precision), ctx.backend
    layout = dg_layout(backend)
    ref, K, Np = m.ref, nelements(m), m.npad
    Nfp, Nq, Nfq = nface_nodes(ref), length(ref.wq), length(ref.wfq)
    dev(x) = to_device(backend, T.(x))
    idx(x) = to_device(backend, Int32.(x))
    ε = [m.media[i].eps_inf for i in m.medium]
    Z = 1 ./ sqrt.(ε)
    upwind = zeros(3, 4, K)
    face = zeros(6, 4, K)
    for k in 1:K, f in 1:4
        e = m.exterior[(f - 1) * Nfp + 1, k]
        Zp = e ≤ 0 ? Z[k] : Z[(e - 1) ÷ (6Np) + 1]
        α = 1 / (Z[k] + Zp)
        upwind[1, f, k], upwind[2, f, k], upwind[3, f, k] = α, Z[k], Zp
        face[1, f, k], face[2, f, k], face[3, f, k] = m.face_n[1, f, k], m.face_n[2, f, k], m.face_n[3, f, k]
        face[4, f, k], face[5, f, k], face[6, f, k] = m.fscale[f, k] * α, Z[k], Zp
    end
    straight = [k for k in 1:K if m.curved_id[k] == 0]
    NB = straight_batch_size(ref.N, T)
    NBc = curved_batch_size(ref.N, T)
    NM = max(4Nfp, Nq)
    node = layout isa NodeKernels
    linear = ref.N == 1
    Drp, Dsp, Dtp = padded(ref.Dr, Np, Np), padded(ref.Ds, Np, Np), padded(ref.Dt, Np, Np)
    Dpack = cat(Drp, Dsp, Dtp; dims = 3)
    D_c = build_curved_wadg_operators(T, m)
    Vlift = ref.Vq * ref.liftq
    kernels = node ?
        (straight_block! = (linear ? dg3d_linear_block! : dg3d_straight_block!)(backend, Np * NB),
         curved_block! = dg3d_curved_wadg_block!(backend, Np * NBc)) :
        (elements! = dg3d_elements!(backend, 1),)
    D_dev = dev(Dpack)
    lift_p = padded(ref.lift, Np)
    lift_dev = dev(lift_p)
    face_nodes_dev = idx(vec(ref.face_nodes))
    straight_dev = idx(straight)
    vol_dev = dev(m.vol)
    face_dev = dev(face)
    exterior_dev = idx(exterior_nodes(m))
    inv_eps_dev = dev(1 ./ ε)
    upwind_dev = dev(upwind)
    curved_dev = idx(m.curved)
    Pq_dev = dev(padded(ref.Pq, Np))
    Vf_dev = dev(ref.Vf)
    Vlift_dev = dev(Vlift)
    D_c_dev = to_device(backend, D_c)
    invJq_dev = dev(m.invJq)
    nq_dev = dev(m.nq)
    sJq_dev = dev(m.sJq)
    has_local_dev = device_zeros(backend, UInt8, K)
    framed = node && !linear && !isempty(straight)
    D_rows = [vec4(T.((Drp[i, j], Dsp[i, j], Dtp[i, j], 0))...) for i in 1:Np, j in 1:(framed ? Np : 0)]
    lift_rows = [vec4(ntuple(f -> T(lift_p[i, (f - 1) * Nfp + n]), Val(4))...) for i in 1:Np, n in 1:(framed ? Nfp : 0)]
    D_rows_dev, lift_rows_dev = to_device(backend, D_rows), to_device(backend, lift_rows)
    frame_dev = to_device(backend, framed ? face_frames(T, face) : Array{Vec4{T}}(undef, 2, 4, 0))
    ops_s = linear ?
        (; has_local = has_local_dev, face_nodes = face_nodes_dev, D = D_dev, lift = lift_dev,
         vol = vol_dev, face = face_dev, inv_eps = inv_eps_dev) :
        (; has_local = has_local_dev, face_nodes = face_nodes_dev, D = D_rows_dev, lift = lift_rows_dev,
         vol = vol_dev, frame = frame_dev, inv_eps = inv_eps_dev)
    ops_c = (; has_local = has_local_dev, face_nodes = face_nodes_dev, Vlift = Vlift_dev, Pq = Pq_dev,
             Vf = Vf_dev, upwind = upwind_dev, inv_eps = inv_eps_dev)
    dev_s = KernelOps(node ? device_view(backend, (; straight = straight_dev, exterior = exterior_dev, ops = ops_s)) : nothing)
    dev_c = KernelOps(node ? device_view(backend, (; curved = curved_dev, exterior = exterior_dev, D_c = D_c_dev,
                                                   invJq = invJq_dev, nq = nq_dev, sJq = sJq_dev, ops = ops_c)) : nothing)
    return LinearMaxwellDG3DState(
        layout,
        (Val(Np), Val(Nq), Val(Nfp), Val(Nfq), Val(nnodes(m))),
        (Val(Np), Val(Nq), Val(Nfp), Val(Nfq), Val(NB), Val(NBc), Val(NM)),
        dev(Drp), dev(Dsp), dev(Dtp), D_dev,
        lift_dev, face_nodes_dev, straight_dev,
        vol_dev, face_dev, exterior_dev, inv_eps_dev, upwind_dev,
        curved_dev, idx(m.curved_id),
        dev(padded(ref.Vq, Nq, Np)), Pq_dev,
        Vf_dev, dev(padded(ref.liftq, Np)), Vlift_dev,
        D_c_dev, invJq_dev, nq_dev, sJq_dev,
        D_rows_dev, lift_rows_dev, frame_dev, has_local_dev, Ref(false), dev_s, dev_c, kernels)
end

function apply_term!(s::LinearMaxwellDG3DState{ElementKernels}, ws, ::RKStage, info)
    T = eltype(ws.q)
    maxwell_3d_elements!(s, ws, ws.locals, T(info.a), T(info.b), T(info.dt), info.t)
    return nothing
end

element_operators(s::LinearMaxwellDG3DState, exterior = s.exterior) =
    (; s.face_nodes, exterior, s.Dr, s.Ds, s.Dt, s.lift, s.vol, s.face, s.inv_eps, s.upwind,
     s.curved_id, s.Vq, s.Pq, s.Vf, s.liftq, s.D_c, s.invJq, s.nq, s.sJq)

"CPU stage of the 3D Maxwell term, with the node-local terms `locals` applied in the element kernels."
function maxwell_3d_elements!(s::LinearMaxwellDG3DState{ElementKernels}, ws, locals, a, b, dt, t)
    s.kernels.elements!(ws.res, ws.q, element_operators(s), locals, a, b, dt, t, s.sizes...; ndrange = size(ws.res, 3))
    return nothing
end

function apply_term!(s::LinearMaxwellDG3DState{NodeKernels}, ws, ::RKStage, info)
    remaining = remaining_elements(ws.ghosts)
    remaining === nothing || return maxwell_stage!(s, ws, remaining, info)
    T = eltype(ws.q)
    a, b, dt = T(info.a), T(info.b), T(info.dt)
    s.fused_local[] ? maxwell_3d_blocks!(s, ws, a, b, dt, Val(true)) : maxwell_3d_blocks!(s, ws, a, b, dt, Val(false))
    return nothing
end

"The stage of the Maxwell term in the elements that `e` lists: on a GPU, for the parts of a stage beside and after an exchange (parallel/mesh_halo.jl)."
function maxwell_stage!(s::LinearMaxwellDG3DState{NodeKernels}, ws, e, info)
    T = eltype(ws.q)
    a, b, dt = T(info.a), T(info.b), T(info.dt)
    s.fused_local[] ? maxwell_nodes!(s, ws.res, ws.q_next, ws.q, s.exterior, e, a, b, dt, Val(true)) :
                      maxwell_nodes!(s, ws.res, ws.q_next, ws.q, s.exterior, e, a, b, dt, Val(false))
    return nothing
end
function maxwell_stage!(s::LinearMaxwellDGState{NodeKernels}, ws, e, info)
    T = eltype(ws.q)
    maxwell_nodes!(s, ws.res, ws.q, s.exterior, e, T(info.a), T(info.dt))
    return nothing
end
"All curved elements and the listed straight ones, for `maxwell_stage!`."
stage_elements(s::LinearMaxwellDG3DState, straight) = (; straight, s.curved, s.D_c, s.invJq, s.nq, s.sJq)
stage_elements(s::LinearMaxwellDGState, straight) = (; straight, s.curved, s.Gq, s.Wk, s.nq, s.sJq)

"GPU stage of the 3D Maxwell term: the straight and the curved block kernels."
function maxwell_3d_blocks!(s::LinearMaxwellDG3DState{NodeKernels}, ws, a, b, dt, fused::Val)
    vnp, vnq, vnf, vnfq, vnb, vnbc, vnm = s.gpu_sizes
    Np = size(ws.q, 1)
    NB, NBc = _val_int(vnb), _val_int(vnbc)
    kn = s.kernels
    Ns = length(s.straight)
    Kc = length(s.curved)
    GC.@preserve s ws begin
        if Ns > 0
            ds = s.dev_s.data
            kn.straight_block!(ws.res, ws.q_next, ws.q, ds.straight, ds.exterior, ds.ops,
                               a, b, dt, Ns, fused, vnp, vnf, vnb;
                               ndrange = Np * NB * cld(Ns, NB))
        end
        if Kc > 0
            dc = s.dev_c.data
            kn.curved_block!(ws.res, ws.q_next, ws.q, dc.curved, dc.exterior,
                             dc.D_c, dc.invJq, dc.nq, dc.sJq, dc.ops,
                             a, b, dt, Kc, fused, vnp, vnq, vnf, vnfq, vnbc, vnm;
                             ndrange = Np * NBc * cld(Kc, NBc))
        end
    end
    return nothing
end

"The same for the elements that `e` lists, with the arrays of its curved ones."
function maxwell_nodes!(s::LinearMaxwellDG3DState{NodeKernels}, res, q_next, q, exterior, e, a, b, dt, fused::Val)
    vnp, vnq, vnf, vnfq, vnb, vnbc, vnm = s.gpu_sizes
    Np = size(q, 1)
    NB, NBc = _val_int(vnb), _val_int(vnbc)
    kn = s.kernels
    Ns = length(e.straight)
    Kc = length(e.curved)
    GC.@preserve s res q_next q exterior e begin
        if Ns > 0
            kn.straight_block!(res, q_next, q, e.straight, exterior, s.dev_s.data.ops,
                               a, b, dt, Ns, fused, vnp, vnf, vnb;
                               ndrange = Np * NB * cld(Ns, NB))
        end
        if Kc > 0
            kn.curved_block!(res, q_next, q, e.curved, exterior,
                             e.D_c, e.invJq, e.nq, e.sJq, s.dev_c.data.ops,
                             a, b, dt, Kc, fused, vnp, vnq, vnf, vnfq, vnbc, vnm;
                             ndrange = Np * NBc * cld(Kc, NBc))
        end
    end
    return nothing
end

@inline _val_int(::Val{X}) where {X} = X

# ---------------------------------------------------------------------------------------
# 3D CPU: one work-item per tetrahedron, SIMD over padded nodes.

@inline function zero_work(::Type{T}, ::Val{N}) where {T,N}
    v = WorkVector{N,T}(undef)
    @inbounds @simd ivdep for i in 1:N
        v[i] = zero(T)
    end
    return v
end

@kernel function dg3d_elements!(res, @Const(q), ops, locals, a, b, dt, t, vp, vq, vf, vfq, vn)
    k = @index(Global)
    c = @inbounds Int(ops.curved_id[k])
    if c == 0
        straight_element_3d!(res, q, ops, locals, k, a, b, dt, t, vp, vf, vn)
    else
        curved_element_3d!(res, q, ops, locals, k, c, a, b, dt, t, vp, vq, vf, vfq, vn)
    end
end

@inline function straight_element_3d!(res, q, ops, locals, k, a, b, dt, t, ::Val{NP}, ::Val{NF}, ::Val{NN}) where {NP,NF,NN}
    T = typeof(a)
    (; face_nodes, exterior, Dr, Ds, Dt, lift, vol, face, inv_eps) = ops
    @inbounds begin
        arx, ary, arz = vol[1, k], vol[2, k], vol[3, k]
        asx, asy, asz = vol[4, k], vol[5, k], vol[6, k]
        atx, aty, atz = vol[7, k], vol[8, k], vol[9, k]
        invJ = vol[10, k]
        cE1, cE2, cE3 = zero_work(T, Val(NP)), zero_work(T, Val(NP)), zero_work(T, Val(NP))
        cH1, cH2, cH3 = zero_work(T, Val(NP)), zero_work(T, Val(NP)), zero_work(T, Val(NP))
        for j in 1:NN
            Ex, Ey, Ez = q[j, 1, k], q[j, 2, k], q[j, 3, k]
            Hx, Hy, Hz = q[j, 4, k], q[j, 5, k], q[j, 6, k]
            # Covariant components w = Aᵀ u
            wE1 = arx * Ex + ary * Ey + arz * Ez
            wE2 = asx * Ex + asy * Ey + asz * Ez
            wE3 = atx * Ex + aty * Ey + atz * Ez
            wH1 = arx * Hx + ary * Hy + arz * Hz
            wH2 = asx * Hx + asy * Hy + asz * Hz
            wH3 = atx * Hx + aty * Hy + atz * Hz
            @simd ivdep for i in 1:NP
                dr, ds, d_t = Dr[i, j], Ds[i, j], Dt[i, j]
                # cH = +∇_r × wH,  cE = -∇_r × wE
                cH1[i] = muladd(ds, wH3, muladd(-d_t, wH2, cH1[i]))
                cH2[i] = muladd(d_t, wH1, muladd(-dr, wH3, cH2[i]))
                cH3[i] = muladd(dr, wH2, muladd(-ds, wH1, cH3[i]))
                cE1[i] = muladd(d_t, wE2, muladd(-ds, wE3, cE1[i]))
                cE2[i] = muladd(dr, wE3, muladd(-d_t, wE1, cE2[i]))
                cE3[i] = muladd(ds, wE1, muladd(-dr, wE2, cE3[i]))
            end
        end
        f1, f2, f3 = zero_work(T, Val(NP)), zero_work(T, Val(NP)), zero_work(T, Val(NP))
        f4, f5, f6 = zero_work(T, Val(NP)), zero_work(T, Val(NP)), zero_work(T, Val(NP))
        @simd ivdep for i in 1:NP
            h1, h2, h3 = cH1[i], cH2[i], cH3[i]
            e1, e2, e3 = cE1[i], cE2[i], cE3[i]
            f1[i] = invJ * (arx * h1 + asx * h2 + atx * h3)
            f2[i] = invJ * (ary * h1 + asy * h2 + aty * h3)
            f3[i] = invJ * (arz * h1 + asz * h2 + atz * h3)
            f4[i] = invJ * (arx * e1 + asx * e2 + atx * e3)
            f5[i] = invJ * (ary * e1 + asy * e2 + aty * e3)
            f6[i] = invJ * (arz * e1 + asz * e2 + atz * e3)
        end
        for f in 1:4
            nx, ny, nz = face[1, f, k], face[2, f, k], face[3, f, k]
            αsc, Zm, Zp = face[4, f, k], face[5, f, k], face[6, f, k]
            for l in 1:NF
                p = (f - 1) * NF + l
                dE1, dE2, dE3, dH1, dH2, dH3 = face_jump_3d(q, Int(face_nodes[p]), k, Int(exterior[p, k]), NP)
                fe1, fe2, fe3, fh1, fh2, fh3 = upwind_3d(nx, ny, nz, αsc, Zm, Zp, dE1, dE2, dE3, dH1, dH2, dH3)
                @simd ivdep for i in 1:NP
                    L = lift[i, p]
                    f1[i] = muladd(L, fe1, f1[i])
                    f2[i] = muladd(L, fe2, f2[i])
                    f3[i] = muladd(L, fe3, f3[i])
                    f4[i] = muladd(L, fh1, f4[i])
                    f5[i] = muladd(L, fh2, f5[i])
                    f6[i] = muladd(L, fh3, f6[i])
                end
            end
        end
        finish_element_3d!(res, q, k, f1, f2, f3, f4, f5, f6, inv_eps[k], locals, a, b, dt, t, Val(NP))
    end
    return nothing
end

@inline function finish_element_3d!(res, q, k, f1, f2, f3, f4, f5, f6, ie, locals, a, b, dt, t, ::Val{NP}) where {NP}
    @inbounds begin
        @simd ivdep for i in 1:NP
            f1[i] *= ie
            f2[i] *= ie
            f3[i] *= ie
        end
        apply_locals_3d!(locals, f1, f2, f3, f4, f5, f6, q, k, ie, a, b, dt, t, Val(NP))
        @simd ivdep for i in 1:NP
            res[i, 1, k] = muladd(a, res[i, 1, k], dt * f1[i])
            res[i, 2, k] = muladd(a, res[i, 2, k], dt * f2[i])
            res[i, 3, k] = muladd(a, res[i, 3, k], dt * f3[i])
            res[i, 4, k] = muladd(a, res[i, 4, k], dt * f4[i])
            res[i, 5, k] = muladd(a, res[i, 5, k], dt * f5[i])
            res[i, 6, k] = muladd(a, res[i, 6, k], dt * f6[i])
        end
    end
    return nothing
end

@inline apply_locals_3d!(::Tuple{}, f1, f2, f3, f4, f5, f6, q, k, ie, a, b, dt, t, vnp) = nothing
@inline function apply_locals_3d!(locals::Tuple, f1, f2, f3, f4, f5, f6, q, k, ie, a, b, dt, t, vnp)
    local_rates_3d!(first(locals), f1, f2, f3, f4, f5, f6, q, k, ie, a, b, dt, t, vnp)
    return apply_locals_3d!(Base.tail(locals), f1, f2, f3, f4, f5, f6, q, k, ie, a, b, dt, t, vnp)
end

@inline function curved_element_3d!(res, q, ops, locals, k, c, a, b, dt, t, ::Val{NP}, ::Val{NQ}, ::Val{NF}, ::Val{NFQ},
                                    ::Val{NN}) where {NP,NQ,NF,NFQ,NN}
    T = typeof(a)
    (; face_nodes, exterior, Vq, Pq, Vf, liftq, D_c, invJq, nq, sJq, upwind, inv_eps) = ops
    @inbounds begin
        # 1. Lift upwind face fluxes at S₃-symmetric face quadrature points.
        r1, r2, r3 = zero_work(T, Val(NP)), zero_work(T, Val(NP)), zero_work(T, Val(NP))
        r4, r5, r6 = zero_work(T, Val(NP)), zero_work(T, Val(NP)), zero_work(T, Val(NP))
        j1, j2, j3 = zero_work(T, Val(NF)), zero_work(T, Val(NF)), zero_work(T, Val(NF))
        j4, j5, j6 = zero_work(T, Val(NF)), zero_work(T, Val(NF)), zero_work(T, Val(NF))
        for f in 1:4
            α, Zm, Zp = upwind[1, f, k], upwind[2, f, k], upwind[3, f, k]
            for l in 1:NF
                fp = (f - 1) * NF + l
                j1[l], j2[l], j3[l], j4[l], j5[l], j6[l] = face_jump_3d(q, Int(face_nodes[fp]), k, Int(exterior[fp, k]), NP)
            end
            for iq in 1:NFQ
                dE1 = dE2 = dE3 = dH1 = dH2 = dH3 = zero(T)
                for l in 1:NF
                    v = Vf[iq, l]
                    dE1 = muladd(v, j1[l], dE1); dE2 = muladd(v, j2[l], dE2); dE3 = muladd(v, j3[l], dE3)
                    dH1 = muladd(v, j4[l], dH1); dH2 = muladd(v, j5[l], dH2); dH3 = muladd(v, j6[l], dH3)
                end
                p = (f - 1) * NFQ + iq
                sJ = sJq[p, c]
                fe1, fe2, fe3, fh1, fh2, fh3 = upwind_3d(nq[1, p, c], nq[2, p, c], nq[3, p, c], α, Zm, Zp, dE1, dE2, dE3, dH1, dH2, dH3)
                fe1 *= sJ; fe2 *= sJ; fe3 *= sJ
                fh1 *= sJ; fh2 *= sJ; fh3 *= sJ
                @simd ivdep for i in 1:NP
                    L = liftq[i, p]
                    r1[i] = muladd(L, fe1, r1[i]); r2[i] = muladd(L, fe2, r2[i]); r3[i] = muladd(L, fe3, r3[i])
                    r4[i] = muladd(L, fh1, r4[i]); r5[i] = muladd(L, fh2, r5[i]); r6[i] = muladd(L, fh3, r6[i])
                end
            end
        end
        # 2. Apply on-the-fly WADG mass inverse Wₖ = Pq diag(1/J) Vq to lifted upwind fluxes.
        g1, g2, g3 = zero_work(T, Val(NP)), zero_work(T, Val(NP)), zero_work(T, Val(NP))
        g4, g5, g6 = zero_work(T, Val(NP)), zero_work(T, Val(NP)), zero_work(T, Val(NP))
        for p in 1:NQ
            v1 = v2 = v3 = v4 = v5 = v6 = zero(T)
            for j in 1:NN
                v = Vq[p, j]
                v1 = muladd(v, r1[j], v1); v2 = muladd(v, r2[j], v2); v3 = muladd(v, r3[j], v3)
                v4 = muladd(v, r4[j], v4); v5 = muladd(v, r5[j], v5); v6 = muladd(v, r6[j], v6)
            end
            ij = invJq[p, c]
            v1 *= ij; v2 *= ij; v3 *= ij; v4 *= ij; v5 *= ij; v6 *= ij
            @simd ivdep for i in 1:NP
                w = Pq[i, p]
                g1[i] = muladd(w, v1, g1[i]); g2[i] = muladd(w, v2, g2[i]); g3[i] = muladd(w, v3, g3[i])
                g4[i] = muladd(w, v4, g4[i]); g5[i] = muladd(w, v5, g5[i]); g6[i] = muladd(w, v6, g6[i])
            end
        end
        # 3. Add precomputed skew-symmetric WADG curl Wₖ (S + B) q.
        for j in 1:NN
            e1, e2, e3 = q[j, 1, k], q[j, 2, k], q[j, 3, k]
            h1, h2, h3 = q[j, 4, k], q[j, 5, k], q[j, 6, k]
            @simd ivdep for i in 1:NP
                dx, dy, dz = D_c[i, 1, j, c], D_c[i, 2, j, c], D_c[i, 3, j, c]
                g1[i] = muladd(dy, h3, muladd(-dz, h2, g1[i]))
                g2[i] = muladd(dz, h1, muladd(-dx, h3, g2[i]))
                g3[i] = muladd(dx, h2, muladd(-dy, h1, g3[i]))
                g4[i] = muladd(dz, e2, muladd(-dy, e3, g4[i]))
                g5[i] = muladd(dx, e3, muladd(-dz, e1, g5[i]))
                g6[i] = muladd(dy, e1, muladd(-dx, e2, g6[i]))
            end
        end
        finish_element_3d!(res, q, k, g1, g2, g3, g4, g5, g6, inv_eps[k], locals, a, b, dt, t, Val(NP))
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# 3D GPU: shared-memory fused straight and skew-symmetric curved WADG kernels.

# Degree 1. Its elements have four nodes and more geometry than fields, so six flux components cost less than the tangents of `face_frames`.
@kernel unsafe_indices = true function dg3d_linear_block!(res, qn, @Const(q), @Const(straight), @Const(exterior),
                                                            ops, a, b, dt, Ns, ::Val{Fused},
                                                            ::Val{NP}, ::Val{NF}, ::Val{NB}) where {Fused,NP,NF,NB}
    W = @localmem eltype(res) (6, NP, NB)
    F = @localmem eltype(res) (6, 4 * NF, NB)
    (; has_local, face_nodes, D, lift, vol, face, inv_eps) = ops
    g, l = @index(Group, Linear), @index(Local, Linear)
    @inbounds begin
        i, el = (l - 1) % NP + 1, (l - 1) ÷ NP + 1
        e = (g - 1) * NB + el
        if e ≤ Ns
            k = Int(straight[e])
            e1, e2, e3 = q[i, 1, k], q[i, 2, k], q[i, 3, k]
            h1, h2, h3 = q[i, 4, k], q[i, 5, k], q[i, 6, k]
            Base.Cartesian.@nexprs 3 d -> begin
                A1, A2, A3 = vol[3d - 2, k], vol[3d - 1, k], vol[3d, k]
                W[d, i, el] = A1 * e1 + A2 * e2 + A3 * e3
                W[d + 3, i, el] = A1 * h1 + A2 * h2 + A3 * h3
            end
        end
        for mm in l:(NP * NB):(4 * NF * NB)
            p = (mm - 1) % (4 * NF) + 1
            bf = (mm - 1) ÷ (4 * NF) + 1
            ef = (g - 1) * NB + bf
            if ef ≤ Ns
                kf = Int(straight[ef])
                f = (p - 1) ÷ NF + 1
                dE1, dE2, dE3, dH1, dH2, dH3 = face_jump_3d(q, Int(face_nodes[p]), kf, Int(exterior[p, kf]), NP)
                fe1, fe2, fe3, fh1, fh2, fh3 = upwind_3d(face[1, f, kf], face[2, f, kf], face[3, f, kf],
                                                         face[4, f, kf], face[5, f, kf], face[6, f, kf],
                                                         dE1, dE2, dE3, dH1, dH2, dH3)
                F[1, p, bf] = fe1; F[2, p, bf] = fe2; F[3, p, bf] = fe3
                F[4, p, bf] = fh1; F[5, p, bf] = fh2; F[6, p, bf] = fh3
            end
        end
    end
    @synchronize()
    g, l = @index(Group, Linear), @index(Local, Linear)
    @inbounds begin
        i, el = (l - 1) % NP + 1, (l - 1) ÷ NP + 1
        e = (g - 1) * NB + el
        if e ≤ Ns
            k = Int(straight[e])
            Base.Cartesian.@nexprs 6 c -> (c_c = zero(dt); s_c = zero(dt))
            for j in 1:NP
                dr, ds, d_t = D[i, j, 1], D[i, j, 2], D[i, j, 3]
                u1, u2, u3 = W[1, j, el], W[2, j, el], W[3, j, el]
                v1, v2, v3 = W[4, j, el], W[5, j, el], W[6, j, el]
                c_1 = muladd(ds, u3, muladd(-d_t, u2, c_1))
                c_2 = muladd(d_t, u1, muladd(-dr, u3, c_2))
                c_3 = muladd(dr, u2, muladd(-ds, u1, c_3))
                c_4 = muladd(ds, v3, muladd(-d_t, v2, c_4))
                c_5 = muladd(d_t, v1, muladd(-dr, v3, c_5))
                c_6 = muladd(dr, v2, muladd(-ds, v1, c_6))
            end
            for p in 1:(4 * NF)
                L = lift[i, p]
                Base.Cartesian.@nexprs 6 c -> (s_c = muladd(L, F[c, p, el], s_c))
            end
            Base.Cartesian.@nexprs 10 c -> (a_c = vol[c, k])
            ie = inv_eps[k]
            de = dt * ie
            ch = de * a_10
            ce = -dt * a_10
            r_1 = muladd(ch, a_1 * c_4 + a_4 * c_5 + a_7 * c_6, de * s_1)
            r_2 = muladd(ch, a_2 * c_4 + a_5 * c_5 + a_8 * c_6, de * s_2)
            r_3 = muladd(ch, a_3 * c_4 + a_6 * c_5 + a_9 * c_6, de * s_3)
            r_4 = muladd(ce, a_1 * c_1 + a_4 * c_2 + a_7 * c_3, dt * s_4)
            r_5 = muladd(ce, a_2 * c_1 + a_5 * c_2 + a_8 * c_3, dt * s_5)
            r_6 = muladd(ce, a_3 * c_1 + a_6 * c_2 + a_9 * c_3, dt * s_6)
            m = has_local[k]
            z = zero(a)
            if Fused
                aE = ifelse(m == 0x00, a, one(a))
                aH = ifelse(m == 0x01, one(a), a)
                if aE == z
                    Base.Cartesian.@nexprs 3 c -> begin
                        res[i, c, k] = r_c
                        qn[i, c, k] = muladd(b, r_c, q[i, c, k])
                    end
                else
                    Base.Cartesian.@nexprs 3 c -> begin
                        sE = muladd(aE, res[i, c, k], r_c)
                        res[i, c, k] = sE
                        qn[i, c, k] = muladd(b, sE, q[i, c, k])
                    end
                end
                if aH == z
                    Base.Cartesian.@nexprs 3 c -> begin
                        res[i, c + 3, k] = r_{c + 3}
                        qn[i, c + 3, k] = muladd(b, r_{c + 3}, q[i, c + 3, k])
                    end
                else
                    Base.Cartesian.@nexprs 3 c -> begin
                        sH = muladd(aH, res[i, c + 3, k], r_{c + 3})
                        res[i, c + 3, k] = sH
                        qn[i, c + 3, k] = muladd(b, sH, q[i, c + 3, k])
                    end
                end
            else
                if a == z
                    Base.Cartesian.@nexprs 6 c -> (res[i, c, k] = r_c)
                else
                    Base.Cartesian.@nexprs 6 c -> begin
                        r_c = muladd(a, res[i, c, k], r_c)
                        res[i, c, k] = r_c
                    end
                end
                if m == 0x00
                    Base.Cartesian.@nexprs 6 c -> (qn[i, c, k] = muladd(b, r_c, q[i, c, k]))
                end
            end
        end
    end
end

# Degree 2 and higher. Each work-item handles one volume node. The workgroup also
# distributes 2 Nfp pairs of face nodes across these same work-items. Each pair
# packs four tangential flux components (see `face_frames`) into a Vec4.
@kernel unsafe_indices = true function dg3d_straight_block!(res, qn, @Const(q), @Const(straight), @Const(exterior),
                                                            ops, a, b, dt, Ns, ::Val{Fused},
                                                            ::Val{NP}, ::Val{NF}, ::Val{NB}) where {Fused,NP,NF,NB}
    W = @localmem Vec4{eltype(res)} (2, NP, NB)         # E and H along the reference axes
    Y = @localmem Vec4{eltype(res)} (2, NF, NB)         # (y₁, y₂) on faces 1 and 2, and on faces 3 and 4
    (; has_local, face_nodes, D, lift, vol, frame, inv_eps) = ops
    g, l = @index(Group, Linear), @index(Local, Linear)
    i, el = (l - 1) % NP + 1, (l - 1) ÷ NP + 1
    e = (g - 1) * NB + el
    Base.Cartesian.@nexprs 6 c -> (q_c = zero(dt))
    @inbounds begin
        if e ≤ Ns
            k = Int(straight[e])
            Base.Cartesian.@nexprs 6 c -> (q_c = q[i, c, k])
            Base.Cartesian.@nexprs 3 d -> begin
                A1, A2, A3 = vol[3d - 2, k], vol[3d - 1, k], vol[3d, k]
                u_d = muladd(A1, q_1, muladd(A2, q_2, A3 * q_3))
                v_d = muladd(A1, q_4, muladd(A2, q_5, A3 * q_6))
            end
            W[1, i, el] = vec4(u_1, u_2, u_3, zero(dt))
            W[2, i, el] = vec4(v_1, v_2, v_3, zero(dt))
        end
        for mm in l:(NP * NB):(2 * NF * NB)
            p, bf = (mm - 1) % (2 * NF) + 1, (mm - 1) ÷ (2 * NF) + 1
            ef = (g - 1) * NB + bf
            if ef ≤ Ns
                kf = Int(straight[ef])
                n, pair = (p - 1) % NF + 1, (p - 1) ÷ NF
                Base.Cartesian.@nexprs 2 s -> begin
                    f_s = 2 * pair + s
                    o_s = (f_s - 1) * NF + n
                    dE1, dE2, dE3, dH1, dH2, dH3 = face_jump_3d(q, Int(face_nodes[o_s]), kf, Int(exterior[o_s, kf]), NP)
                    t1, t2, t3, κ = numbers(frame[1, f_s, kf])
                    τ1, τ2, τ3, κZ = numbers(frame[2, f_s, kf])
                    y1_s = muladd(κ, muladd(t1, dE1, muladd(t2, dE2, t3 * dE3)), -κZ * muladd(τ1, dH1, muladd(τ2, dH2, τ3 * dH3)))
                    y2_s = muladd(κ, muladd(τ1, dE1, muladd(τ2, dE2, τ3 * dE3)), κZ * muladd(t1, dH1, muladd(t2, dH2, t3 * dH3)))
                end
                Y[pair + 1, n, bf] = vec4(y1_1, y2_1, y1_2, y2_2)
            end
        end
    end
    @synchronize()
    @inbounds begin
        if e ≤ Ns
            k = Int(straight[e])
            Base.Cartesian.@nexprs 6 c -> (c_c = zero(dt); s_c = zero(dt))
            for j in 1:NP
                dr, ds, d_t, _ = numbers(D[i, j])
                u1, u2, u3, _ = numbers(W[1, j, el])
                v1, v2, v3, _ = numbers(W[2, j, el])
                c_1 = muladd(ds, u3, muladd(-d_t, u2, c_1))
                c_2 = muladd(d_t, u1, muladd(-dr, u3, c_2))
                c_3 = muladd(dr, u2, muladd(-ds, u1, c_3))
                c_4 = muladd(ds, v3, muladd(-d_t, v2, c_4))
                c_5 = muladd(d_t, v1, muladd(-dr, v3, c_5))
                c_6 = muladd(dr, v2, muladd(-ds, v1, c_6))
            end
            Base.Cartesian.@nexprs 4 f -> (y1_f = zero(dt); y2_f = zero(dt))
            for n in 1:NF
                L_1, L_2, L_3, L_4 = numbers(lift[i, n])
                z1_1, z2_1, z1_2, z2_2 = numbers(Y[1, n, el])
                z1_3, z2_3, z1_4, z2_4 = numbers(Y[2, n, el])
                Base.Cartesian.@nexprs 4 f -> (y1_f = muladd(L_f, z1_f, y1_f); y2_f = muladd(L_f, z2_f, y2_f))
            end
            Base.Cartesian.@nexprs 4 f -> begin                                       # f_E, and f_H / Z⁻
                t_1, t_2, t_3, _ = numbers(frame[1, f, k])
                τ_1, τ_2, τ_3, _ = numbers(frame[2, f, k])
                Base.Cartesian.@nexprs 3 c -> begin
                    s_c = muladd(y1_f, t_c, muladd(y2_f, τ_c, s_c))
                    s_{c + 3} = muladd(y2_f, t_c, muladd(-y1_f, τ_c, s_{c + 3}))
                end
            end
            Base.Cartesian.@nexprs 10 c -> (a_c = vol[c, k])
            ie = inv_eps[k]
            de = dt * ie
            dh = dt * sqrt(ie)                                                         # Z⁻ = 1/√ε∞
            ch = de * a_10
            ce = -dt * a_10
            r_1 = muladd(ch, a_1 * c_4 + a_4 * c_5 + a_7 * c_6, de * s_1)
            r_2 = muladd(ch, a_2 * c_4 + a_5 * c_5 + a_8 * c_6, de * s_2)
            r_3 = muladd(ch, a_3 * c_4 + a_6 * c_5 + a_9 * c_6, de * s_3)
            r_4 = muladd(ce, a_1 * c_1 + a_4 * c_2 + a_7 * c_3, dh * s_4)
            r_5 = muladd(ce, a_2 * c_1 + a_5 * c_2 + a_8 * c_3, dh * s_5)
            r_6 = muladd(ce, a_3 * c_1 + a_6 * c_2 + a_9 * c_3, dh * s_6)
            m = has_local[k]
            aE = Fused && m != 0x00 ? one(a) : a
            aH = Fused && m == 0x01 ? one(a) : a
            if aE != zero(a)                                # a = 0 starts a step, and res may hold anything then
                Base.Cartesian.@nexprs 3 c -> (r_c = muladd(aE, res[i, c, k], r_c))
            end
            if aH != zero(a)
                Base.Cartesian.@nexprs 3 c -> (r_{c + 3} = muladd(aH, res[i, c + 3, k], r_{c + 3}))
            end
            Base.Cartesian.@nexprs 6 c -> (res[i, c, k] = r_c)
            if Fused || m == 0x00
                Base.Cartesian.@nexprs 6 c -> (qn[i, c, k] = muladd(b, r_c, q_c))
            end
        end
    end
end

@kernel unsafe_indices = true function dg3d_curved_wadg_block!(res, qn, @Const(q), @Const(curved), @Const(exterior),
                                                               @Const(D_c), @Const(invJq), @Const(nq), @Const(sJq),
                                                               ops, a, b, dt, Kc, ::Val{Fused},
                                                               ::Val{NP}, ::Val{NQ}, ::Val{NF}, ::Val{NFQ},
                                                               ::Val{NB}, ::Val{NM}) where {Fused,NP,NQ,NF,NFQ,NB,NM}
    Qloc = @localmem eltype(res) (6, NP, NB)
    Jbuf = @localmem eltype(res) (6, NM, NB)        # holds face jumps (4NF), then invJq * (Vlift * Fbuf) (NQ)
    Fbuf = @localmem eltype(res) (6, 4 * NFQ, NB)   # holds face upwind fluxes at S₃ quadrature points
    (; has_local, face_nodes, Vlift, Pq, Vf, upwind, inv_eps) = ops
    g, l = @index(Group, Linear), @index(Local, Linear)

    # 1. Load interior element fields and exterior jumps into shared memory.
    @inbounds begin
        i, el = (l - 1) % NP + 1, (l - 1) ÷ NP + 1
        c = (g - 1) * NB + el
        if c ≤ Kc
            k = Int(curved[c])
            Base.Cartesian.@nexprs 6 d -> (Qloc[d, i, el] = q[i, d, k])
        end
        for mm in l:(NP * NB):(4 * NF * NB)
            fp = (mm - 1) % (4 * NF) + 1
            bf = (mm - 1) ÷ (4 * NF) + 1
            cf = (g - 1) * NB + bf
            if cf ≤ Kc
                kf = Int(curved[cf])
                dE1, dE2, dE3, dH1, dH2, dH3 = face_jump_3d(q, Int(face_nodes[fp]), kf, Int(exterior[fp, kf]), NP)
                Jbuf[1, fp, bf] = dE1; Jbuf[2, fp, bf] = dE2; Jbuf[3, fp, bf] = dE3
                Jbuf[4, fp, bf] = dH1; Jbuf[5, fp, bf] = dH2; Jbuf[6, fp, bf] = dH3
            end
        end
    end
    @synchronize()

    # 2. Interpolate jumps to S₃-symmetric face quadrature points and evaluate upwind fluxes.
    @inbounds for mm in l:(NP * NB):(4 * NFQ * NB)
        fq = (mm - 1) % (4 * NFQ) + 1
        bf = (mm - 1) ÷ (4 * NFQ) + 1
        cf = (g - 1) * NB + bf
        if cf ≤ Kc
            kf = Int(curved[cf])
            f = (fq - 1) ÷ NFQ + 1
            iq = fq - (f - 1) * NFQ
            fbase = (f - 1) * NF
            dE1 = dE2 = dE3 = dH1 = dH2 = dH3 = zero(dt)
            for m in 1:NF
                v = Vf[iq, m]
                fp = fbase + m
                dE1 = muladd(v, Jbuf[1, fp, bf], dE1); dE2 = muladd(v, Jbuf[2, fp, bf], dE2); dE3 = muladd(v, Jbuf[3, fp, bf], dE3)
                dH1 = muladd(v, Jbuf[4, fp, bf], dH1); dH2 = muladd(v, Jbuf[5, fp, bf], dH2); dH3 = muladd(v, Jbuf[6, fp, bf], dH3)
            end
            sJ = sJq[fq, cf]
            fe1, fe2, fe3, fh1, fh2, fh3 = upwind_3d(nq[1, fq, cf], nq[2, fq, cf], nq[3, fq, cf],
                                                     upwind[1, f, kf], upwind[2, f, kf], upwind[3, f, kf],
                                                     dE1, dE2, dE3, dH1, dH2, dH3)
            Fbuf[1, fq, bf] = sJ * fe1; Fbuf[2, fq, bf] = sJ * fe2; Fbuf[3, fq, bf] = sJ * fe3
            Fbuf[4, fq, bf] = sJ * fh1; Fbuf[5, fq, bf] = sJ * fh2; Fbuf[6, fq, bf] = sJ * fh3
        end
    end
    @synchronize()

    # 3. Fused lift + WADG step 1: Jbuf = invJq * (Vq * liftq * Fbuf).
    @inbounds for mm in l:(NP * NB):(NQ * NB)
        p = (mm - 1) % NQ + 1
        bf = (mm - 1) ÷ NQ + 1
        cf = (g - 1) * NB + bf
        if cf ≤ Kc
            Base.Cartesian.@nexprs 6 d -> (v_d = zero(dt))
            for fq in 1:(4 * NFQ)
                v = Vlift[p, fq]
                Base.Cartesian.@nexprs 6 d -> (v_d = muladd(v, Fbuf[d, fq, bf], v_d))
            end
            ij = invJq[p, cf]
            Base.Cartesian.@nexprs 6 d -> (Jbuf[d, p, bf] = ij * v_d)
        end
    end
    @synchronize()

    # 4. Finish WADG projection + precomputed skew-symmetric volume/surface operators Dx, Dy, Dz.
    @inbounds begin
        i, el = (l - 1) % NP + 1, (l - 1) ÷ NP + 1
        c = (g - 1) * NB + el
        if c ≤ Kc
            k = Int(curved[c])
            Base.Cartesian.@nexprs 6 d -> (r_d = zero(dt))
            for p in 1:NQ
                w = Pq[i, p]
                Base.Cartesian.@nexprs 6 d -> (r_d = muladd(w, Jbuf[d, p, el], r_d))
            end
            for j in 1:NP
                dx, dy, dz = D_c[i, 1, j, c], D_c[i, 2, j, c], D_c[i, 3, j, c]
                e1, e2, e3 = Qloc[1, j, el], Qloc[2, j, el], Qloc[3, j, el]
                h1, h2, h3 = Qloc[4, j, el], Qloc[5, j, el], Qloc[6, j, el]
                r_1 = muladd(dy, h3, muladd(-dz, h2, r_1))
                r_2 = muladd(dz, h1, muladd(-dx, h3, r_2))
                r_3 = muladd(dx, h2, muladd(-dy, h1, r_3))
                r_4 = muladd(dz, e2, muladd(-dy, e3, r_4))
                r_5 = muladd(dx, e3, muladd(-dz, e1, r_5))
                r_6 = muladd(dy, e1, muladd(-dx, e2, r_6))
            end
            de = dt * inv_eps[k]
            r_1 *= de; r_2 *= de; r_3 *= de
            r_4 *= dt; r_5 *= dt; r_6 *= dt
            m = has_local[k]
            z = zero(a)
            if Fused
                aE = ifelse(m == 0x00, a, one(a))
                aH = ifelse(m == 0x01, one(a), a)
                if aE == z
                    Base.Cartesian.@nexprs 3 d -> begin
                        res[i, d, k] = r_d
                        qn[i, d, k] = muladd(b, r_d, Qloc[d, i, el])
                    end
                else
                    Base.Cartesian.@nexprs 3 d -> begin
                        sE = muladd(aE, res[i, d, k], r_d)
                        res[i, d, k] = sE
                        qn[i, d, k] = muladd(b, sE, Qloc[d, i, el])
                    end
                end
                if aH == z
                    Base.Cartesian.@nexprs 3 d -> begin
                        res[i, d + 3, k] = r_{d + 3}
                        qn[i, d + 3, k] = muladd(b, r_{d + 3}, Qloc[d + 3, i, el])
                    end
                else
                    Base.Cartesian.@nexprs 3 d -> begin
                        sH = muladd(aH, res[i, d + 3, k], r_{d + 3})
                        res[i, d + 3, k] = sH
                        qn[i, d + 3, k] = muladd(b, sH, Qloc[d + 3, i, el])
                    end
                end
            else
                if a == z
                    Base.Cartesian.@nexprs 6 d -> (res[i, d, k] = r_d)
                else
                    Base.Cartesian.@nexprs 6 d -> begin
                        r_d = muladd(a, res[i, d, k], r_d)
                        res[i, d, k] = r_d
                    end
                end
                if m == 0x00
                    Base.Cartesian.@nexprs 6 d -> (qn[i, d, k] = muladd(b, r_d, Qloc[d, i, el]))
                end
            end
        end
    end
end

# =======================================================================================
# With ADER_LTS (dgtd/local_steps.jl): the curl inside the elements, and q ← q + L(U) for the elements of one level.

"The curl inside the straight and inside the curved elements (dgtd/element_series.jl), with the [`node_metrics`](@ref)."
function curl_operators(s::LinearMaxwellDGState, metric, backend, ::Type{T}) where {T}
    dev(x) = to_device(backend, T.(x))
    D = cat(Array(s.Dr), Array(s.Ds); dims = 3)                # with the rows and columns of the padded nodes
    return StraightCurl2D(s.Dr, s.Ds, s.metric, s.inv_eps), CurvedCurl(Val(2), dev(D), dev(metric), s.curved_id, s.inv_eps)
end
curl_operators(s::LinearMaxwellDG3DState, metric, backend, ::Type{T}) where {T} =
    (StraightCurl3D(s.D, s.vol, s.inv_eps), CurvedCurl(Val(3), s.D, to_device(backend, T.(metric)), s.curved_id, s.inv_eps))

"The faces of the straight and of the curved elements for the rate at the start of a step, with their [`face_normals`](@ref)."
face_operators(s::LinearMaxwellDGState, normals) =
    (StraightFaces2D(s.nx, s.ny, s.fscale, s.upwind, s.Z, s.inv_eps), CurvedFaces(Val(2), normals, s.curved_id, s.upwind, s.Z, s.inv_eps))
face_operators(s::LinearMaxwellDG3DState, normals) =
    (StraightFaces3D(s.face, s.inv_eps), CurvedFaces(Val(3), normals, s.curved_id, s.upwind, s.inv_eps, s.inv_eps))

"The ∂ξ_b/∂x_a at the nodes of curved elements, in the row b + D(a - 1): npad × D² × elements."
function node_metrics(m::AbstractDGMesh{D}, elements = m.curved) where {D}
    slopes = [∂ * x[1:nnodes(m), elements] for ∂ in derivatives(m.ref), x in coordinates(m)]              # ∂x_a/∂ξ_b at [b, a]
    metric = zeros(m.npad, D * D, length(elements))
    Threads.@threads for c in eachindex(elements)
        for i in 1:nnodes(m)
            metric[i, :, c] = vec(inv([slopes[b, a][i, c] for a in 1:D, b in 1:D]))
        end
    end
    return metric
end

"The matrices ∂ₐ of element k for its series, on the host."
function element_derivatives(m::AbstractDGMesh{D}, k) where {D}
    slopes, nodes = derivatives(m.ref), 1:nnodes(m)
    metric = [inv([dot(view(∂, i, :), view(x, nodes, k)) for x in coordinates(m), ∂ in slopes]) for i in nodes]           # ∂ξ_b/∂x_a at [b, a]
    return ntuple(a -> sum([g[b, a] for g in metric] .* slopes[b] for b in 1:D), Val(D))
end

"The elements of one level for `exchange_elements!`; the arrays of its curved elements are a part of those of the mesh."
level_elements(::Union{LinearMaxwellDGState{ElementKernels},LinearMaxwellDG3DState{ElementKernels}}, m, elements, index) = index(elements)
function level_elements(s::Union{LinearMaxwellDGState{NodeKernels},LinearMaxwellDG3DState{NodeKernels}}, m, elements, index)
    curved = filter(>(0), m.curved_id[elements])
    range = isempty(curved) ? (1:0) : minimum(curved):maximum(curved)
    length(range) == length(curved) || error("the curved elements of a level must stand together")
    part(A) = view(A, ntuple(_ -> :, ndims(A) - 1)..., range)
    straight = index(filter(k -> m.curved_id[k] == 0, elements))
    s isa LinearMaxwellDGState && return (; straight, curved = part(s.curved), Gq = part(s.Gq), Wk = part(s.Wk), nq = part(s.nq), sJq = part(s.sJq))
    return (; straight, curved = part(s.curved), D_c = part(s.D_c), invJq = part(s.invJq), nq = part(s.nq), sJq = part(s.sJq))
end

@kernel function dg_listed_elements!(q, @Const(U), ops, @Const(list), w, vp, vq, vf, vfq, vn)
    k = Int(@inbounds list[@index(Global)])
    c, o, z = Int(@inbounds ops.curved_id[k]), one(w), zero(w)
    if c == 0
        straight_element!(q, U, ops, (), k, o, z, w, 0.0, vp, vf, vn)
    else
        curved_element!(q, U, ops, (), k, c, o, z, w, 0.0, vp, vq, vf, vfq, vn)
    end
end
@kernel function dg3d_listed_elements!(q, @Const(U), ops, @Const(list), w, vp, vq, vf, vfq, vn)
    k = Int(@inbounds list[@index(Global)])
    c, o, z = Int(@inbounds ops.curved_id[k]), one(w), zero(w)
    if c == 0
        straight_element_3d!(q, U, ops, (), k, o, z, w, 0.0, vp, vf, vn)
    else
        curved_element_3d!(q, U, ops, (), k, c, o, z, w, 0.0, vp, vq, vf, vfq, vn)
    end
end
listed_kernel(::LinearMaxwellDGState, backend) = dg_listed_elements!(backend)
listed_kernel(::LinearMaxwellDG3DState, backend) = dg3d_listed_elements!(backend)

"q ← q + w L(U) in the `elements` of a level: the time integrals U of the fields in place of the fields."
function exchange_elements!(s::Union{LinearMaxwellDGState{ElementKernels},LinearMaxwellDG3DState{ElementKernels}}, q, U, steps, l, w)
    elements = steps.elements[l]
    isempty(elements) || steps.kernels.listed!(q, U, element_operators(s, steps.exterior), elements, w, s.sizes...;
                                               ndrange = length(elements), workgroupsize = group_of(l, ElementKernels()))
    return nothing
end
function exchange_elements!(s::LinearMaxwellDGState{NodeKernels}, q, U, steps, l, w)
    maxwell_nodes!(s, q, U, steps.exterior, steps.elements[l], one(w), w)
    return nothing
end
function exchange_elements!(s::LinearMaxwellDG3DState{NodeKernels}, q, U, steps, l, w)
    maxwell_nodes!(s, q, q, U, steps.exterior, steps.elements[l], one(w), zero(w), w, Val(false))
    return nothing
end

"With `has_local` = 1 the block kernels change `res` alone."
prepare_corrector!(s) = nothing
prepare_corrector!(s::LinearMaxwellDG3DState{NodeKernels}) = (fill!(s.has_local, 0x01); s.fused_local[] = false; nothing)
