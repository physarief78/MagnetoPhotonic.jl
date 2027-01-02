# Two-way FDTD–DGTD coupling operators and KernelAbstractions GPU/CPU kernels.
#
# Yee -> DG:
#   - Collar-only single-half-step curl lookahead (touches only the Yee sites needed by Γ_out
#     stencils, never mutating CPML auxiliary variables or copying full field arrays).
#   - Fourth-order spatial Lagrange gather (`SparseRows`) from the Yee collar to every DG
#     boundary face node (with exact Bloch phase factors on spanned periodic axes).
#   - Quadratic temporal interpolation at every Runge–Kutta stage (`LSRK5` or `LSRK14`)
#     injected via `upwind_3d` and `dg_lift_flux!`, supporting 3D GPU stage fusion.
#
# DG -> Yee:
#   - Exact nodal polynomial evaluation at every Yee site inside the box (fast spatial hash
#     over DG elements during setup) blended smoothly into Yee with Hermite weights w ∈ (0, 1].

# ---------------------------------------------------------------------------------------
# Internal DG term that injects the interpolated outer Yee trace on Γ_out.

"Internal marker term inserted into the inner DG model to couple its outer boundary faces to Yee."
struct HybridBoundaryTerm <: AbstractTerm end

acts_on(::HybridBoundaryTerm) = ()
runs_in_stages(::HybridBoundaryTerm) = true
supports_dg(::HybridBoundaryTerm) = true
validate_term(::HybridBoundaryTerm, model, ::AbstractDGMesh) = nothing

"""
    HybridBoundaryState

Device state of the hybrid coupling boundary on the inner DG workspace. It sits in the DG
stage schedule, supports 3D GPU stage fusion (`supports_starts_stage = true`), and injects
the upwind flux of the outer Yee trace `(E⁺, H⁺)` on all `exterior == -1` boundary faces.
"""
struct HybridBoundaryState{D,I,IM,A,V,M,TR,FL,DO,K1,K2}
    dimension::Val{D}
    elements::I                      # Int32 device list of DG elements with a boundary face
    elements_host::Vector{Int32}
    face::IM                         # (D + 1) × length(elements): face index in 1:nfaces or 0
    normal::A                        # 4 × nfaces: (nx, ny, nz, fscale * n_ref / 2)
    Z::V                             # nfaces: 1 / n_ref
    inv_eps::V                       # nfaces: 1 / eps_inf
    lift::M                          # npad × ((D + 1) * Nfp)
    E_hist::NTuple{3,TR}             # (E_m1, E_0, E_p1): (nE, Nfp, nfaces)
    H_hist::NTuple{4,TR}             # (H_m3, H_m1, H_p1, H_p3): (nH, Nfp, nfaces)
    flux::FL                         # (ncomp, Nfp, nfaces)
    bdy_faces_host::Vector{NTuple{2,Int}} # (k, f) for real copy 1:K0 (used by coupler setup)
    time_window::Base.RefValue{NTuple{3,Float64}} # (t_n, dt_yee, half_flag ∈ {0.0, 1.0})
    starts_stage::Base.RefValue{Bool}
    dev_ops::DO                      # KernelOps: pre-adapted device views
    eval_flux!::K1
    lift_flux!::K2
end

dg_active_elements(s::HybridBoundaryState, K::Int) = s.elements_host
supports_starts_stage(::HybridBoundaryState) = true
set_starts_stage!(s::HybridBoundaryState, flag::Bool) = (s.starts_stage[] = flag; nothing)
changes_inside(s::HybridBoundaryState, region::ElementRegion) = any(k -> region.inside[k], s.elements_host)
box_hint(::HybridBoundaryState, ::AbstractDGMesh, units) = "; keep it clear of the hybrid box boundary"

@inline function quad_weights(τ::T) where {T}
    half = T(0.5)
    return (half * τ * (τ - one(T)), one(T) - τ * τ, half * τ * (τ + one(T)))
end

@kernel function hybrid_bdy_flux_2d!(flux, @Const(normal), @Const(Z), @Const(inv_eps),
                                     @Const(Em1), @Const(E0), @Const(Ep1),
                                     @Const(Hm), @Const(H0), @Const(Hp),
                                     we1, we2, we3, wh1, wh2, wh3)
    l, j = @index(Global, NTuple)
    @inbounds begin
        T = eltype(flux)
        z = zero(T)
        nx, ny, α = normal[1, j], normal[2, j], normal[4, j]
        Zj, ie = Z[j], inv_eps[j]
        Ex = muladd(we1, Em1[1, l, j], muladd(we2, E0[1, l, j], we3 * Ep1[1, l, j]))
        Ey = muladd(we1, Em1[2, l, j], muladd(we2, E0[2, l, j], we3 * Ep1[2, l, j]))
        Hz = muladd(wh1, Hm[1, l, j],  muladd(wh2, H0[1, l, j], wh3 * Hp[1, l, j]))
        fl = upwind_3d(nx, ny, z, α, Zj, Zj, Ex, Ey, z, z, z, Hz)
        flux[1, l, j] = ie * fl[1]
        flux[2, l, j] = ie * fl[2]
        flux[3, l, j] = fl[6]
    end
end

@kernel function hybrid_bdy_flux_3d!(flux, @Const(normal), @Const(Z), @Const(inv_eps),
                                     @Const(Em1), @Const(E0), @Const(Ep1),
                                     @Const(Hm), @Const(H0), @Const(Hp),
                                     we1, we2, we3, wh1, wh2, wh3)
    l, j = @index(Global, NTuple)
    @inbounds begin
        nx, ny, nz, α = normal[1, j], normal[2, j], normal[3, j], normal[4, j]
        Zj, ie = Z[j], inv_eps[j]
        e1 = muladd(we1, Em1[1, l, j], muladd(we2, E0[1, l, j], we3 * Ep1[1, l, j]))
        e2 = muladd(we1, Em1[2, l, j], muladd(we2, E0[2, l, j], we3 * Ep1[2, l, j]))
        e3 = muladd(we1, Em1[3, l, j], muladd(we2, E0[3, l, j], we3 * Ep1[3, l, j]))
        h1 = muladd(wh1, Hm[1, l, j],  muladd(wh2, H0[1, l, j], wh3 * Hp[1, l, j]))
        h2 = muladd(wh1, Hm[2, l, j],  muladd(wh2, H0[2, l, j], wh3 * Hp[2, l, j]))
        h3 = muladd(wh1, Hm[3, l, j],  muladd(wh2, H0[3, l, j], wh3 * Hp[3, l, j]))
        fl = upwind_3d(nx, ny, nz, α, Zj, Zj, e1, e2, e3, h1, h2, h3)
        flux[1, l, j] = ie * fl[1]
        flux[2, l, j] = ie * fl[2]
        flux[3, l, j] = ie * fl[3]
        flux[4, l, j] = fl[4]
        flux[5, l, j] = fl[5]
        flux[6, l, j] = fl[6]
    end
end

function instantiate_term(::HybridBoundaryTerm, m::AbstractDGMesh{D}, ctx) where {D}
    T, backend = field_type(ctx.precision), ctx.backend
    Nfp, K, K0 = nface_nodes(m.ref), nelements(m), nelements(m) ÷ ncopies(m)
    faces = NTuple{2,Int}[]
    for k in 1:K, f in 1:D+1
        rows = (f - 1) * Nfp + 1:f * Nfp
        m.exterior[first(rows), k] == -1 || continue
        m.curved_id[k] == 0 || throw(ArgumentError(
            "curved DG element $k touches the hybrid box boundary; keep curved shapes at least one element inside the box"))
        push!(faces, (k, f))
    end
    isempty(faces) && throw(ArgumentError("HybridFDTD_DGTD found no coupling boundary faces on the inner DG mesh"))
    faces_copy1 = [(k, f) for (k, f) in faces if k ≤ K0]
    elements = sort!(unique(Int32(k) for (k, _) in faces))
    slot = zeros(Int32, K)
    slot[elements] = eachindex(elements)
    face_map = zeros(Int32, D + 1, length(elements))
    normal = zeros(Float64, 4, length(faces))
    Z_vec = zeros(Float64, length(faces))
    ie_vec = zeros(Float64, length(faces))
    for (j, (k, f)) in enumerate(faces)
        face_map[f, slot[k]] = j
        n = D == 2 ? (m.nx[f, k], m.ny[f, k], 0.0) : ntuple(a -> m.face_n[a, f, k], 3)
        eps_inf = m.media[m.medium[k]].eps_inf
        n_ref = sqrt(eps_inf)
        normal[:, j] .= (n..., m.fscale[f, k] * n_ref / 2)
        Z_vec[j] = 1.0 / n_ref
        ie_vec[j] = 1.0 / eps_inf
    end
    nE, nH = D == 2 ? (2, 1) : (3, 3)
    ncomp = ncomponents(m)
    nf = length(faces)
    E_hist = ntuple(_ -> device_zeros(backend, T, nE, Nfp, nf), 3)
    H_hist = ntuple(_ -> device_zeros(backend, T, nH, Nfp, nf), 4)
    flux = device_zeros(backend, T, ncomp, Nfp, nf)
    eval_flux! = D == 2 ? hybrid_bdy_flux_2d!(backend) : hybrid_bdy_flux_3d!(backend)
    el_d = to_device(backend, elements)
    fm_d = to_device(backend, face_map)
    n_d = to_device(backend, T.(normal))
    z_d = to_device(backend, T.(Z_vec))
    ie_d = to_device(backend, T.(ie_vec))
    lift_d = to_device(backend, T.(padded(m.ref.lift, m.npad)))
    dev_ops = KernelOps(device_view(backend, (; elements = el_d, face = fm_d, normal = n_d, Z = z_d,
                                              inv_eps = ie_d, lift = lift_d, E_hist, H_hist, flux)))
    return HybridBoundaryState(Val(D), el_d, elements, fm_d, n_d, z_d, ie_d, lift_d,
                               E_hist, H_hist, flux, faces_copy1, Ref((0.0, 1.0, 0.0)), Ref(false),
                               dev_ops, eval_flux!, dg_lift_flux!(backend))
end

function apply_term!(s::HybridBoundaryState, ws, ::RKStage, info)
    T = eltype(ws.q)
    t_n, dt_yee, half_flag = s.time_window[]
    we1, we2, we3 = quad_weights(T((info.t - t_n) / dt_yee))
    first_half = half_flag == 0.0
    τH = first_half ? (info.t - (t_n - 0.5 * dt_yee)) / dt_yee : (info.t - (t_n + 0.5 * dt_yee)) / dt_yee
    wh1, wh2, wh3 = quad_weights(T(τH))
    d = s.dev_ops.data
    Hm, H0, Hp = first_half ? (d.H_hist[1], d.H_hist[2], d.H_hist[3]) : (d.H_hist[2], d.H_hist[3], d.H_hist[4])
    GC.@preserve s ws begin
        s.eval_flux!(d.flux, d.normal, d.Z, d.inv_eps,
                     d.E_hist[1], d.E_hist[2], d.E_hist[3], Hm, H0, Hp,
                     we1, we2, we3, wh1, wh2, wh3;
                     ndrange = (size(s.flux, 2), size(s.flux, 3)))
        s.lift_flux!(ws.res, d.elements, d.face, d.lift, d.flux,
                     s.starts_stage[] ? T(info.a) : one(T), T(info.dt);
                     ndrange = (size(ws.q, 1), size(ws.q, 2), length(s.elements)))
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# Collar lookahead and gather kernels (Yee -> DG) and smooth injection kernels (DG -> Yee).

@kernel function collar_copy!(dst, @Const(src), @Const(lin))
    m = @index(Global)
    @inbounds dst[m] = src[Int(lin[m])]
end

# Unstretched Yee E half-step lookahead evaluated ONLY at the collar sites needed by Γ_out.
@kernel function collar_lookahead_E!(e_col, @Const(E), @Const(H), @Const(cx), @Const(cy), @Const(cz),
                                     @Const(class), @Const(inv_eps), @Const(ijkc), n, periodic, wraps)
    m = @index(Global)
    Nx, Ny, Nz = size(E, 1), size(E, 2), size(E, 3)
    @inbounds begin
        i, j, k, c = Int(ijkc[1, m]), Int(ijkc[2, m]), Int(ijkc[3, m]), Int(ijkc[4, m])
        I = (i, j, k)
        val = E[i, j, k, c]
        if is_active_E(c, I, n, periodic)
            im = prev_index(i, Nx)
            jm = prev_index(j, Ny)
            km = prev_index(k, Nz)
            ie = inv_eps[class[i, j, k, c]]
            if c == 1
                hm_y = (j == 1 && periodic[2]) ? shifted(H[i, jm, k, 3], conj(wraps[2])) : H[i, jm, k, 3]
                hm_z = (k == 1 && periodic[3]) ? shifted(H[i, j, km, 2], conj(wraps[3])) : H[i, j, km, 2]
                ∂y = cy[j] * (H[i, j, k, 3] - hm_y)
                ∂z = cz[k] * (H[i, j, k, 2] - hm_z)
                val += ie * (∂y - ∂z)
            elseif c == 2
                hm_z = (k == 1 && periodic[3]) ? shifted(H[i, j, km, 1], conj(wraps[3])) : H[i, j, km, 1]
                hm_x = (i == 1 && periodic[1]) ? shifted(H[im, j, k, 3], conj(wraps[1])) : H[im, j, k, 3]
                ∂z = cz[k] * (H[i, j, k, 1] - hm_z)
                ∂x = cx[i] * (H[i, j, k, 3] - hm_x)
                val += ie * (∂z - ∂x)
            else
                hm_x = (i == 1 && periodic[1]) ? shifted(H[im, j, k, 2], conj(wraps[1])) : H[im, j, k, 2]
                hm_y = (j == 1 && periodic[2]) ? shifted(H[i, jm, k, 1], conj(wraps[2])) : H[i, jm, k, 1]
                ∂x = cx[i] * (H[i, j, k, 2] - hm_x)
                ∂y = cy[j] * (H[i, j, k, 1] - hm_y)
                val += ie * (∂x - ∂y)
            end
        end
        e_col[m] = val
    end
end

# Unstretched Yee H half-step lookahead evaluated ONLY at the collar sites needed by Γ_out.
@kernel function collar_lookahead_H!(h_col, @Const(H), @Const(E), @Const(cx), @Const(cy), @Const(cz),
                                     @Const(ijkc), n, periodic, wraps)
    m = @index(Global)
    Nx, Ny, Nz = size(E, 1), size(E, 2), size(E, 3)
    @inbounds begin
        i, j, k, c = Int(ijkc[1, m]), Int(ijkc[2, m]), Int(ijkc[3, m]), Int(ijkc[4, m])
        ip = next_index(i, Nx)
        jp = next_index(j, Ny)
        kp = next_index(k, Nz)
        val = H[i, j, k, c]
        if c == 1 && j ≤ n[2] && k ≤ n[3]
            ep_y = (j == Ny && periodic[2]) ? shifted(E[i, jp, k, 3], wraps[2]) : E[i, jp, k, 3]
            ep_z = (k == Nz && periodic[3]) ? shifted(E[i, j, kp, 2], wraps[3]) : E[i, j, kp, 2]
            ∂y = cy[j] * (ep_y - E[i, j, k, 3])
            ∂z = cz[k] * (ep_z - E[i, j, k, 2])
            val -= ∂y - ∂z
        elseif c == 2 && i ≤ n[1] && k ≤ n[3]
            ep_z = (k == Nz && periodic[3]) ? shifted(E[i, j, kp, 1], wraps[3]) : E[i, j, kp, 1]
            ep_x = (i == Nx && periodic[1]) ? shifted(E[ip, j, k, 3], wraps[1]) : E[ip, j, k, 3]
            ∂z = cz[k] * (ep_z - E[i, j, k, 1])
            ∂x = cx[i] * (ep_x - E[i, j, k, 3])
            val -= ∂z - ∂x
        elseif c == 3 && i ≤ n[1] && j ≤ n[2]
            ep_x = (i == Nx && periodic[1]) ? shifted(E[ip, j, k, 2], wraps[1]) : E[ip, j, k, 2]
            ep_y = (j == Ny && periodic[2]) ? shifted(E[i, jp, k, 1], wraps[2]) : E[i, jp, k, 1]
            ∂x = cx[i] * (ep_x - E[i, j, k, 2])
            ∂y = cy[j] * (ep_y - E[i, j, k, 1])
            val -= ∂x - ∂y
        end
        h_col[m] = val
    end
end

@kernel function gather_trace_real!(out, @Const(first_row), @Const(col), @Const(weight), @Const(src))
    r = @index(Global)
    @inbounds begin
        s = zero(eltype(out))
        for p in Int(first_row[r]):(Int(first_row[r + 1]) - 1)
            s = muladd(weight[p], src[Int(col[p])], s)
        end
        out[r] = s
    end
end

@kernel function gather_trace_bloch!(out, @Const(first_row), @Const(col), @Const(weight), @Const(src), n_rows)
    r = @index(Global)
    @inbounds begin
        s = zero(eltype(src))
        for p in Int(first_row[r]):(Int(first_row[r + 1]) - 1)
            s = muladd(weight[p], src[Int(col[p])], s)
        end
        out[r] = real(s)
        out[r + n_rows] = imag(s)
    end
end

@kernel function inject_dg_to_yee_real!(F, @Const(q), @Const(site), @Const(elem), @Const(comp),
                                        @Const(phi), @Const(weight))
    s = @index(Global)
    @inbounds begin
        k, c = Int(elem[s]), Int(comp[s])
        val = zero(eltype(F))
        for i in axes(phi, 1)
            val = muladd(phi[i, s], q[i, c, k], val)
        end
        idx = Int(site[s])
        w = weight[s]
        F[idx] = w == one(w) ? val : muladd(one(w) - w, F[idx], w * val)
    end
end

@kernel function inject_dg_to_yee_bloch!(F, @Const(q), @Const(site), @Const(elem), @Const(comp),
                                         @Const(phi), @Const(weight), K_half)
    s = @index(Global)
    @inbounds begin
        k, c = Int(elem[s]), Int(comp[s])
        re = zero(eltype(q))
        im_ = zero(eltype(q))
        for i in axes(phi, 1)
            p = phi[i, s]
            re = muladd(p, q[i, c, k], re)
            im_ = muladd(p, q[i, c, k + K_half], im_)
        end
        val = complex(re, im_)
        idx = Int(site[s])
        w = weight[s]
        F[idx] = w == one(w) ? val : muladd(one(w) - w, F[idx], w * val)
    end
end

# ---------------------------------------------------------------------------------------
# Setup helpers: 4-point Lagrange stencils and fast spatial-hash element location.

"4-point cubic Lagrange stencil on one Yee axis, returning `(indices, complex_weights)` with near-zeros dropped."
function lagrange_1d(ax::YeeAxis, at_half::Bool, x::Float64)
    n = at_half ? ncells(ax) : nsites(ax)
    xs = at_half ? Float64[half_node(ax, i) for i in 1:n] : ax.nodes[1:n]
    L = ax.nodes[end]
    order = min(4, n)
    half = order ÷ 2
    idxs = Vector{Int}(undef, order)
    pts = Vector{Float64}(undef, order)
    phases = Vector{ComplexF64}(undef, order)
    if ax.periodic
        nwrap = floor(Int, x / L)
        xm = x - nwrap * L
        k = searchsortedlast(xs, xm)
        for j in 1:order
            # On a graded axis the nearest image need not be the next sample.
            raw = k - half + j
            turn = fld(raw - 1, n)
            idxs[j] = mod1(raw, n)
            pts[j] = xs[idxs[j]] + turn * L
            phases[j] = ax.wrap^(nwrap + turn)
        end
        x_eval = xm
    else
        k = clamp(searchsortedlast(xs, x) - half + 1, 1, max(1, n - order + 1))
        for j in 1:order
            idx = k + j - 1
            idxs[j] = idx
            pts[j] = xs[idx]
            phases[j] = complex(1.0)
        end
        x_eval = x
    end
    out = Tuple{Int,ComplexF64}[]
    for i in 1:order
        num, den = 1.0, 1.0
        for j in 1:order
            j == i && continue
            num *= (x_eval - pts[j])
            den *= (pts[i] - pts[j])
        end
        w = (num / den) * phases[i]
        abs(w) > 1e-14 && push!(out, (idxs[i], w))
    end
    return out
end

"Compact device map from DG nodal fields to Yee field sites inside the box."
struct YeeSyncMap{I,C,M,V}
    site::I                          # linear index in ws_yee.E or ws_yee.H
    elem::I                          # DG element index (in 1:K0)
    comp::C                          # DG component column (Int8)
    phi::M                           # Np × nsites nodal weights
    weight::V                        # nsites Hermite blend weights w ∈ (0, 1]
end

"Fast uniform-grid spatial index over DG elements `1:K0` for locating thousands of Yee sites."
struct ElementHash{D}
    lo::NTuple{D,Float64}
    inv_h::NTuple{D,Float64}
    nb::NTuple{D,Int}
    bins::Array{Vector{Int},D}
    bboxes::Vector{NTuple{D,NTuple{2,Float64}}}
end

function ElementHash(m::AbstractDGMesh{D}) where {D}
    x, K0 = coordinates(m), nelements(m) ÷ ncopies(m)
    bboxes = Vector{NTuple{D,NTuple{2,Float64}}}(undef, K0)
    lo = ntuple(a -> minimum(view(x[a], :, 1:K0)), D)
    hi = ntuple(a -> maximum(view(x[a], :, 1:K0)), D)
    span = max.(hi .- lo, 1e-15)
    nb_scalar = clamp(round(Int, K0^(1 / D)), 4, 24)
    nb = ntuple(_ -> nb_scalar, D)
    inv_h = ntuple(a -> nb[a] / span[a], D)
    bins = [Int[] for _ in CartesianIndices(nb)]
    for k in 1:K0
        bb = ntuple(a -> extrema(view(x[a], :, k)), D)
        bboxes[k] = bb
        pad = 2e-6 * m.size[k]
        b0 = ntuple(a -> clamp(floor(Int, (bb[a][1] - pad - lo[a]) * inv_h[a]) + 1, 1, nb[a]), D)
        b1 = ntuple(a -> clamp(floor(Int, (bb[a][2] + pad - lo[a]) * inv_h[a]) + 1, 1, nb[a]), D)
        for I in CartesianIndices(ntuple(a -> b0[a]:b1[a], D))
            push!(bins[I], k)
        end
    end
    return ElementHash{D}(lo, inv_h, nb, bins, bboxes)
end

function locate_fast(m::AbstractDGMesh{D}, h::ElementHash{D}, r::NTuple{D,Float64}) where {D}
    x, ref = coordinates(m), m.ref
    I = ntuple(a -> clamp(floor(Int, (r[a] - h.lo[a]) * h.inv_h[a]) + 1, 1, h.nb[a]), D)
    rounding = 64eps(max(1.0, maximum(abs, r)))
    for k in h.bins[I...]
        tol = 1e-9 * m.size[k] + rounding
        if m.curved_id[k] == 0
            bb = h.bboxes[k]
            all(a -> bb[a][1] - tol ≤ r[a] ≤ bb[a][2] + tol, 1:D) || continue
        end
        ξ, φ = element_basis(m, k, r)
        in_reference(ref, ξ, 1e-9) || continue
        res = 0.0
        for a in 1:D
            res = max(res, abs(dot(φ, view(x[a], :, k)) - r[a]))
        end
        res ≤ tol && return k, φ
    end
    return locate(m, r)
end

"Whether local coordinate `r` (internal units) sits inside a thin-film gap of `m`."
function in_film_gap(m::AbstractDGMesh{D}, r::NTuple{D,Float64}) where {D}
    f = m.film
    f === nothing && return false
    a = f.axis
    x = film_positions(m)[a]
    for e in 1:length(f)
        mid = sum(view(x, :, e)) / size(x, 1)
        abs(r[a] - mid) ≤ 0.55 * f.thickness[e] && return true
    end
    return false
end

# ---------------------------------------------------------------------------------------
# HybridCoupler: everything needed to drive both directions with zero CPU allocations.

struct HybridCoupler{B,F,I,IM,SR,SM,W,DO,K0,K1,K2,K3,K4}
    bdy::B                           # HybridBoundaryState on ws_dg
    e_col::F                         # collar E buffer (M_E)
    h_col::F                         # collar H buffer (M_H)
    e_lin::I                         # Int32 linear indices into ws_yee.E (M_E)
    h_lin::I                         # Int32 linear indices into ws_yee.H (M_H)
    e_ijkc::IM                       # Int32 4 × M_E
    h_ijkc::IM                       # Int32 4 × M_H
    gather_E::SR                     # SparseRows mapping e_col -> E_hist rows (1 copy)
    gather_H::SR                     # SparseRows mapping h_col -> H_hist rows (1 copy)
    sync_E::SM                       # YeeSyncMap for DG -> Yee E
    sync_H::SM                       # YeeSyncMap for DG -> Yee H
    n_rows_E::Int                    # entries in real copy of E_hist
    n_rows_H::Int                    # entries in real copy of H_hist
    K_half::Int                      # nelements(mesh) ÷ ncopies(mesh)
    wraps::W                         # NTuple{3,Complex{T}} Bloch wrap factors
    is_bloch::Bool
    dev_ops::DO                      # KernelOps: pre-adapted device views
    copy!::K0
    lookahead_E!::K1
    lookahead_H!::K2
    gather!::K3
    inject!::K4
end

"Build the two-way coupler between `ws_yee` and `ws_dg` for `hbox`."
function build_hybrid_coupler(ws_yee::YeeWorkspace{N}, ws_dg::DGWorkspace, hbox::HybridBox{N}) where {N}
    bdy = only(s for s in ws_dg.states if s isa HybridBoundaryState)
    backend, precision = ws_yee.backend, ws_yee.precision
    T = field_type(precision)
    F = eltype(ws_yee.E)
    is_bloch = F <: Complex
    g, m = ws_yee.grid, ws_dg.mesh
    ncopies(m) == (is_bloch ? 2 : 1) || throw(ArgumentError(
        "the DG mesh must have one copy for real Yee fields and two for complex Yee fields"))
    Nfp, Np = nface_nodes(m.ref), nnodes(m)
    K_half = nelements(m) ÷ ncopies(m)
    linear = LinearIndices((array_size(g)..., 3))

    # --- 1. Yee -> DG collar site tables and SparseRows gather maps ---
    coords_dg = coordinates(m)
    nE, nH = N == 2 ? (2, 1) : (3, 3)
    h_comps = N == 2 ? (3,) : (1, 2, 3)
    e_map = Dict{NTuple{4,Int},Int}()
    h_map = Dict{NTuple{4,Int},Int}()
    e_list = NTuple{4,Int}[]
    h_list = NTuple{4,Int}[]
    Wtype = is_bloch ? ComplexF64 : Float64
    rows_E = Vector{Tuple{Int,Wtype}}[]
    rows_H = Vector{Tuple{Int,Wtype}}[]
    sizehint!(rows_E, nE * Nfp * length(bdy.bdy_faces_host))
    sizehint!(rows_H, nH * Nfp * length(bdy.bdy_faces_host))

    add_site!(dict, list, key) = get!(dict, key) do
        push!(list, key)
        return length(list)
    end

    for (k, f) in bdy.bdy_faces_host, l in 1:Nfp
        nd = m.ref.face_nodes[l, f]
        r_glob = ntuple(a -> coords_dg[a][nd, k] + hbox.lo_int[a], N)
        # E components
        for c in 1:nE
            stencils = ntuple(a -> a ≤ N ? lagrange_1d(g.axes[a], a == c, r_glob[a]) : [(1, complex(1.0))], 3)
            row = Tuple{Int,Wtype}[]
            for (i, wx) in stencils[1], (j, wy) in stencils[2], (kz, wz) in stencils[3]
                w = wx * wy * wz
                abs(w) ≤ 1e-14 && continue
                col = add_site!(e_map, e_list, (i, j, kz, c))
                push!(row, (col, is_bloch ? w : real(w)))
            end
            push!(rows_E, row)
        end
        # H components
        for c in h_comps
            stencils = ntuple(a -> a ≤ N ? lagrange_1d(g.axes[a], a != c, r_glob[a]) : [(1, complex(1.0))], 3)
            row = Tuple{Int,Wtype}[]
            for (i, wx) in stencils[1], (j, wy) in stencils[2], (kz, wz) in stencils[3]
                w = wx * wy * wz
                abs(w) ≤ 1e-14 && continue
                col = add_site!(h_map, h_list, (i, j, kz, c))
                push!(row, (col, is_bloch ? w : real(w)))
            end
            push!(rows_H, row)
        end
    end

    e_lin_host = Int32[linear[s...] for s in e_list]
    h_lin_host = Int32[linear[s...] for s in h_list]

    # Verify no off-diagonal AnisotropicSubpixel tensor site lies in the lookahead collar.
    if ws_yee.material.tensor !== nothing
        t_sites = Set(ws_yee.material.tensor.host.site)
        any(in(t_sites), e_lin_host) && throw(ArgumentError(
            "an oblique or curved dielectric interface with AnisotropicSubpixel() crosses the hybrid coupling collar; " *
            "keep curved interfaces inside the DG core or use subpixel = VolumeAverage()"))
    end

    e_ijkc_host = Matrix{Int32}(undef, 4, length(e_list))
    for (idx, s) in enumerate(e_list), d in 1:4
        e_ijkc_host[d, idx] = Int32(s[d])
    end
    h_ijkc_host = Matrix{Int32}(undef, 4, length(h_list))
    for (idx, s) in enumerate(h_list), d in 1:4
        h_ijkc_host[d, idx] = Int32(s[d])
    end

    sr_E = on_device(SparseRows(rows_E), backend, is_bloch ? Complex{T} : T)
    sr_H = on_device(SparseRows(rows_H), backend, is_bloch ? Complex{T} : T)

    # --- 2. DG -> Yee smooth collar sync maps ---
    d0, W_ramp = collar_ramp(hbox.padding)
    ehash = ElementHash(m)
    nodes = ntuple(a -> g.axes[a].nodes[1:nsites(g.axes[a])], 3)
    halves = ntuple(a -> Float64[half_node(g.axes[a], i) for i in 1:ncells(g.axes[a])], 3)
    Ls_int = ntuple(a -> g.axes[a].nodes[end], 3)

    # Padding counts Yee cells, including on axes of varying width.
    function site_distance_cells(I, isE, c)
        dmin = Inf
        for a in 1:N
            hbox.spans[a] && continue
            x = I[a] + (isE == (a == c) ? 0.5 : 0.0)
            dmin = min(dmin, x - hbox.lo_idx[a], hbox.hi_idx[a] - x)
        end
        return dmin
    end

    function build_sync(isE::Bool)
        comps = isE ? (1:nE) : h_comps
        sites_v = Int32[]
        elems_v = Int32[]
        comps_v = Int8[]
        weights_v = T[]
        phis_v = Vector{Float64}[]
        for c in comps
            dg_col = isE ? c : (N == 2 ? 3 : c + 3)
            rngs = ntuple(3) do a
                a > N && return 1:1
                at_half = isE == (a == c)
                hbox.spans[a] && return 1:(at_half ? ncells(g.axes[a]) : nsites(g.axes[a]))
                return at_half ? (hbox.lo_idx[a]:hbox.hi_idx[a] - 1) : (hbox.lo_idx[a]:hbox.hi_idx[a])
            end
            for kz in rngs[3], j in rngs[2], i in rngs[1]
                I = (i, j, kz)
                r_glob = ntuple(a -> (isE == (a == c)) ? halves[a][I[a]] : nodes[a][I[a]], N)
                d_cells = site_distance_cells(I, isE, c)
                w = blend_weight(d_cells, d0, W_ramp)
                w > 0.0 || continue
                r_loc = ntuple(a -> hbox.spans[a] ? mod(r_glob[a], Ls_int[a]) : r_glob[a] - hbox.lo_int[a], N)
                loc = locate_fast(m, ehash, r_loc)
                if loc === nothing
                    # Strictly inside the interior core, a Yee site may fall inside a SheetFilmGSTC gap.
                    if d_cells ≥ hbox.padding - 0.5 && in_film_gap(m, r_loc)
                        continue
                    end
                    throw(ArgumentError("HybridFDTD_DGTD could not locate interior Yee site at $r_loc in the DG mesh"))
                end
                ke, φ = loc
                push!(sites_v, Int32(linear[i, j, kz, c]))
                push!(elems_v, Int32(ke))
                push!(comps_v, Int8(dg_col))
                push!(weights_v, T(w))
                push!(phis_v, φ)
            end
        end
        # The lookahead uses a scalar permittivity. Writing a new E at a
        # tensor site would also leave its independently stored D out of sync.
        tensor = ws_yee.material.tensor
        if isE && tensor !== nothing
            sites = tensor.host.site
            isdisjoint(sites, e_lin_host) && isdisjoint(sites, sites_v) || throw(ArgumentError(
                "AnisotropicSubpixel tensor sites overlap the hybrid coupling region. " *
                "Move the interface away from the collar or use VolumeAverage()."))
        end
        phi_mat = Matrix{T}(undef, Np, length(phis_v))
        for (s, φ) in enumerate(phis_v), p in 1:Np
            phi_mat[p, s] = T(φ[p])
        end
        return YeeSyncMap(to_device(backend, sites_v), to_device(backend, elems_v),
                          to_device(backend, comps_v), to_device(backend, phi_mat),
                          to_device(backend, weights_v))
    end

    sync_E = build_sync(true)
    sync_H = build_sync(false)
    wraps = ntuple(a -> Complex{T}(g.axes[a].wrap), 3)
    e_col_d = device_zeros(backend, F, length(e_list))
    h_col_d = device_zeros(backend, F, length(h_list))
    e_lin_d = to_device(backend, e_lin_host)
    h_lin_d = to_device(backend, h_lin_host)
    e_ijkc_d = to_device(backend, e_ijkc_host)
    h_ijkc_d = to_device(backend, h_ijkc_host)
    dev_ops = KernelOps(device_view(backend, (; e_col = e_col_d, h_col = h_col_d,
                                              e_lin = e_lin_d, h_lin = h_lin_d,
                                              e_ijkc = e_ijkc_d, h_ijkc = h_ijkc_d,
                                              gather_E = sr_E, gather_H = sr_H,
                                              sync_E = (; sync_E.site, sync_E.elem, sync_E.comp, sync_E.phi, sync_E.weight),
                                              sync_H = (; sync_H.site, sync_H.elem, sync_H.comp, sync_H.phi, sync_H.weight))))
    wg = gpu_linear_group(backend)

    return HybridCoupler(bdy, e_col_d, h_col_d, e_lin_d, h_lin_d, e_ijkc_d, h_ijkc_d,
                         sr_E, sr_H, sync_E, sync_H,
                         length(rows_E), length(rows_H), K_half, wraps, is_bloch, dev_ops,
                         make_kernel(collar_copy!, backend, wg),
                         make_kernel(collar_lookahead_E!, backend, wg),
                         make_kernel(collar_lookahead_H!, backend, wg),
                         make_kernel(is_bloch ? gather_trace_bloch! : gather_trace_real!, backend, wg),
                         make_kernel(is_bloch ? inject_dg_to_yee_bloch! : inject_dg_to_yee_real!, backend, wg))
end

# ---------------------------------------------------------------------------------------
# Zero-allocation per-step coupler actions.

@inline function run_gather!(c::HybridCoupler, dst, sr, src, n_rows::Int)
    if c.is_bloch
        c.gather!(dst, sr.first, sr.col, sr.weight, src, n_rows; ndrange = n_rows)
    else
        c.gather!(dst, sr.first, sr.col, sr.weight, src; ndrange = n_rows)
    end
    return nothing
end

function extract_yee_E!(c::HybridCoupler, ws_yee::YeeWorkspace, dst)
    d = c.dev_ops.data
    GC.@preserve c ws_yee dst begin
        c.copy!(d.e_col, ws_yee.E, d.e_lin; ndrange = length(c.e_lin))
        run_gather!(c, dst, d.gather_E, d.e_col, c.n_rows_E)
    end
    return nothing
end

function extract_yee_H!(c::HybridCoupler, ws_yee::YeeWorkspace, dst)
    d = c.dev_ops.data
    GC.@preserve c ws_yee dst begin
        c.copy!(d.h_col, ws_yee.H, d.h_lin; ndrange = length(c.h_lin))
        run_gather!(c, dst, d.gather_H, d.h_col, c.n_rows_H)
    end
    return nothing
end

function lookahead_yee_E!(c::HybridCoupler, ws_yee::YeeWorkspace, lm::LinearMaxwellState, dst)
    d = c.dev_ops.data
    oe = lm.ops_E.data
    GC.@preserve c ws_yee lm dst begin
        c.lookahead_E!(d.e_col, ws_yee.E, ws_yee.H, oe.cE..., oe.class, oe.inv_eps,
                       d.e_ijkc, lm.ncells, lm.periodic, c.wraps; ndrange = length(c.e_lin))
        run_gather!(c, dst, d.gather_E, d.e_col, c.n_rows_E)
    end
    return nothing
end

function lookahead_yee_H!(c::HybridCoupler, ws_yee::YeeWorkspace, lm::LinearMaxwellState, dst)
    d = c.dev_ops.data
    oh = lm.ops_H.data
    GC.@preserve c ws_yee lm dst begin
        c.lookahead_H!(d.h_col, ws_yee.H, ws_yee.E, oh.cH...,
                       d.h_ijkc, lm.ncells, lm.periodic, c.wraps; ndrange = length(c.h_lin))
        run_gather!(c, dst, d.gather_H, d.h_col, c.n_rows_H)
    end
    return nothing
end

function sync_dg_to_yee!(c::HybridCoupler, F, q, sm::YeeSyncMap)
    isempty(sm.site) && return nothing
    dsm = sm === c.sync_E ? c.dev_ops.data.sync_E : c.dev_ops.data.sync_H
    GC.@preserve c F q sm begin
        if c.is_bloch
            c.inject!(F, q, dsm.site, dsm.elem, dsm.comp, dsm.phi, dsm.weight, c.K_half; ndrange = length(sm.site))
        else
            c.inject!(F, q, dsm.site, dsm.elem, dsm.comp, dsm.phi, dsm.weight; ndrange = length(sm.site))
        end
    end
    return nothing
end

"Initialize the boundary trace history from the current Yee fields (used by set_initial_field!)."
function refresh_coupler!(c::HybridCoupler, ws_yee::YeeWorkspace)
    extract_yee_E!(c, ws_yee, c.bdy.E_hist[2])
    copyto!(c.bdy.E_hist[1], c.bdy.E_hist[2])
    copyto!(c.bdy.E_hist[3], c.bdy.E_hist[2])
    extract_yee_H!(c, ws_yee, c.bdy.H_hist[2])
    copyto!(c.bdy.H_hist[1], c.bdy.H_hist[2])
    copyto!(c.bdy.H_hist[3], c.bdy.H_hist[2])
    copyto!(c.bdy.H_hist[4], c.bdy.H_hist[2])
    return nothing
end
