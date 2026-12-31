# Thin films as sheets (`SheetFilmGSTC`): a generalized sheet transition condition for DG.
#
# A film of thickness d fills the gap between two planes of the mesh. Its normal n leads from
# the lower side (−) to the upper one (+). Components along n and the tangents t₁, t₂ carry the
# numbers 1, 2, 3; [u] = u⁺ − u⁻ and {u} = (u⁻ + u⁺)/2 are the jump and the mean of the fields
# of the elements on its two sides. The fields in the film vary linearly across it,
#
#     E(z) = E + z/d E′,    H(z) = H + z/d H′,    −d/2 < z < d/2,
#
# and the tangential slopes are the jumps: E′ₜ = [E]ₜ, H′ₜ = [H]ₜ. With the curl along the film,
# ∇ₜ × (∂₁ = 0), the mean of Maxwell's equations over the thickness is
#
#     ε∞ ∂ₜE = ∇ₜ × H + n × [H]/d − J,                       ∂ₜH = −∇ₜ × E − n × [E]/d,
#
# and their first moment, with E* and H* the fields at the surfaces of the film,
#
#     ε∞ ∂ₜE′ = ∇ₜ × H′ + 12/d n × ({H*} − H) − J′,          ∂ₜH′ = −∇ₜ × E′ − 12/d n × ({E*} − E).
#
# Along n the last terms vanish, and E′₁, H′₁ follow from the film alone. Along the tangents
# the slopes belong to the elements, so these equations give the surface fields: they differ
# from those of the elements by the same e and h on both sides, E* = E^∓ + e and H* = H^∓ + h,
#
#     n × h = n × (H − {H}) + d/12 (ε∞ ∂ₜ[E] − ∇ₜ × H′ + J′),
#    −n × e = −n × (E − {E}) + d/12 (∂ₜ[H] + ∇ₜ × E′),
#
# and the elements see E* and H* as their numerical flux. For plane waves of every angle and
# polarization the error against the exact slab is of order φ⁴, φ = n k d. A sheet current
# d ∂ₜP between the two sides alone, without the mean H and the moments, has an error of
# order φ².
#
# Every pole of the film's medium has a P and a J for the mean and for the slope,
#
#     ∂ₜP = J,  ∂ₜJ = S E − ω₀² P − γ J + ω_c m × J    and the same for P′, J′ and E′,
#
# and the film holds the energy, per area,
#
#     d (ε∞ E² + H² + Σ (J² + ω₀² P²)/S) / 2  +  d/12 (the same of the slopes).
#
# What it exchanges with the elements cancels exactly, so with the upwind flux along the film
# and the losses of the poles the energy never grows.
#
# Where the plane of a film runs through a CPML, the damping of the layer (cfs_pml.jl) acts on
# the mean and on the slope of every component as it does in the elements next to them.
#
# Along the film both parts use the DG scheme of the mesh on its faces. The jumps on the
# right-hand sides of n × h and −n × e change through the rates of the elements next to the
# film, which the film itself changes: that couples the nodes of one face, and each film
# element solves for its Δt ∂ₜ[u] with the eigenvectors of the lift of a face.

validate_term(::SheetFilmGSTC, model, grid) =
    throw(ArgumentError("SheetFilmGSTC is a setting of the solver, not a term of the model: NodalDGTD(film = SheetFilmGSTC())"))
reports_energy(::SheetFilmGSTC) = true

"The tangential components of the six (E₁, E₂, E₃, H₁, H₂, H₃) in the frame of a film."
const TANGENTIAL = (2, 3, 5, 6)

"""
    SheetFilmState

The film elements of a DG workspace: Nfp nodes on each of F faces. Item e of an array holds
the mean across film element e, and item e + F the slope.

- `fields.u` (Nfp × 6 × 2F): (E₁, E₂, E₃, H₁, H₂, H₃), and `fields.r` its register. The
  tangential slopes are the jumps of the fields of the elements and of their register;
- `fields.P`, `J`, `rP`, `rJ` (Nfp × 3 × poles × 2F): the poles of (E₁, E₂, E₃);
- `film`: what the kernels read, the [`FilmMesh`](@ref) with coefficients of the media, and
  `film.layer`, the [`film_layer`](@ref);
- `gyration`: how the poles turn ([`gyration_of`](@ref));
- `sources`: the [`film_sources`](@ref).
"""
struct SheetFilmState{L,F<:NamedTuple,G<:NamedTuple,Y,P<:Tuple,S<:Tuple,OF,OD,K0,K1,K2}
    layout::L
    mesh::FilmMesh
    fields::F
    film::G
    gyration::Y
    sources::P
    sizes::S                         # Val(D), Val(npad), Val(Nfp), Val(edge nodes), Val(NBf), Val(NM)
    dev_fields::OF                   # KernelOps: pre-adapted fields
    dev_film::OD                     # KernelOps: pre-adapted film operators
    slopes!::K0
    stage!::K1
    update!::K2
    fused::Base.RefValue{Bool}       # whether q_next already holds the stage of the elements
end

function film_batch_size(NP::Int, NF::Int, NM::Int, ::Type{T}) where {T}
    per_face = 12 * (2 * NF + NM) * sizeof(T)
    max_by_shm = max(1, 24576 ÷ per_face)
    max_by_thr = max(1, 256 ÷ NP)
    return min(max_by_shm, max_by_thr, 8)
end

"The column in q of the frame component c (1–6: E₁, E₂, E₃, H₁, H₂, H₃) for a film normal to `axis`; 0 if a 2D mesh lacks it."
function film_column(axis, c, D)
    a = mod1(axis + mod1(c, 3) - 1, 3)
    D == 3 && return c ≤ 3 ? a : a + 3
    return c ≤ 3 ? (a ≤ 2 ? a : 0) : (a == 3 ? 3 : 0)
end

"""
    film_layer(m, ctx) -> (; α, slot, σ, memory, register) or nothing

The film elements inside the CPML of the model: the `slot` of each film element among them, or
0; σ (Nfp × 3 × slots) along n, t₁ and t₂ at their nodes; and the memories P and Q of
[`cfs_rates`](@ref) for the columns 1–12 of a film element, its mean and its slope (Nfp × 2 ×
12 × slots).
"""
function film_layer(m::AbstractDGMesh{D}, ctx) where {D}
    f, terms, x = m.film, all_terms(ctx.model), film_positions(m)
    any(t -> t isa SphericalPML, terms) && throw(ArgumentError(
        "SheetFilmGSTC needs a box-shaped domain: use a CPML instead of the SphericalPML"))
    i = findfirst(t -> t isa CPML, terms)
    i === nothing && return nothing
    p, units, Nfp = terms[i], ctx.units, size(f.node, 1)
    index = layer_index(p, m, map(l -> internal(units, l, Length()), ctx.model.scene.size), units)
    σ = zeros(Nfp, 3, length(f))
    for a in covered_axes(p, m)
        L = internal(units, ctx.model.scene.size[a], Length())
        width = internal(units, p.thickness, Length())
        for e in 1:length(f)
            # The field samples are at the mid-plane. A dispersive film must stay
            # out of the CPML over its full thickness, including both end faces.
            half = a == f.axis ? f.thickness[e] / 2 : 0.0
            medium = f.media[f.medium[e]]
            for n in 1:Nfp
                y = x[a][n, e]
                if is_dispersive(medium) && min(y, L - y) - half < width - 64eps(L)
                    throw(ArgumentError(
                        "a film of $(medium.name) reaches into a CPML: end the film before the layer. NodalDGTD keeps dispersive media out of the layers so far"))
                end
                σ[n, mod1(a - f.axis + 1, 3), e] = pml_sigma(p, y, L, index[a], units)
            end
        end
    end
    inside = findall(e -> any(>(0), @view σ[:, :, e]), 1:length(f))
    isempty(inside) && return nothing
    T, slot = field_type(ctx.precision), zeros(Int32, length(f))
    slot[inside] = eachindex(inside)
    memory() = device_zeros(ctx.backend, T, Nfp, 2, 12, length(inside))
    return (; α = T(internal(units, p.alpha, Rate())), slot = to_device(ctx.backend, slot),
            σ = to_device(ctx.backend, T.(σ[:, :, inside])), memory = memory(), register = memory())
end

# Transposed film-layer wrapper for the second run of `design_gradient`: nodewise damping
# D does not commute with the face mass matrix M_f where σ varies along the film, so its
# W_eff-transpose applies M_f⁻¹ D M_f to all 12 film columns (means and slopes).
struct TransposedFilmLayer{L,M}
    layer::L
    mass::M
    inverse::M
end
Adapt.@adapt_structure TransposedFilmLayer

# The damping of film element e inside a layer adds to the rates f of its 12 columns.
@inline damp_film!(f, u, ::Nothing, args...) = nothing
@inline function damp_film!(f, u, layer::NamedTuple, e, F, ε, a, b, dt, ::Val{NF}) where {NF}
    @inbounds begin
        l = Int(layer.slot[e])
        l == 0 && return nothing
        (; α, σ, memory, register) = layer
        for part in 0:1, c in 1:6
            column, s, weight = 6part + c, mod1(c, 3), c ≤ 3 ? ε : one(ε)
            for i in 1:NF
                P, Q = memory[i, 1, column, l], memory[i, 2, column, l]
                ∂U, ∂P, ∂Q = cfs_rates(σ[i, mod1(s + 1, 3), l], σ[i, mod1(s + 2, 3), l], σ[i, s, l], α, u[i, c, e + part * F], P, Q)
                f[i, column] += weight * ∂U
                r_P = a * register[i, 1, column, l] + dt * ∂P
                r_Q = a * register[i, 2, column, l] + dt * ∂Q
                register[i, 1, column, l], register[i, 2, column, l] = r_P, r_Q
                memory[i, 1, column, l], memory[i, 2, column, l] = P + b * r_P, Q + b * r_Q
            end
        end
    end
    return nothing
end

@inline function damp_film!(f, u, tlayer::TransposedFilmLayer, e, F, ε, a, b, dt, ::Val{NF}) where {NF}
    @inbounds begin
        layer = tlayer.layer
        l = Int(layer.slot[e])
        l == 0 && return nothing
        (; α, σ, memory, register) = layer
        (; mass, inverse) = tlayer
        T = eltype(f)
        dv = WorkVector{NF,T}(undef)
        for part in 0:1, c in 1:6
            column, s, weight = 6part + c, mod1(c, 3), c ≤ 3 ? ε : one(ε)
            for i in 1:NF
                v = zero(T)
                for j in 1:NF
                    v = muladd(mass[i, j], u[j, c, e + part * F], v)
                end
                P, Q = memory[i, 1, column, l], memory[i, 2, column, l]
                ∂V, ∂P, ∂Q = cfs_rates(σ[i, mod1(s + 1, 3), l], σ[i, mod1(s + 2, 3), l], σ[i, s, l], α, v, P, Q)
                dv[i] = ∂V
                r_P = a * register[i, 1, column, l] + dt * ∂P
                r_Q = a * register[i, 2, column, l] + dt * ∂Q
                register[i, 1, column, l], register[i, 2, column, l] = r_P, r_Q
                memory[i, 1, column, l], memory[i, 2, column, l] = P + b * r_P, Q + b * r_Q
            end
            for i in 1:NF
                du = zero(T)
                for j in 1:NF
                    du = muladd(inverse[i, j], dv[j], du)
                end
                f[i, column] += weight * du
            end
        end
    end
    return nothing
end

function instantiate_term(::SheetFilmGSTC, m::AbstractDGMesh{D}, ctx) where {D}
    T, backend, f, ref = field_type(ctx.precision), ctx.backend, m.film, m.ref
    Nfp, F, Ne = nface_nodes(ref), length(f), nedge_nodes(f)
    dev(x) = to_device(backend, T.(x))
    idx(x) = to_device(backend, Int32.(x))
    stride = ncomponents(m) * m.npad
    node, column = zeros(Int, Nfp, 2, F), zeros(Int, Nfp, 2, F)
    scale, edge = zeros(4, F), zeros(6, D, F)
    for e in 1:F
        for side in 1:2
            k, face = f.element[side, e], f.face[side, e]
            node[:, side, e] = ref.face_nodes[f.node[:, side, e], face] .+ stride * (k - 1)
            column[:, side, e] = f.node[:, side, e] .+ (face - 1) * Nfp
            scale[side, e] = m.fscale[face, k] / m.media[m.medium[k]].eps_inf
            scale[side + 2, e] = m.fscale[face, k]
        end
        for s in 1:D
            edge[:, s, e] .= (f.edge_normal[1, s, e], f.edge_normal[2, s, e], f.edge_scale[s, e], edge_impedance(f, e, s)...)
        end
    end
    npoles, coeff = pole_table(f.media, T, ctx.units)
    gyration = gyration_for(dg_layout(backend), gyration_of(f.media, ctx, () -> turning_rule(m, f); f.axis), 2, 3, 2)
    film = (; columns = map(c -> film_column(f.axis, c, D), TANGENTIAL),
            node = idx(node), column = idx(column), element = idx(f.element), scale = dev(scale),
            slab = dev(reduce(hcat, [[1 / d, d / 12, f.media[f.medium[e]].eps_inf] for (e, d) in enumerate(f.thickness)])),
            D = dev(f.ref.D), gradient = dev(f.gradient), edge = dev(edge), edge_nodes = idx(f.ref.edge_nodes),
            edge_lift = dev(f.ref.lift), exterior = idx(f.exterior), R = dev(f.ref.R), λ = dev(f.ref.λ), L = dev(f.ref.L),
            lift = dev(padded(ref.lift, m.npad)), medium = idx(f.medium), npoles = to_device(backend, npoles),
            coeff = to_device(backend, coeff), gyration = kernel_gyration(gyration),
            layer = film_layer(m, ctx))
    zero_array(dims...) = device_zeros(backend, T, Nfp, dims..., 2F)
    poles() = zero_array(3, size(coeff, 1))
    fields = (; u = zero_array(6), r = zero_array(6), P = poles(), J = poles(), rP = poles(), rJ = poles())
    layout = dg_layout(backend)
    NM = max(D * Ne, Nfp)
    NBf = film_batch_size(m.npad, Nfp, NM, T)
    node_k = layout isa NodeKernels
    dev_fields = KernelOps(node_k ? device_view(backend, fields) : nothing)
    dev_film = KernelOps(node_k ? device_view(backend, film) : nothing)
    slopes_k = node_k ? film_slopes_gpu!(backend, 256) : film_slopes!(backend)
    stage_k = node_k ? film_stage_gpu!(backend, m.npad * NBf) : film_stage!(backend, element_group(backend))
    update_k = make_kernel(rk_update!, backend, gpu_linear_group(backend))
    return SheetFilmState(layout, f, fields, film, gyration, film_sources(ctx),
                          (Val(D), Val(m.npad), Val(Nfp), Val(Ne), Val(NBf), Val(NM)),
                          dev_fields, dev_film, slopes_k, stage_k, update_k, Ref(false))
end

# The jumps of the fields q of the elements, into the tangential slopes.
@kernel function film_slopes!(u, @Const(q), film, ::Val{NP}) where {NP}
    i, c, e = @index(Global, NTuple)
    @inbounds begin
        shift = (film.columns[c] - 1) * NP
        if shift ≥ 0                                                            # a 2D mesh lacks two of them
            u[i, TANGENTIAL[c], e + size(u, 3) ÷ 2] = q[Int(film.node[i, 2, e]) + shift] - q[Int(film.node[i, 1, e]) + shift]
        end
    end
end

@kernel unsafe_indices = true function film_slopes_gpu!(u, @Const(q), columns, @Const(node), Ntot, ::Val{NP}, ::Val{NF}) where {NP,NF}
    idx = @index(Global, Linear)
    @inbounds if idx ≤ Ntot
        F = size(u, 3) ÷ 2
        t = idx - 1
        i = t % NF + 1
        t = t ÷ NF
        c = t % 4 + 1
        e = t ÷ 4 + 1
        shift = (columns[c] - 1) * NP
        if shift ≥ 0
            u[i, TANGENTIAL[c], e + F] = q[Int(node[i, 2, e]) + shift] - q[Int(node[i, 1, e]) + shift]
        end
    end
end

# One stage of one film element: the rates of its fields go into their register, its poles
# advance, and its surface fields are lifted into the elements on its two sides. The film runs
# last, when `res` holds their complete rates.
@kernel function film_stage!(res, q_next, fields, @Const(q), film, drives, a, b, dt, ::Val{D}, ::Val{NP}, ::Val{NF}, ::Val{NE}) where {D,NP,NF,NE}
    e = @index(Global)
    T = eltype(q)
    @inbounds begin
        (; u, r, P, J, rP, rJ) = fields
        F = size(u, 3) ÷ 2
        inv_d, moment, ε = film.slab[1, e], film.slab[2, e], film.slab[3, e]           # 1/d, d/12, ε∞

        # {u} and Δt ∂ₜ[u] without the film, for u = E₂, E₃, H₂, H₃ of the elements.
        mean, free = WorkMatrix{NF,4,T}(undef), WorkMatrix{NF,4,T}(undef)
        for c in 1:4
            shift = (film.columns[c] - 1) * NP
            for i in 1:NF
                if shift < 0                                                    # not in a 2D mesh
                    mean[i, c] = free[i, c] = zero(T)
                else
                    n⁻, n⁺ = Int(film.node[i, 1, e]) + shift, Int(film.node[i, 2, e]) + shift
                    mean[i, c] = (q[n⁺] + q[n⁻]) / 2
                    free[i, c] = res[n⁺] - res[n⁻] - a * r[i, TANGENTIAL[c], e + F]
                end
            end
        end

        # The rates (those of E times ε∞) of the mean, columns 1–6, and of the slope, columns
        # 7–12: along the film, …
        f = zero(WorkMatrix{NF,12,T})
        for part in 0:1
            k, o = e + part * F, 6part
            for α in 1:D-1
                g₂, g₃ = film.gradient[1, α, e], film.gradient[2, α, e]
                for j in 1:NF
                    E₁, E₂, E₃, H₁, H₂, H₃ = u[j, 1, k], u[j, 2, k], u[j, 3, k], u[j, 4, k], u[j, 5, k], u[j, 6, k]
                    @simd ivdep for i in 1:NF
                        ∂₂, ∂₃ = g₂ * film.D[i, j, α], g₃ * film.D[i, j, α]
                        f[i, o + 1] += ∂₂ * H₃ - ∂₃ * H₂
                        f[i, o + 2] += ∂₃ * H₁
                        f[i, o + 3] -= ∂₂ * H₁
                        f[i, o + 4] += ∂₃ * E₂ - ∂₂ * E₃
                        f[i, o + 5] -= ∂₃ * E₁
                        f[i, o + 6] += ∂₂ * E₁
                    end
                end
            end
            for s in 1:D
                ν₂, ν₃, size, α, Z⁻, Z⁺ = film.edge[1, s, e], film.edge[2, s, e], film.edge[3, s, e],
                                          film.edge[4, s, e], film.edge[5, s, e], film.edge[6, s, e]
                for l in 1:NE
                    p = (s - 1) * NE + l
                    Δ = face_jump_3d(u, Int(film.edge_nodes[p]), k, part_index(Int(film.exterior[p, e]), part * 6NF * F), NF)
                    c = upwind_3d(zero(T), ν₂, ν₃, α, Z⁻, Z⁺, Δ...)
                    Base.Cartesian.@nexprs 6 m -> begin
                        x = size * c[m]
                        @simd ivdep for i in 1:NF
                            f[i, o + m] += film.edge_lift[i, p] * x
                        end
                    end
                end
            end
        end
        # … across it, …
        @simd ivdep for i in 1:NF
            f[i, 2] -= inv_d * u[i, 6, e + F]
            f[i, 3] += inv_d * u[i, 5, e + F]
            f[i, 5] += inv_d * u[i, 3, e + F]
            f[i, 6] -= inv_d * u[i, 2, e + F]
        end
        # … from an absorbing layer around the film element, from a mode source at its edges, …
        damp_film!(f, u, film.layer, e, F, ε, a, b, dt, Val(NF))
        add_film_rates!(f, drives, e, F, Val(NF))
        # … and from the poles, which advance here.
        md = Int(film.medium[e])
        for part in 0:1, p in 1:Int(film.npoles[md])
            k, pole = e + part * F, film.coeff[p, md]
            gyration = for_nodes(film.gyration, p, md, k, i -> (@inbounds(J[i, 1, p, k]), @inbounds(J[i, 2, p, k]), @inbounds(J[i, 3, p, k])), Val(NF))
            for i in 1:NF
                Base.Cartesian.@nexprs 3 c -> (P_c = P[i, c, p, k]; J_c = J[i, c, p, k]; rP_c = rP[i, c, p, k]; rJ_c = rJ[i, c, p, k])
                G = turning_at_node(gyration, p, md, k, (J_1, J_2, J_3))
                Base.Cartesian.@nexprs 3 c -> begin
                    ∂P, ∂J = pole_rates(pole, P_c, J_c, u[i, c, k])
                    rP_c = a * rP_c + dt * ∂P
                    rJ_c = a * rJ_c + dt * turned(∂J, G, i, c)
                    f[i, 6part + c] -= ∂P
                end
                Base.Cartesian.@nexprs 3 c -> begin
                    rP[i, c, p, k], rJ[i, c, p, k] = rP_c, rJ_c
                    P[i, c, p, k], J[i, c, p, k] = P_c + b * rP_c, J_c + b * rJ_c
                end
            end
        end

        # What the film adds to the elements, w = Δt (n × h, −n × e), solved together with the
        # Δt ∂ₜ[u] that it depends on, y = free − (s⁻ + s⁺) G w: with G = R λ L, one mode at a time.
        w = WorkMatrix{NF,4,T}(undef)
        @simd ivdep for i in 1:NF
            w[i, 1] = -dt * (u[i, 6, e] - mean[i, 4] + moment * f[i, 8])
            w[i, 2] = dt * (u[i, 5, e] - mean[i, 3] - moment * f[i, 9])
            w[i, 3] = dt * (u[i, 3, e] - mean[i, 2] - moment * f[i, 11])
            w[i, 4] = -dt * (u[i, 2, e] - mean[i, 1] + moment * f[i, 12])
        end
        for c in 1:4
            inertia = c ≤ 2 ? moment * ε : moment
            s = c ≤ 2 ? film.scale[1, e] + film.scale[2, e] : film.scale[3, e] + film.scale[4, e]
            mode = WorkVector{NF,T}(undef)
            for m in 1:NF
                x = zero(T)
                S = s * film.λ[m]
                for i in 1:NF
                    x = muladd(film.L[m, i], free[i, c] - S * w[i, c], x)
                end
                mode[m] = x / (1 + inertia * S)
            end
            for i in 1:NF
                y = zero(T)
                for m in 1:NF
                    y = muladd(film.R[i, m], mode[m], y)
                end
                r[i, TANGENTIAL[c], e + F] = a * r[i, TANGENTIAL[c], e + F] + y
                w[i, c] += inertia * y
            end
        end
        for side in 1:2, c in 1:4
            col = Int(film.columns[c])
            col == 0 && continue
            k = Int(film.element[side, e])
            s = film.scale[c ≤ 2 ? side : side + 2, e] * (side == 1 ? 1 : -1)
            δ = zero(WorkVector{NP,T})
            for i in 1:NF
                x, p = s * w[i, c], Int(film.column[i, side, e])
                @simd ivdep for n in 1:NP
                    δ[n] = muladd(film.lift[n, p], x, δ[n])
                end
            end
            for n in 1:NP
                res[n, col, k] += δ[n]
                q_next === nothing || (q_next[n, col, k] += b * δ[n])
            end
        end

        for c in 1:6
            x = c ≤ 3 ? dt / ε : dt
            @simd ivdep for i in 1:NF
                r[i, c, e] = a * r[i, c, e] + x * f[i, c]
            end
        end
        @simd ivdep for i in 1:NF
            r[i, 1, e + F] = a * r[i, 1, e + F] + dt / ε * f[i, 7]
            r[i, 4, e + F] = a * r[i, 4, e + F] + dt * f[i, 10]
        end
    end
end

# Node-parallel shared-memory GPU kernel for SheetFilmGSTC: batches NBf film elements per
# workgroup with NP threads per film element (NF <= NP), avoiding local-memory register spills
# and coalescing node reads/writes across face nodes and adjacent volume elements.
@inline damp_film_node!(Floc, Ebuf, Uloc, ::Nothing, args...) = nothing
@inline function damp_film_node!(Floc, Ebuf, Uloc, layer::NamedTuple, i, el, e, F, ε, a, b, dt, ::Val{NF}) where {NF}
    @inbounds begin
        l = Int(layer.slot[e])
        l == 0 && return nothing
        (; α, σ, memory, register) = layer
        z = zero(a)
        for part in 0:1, c in 1:6
            column, s, weight = 6part + c, mod1(c, 3), c ≤ 3 ? ε : one(ε)
            P, Q = memory[i, 1, column, l], memory[i, 2, column, l]
            ∂U, ∂P, ∂Q = cfs_rates(σ[i, mod1(s + 1, 3), l], σ[i, mod1(s + 2, 3), l], σ[i, s, l], α, Uloc[column, i, el], P, Q)
            Floc[column, i, el] += weight * ∂U
            r_P = a == z ? dt * ∂P : muladd(a, register[i, 1, column, l], dt * ∂P)
            r_Q = a == z ? dt * ∂Q : muladd(a, register[i, 2, column, l], dt * ∂Q)
            register[i, 1, column, l], register[i, 2, column, l] = r_P, r_Q
            memory[i, 1, column, l], memory[i, 2, column, l] = muladd(b, r_P, P), muladd(b, r_Q, Q)
        end
    end
    return nothing
end

@inline function damp_film_node_transposed_stage1!(Ebuf, Uloc, tlayer::TransposedFilmLayer, i, el, e, F, a, b, dt, ::Val{NF}) where {NF}
    @inbounds begin
        layer = tlayer.layer
        l = Int(layer.slot[e])
        l == 0 && return nothing
        (; α, σ, memory, register) = layer
        mass = tlayer.mass
        T = eltype(Ebuf)
        z = zero(a)
        for part in 0:1, c in 1:6
            column, s = 6part + c, mod1(c, 3)
            v = zero(T)
            for j in 1:NF
                v = muladd(mass[i, j], Uloc[column, j, el], v)
            end
            P, Q = memory[i, 1, column, l], memory[i, 2, column, l]
            ∂V, ∂P, ∂Q = cfs_rates(σ[i, mod1(s + 1, 3), l], σ[i, mod1(s + 2, 3), l], σ[i, s, l], α, v, P, Q)
            Ebuf[column, i, el] = ∂V
            r_P = a == z ? dt * ∂P : muladd(a, register[i, 1, column, l], dt * ∂P)
            r_Q = a == z ? dt * ∂Q : muladd(a, register[i, 2, column, l], dt * ∂Q)
            register[i, 1, column, l], register[i, 2, column, l] = r_P, r_Q
            memory[i, 1, column, l], memory[i, 2, column, l] = muladd(b, r_P, P), muladd(b, r_Q, Q)
        end
    end
    return nothing
end

@inline function damp_film_node_transposed_stage2!(Floc, Ebuf, tlayer::TransposedFilmLayer, i, el, e, ε, ::Val{NF}) where {NF}
    @inbounds begin
        l = Int(tlayer.layer.slot[e])
        l == 0 && return nothing
        inverse = tlayer.inverse
        T = eltype(Floc)
        for part in 0:1, c in 1:6
            column, weight = 6part + c, c ≤ 3 ? ε : one(ε)
            du = zero(T)
            for j in 1:NF
                du = muladd(inverse[i, j], Ebuf[column, j, el], du)
            end
            Floc[column, i, el] += weight * du
        end
    end
    return nothing
end

@kernel unsafe_indices = true function film_stage_gpu!(res, q_next, fields, @Const(q), film, drives, a, b, dt, F,
                                                       ::Val{D}, ::Val{NP}, ::Val{NF}, ::Val{NE},
                                                       ::Val{NB}, ::Val{NM}) where {D,NP,NF,NE,NB,NM}
    T = eltype(q)
    Uloc = @localmem T (12, NF, NB)
    Floc = @localmem T (12, NF, NB)
    Ebuf = @localmem T (12, NM, NB)
    g, l = @index(Group, Linear), @index(Local, Linear)
    (; u, r, P, J, rP, rJ) = fields
    z = zero(T)

    # 1. Load film mean & slope fields into Uloc and evaluate edge upwind fluxes into Ebuf.
    @inbounds begin
        i, el = (l - 1) % NP + 1, (l - 1) ÷ NP + 1
        e = (g - 1) * NB + el
        if e ≤ F && i ≤ NF
            Base.Cartesian.@nexprs 6 c -> begin
                Uloc[c, i, el] = u[i, c, e]
                Uloc[6 + c, i, el] = u[i, c, e + F]
            end
        end
        for mm in l:(NP * NB):(D * NE * NB)
            p = (mm - 1) % (D * NE) + 1
            bf = (mm - 1) ÷ (D * NE) + 1
            ef = (g - 1) * NB + bf
            if ef ≤ F
                s = (p - 1) ÷ NE + 1
                ν₂, ν₃, sz, α, Z⁻, Z⁺ = film.edge[1, s, ef], film.edge[2, s, ef], film.edge[3, s, ef],
                                         film.edge[4, s, ef], film.edge[5, s, ef], film.edge[6, s, ef]
                enode = Int(film.edge_nodes[p])
                ext0 = Int(film.exterior[p, ef])
                # Mean (part = 0)
                Δ0 = face_jump_3d(u, enode, ef, ext0, NF)
                c0 = upwind_3d(z, ν₂, ν₃, α, Z⁻, Z⁺, Δ0...)
                Base.Cartesian.@nexprs 6 m -> (Ebuf[m, p, bf] = sz * c0[m])
                # Slope (part = 1)
                Δ1 = face_jump_3d(u, enode, ef + F, part_index(ext0, 6 * NF * F), NF)
                c1 = upwind_3d(z, ν₂, ν₃, α, Z⁻, Z⁺, Δ1...)
                Base.Cartesian.@nexprs 6 m -> (Ebuf[6 + m, p, bf] = sz * c1[m])
            end
        end
    end
    @synchronize()

    # 2. Per-face-node along-film curl, edge lift, across-film coupling, drives, CPML, and poles.
    @inbounds begin
        i, el = (l - 1) % NP + 1, (l - 1) ÷ NP + 1
        e = (g - 1) * NB + el
        if e ≤ F && i ≤ NF
            inv_d, ε = film.slab[1, e], film.slab[3, e]
            Base.Cartesian.@nexprs 12 m -> (f_m = z)
            for α in 1:D-1
                g₂, g₃ = film.gradient[1, α, e], film.gradient[2, α, e]
                for j in 1:NF
                    dval = film.D[i, j, α]
                    ∂₂, ∂₃ = g₂ * dval, g₃ * dval
                    # Mean
                    E₁, E₂, E₃ = Uloc[1, j, el], Uloc[2, j, el], Uloc[3, j, el]
                    H₁, H₂, H₃ = Uloc[4, j, el], Uloc[5, j, el], Uloc[6, j, el]
                    f_1 = muladd(∂₂, H₃, muladd(-∂₃, H₂, f_1))
                    f_2 = muladd(∂₃, H₁, f_2)
                    f_3 = muladd(-∂₂, H₁, f_3)
                    f_4 = muladd(∂₃, E₂, muladd(-∂₂, E₃, f_4))
                    f_5 = muladd(-∂₃, E₁, f_5)
                    f_6 = muladd(∂₂, E₁, f_6)
                    # Slope
                    sE₁, sE₂, sE₃ = Uloc[7, j, el], Uloc[8, j, el], Uloc[9, j, el]
                    sH₁, sH₂, sH₃ = Uloc[10, j, el], Uloc[11, j, el], Uloc[12, j, el]
                    f_7 = muladd(∂₂, sH₃, muladd(-∂₃, sH₂, f_7))
                    f_8 = muladd(∂₃, sH₁, f_8)
                    f_9 = muladd(-∂₂, sH₁, f_9)
                    f_10 = muladd(∂₃, sE₂, muladd(-∂₂, sE₃, f_10))
                    f_11 = muladd(-∂₃, sE₁, f_11)
                    f_12 = muladd(∂₂, sE₁, f_12)
                end
            end
            for p in 1:(D * NE)
                lv = film.edge_lift[i, p]
                Base.Cartesian.@nexprs 12 m -> (f_m = muladd(lv, Ebuf[m, p, el], f_m))
            end
            # Across-film coupling
            f_2 -= inv_d * Uloc[12, i, el]
            f_3 += inv_d * Uloc[11, i, el]
            f_5 += inv_d * Uloc[9, i, el]
            f_6 -= inv_d * Uloc[8, i, el]
            # Mode source drives
            if !isempty(drives)
                Base.Cartesian.@nexprs 6 c -> (f_c += film_drive_at(drives, i, e, F, 0, c, T))
                Base.Cartesian.@nexprs 6 c -> (f_{6 + c} += film_drive_at(drives, i, e, F, 1, c, T))
            end
            # Poles (node-local on GPU)
            md = Int(film.medium[e])
            np = Int(film.npoles[md])
            for p in 1:np
                pole = film.coeff[p, md]
                # Mean poles (k = e)
                Base.Cartesian.@nexprs 3 c -> (P_c = P[i, c, p, e]; J_c = J[i, c, p, e];
                                               rP_c = a == z ? z : rP[i, c, p, e]; rJ_c = a == z ? z : rJ[i, c, p, e])
                G0 = turning_at_node(film.gyration, p, md, e, (J_1, J_2, J_3))
                Base.Cartesian.@nexprs 3 c -> begin
                    ∂P, ∂J = pole_rates(pole, P_c, J_c, Uloc[c, i, el])
                    rP_c = muladd(a, rP_c, dt * ∂P)
                    rJ_c = muladd(a, rJ_c, dt * turned(∂J, G0, i, c))
                    f_c -= ∂P
                end
                Base.Cartesian.@nexprs 3 c -> begin
                    rP[i, c, p, e] = rP_c; rJ[i, c, p, e] = rJ_c
                    P[i, c, p, e] = muladd(b, rP_c, P_c); J[i, c, p, e] = muladd(b, rJ_c, J_c)
                end
                # Slope poles (k = e + F)
                ks = e + F
                Base.Cartesian.@nexprs 3 c -> (P_c = P[i, c, p, ks]; J_c = J[i, c, p, ks];
                                               rP_c = a == z ? z : rP[i, c, p, ks]; rJ_c = a == z ? z : rJ[i, c, p, ks])
                G1 = turning_at_node(film.gyration, p, md, ks, (J_1, J_2, J_3))
                Base.Cartesian.@nexprs 3 c -> begin
                    ∂P, ∂J = pole_rates(pole, P_c, J_c, Uloc[6 + c, i, el])
                    rP_c = muladd(a, rP_c, dt * ∂P)
                    rJ_c = muladd(a, rJ_c, dt * turned(∂J, G1, i, c))
                    f_{6 + c} -= ∂P
                end
                Base.Cartesian.@nexprs 3 c -> begin
                    rP[i, c, p, ks] = rP_c; rJ[i, c, p, ks] = rJ_c
                    P[i, c, p, ks] = muladd(b, rP_c, P_c); J[i, c, p, ks] = muladd(b, rJ_c, J_c)
                end
            end
            Base.Cartesian.@nexprs 12 m -> (Floc[m, i, el] = f_m)
            # Standard CPML film layer (node-local)
            if film.layer isa NamedTuple
                damp_film_node!(Floc, Ebuf, Uloc, film.layer, i, el, e, F, ε, a, b, dt, Val(NF))
            end
        end
    end

    # Optional transposed CPML film layer (only instantiated for shape adjoints with CPML films)
    if film.layer isa TransposedFilmLayer
        @synchronize()
        @inbounds begin
            i, el = (l - 1) % NP + 1, (l - 1) ÷ NP + 1
            e = (g - 1) * NB + el
            if e ≤ F && i ≤ NF
                damp_film_node_transposed_stage1!(Ebuf, Uloc, film.layer, i, el, e, F, a, b, dt, Val(NF))
            end
        end
        @synchronize()
        @inbounds begin
            i, el = (l - 1) % NP + 1, (l - 1) ÷ NP + 1
            e = (g - 1) * NB + el
            if e ≤ F && i ≤ NF
                damp_film_node_transposed_stage2!(Floc, Ebuf, film.layer, i, el, e, film.slab[3, e], Val(NF))
            end
        end
    end

    # Synchronize before reusing Ebuf to hold free (1:4) and w (5:8) across nodes.
    @synchronize()

    # 3. Write non-tangential film registers and assemble free[1:4] and w[1:4] into Ebuf[1:8].
    @inbounds begin
        i, el = (l - 1) % NP + 1, (l - 1) ÷ NP + 1
        e = (g - 1) * NB + el
        if e ≤ F && i ≤ NF
            moment, ε = film.slab[2, e], film.slab[3, e]
            dt_ie = dt / ε
            if a == z
                r[i, 1, e] = dt_ie * Floc[1, i, el]
                r[i, 2, e] = dt_ie * Floc[2, i, el]
                r[i, 3, e] = dt_ie * Floc[3, i, el]
                r[i, 4, e] = dt * Floc[4, i, el]
                r[i, 5, e] = dt * Floc[5, i, el]
                r[i, 6, e] = dt * Floc[6, i, el]
                r[i, 1, e + F] = dt_ie * Floc[7, i, el]
                r[i, 4, e + F] = dt * Floc[10, i, el]
            else
                r[i, 1, e] = muladd(a, r[i, 1, e], dt_ie * Floc[1, i, el])
                r[i, 2, e] = muladd(a, r[i, 2, e], dt_ie * Floc[2, i, el])
                r[i, 3, e] = muladd(a, r[i, 3, e], dt_ie * Floc[3, i, el])
                r[i, 4, e] = muladd(a, r[i, 4, e], dt * Floc[4, i, el])
                r[i, 5, e] = muladd(a, r[i, 5, e], dt * Floc[5, i, el])
                r[i, 6, e] = muladd(a, r[i, 6, e], dt * Floc[6, i, el])
                r[i, 1, e + F] = muladd(a, r[i, 1, e + F], dt_ie * Floc[7, i, el])
                r[i, 4, e + F] = muladd(a, r[i, 4, e + F], dt * Floc[10, i, el])
            end
            Base.Cartesian.@nexprs 4 c -> begin
                shift = (film.columns[c] - 1) * NP
                if shift < 0
                    m_c = z
                    fr_c = z
                else
                    n⁻, n⁺ = Int(film.node[i, 1, e]) + shift, Int(film.node[i, 2, e]) + shift
                    m_c = (q[n⁺] + q[n⁻]) / 2
                    fr_c = (res[n⁺] - res[n⁻]) - (a == z ? z : a * r[i, TANGENTIAL[c], e + F])
                end
                Ebuf[c, i, el] = fr_c
            end
            Ebuf[5, i, el] = -dt * (Uloc[6, i, el] - m_4 + moment * Floc[8, i, el])
            Ebuf[6, i, el] = dt * (Uloc[5, i, el] - m_3 - moment * Floc[9, i, el])
            Ebuf[7, i, el] = dt * (Uloc[3, i, el] - m_2 - moment * Floc[11, i, el])
            Ebuf[8, i, el] = -dt * (Uloc[2, i, el] - m_1 + moment * Floc[12, i, el])
        end
    end
    @synchronize()

    # 4. Parallel modal solve: Floc[1:4, m, el] = mode[m, c].
    @inbounds begin
        m, el = (l - 1) % NP + 1, (l - 1) ÷ NP + 1
        e = (g - 1) * NB + el
        if e ≤ F && m ≤ NF
            moment, ε = film.slab[2, e], film.slab[3, e]
            λm = film.λ[m]
            sE = (film.scale[1, e] + film.scale[2, e]) * λm
            sH = (film.scale[3, e] + film.scale[4, e]) * λm
            invE = one(T) / (one(T) + moment * ε * sE)
            invH = one(T) / (one(T) + moment * sH)
            x1 = x2 = x3 = x4 = z
            for j in 1:NF
                Lmj = film.L[m, j]
                x1 = muladd(Lmj, Ebuf[1, j, el] - sE * Ebuf[5, j, el], x1)
                x2 = muladd(Lmj, Ebuf[2, j, el] - sE * Ebuf[6, j, el], x2)
                x3 = muladd(Lmj, Ebuf[3, j, el] - sH * Ebuf[7, j, el], x3)
                x4 = muladd(Lmj, Ebuf[4, j, el] - sH * Ebuf[8, j, el], x4)
            end
            Floc[1, m, el] = x1 * invE
            Floc[2, m, el] = x2 * invE
            Floc[3, m, el] = x3 * invH
            Floc[4, m, el] = x4 * invH
        end
    end
    @synchronize()

    # 5. Parallel back-projection into tangential slope registers and updated w in Ebuf[5:8].
    @inbounds begin
        i, el = (l - 1) % NP + 1, (l - 1) ÷ NP + 1
        e = (g - 1) * NB + el
        if e ≤ F && i ≤ NF
            moment, ε = film.slab[2, e], film.slab[3, e]
            inE, inH = moment * ε, moment
            y1 = y2 = y3 = y4 = z
            for m in 1:NF
                Rim = film.R[i, m]
                y1 = muladd(Rim, Floc[1, m, el], y1)
                y2 = muladd(Rim, Floc[2, m, el], y2)
                y3 = muladd(Rim, Floc[3, m, el], y3)
                y4 = muladd(Rim, Floc[4, m, el], y4)
            end
            if a == z
                r[i, 2, e + F] = y1; r[i, 3, e + F] = y2
                r[i, 5, e + F] = y3; r[i, 6, e + F] = y4
            else
                r[i, 2, e + F] = muladd(a, r[i, 2, e + F], y1)
                r[i, 3, e + F] = muladd(a, r[i, 3, e + F], y2)
                r[i, 5, e + F] = muladd(a, r[i, 5, e + F], y3)
                r[i, 6, e + F] = muladd(a, r[i, 6, e + F], y4)
            end
            Ebuf[5, i, el] = muladd(inE, y1, Ebuf[5, i, el])
            Ebuf[6, i, el] = muladd(inE, y2, Ebuf[6, i, el])
            Ebuf[7, i, el] = muladd(inH, y3, Ebuf[7, i, el])
            Ebuf[8, i, el] = muladd(inH, y4, Ebuf[8, i, el])
        end
    end
    @synchronize()

    # 6. Parallel lift into both adjacent volume elements (all NP threads active).
    @inbounds begin
        n, el = (l - 1) % NP + 1, (l - 1) ÷ NP + 1
        e = (g - 1) * NB + el
        if e ≤ F
            for side in 1:2
                k = Int(film.element[side, e])
                sgn = side == 1 ? one(T) : -one(T)
                sE = film.scale[side, e] * sgn
                sH = film.scale[side + 2, e] * sgn
                d1 = d2 = d3 = d4 = z
                for j in 1:NF
                    lv = film.lift[n, Int(film.column[j, side, e])]
                    d1 = muladd(lv, Ebuf[5, j, el], d1)
                    d2 = muladd(lv, Ebuf[6, j, el], d2)
                    d3 = muladd(lv, Ebuf[7, j, el], d3)
                    d4 = muladd(lv, Ebuf[8, j, el], d4)
                end
                c1, c2, c3, c4 = Int(film.columns[1]), Int(film.columns[2]), Int(film.columns[3]), Int(film.columns[4])
                if c1 > 0
                    δ = sE * d1
                    res[n, c1, k] += δ
                    q_next === nothing || (q_next[n, c1, k] = muladd(b, δ, q_next[n, c1, k]))
                end
                if c2 > 0
                    δ = sE * d2
                    res[n, c2, k] += δ
                    q_next === nothing || (q_next[n, c2, k] = muladd(b, δ, q_next[n, c2, k]))
                end
                if c3 > 0
                    δ = sH * d3
                    res[n, c3, k] += δ
                    q_next === nothing || (q_next[n, c3, k] = muladd(b, δ, q_next[n, c3, k]))
                end
                if c4 > 0
                    δ = sH * d4
                    res[n, c4, k] += δ
                    q_next === nothing || (q_next[n, c4, k] = muladd(b, δ, q_next[n, c4, k]))
                end
            end
        end
    end
end

"The index x of a node of a neighbouring film element, moved by `shift` to its slope; the codes of an end of the film stay."
@inline part_index(x, shift) = ifelse(x > 0, x + shift, x)

function apply_term!(s::SheetFilmState, ws, ::RKStage, info)
    T = eltype(ws.q)
    a, b, dt = T(info.a), T(info.b), T(info.dt)
    drives = film_drives(s.sources, info.t, T)
    s.fused[] ? run_film!(s, ws, ws.q_next, a, b, dt, s.film, drives; use_dev = true) :
                run_film!(s, ws, nothing, a, b, dt, s.film, drives; use_dev = true)
    return nothing
end

# The fields advance after all film elements have read those of their neighbours.
function run_film!(s::SheetFilmState{ElementKernels}, ws, q_next, a, b, dt, film, drives; use_dev::Bool = false)
    set_slopes!(s, ws.q)
    turned_currents!(s.gyration, s.fields.J, s.film.medium)
    s.stage!(ws.res, q_next, s.fields, ws.q, film, drives, a, b, dt, s.sizes[1:4]...; ndrange = length(s.mesh))
    s.update!(s.fields.u, s.fields.r, b; ndrange = length(s.fields.u))
    return nothing
end

function run_film!(s::SheetFilmState{NodeKernels}, ws, q_next, a, b, dt, film, drives; use_dev::Bool = false)
    set_slopes!(s, ws.q)
    turned_currents!(s.gyration, s.fields.J, s.film.medium)
    F = length(s.mesh)
    vd, vnp, vnf, vne, vnbf, vnm = s.sizes
    Np, NBf = _val_int(vnp), _val_int(vnbf)
    dev_f = use_dev ? s.dev_film.data : device_view(ws.backend, film)
    dev_u = s.dev_fields.data
    GC.@preserve s ws film drives begin
        s.stage!(ws.res, q_next, dev_u, ws.q, dev_f, drives, a, b, dt, F, vd, vnp, vnf, vne, vnbf, vnm;
                 ndrange = Np * NBf * cld(F, NBf))
        s.update!(dev_u.u, dev_u.r, b; ndrange = length(s.fields.u))
    end
    return nothing
end

"Take the tangential slopes from the fields q of the elements."
function set_slopes!(s::SheetFilmState{ElementKernels}, q)
    s.slopes!(s.fields.u, q, s.film, s.sizes[2]; ndrange = (size(s.fields.u, 1), 4, length(s.mesh)))
    return nothing
end

function set_slopes!(s::SheetFilmState{NodeKernels}, q)
    NF, F = size(s.fields.u, 1), length(s.mesh)
    Ntot = NF * 4 * F
    df = s.dev_film.data
    GC.@preserve s q begin
        s.slopes!(s.dev_fields.data.u, q, df.columns, df.node, Ntot, s.sizes[2], s.sizes[3];
                  ndrange = 256 * cld(Ntot, 256))
    end
    return nothing
end

dg_active_elements(s::SheetFilmState, K::Int) = unique(Int32.(vec(s.mesh.element)))
supports_dg(::SheetFilmGSTC) = true

"The state of the film elements among the states of a DG workspace, or nothing."
function film_part(states)
    i = findfirst(s -> s isa SheetFilmState, states)
    return i === nothing ? nothing : states[i]
end
film_state(ws::DGWorkspace) = film_part(ws.states)

"The fields that a film element holds itself, as (component, part): the mean (part 0) of all six, and the slopes (1) along the normal."
const FILM_FIELDS = (((c, 0) for c in 1:6)..., (1, 1), (4, 1))

"The weight of component c in the energy of film element e, w u²/2 per area: d for the mean or d/12 for the slope, times ε∞ for E."
film_weight(f::FilmMesh, e, c, part) = f.thickness[e] / (part == 0 ? 1 : 12) * (c ≤ 3 ? f.media[f.medium[e]].eps_inf : 1.0)

"The rates of the fields of the films without poles, absorbing layers and sources, into `fields.r`, and what the films add to those of the elements in `ws.res`."
function film_rates!(s::SheetFilmState, ws)
    T = eltype(ws.q)
    run_film!(s, ws, nothing, zero(T), zero(T), one(T), merge(s.film, (; npoles = zero(s.film.npoles), layer = nothing)), ())
    KernelAbstractions.synchronize(ws.backend)
    return nothing
end

"""
    film_from_energy!(s, x)
    film_to_energy!(y, s)

Set the fields of the film elements from their energy coordinates x, and put their rates into
these coordinates: x = √w R u for each of the `FILM_FIELDS` of a film element, with RᵀR the
mass matrix of its face and w its `film_weight`. Their energy is then ½|x|².
"""
function film_from_energy!(s::SheetFilmState, x)
    f, u = s.mesh, zeros(size(s.fields.u))
    R, x = cholesky(Symmetric(f.ref.mass)).U, reshape(Float64.(x), size(u, 1), length(FILM_FIELDS), :)
    for e in 1:length(f), (j, (c, part)) in enumerate(FILM_FIELDS)
        u[:, c, e + part * length(f)] = (R \ x[:, j, e]) ./ sqrt(f.area[e] * film_weight(f, e, c, part))
    end
    copyto!(s.fields.u, eltype(s.fields.u).(u))
    return nothing
end
function film_to_energy!(y, s::SheetFilmState)
    f, r = s.mesh, Float64.(Array(s.fields.r))
    R, y = cholesky(Symmetric(f.ref.mass)).U, reshape(y, size(r, 1), length(FILM_FIELDS), :)
    for e in 1:length(f), (j, (c, part)) in enumerate(FILM_FIELDS)
        y[:, j, e] = (R * r[:, c, e + part * length(f)]) .* sqrt(f.area[e] * film_weight(f, e, c, part))
    end
    return nothing
end
nfilm_fields(s::SheetFilmState) = size(s.fields.u, 1) * length(FILM_FIELDS) * length(s.mesh)

"The energy of the fields in the films (internal units): d (ε∞ E² + H²)/2 + d/12 (ε∞ E′² + H′²)/2 over their area."
function film_energy(ws::DGWorkspace)
    s = film_state(ws)
    s === nothing && return 0.0
    f, u, W = s.mesh, Float64.(Array(s.fields.u)), 0.0
    for e in 1:length(f), part in 0:1, c in 1:6
        v = view(u, :, c, e + part * length(f))
        W += film_weight(f, e, c, part) * f.area[e] / 2 * dot(v, f.ref.mass, v)
    end
    return W
end

"""
    initialize_film!(ws, E, H, mode)

Set the fields of the films from the functions of [`set_initial_field!`](@ref): the mean from
the mid-plane, the slopes along the normal from the two surfaces, and the tangential ones from
the elements, whose fields must be set. `mode` sets the memories of an absorbing layer, as
`pml_initialization` does in the elements.
"""
function initialize_film!(ws::DGWorkspace, Efun, H, mode)
    s = film_state(ws)
    s === nothing && return nothing
    units, f, x = ws.units, s.mesh, film_positions(ws.mesh)
    inside(values, dimension) = map(v -> internal(units, to_si(v, dimension), dimension), Tuple(values))
    function values(r)
        e, h = length(r) == 2 ? initial_fields_2d(Efun, H, r) :
               (Efun(r...), H === nothing ? (0.0, 0.0, 0.0) : H(r...))
        return (inside(e, ElectricField())..., inside(h, MagneticField())...)
    end
    u = zeros(eltype(ws.q), size(s.fields.u))
    for I in CartesianIndices(x[1])
        i, e = Tuple(I)
        at(ζ) = values(ntuple(a -> si(units, x[a][I] + (a == f.axis ? ζ * f.thickness[e] : 0.0), Length()), length(x)))
        low, middle, high = at(-0.5), at(0.0), at(0.5)
        for c in 1:6
            a = film_column(f.axis, c, 3)              # its place among the components of the scene
            u[i, c, e], u[i, c, e + length(f)] = middle[a], high[a] - low[a]
        end
    end
    copyto!(s.fields.u, u)
    set_slopes!(s, ws.q)
    layer = s.film.layer
    layer === nothing && return nothing
    memory, σ, u = zeros(eltype(u), size(layer.memory)), Array(layer.σ), Array(s.fields.u)
    if mode === :normal
        for (e, l) in enumerate(Array(layer.slot)), part in 0:1, c in 1:6, i in axes(u, 1)
            rate = l == 0 ? zero(eltype(u)) : σ[i, mod1(c, 3), l]
            rate > 0 && (memory[i, 1, 6part + c, l] = u[i, c, e + part * length(f)] / (rate + layer.α))
        end
    end
    copyto!(layer.memory, memory)
    return nothing
end
