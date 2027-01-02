# The way back through the coupled cells of a DynamicLLG ferromagnet.
#
# One forward step of a DynamicLLG (`terms/dynamic_llg.jl`) takes (m, lost, H) through:
#   1. gather B_light = tesla * G * (w * H_in + (1 - w) * H_prev + n ⊙ carried),  carried = M_s_int * P * m
#   2. Pass 1 (`estimate_middle!`): middle = (m + llg_step(m, B1, α, γΔt)) / 2
#   3. Pass 2 (`react_to_turn!`, Yee surfaces only): F_mid = F_app - μ₀ M_s R (middle - m)
#   4. Pass 3 (`turn_cells!`): m⁺ = llg_step(m, B2, α, γΔt),  lost⁺ = lost + gilbert_loss - M_s (m⁺ - m) · driven
#   5. back-action (`follow_magnetization!`): H_out = H_in - M_s_int * P * (m⁺ - m).
#
# Because the discrete coupling conserves energy identically on both Yee grids and 3D DG meshes,
#
#     Pᵀ W_H = -diag(V_int) G,        W_H⁻¹ Gᵀ = -P diag(V_int⁻¹),
#
# where W_H is -V_site on Yee and -M_k on DG, so the reverse coupling uses the existing `gather` and `spread`
# matrices without inverting mass matrices or storing transposes. Inside the spin step, `llg_step_vjp` is exact
# and analytic, and the transpose action of any `MagneticEnergy` (local or pairwise) comes from one nested
# directional derivative of its energy density.

"Tag for outer dual numbers in the second derivatives of a MagneticEnergy."
struct SpinTag end

# Keep EnergyTag outside SpinTag in nested differentiation of MagneticEnergy.
ForwardDiff.:≺(::Type{SpinTag}, ::Type{EnergyTag}) = true
ForwardDiff.:≺(::Type{EnergyTag}, ::Type{SpinTag}) = false

@inline spin_dual(x, dx) = Dual{SpinTag}(x, dx)
@inline spin_partials(d::Dual{SpinTag}) = partials(d, 1)
@inline spin_partials(x) = 0.0

"Opposite neighbour slot in CellLinks: (1 ↔ 2), (3 ↔ 4), (5 ↔ 6)."
@inline opp_link(j) = isodd(j) ? j + 1 : j - 1

"""
    llg_step_vjp(λ, m, B, α, γΔt) -> (m⁺, λ_m, λ_B, dα, dγΔt)

The exact reverse-mode derivative of `llg_step(m, B, α, γΔt)` applied to the output adjoint `λ`,
together with the forward result `m⁺`.
"""
@inline function llg_step_vjp(λ, m, B, α, γΔt)
    w = (γΔt / 2) .* B .+ α .* m
    s = dot3(w, w)
    d = 1 + s
    wm = dot3(w, m)
    m⁺ = ((1 - s) .* m .- 2 .* cross3(m, w) .+ (2 * wm) .* w) ./ d
    ū = λ ./ d
    d̄ = -dot3(ū, m⁺)
    s̄ = d̄ - dot3(ū, m)
    wm̄ = 2 * dot3(ū, w)
    m̄_direct = (1 - s) .* ū .- 2 .* cross3(w, ū) .+ wm̄ .* w
    w̄ = (2 * s̄) .* w .- 2 .* cross3(ū, m) .+ (2 * wm) .* ū .+ wm̄ .* m
    return m⁺, m̄_direct .+ α .* w̄, (γΔt / 2) .* w̄, dot3(w̄, m), dot3(w̄, B) / 2
end

# Exact transpose Hessian-vector products of any MagneticEnergy (local or pairwise).
@inline function local_field_vjp(energies, m, v, M_s)
    md = ntuple(a -> spin_dual(m[a], v[a]), Val(3))
    Bd = local_field(energies, md, M_s)
    return ntuple(a -> spin_partials(Bd[a]), Val(3))
end

@inline function joint_field_vjp_self(energies, m, m′, r, v, M_s)
    md = ntuple(a -> spin_dual(m[a], v[a]), Val(3))
    mpd = ntuple(a -> spin_dual(m′[a], 0.0), Val(3))
    Bd = joint_field(energies, md, mpd, r, M_s)
    return ntuple(a -> spin_partials(Bd[a]), Val(3))
end

@inline function joint_field_vjp_other(energies, m_n, m_c, r_nc, v_n, M_s)
    mnd = ntuple(a -> spin_dual(m_n[a], v_n[a]), Val(3))
    mcd = ntuple(a -> spin_dual(m_c[a], 0.0), Val(3))
    g = gradient(x -> joint_energy(energies, mnd, x, r_nc, M_s), mcd)
    return ntuple(a -> spin_partials(g[a]) / -M_s, Val(3))
end

"Exact transpose action (∂B_energy/∂m_c)ᵀ λB over cell c and its linked neighbours."
@inline energy_field_vjp(law, ::Nothing, m, λB, c) = @inbounds local_field_vjp(law.energies, m[c], λB[c], law.saturation)
@inline function energy_field_vjp(law, links::CellLinks, m, λB, c)
    @inbounds begin
        here, vc, M_s = m[c], λB[c], law.saturation
        out = local_field_vjp(law.energies, here, vc, M_s)
        for j in 1:6
            n = Int(links.cell[c, j])
            n == 0 && continue
            r = link(links, j)
            out = out .+ links.share[c, j] .* joint_field_vjp_self(law.energies, here, m[n], r, vc, M_s)
            oj = opp_link(j)
            w_nc = links.share[n, oj]
            out = out .+ w_nc .* joint_field_vjp_other(law.energies, m[n], here, .-r, λB[n], M_s)
        end
        return out
    end
end

@inline stray_vjp(law, ::WholeStrayField, λB, c) = (-μ₀ * law.saturation) .* law.demagnetization .* λB
@inline stray_vjp(law, s::StaticStrayField, λB, c) = @inbounds (μ₀ * law.saturation) .* s.own[c] .* λB

# ---------------------------------------------------------------------------------------
# Device kernels for one coupled DynamicLLG step backwards.

"Reconstruct applied = field_after_react + μ₀ M_s R (middle - m_before) when recording a step."
@kernel function record_applied!(applied, @Const(field), @Const(m), @Const(middle), rows, M_s)
    c = @index(Global)
    ΔM = (given_up(rows, m, middle, c, 1), given_up(rows, m, middle, c, 2), given_up(rows, m, middle, c, 3))
    @inbounds applied[c] = field[c] .+ (μ₀ * M_s) .* ΔM
end

@kernel function copy_vec!(dst, @Const(src))
    c = @index(Global)
    @inbounds dst[c] = src[c]
end

"Recompute Pass 1 (B1, middle) from recorded m and applied."
@kernel function replay_middle!(middle, B1, @Const(m), @Const(applied), law, links, stray, dt)
    c = @index(Global)
    @inbounds begin
        b = applied[c] .+ stray_field(law, stray, m, c) .+ energy_field(law, links, m, c)
        B1[c] = b
        middle[c] = (m[c] .+ llg_step(m[c], b, law.damping, law.gyromagnetic_ratio * dt)) ./ 2
    end
end

"Recompute Pass 2 (field_mid = applied - μ₀ M_s R (middle - m))."
@kernel function replay_react!(field_mid, @Const(applied), @Const(m), @Const(middle), rows, M_s)
    c = @index(Global)
    ΔM = (given_up(rows, m, middle, c, 1), given_up(rows, m, middle, c, 2), given_up(rows, m, middle, c, 3))
    @inbounds field_mid[c] = applied[c] .- (μ₀ * M_s) .* ΔM
end

"Reverse Pass 3 (`turn_cells!`): updates λ_m with direct part, produces λB2, m⁺, and (dα, dγΔt) from Pass 3."
@kernel function turn_cells_back!(λ_m, λB2, m_next, dα_buf, dγ_buf, @Const(λ_lost), @Const(m), @Const(middle), @Const(field_mid),
                                  law, links, stray, optical, @Const(volume), @Const(number), dt, step, seed, noise)
    c = @index(Global)
    @inbounds begin
        m₀ = m[c]
        B2 = field_mid[c] .+ stray_field(law, stray, middle, c) .+ energy_field(law, links, middle, c)
        driven = optical_field(optical, c) .+ noise_of(noise, law, volume[c], number[c], dt, step, seed)
        m⁺ = llg_step(m₀, B2, law.damping, law.gyromagnetic_ratio * dt)
        m_next[c] = m⁺
        δ = m⁺ .- m₀
        M_s, α, γ = law.saturation, law.damping, law.gyromagnetic_ratio
        g = (2 * α * M_s / (γ * dt)) .* δ .- M_s .* driven
        λl = λ_lost[c]
        _, lm2, lB2, da2, dg2 = llg_step_vjp(λ_m[c] .+ λl .* g, m₀, B2, α, γ * dt)
        λ_m[c] = lm2 .- λl .* g
        λB2[c] = lB2
        dα_buf[c] = da2
        dγ_buf[c] = dg2
    end
end

"Propagate λB2 back through stray(middle) + energy_field(middle) into λ_mid."
@kernel function middle_field_back!(λ_mid, @Const(middle), @Const(λB2), law, links, stray)
    c = @index(Global)
    @inbounds λ_mid[c] = stray_vjp(law, stray, λB2[c], c) .+ energy_field_vjp(law, links, middle, λB2, c)
end

"Reverse Pass 2 (`react_to_turn!`): add -μ₀ M_s Rᵀ λB2 to λ_mid and +μ₀ M_s Rᵀ λB2 to λ_m."
@kernel function react_back!(λ_mid, λ_m, @Const(λB2), rows_T, M_s)
    j = @index(Global)
    @inbounds begin
        r = ntuple(3) do a
            row, acc = a + 3 * (j - 1), 0.0
            for k in rows_T.first[row]:rows_T.first[row + 1]-1
                c = Int(rows_T.col[k])
                acc += rows_T.weight[k] * λB2[c][a]
            end
            -μ₀ * M_s * acc
        end
        λ_mid[j] = λ_mid[j] .+ r
        λ_m[j] = λ_m[j] .- r
    end
end

"Reverse Pass 1 (`estimate_middle!`): adds ½ λ_mid + llg_step_vjp to λ_m, stores λB1, by_light, by_field."
@kernel function estimate_middle_back!(λ_m, λB1, by_light, by_field, dα_buf, dγ_buf, @Const(λ_mid), @Const(λB2), @Const(λ_lost), @Const(m), @Const(m_next), @Const(B1),
                                       law, dt)
    c = @index(Global)
    @inbounds begin
        m₀ = m[c]
        half_mid = 0.5 .* λ_mid[c]
        _, lm1, lB1, da1, dg1 = llg_step_vjp(half_mid, m₀, B1[c], law.damping, law.gyromagnetic_ratio * dt)
        λ_m[c] = λ_m[c] .+ half_mid .+ lm1
        λB1[c] = lB1
        dα_buf[c] += da1
        dγ_buf[c] += dg1
        lapp = λB2[c] .+ lB1
        by_light[c] = lapp
        lf = lapp .- (λ_lost[c] * law.saturation) .* (m_next[c] .- m₀)
        by_field[1, c], by_field[2, c], by_field[3, c] = lf[1], lf[2], lf[3]
    end
end

"Propagate λB1 back through stray(m) + energy_field(m) into λ_m."
@kernel function start_field_back!(λ_m, @Const(m), @Const(λB1), law, links, stray)
    c = @index(Global)
    @inbounds λ_m[c] = λ_m[c] .+ stray_vjp(law, stray, λB1[c], c) .+ energy_field_vjp(law, links, m, λB1, c)
end

# ---------------------------------------------------------------------------------------
# Maxwell-LLG coupling reverse kernels (exact via Pᵀ W_H = -V_int G and W_H⁻¹ Gᵀ = -P V_int⁻¹).

"Gather G * (μ_H + μ_last) at the cells: g_back[c] = G * μ̃_H, and add +M_s_int V_int g_back to λ_m."
@kernel function gather_follow_back!(λ_m, g_back, @Const(μ_H), μ_last, @Const(site), gather, @Const(V_int), M_s_int)
    c = @index(Global)
    @inbounds begin
        g = ntuple(3) do a
            r, acc = a + 3 * (c - 1), 0.0
            for k in gather.first[r]:gather.first[r + 1]-1
                s = Int(gather.col[k])
                acc += gather.weight[k] * total_mu(μ_H, μ_last, Int(site[s]), s)
            end
            acc
        end
        g_back[c] = g
        λ_m[c] = λ_m[c] .+ (M_s_int * V_int[c]) .* g
    end
end
@inline total_mu(μ_H, ::Nothing, idx, s) = @inbounds Float64(μ_H[idx])
@inline total_mu(μ_H, μ_last, idx, s) = @inbounds Float64(μ_H[idx]) + μ_last[s]

"Spread z_s = tesla * (P * (by_light / V_int))_s; update μ_H ← μ_H + μ_last - w z_s and μ_last ← -(1-w) z_s."
@kernel function spread_light_back!(μ_H, μ_last, z_buf, @Const(by_light), @Const(V_int), @Const(site), @Const(axis), spread, tesla, w)
    s = @index(Global)
    @inbounds begin
        a, acc = Int(axis[s]), 0.0
        for k in spread.first[s]:spread.first[s + 1]-1
            c = Int(spread.col[k])
            acc += spread.weight[k] * by_light[c][a] / V_int[c]
        end
        z = tesla * acc
        z_buf[s] = z
        idx = Int(site[s])
        μ_H[idx] = eltype(μ_H)(total_mu(μ_H, μ_last, idx, s) - w * z)
        set_mu_last!(μ_last, s, -(1 - w) * z)
    end
end
@inline set_mu_last!(::Nothing, s, val) = nothing
@inline set_mu_last!(μ_last, s, val) = (@inbounds μ_last[s] = val; nothing)

"Complete reverse of carried magnetization in follow_magnetization! and mean_field_of: λ_m += -M_s_int V_int g_back + M_s_int V_int G (n ⊙ z)."
@kernel function gather_carried_back!(λ_m, g_nz, @Const(g_back), @Const(z_buf), @Const(normal), gather, @Const(V_int), M_s_int)
    c = @index(Global)
    @inbounds begin
        gn = ntuple(3) do a
            r, acc = a + 3 * (c - 1), 0.0
            for k in gather.first[r]:gather.first[r + 1]-1
                s = Int(gather.col[k])
                acc += gather.weight[k] * normal[s] * z_buf[s]
            end
            acc
        end
        g_nz[c] = gn
        λ_m[c] = λ_m[c] .+ (M_s_int * V_int[c]) .* (gn .- g_back[c])
    end
end

"Add μ_last into μ_H at the end of a Yee reverse pass (for t = 0 initial-field transpose tests)."
@kernel function flush_mu_last!(μ_H, μ_last, @Const(site))
    s = @index(Global)
    @inbounds begin
        idx = Int(site[s])
        μ_H[idx] = eltype(μ_H)(Float64(μ_H[idx]) + μ_last[s])
        μ_last[s] = 0.0
    end
end

# Difference each energy before adding the contributions. A small anisotropy can otherwise
# disappear on subtraction of two nearly equal total energies or effective fields.
@inline function energy_difference(f::F, zero_value, plus, minus, links, m, c) where {F}
    changes = map(plus.energies, minus.energies) do a, b
        a === b && plus.saturation == minus.saturation && return zero_value
        neighbours = couples_cells(a) ? links : nothing
        f((; plus.saturation, energies = (a,)), neighbours, m, c) .-
            f((; minus.saturation, energies = (b,)), neighbours, m, c)
    end
    return foldl((x, y) -> x .+ y, changes; init = zero_value)
end

"Accumulate LLGChange parameter derivatives for one step."
@kernel function spin_param_step!(sum, @Const(m), @Const(middle), @Const(m_next), @Const(λB1), @Const(λB2), @Const(λ_lost), @Const(dα_buf), @Const(dγ_buf),
                                  g_back, g_nz, @Const(V_int), @Const(applied), @Const(field_mid),
                                  law, law⁺, law⁻, width, d_Ms, d_α, d_γ, d_T, d_N, d_Ms_int, d_static, energies_differ::Bool, has_light::Bool,
                                  links, stray, optical, @Const(volume), @Const(number), dt, step, seed, noise)
    c = @index(Global)
    @inbounds begin
        m₀, mid, m⁺ = m[c], middle[c], m_next[c]
        δ = m⁺ .- m₀
        δ2 = dot3(δ, δ)
        M_s, α, γ, T = law.saturation, law.damping, law.gyromagnetic_ratio, law.temperature
        lB1, lB2, λl = λB1[c], λB2[c], λ_lost[c]
        noise_v = noise_of(noise, law, volume[c], number[c], dt, step, seed)
        driven = optical_field(optical, c) .+ noise_v

        acc = dα_buf[c] * d_α + dγ_buf[c] * (d_γ * dt)
        # Loss term derivatives
        if !iszero(λl)
            d_loss = (d_α * M_s / (γ * dt) - α * M_s * d_γ / (γ * γ * dt) + α * d_Ms / (γ * dt)) * δ2 - d_Ms * dot3(δ, driven)
            acc += λl * d_loss
        end
        # Stray field derivatives
        acc += stray_param_dot(law, stray, d_static, m₀, mid, lB1, lB2, d_Ms, d_N, c)
        # Reaction term derivative (applied - field_mid == μ₀ M_s ΔM_react)
        if has_light && d_Ms != 0.0 && M_s != 0.0
            acc -= (d_Ms / M_s) * dot3(lB2, applied[c] .- field_mid[c])
        end
        # Energy field derivatives (centred difference of energy_field w.r.t. law⁺ and law⁻)
        if energies_differ
            dB1 = energy_difference(energy_field, (0.0, 0.0, 0.0), law⁺, law⁻, links, m, c) ./ width
            dB2 = energy_difference(energy_field, (0.0, 0.0, 0.0), law⁺, law⁻, links, middle, c) ./ width
            acc += dot3(lB1, dB1) + dot3(lB2, dB2)
        end
        # Thermal noise derivative (smooth for T > 0)
        if T > 0.0 && (d_α != 0.0 || d_T != 0.0 || d_γ != 0.0 || d_Ms != 0.0)
            dlogσ = 0.5 * (d_α / α + d_T / T - d_γ / γ - d_Ms / M_s)
            lnoise = (lB1 .+ lB2) .- (λl * M_s) .* δ
            acc += dot3(lnoise, noise_v) * dlogσ
        end
        # Coupling M_s_int derivatives (follow_magnetization! and carried in mean_field_of)
        if has_light && d_Ms_int != 0.0
            acc += d_Ms_int * V_int[c] * (dot3(δ, g_back[c]) + dot3(m₀, g_nz[c]))
        end
        sum[c] += acc
    end
end

@inline function stray_param_dot(law, s::StaticStrayField, d_static, m₀, mid, lB1, lB2, d_Ms, d_N, c)
    @inbounds begin
        ds, o = d_static[c], s.own[c]
        return dot3(lB1, ds .+ (μ₀ * d_Ms) .* o .* m₀) + dot3(lB2, ds .+ (μ₀ * d_Ms) .* o .* mid)
    end
end
@inline function stray_param_dot(law, ::WholeStrayField, d_static, m₀, mid, lB1, lB2, d_Ms, d_N, c)
    M_s, N = law.saturation, law.demagnetization
    d1 = (-μ₀ * d_Ms) .* N .* m₀ .- (μ₀ * M_s) .* d_N .* m₀
    d2 = (-μ₀ * d_Ms) .* N .* mid .- (μ₀ * M_s) .* d_N .* mid
    return dot3(lB1, d1) + dot3(lB2, d2)
end

"Copy spin unit vectors m into 3 × cells matrix for VoigtGyrotropy, scaled by ±1."
@kernel function spin_optical_columns!(out, @Const(m), scale)
    c = @index(Global)
    @inbounds begin
        v = m[c]
        out[1, c] = scale * v[1]
        out[2, c] = scale * v[2]
        out[3, c] = scale * v[3]
    end
end

"Add magnetization slopes from VoigtGyrotropy (3 × cells) into λ_m."
@kernel function add_spin_turn_slopes!(λ_m, @Const(by_m))
    c = @index(Global)
    @inbounds λ_m[c] = λ_m[c] .+ (Float64(by_m[1, c]), Float64(by_m[2, c]), Float64(by_m[3, c]))
end

"Add MagnetTrace slopes (mx, my, mz, lost) weighted by cell volume share into λ_m and λ_lost."
@kernel function add_spin_trace_slopes!(λ_m, λ_lost, @Const(share), s)
    c = @index(Global)
    @inbounds begin
        w = share[c]
        λ_m[c] = λ_m[c] .+ (w * s[1], w * s[2], w * s[3])
        λ_lost[c] += w * s[4]
    end
end

# ---------------------------------------------------------------------------------------
# LLGChange and LLGBack structs.

"A parameter that changes a DynamicLLG's SpinLaw or initial magnetization."
struct LLGChange{L<:SpinLaw,D,S,V}
    p::Int
    width::Float64
    laws::NTuple{2,L}
    d_Ms::Float64
    d_α::Float64
    d_γ::Float64
    d_T::Float64
    d_N::NTuple{3,Float64}
    d_Ms_int::Float64
    d_static::D
    d_start::S                       # host Vector{NTuple{3,Float64}}
    energies_differ::Bool
    sum::V
end

"Static stray field vector on the host for a given law and initial directions `start`."
function static_stray_host(law::SpinLaw, start, coupling::MagnetCoupling, units)
    M_s_int = internal(units, law.saturation, MagneticField())
    spread = host_rows(coupling.spread)
    axis = Int.(Array(coupling.axis))
    carried = [begin
        a = axis[s]
        M_s_int * sum(spread.weight[k] * start[spread.col[k]][a] for k in spread.first[s]:spread.first[s + 1]-1; init = 0.0)
    end for s in eachindex(axis)]
    seen, tesla = seen_magnetization(coupling, carried), unit_scale(units, FluxDensity())
    return [stray_field(law, m) .+ (μ₀ * law.saturation) .* (1 .- own) .* m .- tesla .* B for (m, own, B) in zip(start, coupling.own, seen)]
end

function LLGChange(p, width, terms::NTuple{2,DynamicLLG}, state::DynamicLLGState, ws)
    (; backend, units) = ws
    N = dimension(ws)
    law, law⁺, law⁻ = state.term.law, terms[1].law, terms[2].law
    start⁺ = first_directions(terms[1], state.grid, state.coupling.number, N)
    start⁻ = first_directions(terms[2], state.grid, state.coupling.number, N)
    static⁺ = static_stray_host(law⁺, start⁺, state.coupling, units)
    static⁻ = static_stray_host(law⁻, start⁻, state.coupling, units)
    d_static = to_device(backend, [(a .- b) ./ width for (a, b) in zip(static⁺, static⁻)])
    d_start = [(a .- b) ./ width for (a, b) in zip(start⁺, start⁻)]
    d_Ms = (law⁺.saturation - law⁻.saturation) / width
    d_α = (law⁺.damping - law⁻.damping) / width
    d_γ = (law⁺.gyromagnetic_ratio - law⁻.gyromagnetic_ratio) / width
    d_T = (law⁺.temperature - law⁻.temperature) / width
    d_N = (law⁺.demagnetization .- law⁻.demagnetization) ./ width
    d_Ms_int = internal(units, d_Ms, MagneticField())
    energies_differ = law⁺.energies != law⁻.energies || d_Ms != 0.0
    return LLGChange(p, width, (law⁺, law⁻), d_Ms, d_α, d_γ, d_T, d_N, d_Ms_int, d_static, d_start, energies_differ,
                     device_zeros(backend, Float64, length(state.spins.m)))
end

"""
    LLGBack

The way back through a [`DynamicLLGState`](@ref): adjoint magnetizations `λ_m` and loss adjoints
`λ_lost`, workspace buffers for the transposed midpoint stages, coupling buffers (`μ_last`, `z_buf`,
`reaction_T`), and parameter accumulators for `SpinLaw`, `initial`, and `InverseFaradayTorque`.
"""
struct LLGBack{S,V3,V1,B,M,R,O,C,K<:NamedTuple}
    state::S
    λ_m::V3
    λ_lost::V1
    middle::V3
    field_mid::V3
    B1::V3
    m_next::V3
    λ_mid::V3
    λB1::V3
    λB2::V3
    by_light::V3
    by_field::B                      # 3 × cells
    dα_buf::V1
    dγ_buf::V1
    g_back::V3
    g_nz::V3
    V_int::V1                        # coupling.volume (internal units)
    μ_last::M                        # Float64 vector of length n_sites on Yee, or nothing on DG
    z_buf::V1                        # Float64 vector of length n_sites
    reaction_T::R                    # transposed reaction SparseRows (or nothing)
    field_product::O                 # Σ B · ∂f/∂B for IFE strength, or nothing
    changes::C
    spins::Vector{Tuple{Int,Float64}}
    tesla::Float64
    kernels::K
end

"Transpose component-wise `reaction` SparseRows (3n rows `a + 3*(c-1)`, cell cols `j`) into 3n rows `a + 3*(j-1)` with cell cols `c`."
function transpose_reaction(rows::SparseRows, n::Int)
    lists = [Tuple{Int,Float64}[] for _ in 1:3n]
    for c in 1:n, a in 1:3
        r = a + 3 * (c - 1)
        for k in rows.first[r]:rows.first[r + 1]-1
            j = Int(rows.col[k])
            push!(lists[a + 3 * (j - 1)], (c, rows.weight[k]))
        end
    end
    return SparseRows(lists)
end

function LLGBack(ws, state::DynamicLLGState, sides)
    (; backend, units) = ws
    n = length(state.spins.m)
    ns = length(state.coupling.site)
    N = dimension(ws)
    v3() = to_device(backend, fill((0.0, 0.0, 0.0), n))
    v1(len = n) = device_zeros(backend, Float64, len)
    term(model, T) = only(t for t in all_terms(model) if t isa T)
    changes, spins = LLGChange[], Tuple{Int,Float64}[]
    for side in sides
        two = map(m -> term(m, DynamicLLG), side.models)
        s1 = first_directions(two[1], state.grid, state.coupling.number, N)
        s2 = first_directions(two[2], state.grid, state.coupling.number, N)
        if two[1].law != two[2].law || s1 != s2
            push!(changes, LLGChange(side.p, side.width, two, state, ws))
        end
        state.optical === nothing && continue
        β, β⁺, β⁻ = map(m -> term(m, InverseFaradayTorque).strength, (ws.model, side.models...))
        β⁺ == β⁻ && continue
        iszero(β) && throw(ArgumentError("design_gradient cannot take the strength of an InverseFaradayTorque as a parameter at zero"))
        push!(spins, (side.p, (β⁺ - β⁻) / (side.width * β)))
    end
    has_react = !isempty(state.stray.reaction.col)
    reaction_T = has_react ? on_device(transpose_reaction(host_rows(state.stray.reaction), n), backend, Float64) : nothing
    μ_last = state.last === nothing ? nothing : v1(ns)
    kernels = (; replay_mid! = replay_middle!(backend), replay_react! = replay_react!(backend),
               turn_back! = turn_cells_back!(backend), mid_field! = middle_field_back!(backend),
               react_back! = react_back!(backend), est_back! = estimate_middle_back!(backend),
               start_field! = start_field_back!(backend), gather_follow! = gather_follow_back!(backend),
               spread_light! = spread_light_back!(backend), gather_carried! = gather_carried_back!(backend),
               flush_last! = flush_mu_last!(backend), param_step! = spin_param_step!(backend),
               turn! = add_spin_turn_slopes!(backend), trace! = add_spin_trace_slopes!(backend),
               spin! = add_field_products!(backend), copy_v! = copy_vec!(backend))
    return LLGBack(state, v3(), v1(), v3(), v3(), v3(), v3(), v3(), v3(), v3(), v3(), device_zeros(backend, Float64, 3, n),
                   v1(), v1(), v3(), v3(), to_device(backend, copy(state.coupling.volume)), μ_last, v1(ns), reaction_T,
                   isempty(spins) ? nothing : v1(), Tuple(changes), spins, unit_scale(units, FluxDensity()), kernels)
end

"""
    spin_step_back!(way::LLGBack, light_H, m_before, applied, optical, step_idx, dt; stray = way.state.stray, has_light = true)

Take `(λ_m, λ_lost)` and (when `has_light`) `light_H` (`μ_H`) back through one coupled `DynamicLLG` step.
"""
function spin_step_back!(way::LLGBack, light_H, m_before, applied, optical, step_idx, dt;
                         stray = way.state.stray, has_light::Bool = true)
    (; state, kernels) = way
    (; spins, coupling, M_s) = state
    (; law, links, volume, number, seed, noise) = spins
    n, ns = length(way.λ_m), length(coupling.site)

    # 1. Reverse follow_magnetization!: add +M_s_int V_int G (μ_H + μ_last) to λ_m.
    if has_light
        kernels.gather_follow!(way.λ_m, way.g_back, light_H, way.μ_last, coupling.site, coupling.gather, way.V_int, M_s; ndrange = n)
    end

    # 2. Recompute forward Pass 1 (B1, middle) and Pass 2 (field_mid).
    kernels.replay_mid!(way.middle, way.B1, m_before, applied, law, links, stray, dt; ndrange = n)
    has_react = has_light && way.reaction_T !== nothing
    if has_react
        kernels.replay_react!(way.field_mid, applied, m_before, way.middle, stray.reaction, law.saturation; ndrange = n)
    else
        kernels.copy_v!(way.field_mid, applied; ndrange = n)
    end

    # 3. Reverse Pass 3 (`turn_cells!`) and propagate λB2 to middle.
    kernels.turn_back!(way.λ_m, way.λB2, way.m_next, way.dα_buf, way.dγ_buf, way.λ_lost, m_before, way.middle, way.field_mid,
                       law, links, stray, optical, volume, number, dt, step_idx, seed, noise; ndrange = n)
    kernels.mid_field!(way.λ_mid, way.middle, way.λB2, law, links, stray; ndrange = n)

    # 4. Reverse Pass 2 (`react_to_turn!`).
    if has_react
        kernels.react_back!(way.λ_mid, way.λ_m, way.λB2, way.reaction_T, law.saturation; ndrange = n)
    end

    # 5. Reverse Pass 1 (`estimate_middle!`) and propagate λB1 to m_before.
    kernels.est_back!(way.λ_m, way.λB1, way.by_light, way.by_field, way.dα_buf, way.dγ_buf, way.λ_mid, way.λB2, way.λ_lost,
                      m_before, way.m_next, way.B1, law, dt; ndrange = n)
    kernels.start_field!(way.λ_m, m_before, way.λB1, law, links, stray; ndrange = n)

    # 6. Reverse mean_field_of and carried back into μ_H, μ_last, and λ_m.
    if has_light
        w = way.μ_last === nothing ? 1.0 : 0.5
        kernels.spread_light!(light_H, way.μ_last, way.z_buf, way.by_light, way.V_int, coupling.site, coupling.axis,
                              coupling.spread, way.tesla, w; ndrange = ns)
        kernels.gather_carried!(way.λ_m, way.g_nz, way.g_back, way.z_buf, coupling.normal, coupling.gather, way.V_int, M_s; ndrange = n)
        way.field_product === nothing || optical === nothing || kernels.spin!(way.field_product, way.by_field, optical; ndrange = n)
    end

    # 7. Accumulate SpinLaw parameter derivatives for this step.
    for c in way.changes
        kernels.param_step!(c.sum, m_before, way.middle, way.m_next, way.λB1, way.λB2, way.λ_lost, way.dα_buf, way.dγ_buf,
                            way.g_back, way.g_nz, way.V_int, applied, way.field_mid,
                            law, c.laws[1], c.laws[2], c.width, c.d_Ms, c.d_α, c.d_γ, c.d_T, c.d_N, c.d_Ms_int, c.d_static,
                            c.energies_differ, has_light, links, stray, optical, volume, number, dt, step_idx, seed, noise; ndrange = n)
    end
    return nothing
end

add_turn!(way::LLGBack, ::Nothing, cells) = nothing
function add_turn!(way::LLGBack, by_m, cells)
    way.kernels.turn!(way.λ_m, by_m; ndrange = length(way.λ_m))
    return nothing
end

function add_traces!(way::LLGBack, traces, n, nsteps)
    for (trace, slopes) in traces
        n % trace.every == 0 || continue
        idx = n ÷ trace.every + 1
        s = ntuple(i -> slopes[i][idx], Val(length(SPIN_NAMES)))
        all(iszero, s) || way.kernels.trace!(way.λ_m, way.λ_lost, trace.share, s; ndrange = length(way.λ_m))
    end
    return nothing
end

"Explicit derivative of the snapshot energy (J) with the final magnetizations held fixed."
function spin_energy_change(ch, law, links, m, volume)
    M, N = law.saturation, law.demagnetization
    # d(μ₀ M² N / 2) for the stray-field energy of a unit magnetization along each axis.
    d_stray = (μ₀ * M) .* (ch.d_Ms .* N .+ (M / 2) .* ch.d_N)
    return sum(eachindex(m)) do c
        dF = energy_difference(cell_energy, 0.0, ch.laws..., links, m, c) / ch.width
        volume[c] * (dF + dot3(d_stray, m[c] .* m[c]))
    end
end

"Exact derivative ∂(magnetic_energy)/∂m[c] on the host."
function spin_energy_slopes(law::SpinLaw, links, m, volume)
    M_s = law.saturation
    return map(eachindex(m)) do c
        here = m[c]
        g = volume[c] .* (gradient(x -> local_energy(law.energies, x, M_s), here) .- M_s .* stray_field(law, here))
        if links !== nothing
            for j in 1:6
                n = Int(links.cell[c, j])
                n == 0 && continue
                r = link(links, j)
                g1 = gradient(x -> joint_energy(law.energies, x, m[n], r, M_s), here)
                g2 = gradient(x -> joint_energy(law.energies, m[n], x, .-r, M_s), here)
                w1 = volume[c] * links.share[c, j] / 2
                w2 = volume[n] * links.share[n, opp_link(j)] / 2
                g = g .+ w1 .* g1 .+ w2 .* g2
            end
        end
        g
    end
end

"Add to `way.λ_m` and `gradient` what comes from a `MagnetSnapshot` of a `DynamicLLG` (including dark evolution when `after > 0`)."
function add_snapshot!(way::LLGBack, gradient, state::SpinState, s::MagnetSnapshotState, slopes, backend)
    (; spins) = way.state
    (; law, links) = spins
    n = length(state.m)
    m_host = copy(state.m)
    n_dark = s.after > 0 ? ceil(Int, s.after / s.step - 1e-9) : 0
    dt_dark = n_dark > 0 ? s.after / n_dark : 0.0
    # Chunk dark history if it would take more than an eighth of free device memory.
    free = something(free_memory(backend), 0.5 * free_host_memory())
    budget = max(24 * n, floor(Int, 0.125 * free))
    dark_stretch = n_dark > 0 ? max(1, min(n_dark, budget ÷ (24 * n))) : 0
    anchors = Vector{Vector{NTuple{3,Float64}}}()
    dark = nothing
    if n_dark > 0
        check_turn(law, state.grid, links !== nothing, dt_dark)
        dark = SpinCells(law, m_host, state.grid, state.number, state.volume, state.seed, Float64, backend)
        push!(anchors, copy(m_host))
        for k in 1:n_dark
            advance!(dark, nothing, WholeStrayField(), nothing, dt_dark, state.steps + k)
            if k % dark_stretch == 0 && k < n_dark
                KernelAbstractions.synchronize(backend)
                push!(anchors, Array(dark.m))
            end
        end
        KernelAbstractions.synchronize(backend)
        m_end = Array(dark.m)
    else
        m_end = m_host
    end
    # Slopes at tstop + after from m and energy.
    links_host = host_links(links)
    s_E = slopes.energy
    e_slopes = iszero(s_E) ? fill((0.0, 0.0, 0.0), n) : spin_energy_slopes(law, links_host, m_end, state.volume)
    λ_end = [(slopes.m[1, c], slopes.m[2, c], slopes.m[3, c]) .+ s_E .* e_slopes[c] for c in 1:n]
    if !iszero(s_E)
        for ch in way.changes
            gradient[ch.p] += s_E * spin_energy_change(ch, law, links_host, m_end, state.volume)
        end
    end
    if dark !== nothing
        saved_λm, saved_λl = copy(way.λ_m), copy(way.λ_lost)
        copyto!(way.λ_m, λ_end)
        fill!(way.λ_lost, 0.0)
        zero_app = to_device(backend, fill((0.0, 0.0, 0.0), n))
        m_hist = [to_device(backend, fill((0.0, 0.0, 0.0), n)) for _ in 1:dark_stretch]
        for chunk in length(anchors):-1:1
            first_k = (chunk - 1) * dark_stretch + 1
            last_k = min(chunk * dark_stretch, n_dark)
            copyto!(dark.m, anchors[chunk])
            for k in first_k:last_k
                copyto!(m_hist[k - first_k + 1], dark.m)
                advance!(dark, nothing, WholeStrayField(), nothing, dt_dark, state.steps + k)
            end
            for k in last_k:-1:first_k
                dark_applied!(backend)(zero_app, law, spins.volume, spins.number, dt_dark, state.steps + k, spins.seed, spins.noise; ndrange = n)
                spin_step_back!(way, nothing, m_hist[k - first_k + 1], zero_app, nothing, state.steps + k, dt_dark; stray = WholeStrayField(), has_light = false)
            end
        end
        λ_back = Array(way.λ_m)
        copyto!(way.λ_m, map((a, b) -> a .+ b, Array(saved_λm), λ_back))
        copyto!(way.λ_lost, saved_λl)
        foreach(KernelAbstractions.unsafe_free!, m_hist)
        KernelAbstractions.unsafe_free!(zero_app)
        KernelAbstractions.unsafe_free!(saved_λm)
        KernelAbstractions.unsafe_free!(saved_λl)
    else
        copyto!(way.λ_m, map((a, b) -> a .+ b, Array(way.λ_m), λ_end))
    end
    return nothing
end

@kernel function dark_applied!(applied, law, @Const(volume), @Const(number), dt, step, seed, noise)
    c = @index(Global)
    @inbounds applied[c] = noise_of(noise, law, volume[c], number[c], dt, step, seed)
end

"Add to `gradient` the accumulated parameter derivatives and initial-magnetization slopes."
function add_magnet_changes!(gradient, way::LLGBack, ws)
    λ = Array(way.λ_m)
    for c in way.changes
        gradient[c.p] += sum(Array(c.sum)) + sum(dot3(l, ds) for (l, ds) in zip(λ, c.d_start))
    end
    for (p, change) in way.spins
        gradient[p] += change * sum(Array(way.field_product))
    end
    return nothing
end
