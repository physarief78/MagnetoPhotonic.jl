@doc raw"""
    DispersivePoles(; damping_scale = nothing)

The pole currents of every dispersive medium in the scene. In internal units
(``ε_0 = μ_0 = c_0 = 1``) each pole of a medium obeys

```math
∂_t P = J, \qquad ∂_t J = S E + S_1 ∂_t E - ω_0^2 P - γ J ,
```

with ``S = ω_p^2, ω_0 = 0`` for a Drude pole, ``S = Δε\, ω_0^2`` for a Lorentz pole, and
``S_1 ≠ 0`` only for a [`CriticalPoint`](@ref). On an E site that a medium fills to the
fraction ``f``, its currents enter Ampère's law as ``ε_∞ ∂_t E = ∇ × H - \sum f J``.

Drude and Lorentz poles store the energy ``\sum f (J^2 + ω_0^2 P^2) / 2S`` and dissipate the
power ``\sum f γ J^2 / S``, which other terms on the Yee grid can read as `:absorbed_power`,
with one value per (site, medium) entry. A critical point permits no such separation: at low
frequencies its own Im χ can be negative, although that of the whole medium is not. Its entire
work E·J is counted as dissipation, so the energy that it returns appears as a decrease.
Averaged over a pulse, this quantity equals the absorbed energy.

`damping_scale = :name` multiplies the damping γ of every pole of an entry by a factor that
another term provides as `:name`, taken from the previous step. This coupling and the output
of the absorbed power are available only on Yee grids. The coupling does not accept critical
points, because their S and ω₀² also depend on the damping.
"""
Base.@kwdef struct DispersivePoles <: AbstractTerm
    damping_scale::Union{Nothing,Symbol} = nothing
end

acts_on(::DispersivePoles) = (EStep(),)

"The media of a scene: the background and those of its shapes."
scene_media(scene) = unique!([scene.background; [s.medium for s in scene.shapes]])

function check_pole_terms(terms, media)
    gyrotropy(terms) === nothing && for m in media
        is_gyrotropic(m) && throw(ArgumentError(
            "$m has poles with omega_c. Include VoigtGyrotropy(magnetization = …) in terms, or leave omega_c out."))
    end
    any(t -> t isa DispersivePoles, terms) && return nothing
    for m in media
        is_dispersive(m) && throw(ArgumentError(
            "$m has poles. Include DispersivePoles() in terms or use an explicit pole-free Medium for ε∞ alone."))
    end
    return nothing
end

function validate_term(t::DispersivePoles, model, ::AbstractDGMesh)
    isnothing(t.damping_scale) || throw(ArgumentError("damping_scale requires a Yee grid"))
    return nothing
end

function validate_term(t::DispersivePoles, model, grid::YeeGrid)
    isnothing(t.damping_scale) && return nothing
    for m in scene_media(model.scene), law in m.poles
        law isa CriticalPoint && throw(ArgumentError(
            "damping_scale cannot scale the CriticalPoint pole of the $m, whose strength depends on its damping"))
    end
    return nothing
end
reports_energy(::DispersivePoles) = true
provides(::DispersivePoles) = (:absorbed_power, :pole_currents)
needs(t::DispersivePoles) = t.damping_scale === nothing ? () : (Lagged(t.damping_scale),)

# ---------------------------------------------------------------------------------------
# Physics of one pole, discretized with the trapezoidal (Crank–Nicolson) rule:
#
#     J⁺ = a J⁻ + b (E⁺ + E⁻) + b₁ (E⁺ − E⁻) − c P⁻,        P⁺ = P⁻ + Δt (J⁺ + J⁻) / 2,
#
# which, with Ampère's law also trapezoidal in E, keeps the Yee scheme's exact discrete
# energy balance. (⁻ is the value at t, ⁺ at t + Δt.) b₁ = 0 except for a critical point.

"Coefficients of one pole for the time step `dt`; see [`pole_coefficients`](@ref)."
struct PoleCoefficients{T}
    a::T
    b::T
    b₁::T
    c::T
    S::T
    S₁::T
    ω₀²::T
    γ::T
    dt::T
end

"""
    pole_coefficients(S, S₁, ω₀², γ, dt)

Trapezoidal update of ∂ₜP = J, ∂ₜJ = S E + S₁ ∂ₜE − ω₀² P − γ J, solved for J⁺:
with d = 1 + Δt²ω₀²/4 + Δtγ/2, a = (1 − Δt²ω₀²/4 − Δtγ/2)/d, b = ΔtS/2d, b₁ = S₁/d,
c = Δtω₀²/d.
"""
function pole_coefficients(S, S₁, ω₀², γ, dt)
    d = 1 + dt^2 * ω₀² / 4 + dt * γ / 2
    a = (1 - dt^2 * ω₀² / 4 - dt * γ / 2) / d
    return PoleCoefficients(a, dt * S / (2d), S₁ / d, dt * ω₀² / d, S, S₁, ω₀², γ, dt)
end

"The same pole with its damping multiplied by σ (no change for σ = `nothing`)."
@inline with_damping(c::PoleCoefficients, σ) = pole_coefficients(c.S, c.S₁, c.ω₀², c.γ * σ, c.dt)
@inline with_damping(c::PoleCoefficients, ::Nothing) = c

"""
    pole_share(c, J⁻, P⁻, E⁻) -> (numerator, denominator)

What one pole adds to the local solve of Ampère's law,
E⁺ (ε∞ + Σ f (b + b₁) Δt/2) = ε∞ E_curl − Σ f Δt/2 [(1 + a) J⁻ + (b − b₁) E⁻ − c P⁻],
where E_curl = E⁻ + Δt ε∞⁻¹ ∇×H is the field after the curl update alone.
"""
@inline pole_share(c, J⁻, P⁻, E⁻) =
    (c.dt / 2 * ((1 + c.a) * J⁻ + (c.b - c.b₁) * E⁻ - c.c * P⁻), c.dt / 2 * (c.b + c.b₁))

"""
    pole_advance(c, J⁻, P⁻, E⁻, E⁺) -> (J⁺, P⁺, dissipated power)

Advance one pole once E⁺ is known. With J̄ = (J⁺ + J⁻)/2, the dissipated power is γ J̄²/S,
or for a critical point the whole work (E⁺ + E⁻)/2 J̄ of the field on it.
"""
@inline function pole_advance(c, J⁻, P⁻, E⁻, E⁺)
    J⁺ = c.a * J⁻ + c.b * (E⁺ + E⁻) + c.b₁ * (E⁺ - E⁻) - c.c * P⁻
    P⁺ = P⁻ + c.dt / 2 * (J⁺ + J⁻)
    J̄ = (J⁺ + J⁻) / 2
    return J⁺, P⁺, ifelse(iszero(c.S₁), c.γ * mean_product(J̄, J̄) / c.S, mean_product((E⁺ + E⁻) / 2, J̄))
end

# ---------------------------------------------------------------------------------------
# State on the Yee grid. A site is an E site (one component at one place) covered by at
# least one dispersive medium; an entry is one (site, medium) pair with its fill fraction.
# The entries of site s are entry_first[s]:entry_first[s+1]-1. Sites are sorted by their
# media, then by place, so the tables do not depend on the order in which shapes were added.

struct DispersivePolesState{A,F,Acc,I,M,Cf,D,K,KG}
    site_index::I       # linear index of each site into the E array
    site_eps::A         # ε∞ at each site
    site_volume::Vector{Float64}  # volume of each site (host), for the energy
    entry_first::I      # first entry of each site, plus one past the end
    entry_medium::I     # medium of each entry (column of coeff)
    entry_fill::A       # fill fraction f of each entry
    npoles::I           # number of poles of each medium
    active_poles::Int   # sum over site entries, excluding unused rows in J and P
    coeff::Cf           # PoleCoefficients{T}, poles × media
    J::M                # pole currents, poles × entries
    P::M                # pole polarizations, poles × entries
    E_prev::F           # E at each site after the previous step
    p_abs::A            # dissipated power of each entry, see pole_advance (provided as :absorbed_power)
    q::Acc              # dissipated energy of each entry so far (Taccum)
    damping::D          # nothing, or Val(name) of the damping-scale quantity
    update!::K
    gather!::KG
end

function instantiate_term(t::DispersivePoles, grid::YeeGrid, ctx)
    T, F, Tacc = field_type(ctx.precision), field_number(ctx), accum_type(ctx.precision)
    r, backend = ctx.raster, ctx.backend
    T₀ = unit_scale(ctx.units, Time())
    dispersive = [is_dispersive(m) for m in r.media]

    # Sites: E sites that the curl updates and that hold a dispersive medium.
    n, periodic = ncells(grid), periodic_axes(grid)
    place = CartesianIndices(r.pure)
    active(s) = (I = place[s]; is_active_E(I[4], Tuple(I)[1:3], n, periodic))
    fills = Dict{Int,Vector{Tuple{UInt8,Float64}}}()
    for s in eachindex(r.pure)
        id = r.pure[s]
        id != 0 && dispersive[id] && active(s) && (fills[s] = [(id, 1.0)])
    end
    for s in r.mixed_site
        f = site_fills(r, s)
        any(dispersive[id] for (id, _) in f) && active(s) && (fills[s] = f)
    end
    site_media(s) = Tuple(id for (id, _) in fills[s] if dispersive[id])
    sites = sort!(collect(keys(fills)); by = s -> (site_media(s), s))

    entry_first, entry_medium, entry_fill = Int32[1], Int32[], Float64[]
    for s in sites
        for (id, f) in fills[s]
            dispersive[id] || continue
            push!(entry_medium, id)
            push!(entry_fill, f)
        end
        push!(entry_first, length(entry_medium) + 1)
    end

    # Pole coefficients in internal units, one column per medium.
    npoles = Int32[length(m.poles) for m in r.media]
    K = max(1, maximum(npoles; init = 0))
    coeff = fill(pole_coefficients(1.0, 0.0, 0.0, 0.0, grid.dt), K, length(r.media))
    for (id, m) in enumerate(r.media), (k, law) in enumerate(m.poles)
        (; S, S₁, ω₀², γ) = pole_parameters(law)
        coeff[k, id] = pole_coefficients(S * T₀^2, S₁ * T₀, ω₀² * T₀^2, γ * T₀, grid.dt)
    end
    coeffT = [PoleCoefficients{T}(c.a, c.b, c.b₁, c.c, c.S, c.S₁, c.ω₀², c.γ, c.dt) for c in coeff]

    ne = length(entry_medium)
    eps_inf = [sum(f * r.media[id].eps_inf for (id, f) in fills[s]) for s in sites]
    volume = [(I = place[s]; site_volume(grid, :E, I[4], Tuple(I)[1:3])) for s in sites]
    damping = t.damping_scale === nothing ? nothing : Val(t.damping_scale)
    wg1 = gpu_linear_group(backend)
    return DispersivePolesState(
        to_device(backend, Int32.(sites)), to_device(backend, T.(eps_inf)), volume,
        to_device(backend, entry_first), to_device(backend, entry_medium),
        to_device(backend, T.(entry_fill)), to_device(backend, npoles),
        sum(m -> Int(npoles[m]), entry_medium; init = 0), to_device(backend, coeffT),
        device_zeros(backend, F, K, ne), device_zeros(backend, F, K, ne),
        device_zeros(backend, F, length(sites)), device_zeros(backend, T, ne),
        device_zeros(backend, Tacc, ne), damping, make_kernel(update_poles!, backend, wg1),
        make_kernel(gather_sites!, backend, wg1))
end

provided(s::DispersivePolesState) = (; absorbed_power = s.p_abs, pole_currents = s.J)

@kernel function update_poles!(E, E_prev, J, P, p_abs, q, @Const(site_index), @Const(site_eps),
                               @Const(entry_first), @Const(entry_medium), @Const(entry_fill),
                               @Const(npoles), @Const(coeff), σ, dt)
    s = @index(Global)
    @inbounds begin
        i = site_index[s]
        E⁻ = E_prev[s]
        entries = entry_first[s]:(entry_first[s+1] - 1)

        # Ampère's law at this site, solved for E⁺ with every pole of every entry.
        num = site_eps[s] * E[i]
        den = site_eps[s]
        for e in entries
            m, f = entry_medium[e], entry_fill[e]
            for k in 1:npoles[m]
                c = with_damping(coeff[k, m], damping_factor(σ, e))
                n_k, d_k = pole_share(c, J[k, e], P[k, e], E⁻)
                num -= f * n_k
                den += f * d_k
            end
        end
        E⁺ = num / den

        # Advance every pole with the new field.
        for e in entries
            m, f = entry_medium[e], entry_fill[e]
            power = zero(den)
            for k in 1:npoles[m]
                c = with_damping(coeff[k, m], damping_factor(σ, e))
                J⁺, P⁺, p = pole_advance(c, J[k, e], P[k, e], E⁻, E⁺)
                J[k, e] = J⁺
                P[k, e] = P⁺
                power += f * p
            end
            p_abs[e] = power
            q[e] += dt * power
        end
        E[i] = E⁺
        E_prev[s] = E⁺
    end
end

@inline damping_factor(::Nothing, e) = nothing
@inline damping_factor(σ::AbstractArray, e) = @inbounds σ[e]

damping_array(::Nothing, ws) = nothing
damping_array(::Val{name}, ws) where {name} = getfield(ws.coupling, name)

function apply_term!(s::DispersivePolesState, ws, ::EStep, info)
    isempty(s.site_index) && return nothing
    s.update!(ws.E, s.E_prev, s.J, s.P, s.p_abs, s.q, s.site_index, s.site_eps, s.entry_first,
              s.entry_medium, s.entry_fill, s.npoles, s.coeff, damping_array(s.damping, ws), info.dt;
              ndrange = length(s.site_index))
    return nothing
end

@kernel function gather_sites!(E_prev, @Const(E), @Const(site_index))
    s = @index(Global)
    @inbounds E_prev[s] = E[site_index[s]]
end

# The fields were set by hand: E⁻ of the next step is the new E.
function refresh_term!(s::DispersivePolesState, ws)
    isempty(s.site_index) && return nothing
    s.gather!(s.E_prev, ws.E, s.site_index; ndrange = length(s.site_index))
    return nothing
end

function term_energetics(s::DispersivePolesState, ws, box)
    J, P, coeff, fill = host64(s.J), host64(s.P), Array(s.coeff), Array(s.entry_fill)
    medium, npoles, first = Array(s.entry_medium), Array(s.npoles), Array(s.entry_first)
    q, sites = Array(s.q), Array(s.site_index)
    index = CartesianIndices(size(ws.E))
    stored = dissipated = 0.0
    for site in eachindex(s.site_volume)
        I = index[sites[site]]
        V = box_weight(box, :E, I[4], Tuple(I)[1:3]) * s.site_volume[site]
        V > 0 || continue
        for e in first[site]:first[site + 1]-1
            for k in 1:npoles[medium[e]]
                c = coeff[k, medium[e]]
                iszero(c.S₁) || continue             # a critical point reports its whole work in q
                stored += fill[e] * (mean_product(J[k, e], J[k, e]) + c.ω₀² * mean_product(P[k, e], P[k, e])) / (2 * c.S) * V
            end
            dissipated += Float64(q[e]) * V
        end
    end
    return (; stored, dissipated)
end

# =======================================================================================
# Nodal DGTD. Every element holds one medium, so each node of a dispersive element carries
# the polarization P and the current J̃ = ∂ₜP − S₁E of each pole, for Eˣ and Eʸ, advanced
# by the same Runge–Kutta stages as the fields:
#
#     ∂ₜP = J̃ + S₁ E,    ∂ₜJ̃ = (S − γ S₁) E − ω₀² P − γ J̃,    ε∞ ∂ₜE = ∇ × H − Σ ∂ₜP.
#
# A magnetization adds ω_c m × J̃ to ∂ₜJ̃ (terms/voigt_gyrotropy.jl).

"Coefficients of one pole in internal units, for the rates of [`pole_rates`](@ref)."
struct PoleRates{T}
    S::T
    S₁::T
    ω₀²::T
    γ::T
end

"""
    pole_rates(c, P, J̃, E) -> (∂ₜP, ∂ₜJ̃)

The rates of one pole; ∂ₜP is also the current that enters Ampère's law.
"""
@inline function pole_rates(c::PoleRates, P, J̃, E)
    ∂P = J̃ + c.S₁ * E
    return ∂P, (c.S - c.γ * c.S₁) * E - c.ω₀² * P - c.γ * J̃
end

"The number of poles of each medium and their [`PoleRates`](@ref), poles × media, on the host."
function pole_table(media, T, units)
    T₀ = unit_scale(units, Time())
    npoles = Int32[length(md.poles) for md in media]
    coeff = fill(PoleRates{T}(0, 0, 0, 0), max(1, maximum(npoles; init = 0)), length(media))
    for (id, md) in enumerate(media), (k, law) in enumerate(md.poles)
        (; S, S₁, ω₀², γ) = pole_parameters(law)
        coeff[k, id] = PoleRates{T}(S * T₀^2, S₁ * T₀, ω₀² * T₀^2, γ * T₀)
    end
    return npoles, coeff
end

"How the poles in the dispersive `elements` of a mesh turn, for the kernels of the stages or for the series of [`ADER_LTS`](@ref)."
function element_gyration(layout, m::AbstractDGMesh{D}, elements, ctx) where {D}
    gyration = gyration_of(m.media, ctx, () -> turning_rule(m, elements))
    ctx.local_steps || return gyration_for(layout, gyration, D, D)
    return gyration_in_series(gyration, [is_gyrotropic(m.media[m.medium[k]]) for k in elements])
end

struct DispersivePolesDGState{L,A,I,Cf,G,V,K}
    layout::L
    elements::I         # the dispersive elements
    slot::I             # position of each element among them, or 0
    medium::I           # medium of each, a column of coeff
    npoles::I           # number of poles of each medium
    coeff::Cf           # PoleRates{T}, poles × media
    gyration::G         # ω_c m of the poles (gyration_of), or nothing
    inv_eps::A          # 1/ε∞ of each dispersive element
    P::V                # Np × 2 × poles × elements, for Eˣ and Eʸ
    J::V
    rP::V               # their Runge–Kutta registers
    rJ::V
    update!::K
end

function instantiate_term(::DispersivePoles, m::DGMesh, ctx)
    T, backend = field_type(ctx.precision), ctx.backend
    elements = [k for k in 1:nelements(m) if is_dispersive(m.media[m.medium[k]])]
    npoles, coeff = pole_table(m.media, T, ctx.units)
    dims = (m.npad, 2, size(coeff, 1), length(elements))
    r_dims = (m.npad, 2, size(coeff, 1), ctx.local_steps ? 0 : length(elements))
    zero_array(d = dims) = device_zeros(backend, T, d...)
    layout = dg_layout(backend)
    slot = zeros(Int32, nelements(m))
    slot[elements] = eachindex(elements)
    return DispersivePolesDGState(layout, to_device(backend, Int32.(elements)), to_device(backend, slot),
                                  to_device(backend, Int32.(m.medium[elements])),
                                  to_device(backend, npoles), to_device(backend, coeff),
                                  element_gyration(layout, m, elements, ctx),
                                  to_device(backend, T[1 / m.media[m.medium[k]].eps_inf for k in elements]),
                                  zero_array(), zero_array(), zero_array(r_dims), zero_array(r_dims), dg_poles!(backend))
end

# CPU: the element kernels of LinearMaxwell apply the poles of their element.
struct PolesLocal{I,Cf,G,V}
    slot::I
    medium::I
    npoles::I
    coeff::Cf
    gyration::G
    P::V
    J::V
    rP::V
    rJ::V
end
Adapt.@adapt_structure PolesLocal

provided(s::DispersivePolesDGState) = (; pole_currents = s.J)

dg_local(s::DispersivePolesDGState{ElementKernels}) =
    PolesLocal(s.slot, s.medium, s.npoles, s.coeff, s.gyration, s.P, s.J, s.rP, s.rJ)

# Add −ε∞⁻¹ ∂ₜP to the rates of E at the nodes of element k and advance the poles, the nodes
# in SIMD lanes. A pole with ω₀ = 0 (Drude) never needs P, which stays zero.
@inline function local_rates!(v::PolesLocal, fx, fy, fH, q, k, ie, a, b, dt, t, vnp)
    @inbounds d = Int(v.slot[k])
    d == 0 && return nothing
    @inbounds md = Int(v.medium[d])
    for p in 1:Int(@inbounds v.npoles[md])
        G = turning(v.gyration, p, md, d, i -> (@inbounds(v.J[i, 1, p, d]), @inbounds(v.J[i, 2, p, d]), zero(a)), vnp)
        pole_component!(fx, v, G, 1, p, md, d, q, k, ie, a, b, dt, vnp)
        pole_component!(fy, v, G, 2, p, md, d, q, k, ie, a, b, dt, vnp)
    end
    return nothing
end

@inline function pole_component!(f, v::PolesLocal, G, c, p, md, d, q, k, ie, a, b, dt, ::Val{NP}) where {NP}
    @inbounds begin
        P, J, rP, rJ = v.P, v.J, v.rP, v.rJ
        cf = v.coeff[p, md]
        if iszero(cf.ω₀²)
            @simd ivdep for i in 1:NP
                ∂P, ∂J = pole_rates(cf, zero(a), J[i, c, p, d], q[i, c, k])
                f[i] -= ie * ∂P
                r_J = a * rJ[i, c, p, d] + dt * turned(∂J, G, i, c)
                rJ[i, c, p, d] = r_J
                J[i, c, p, d] += b * r_J
            end
        else
            @simd ivdep for i in 1:NP
                ∂P, ∂J = pole_rates(cf, P[i, c, p, d], J[i, c, p, d], q[i, c, k])
                f[i] -= ie * ∂P
                r_P = a * rP[i, c, p, d] + dt * ∂P
                r_J = a * rJ[i, c, p, d] + dt * turned(∂J, G, i, c)
                rP[i, c, p, d], rJ[i, c, p, d] = r_P, r_J
                P[i, c, p, d] += b * r_P
                J[i, c, p, d] += b * r_J
            end
        end
    end
    return nothing
end

# GPU: one work-item per node. It loads all values of a pole before it stores any: the compiler
# cannot tell whether two arrays overlap, so a load that follows a store would wait for it.

@kernel function dg_poles!(res, P, J, rP, rJ, @Const(q), @Const(elements), @Const(medium), @Const(npoles),
                           @Const(coeff), gyration, @Const(inv_eps), a, b, dt)
    i, d = @index(Global, NTuple)
    @inbounds begin
        k, md = Int(elements[d]), Int(medium[d])
        E_1, E_2 = q[i, 1, k], q[i, 2, k]
        current_1 = current_2 = zero(E_1)
        for p in 1:Int(npoles[md])
            pole = coeff[p, md]
            Base.Cartesian.@nexprs 2 c -> (P_c = P[i, c, p, d]; J_c = J[i, c, p, d]; rP_c = rP[i, c, p, d]; rJ_c = rJ[i, c, p, d])
            G = turning_at_node(gyration, p, md, d, (J_1, J_2, zero(J_1)))
            Base.Cartesian.@nexprs 2 c -> begin
                ∂P, ∂J = pole_rates(pole, P_c, J_c, E_c)
                current_c += ∂P
                rP_c = a * rP_c + dt * ∂P
                rJ_c = a * rJ_c + dt * turned(∂J, G, i, c)
            end
            Base.Cartesian.@nexprs 2 c -> begin
                rP[i, c, p, d], rJ[i, c, p, d] = rP_c, rJ_c
                P[i, c, p, d], J[i, c, p, d] = P_c + b * rP_c, J_c + b * rJ_c
            end
        end
        Base.Cartesian.@nexprs 2 c -> res[i, c, k] -= dt * inv_eps[d] * current_c
    end
end

function apply_term!(s::DispersivePolesDGState{NodeKernels}, ws, ::RKStage, info)
    isempty(s.elements) && return nothing
    T = eltype(ws.q)
    s.update!(ws.res, s.P, s.J, s.rP, s.rJ, ws.q, s.elements, s.medium, s.npoles, s.coeff, turned_currents!(s.gyration, s.J, s.medium), s.inv_eps,
              T(info.a), T(info.b), T(info.dt); ndrange = (size(ws.q, 1), length(s.elements)))
    return nothing
end

# 3D Nodal DGTD: poles for all three electric field components (Eˣ, Eʸ, Eᶻ).

struct DispersivePolesDG3DState{L,S,A,I,Cf,G,V,O,K}
    layout::L
    vnp::S
    elements::I
    elements_host::Vector{Int32}
    slot::I
    medium::I
    npoles::I
    coeff::Cf
    gyration::G
    inv_eps::A
    P::V                # Np × elements × 3 × poles
    J::V
    rP::V
    rJ::V
    starts_stage::Base.RefValue{Bool}
    dev_ops::O          # KernelOps: pre-adapted device views
    update!::K
end

dg_active_elements(s::DispersivePolesDG3DState, K::Int) = s.elements_host
dg_started_mask(::DispersivePolesDG3DState) = 0x02
supports_starts_stage(::DispersivePolesDG3DState) = true
set_starts_stage!(s::DispersivePolesDG3DState, flag::Bool) = (s.starts_stage[] = flag; nothing)

function instantiate_term(::DispersivePoles, m::DGMesh3D, ctx)
    T, backend = field_type(ctx.precision), ctx.backend
    elements = Int32[k for k in 1:nelements(m) if is_dispersive(m.media[m.medium[k]])]
    npoles, coeff = pole_table(m.media, T, ctx.units)
    dims = (m.npad, length(elements), 3, size(coeff, 1))
    r_dims = (m.npad, ctx.local_steps ? 0 : length(elements), 3, size(coeff, 1))
    zero_array(d = dims) = device_zeros(backend, T, d...)
    layout = dg_layout(backend)
    slot = zeros(Int32, nelements(m))
    for (e, k) in enumerate(elements)
        slot[k] = Int32(e)
    end
    el_dev = to_device(backend, elements)
    slot_dev = to_device(backend, slot)
    med_dev = to_device(backend, Int32.(m.medium[elements]))
    npoles_dev = to_device(backend, npoles)
    coeff_dev = to_device(backend, coeff)
    gyr = element_gyration(layout, m, elements, ctx)
    ie_dev = to_device(backend, T[1 / m.media[m.medium[k]].eps_inf for k in elements])
    P_dev, J_dev, rP_dev, rJ_dev = zero_array(), zero_array(), zero_array(r_dims), zero_array(r_dims)
    dev_ops = KernelOps(layout isa NodeKernels ?
        device_view(backend, (; P = P_dev, J = J_dev, rP = rP_dev, rJ = rJ_dev,
                              elements = el_dev, medium = med_dev, npoles = npoles_dev,
                              coeff = coeff_dev, inv_eps = ie_dev)) :
        nothing)
    return DispersivePolesDG3DState(layout, Val(m.npad), el_dev, elements, slot_dev,
                                    med_dev, npoles_dev, coeff_dev, gyr, ie_dev,
                                    P_dev, J_dev, rP_dev, rJ_dev, Ref(false), dev_ops,
                                    dg3d_poles!(backend, 256))
end

provided(s::DispersivePolesDG3DState) = (; pole_currents = s.J)

struct PolesLocal3D{I,Cf,G,V}
    slot::I
    medium::I
    npoles::I
    coeff::Cf
    gyration::G
    P::V
    J::V
    rP::V
    rJ::V
end
Adapt.@adapt_structure PolesLocal3D

dg_local(s::DispersivePolesDG3DState{ElementKernels}) =
    PolesLocal3D(s.slot, s.medium, s.npoles, s.coeff, s.gyration, s.P, s.J, s.rP, s.rJ)

@inline function local_rates_3d!(v::PolesLocal3D, f1, f2, f3, f4, f5, f6, q, k, ie, a, b, dt, t, vnp)
    @inbounds d = Int(v.slot[k])
    d == 0 && return nothing
    @inbounds md = Int(v.medium[d])
    for p in 1:Int(@inbounds v.npoles[md])
        G = turning(v.gyration, p, md, d, i -> (@inbounds(v.J[i, d, 1, p]), @inbounds(v.J[i, d, 2, p]), @inbounds(v.J[i, d, 3, p])), vnp)
        pole_component_3d!(f1, v, G, 1, p, md, d, q, k, ie, a, b, dt, vnp)
        pole_component_3d!(f2, v, G, 2, p, md, d, q, k, ie, a, b, dt, vnp)
        pole_component_3d!(f3, v, G, 3, p, md, d, q, k, ie, a, b, dt, vnp)
    end
    return nothing
end

@inline function pole_component_3d!(f, v::PolesLocal3D, G, c, p, md, d, q, k, ie, a, b, dt, ::Val{NP}) where {NP}
    @inbounds begin
        P, J, rP, rJ = v.P, v.J, v.rP, v.rJ
        cf = v.coeff[p, md]
        if iszero(cf.ω₀²)
            @simd ivdep for i in 1:NP
                ∂P, ∂J = pole_rates(cf, zero(a), J[i, d, c, p], q[i, c, k])
                f[i] -= ie * ∂P
                r_J = muladd(a, rJ[i, d, c, p], dt * turned(∂J, G, i, c))
                rJ[i, d, c, p] = r_J
                J[i, d, c, p] = muladd(b, r_J, J[i, d, c, p])
            end
        else
            @simd ivdep for i in 1:NP
                ∂P, ∂J = pole_rates(cf, P[i, d, c, p], J[i, d, c, p], q[i, c, k])
                f[i] -= ie * ∂P
                r_P = muladd(a, rP[i, d, c, p], dt * ∂P)
                r_J = muladd(a, rJ[i, d, c, p], dt * turned(∂J, G, i, c))
                rP[i, d, c, p], rJ[i, d, c, p] = r_P, r_J
                P[i, d, c, p] = muladd(b, r_P, P[i, d, c, p])
                J[i, d, c, p] = muladd(b, r_J, J[i, d, c, p])
            end
        end
    end
    return nothing
end

@kernel unsafe_indices = true function dg3d_poles!(res, ops, @Const(q), gyration,
                                                   a, a_res, b, dt, Ntot, ::Val{NP}) where {NP}
    (; P, J, rP, rJ, elements, medium, npoles, coeff, inv_eps) = ops
    idx = @index(Global, Linear)
    @inbounds if idx ≤ Ntot
        d = (idx - 1) ÷ NP + 1
        i = idx - (d - 1) * NP
        k, md = Int(elements[d]), Int(medium[d])
        ie = inv_eps[d]
        np = Int(npoles[md])
        z = zero(a)
        E_1, E_2, E_3 = q[i, 1, k], q[i, 2, k], q[i, 3, k]
        c_1 = c_2 = c_3 = z
        for p in 1:np
            cf = coeff[p, md]
            Base.Cartesian.@nexprs 3 c -> (J_c = J[i, d, c, p]; rJ_c = a == z ? z : rJ[i, d, c, p])
            G = turning_at_node(gyration, p, md, d, (J_1, J_2, J_3))
            if iszero(cf.ω₀²)
                Base.Cartesian.@nexprs 3 c -> begin
                    ∂P, ∂J = pole_rates(cf, z, J_c, E_c)
                    c_c += ∂P
                    rJ_c = muladd(a, rJ_c, dt * turned(∂J, G, i, c))
                end
            else
                Base.Cartesian.@nexprs 3 c -> (P_c = P[i, d, c, p]; rP_c = a == z ? z : rP[i, d, c, p])
                Base.Cartesian.@nexprs 3 c -> begin
                    ∂P, ∂J = pole_rates(cf, P_c, J_c, E_c)
                    c_c += ∂P
                    rP_c = muladd(a, rP_c, dt * ∂P)
                    rJ_c = muladd(a, rJ_c, dt * turned(∂J, G, i, c))
                end
                Base.Cartesian.@nexprs 3 c -> (rP[i, d, c, p] = rP_c; P[i, d, c, p] = muladd(b, rP_c, P_c))
            end
            Base.Cartesian.@nexprs 3 c -> (rJ[i, d, c, p] = rJ_c; J[i, d, c, p] = muladd(b, rJ_c, J_c))
        end
        s = -dt * ie
        if a_res == z
            res[i, 1, k] = s * c_1; res[i, 2, k] = s * c_2; res[i, 3, k] = s * c_3
        else
            res[i, 1, k] = muladd(a_res, res[i, 1, k], s * c_1)
            res[i, 2, k] = muladd(a_res, res[i, 2, k], s * c_2)
            res[i, 3, k] = muladd(a_res, res[i, 3, k], s * c_3)
        end
    end
end

function apply_term!(s::DispersivePolesDG3DState{NodeKernels}, ws, ::RKStage, info)
    isempty(s.elements) && return nothing
    T = eltype(ws.q)
    a = T(info.a)
    a_res = s.starts_stage[] ? a : one(T)
    Ntot = size(ws.q, 1) * length(s.elements)
    gyr = turned_currents!(s.gyration, s.J, s.medium)
    GC.@preserve s ws gyr begin
        s.update!(ws.res, s.dev_ops.data, ws.q, gyr,
                  a, a_res, T(info.b), T(info.dt), Ntot, s.vnp; ndrange = 256 * cld(Ntot, 256))
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# With ADER_LTS (dgtd/element_series.jl): P and J̃ of every pole at a node, first all P and then all J̃.

struct PolesMemory{D,NPOLES,I,Cf,G,A,V}
    slot::I
    medium::I
    coeff::Cf
    gyration::G
    inv_eps::A
    P::V
    J::V
end
PolesMemory{D,NPOLES}(slot::I, medium::I, coeff::Cf, gyration::G, inv_eps::A, P::V, J::V) where {D,NPOLES,I,Cf,G,A,V} =
    PolesMemory{D,NPOLES,I,Cf,G,A,V}(slot, medium, coeff, gyration, inv_eps, P, J)
Adapt.adapt_structure(to, v::PolesMemory{D,NPOLES}) where {D,NPOLES} =
    PolesMemory{D,NPOLES}(map(x -> Adapt.adapt(to, x), (v.slot, v.medium, v.coeff, v.gyration, v.inv_eps, v.P, v.J))...)

# With a magnetization that varies in space the magnetic elements take a memory of their own.
function series_memories(s::Union{DispersivePolesDGState,DispersivePolesDG3DState})
    D, elements, gyration = s isa DispersivePolesDGState ? 2 : 3, Int.(Array(s.elements)), kernel_gyration(s.gyration)
    memory(g) = PolesMemory{D,size(s.coeff, 1)}(s.slot, s.medium, s.coeff, g, s.inv_eps, s.P, s.J)
    gyration isa TurningMatrices || return ((memory(gyration), elements),)
    magnetic = Array(gyration.slot) .> 0
    return ((memory(nothing), elements[.!magnetic]), (memory(gyration), elements[magnetic]))
end

@inline memory_slot(v::PolesMemory, k) = Int(@inbounds v.slot[k])
@inline nvariables(::PolesMemory{D,NPOLES}) where {D,NPOLES} = Val(2 * D * NPOLES)
"The place of component c of pole p at node i of element d in the arrays of the currents and the polarizations of the poles on a mesh in D dimensions."
@inline pole_place(i, d, c, p, ::Val{2}) = (i, c, p, d)
@inline pole_place(i, d, c, p, ::Val{3}) = (i, d, c, p)

"Component and pole of entry j of the components of all poles."
@inline component_and_pole(j, ::Val{D}) where {D} = (mod1(j, D), (j - 1) ÷ D + 1)

@inline function node_memory(v::PolesMemory{D,NPOLES}, i, d) where {D,NPOLES}
    at(A, j) = @inbounds A[pole_place(i, d, component_and_pole(j, Val(D))..., Val(D))...]
    return (ntuple(j -> at(v.P, j), Val(D * NPOLES))..., ntuple(j -> at(v.J, j), Val(D * NPOLES))...)
end
@inline function save_memory!(v::PolesMemory{D,NPOLES}, i, d, m) where {D,NPOLES}
    ntuple(Val(D * NPOLES)) do j
        place = pole_place(i, d, component_and_pole(j, Val(D))..., Val(D))
        @inbounds v.P[place...] = m[j]
        @inbounds v.J[place...] = m[j + D * NPOLES]
        nothing
    end
    return nothing
end

"The coefficients of the poles at a node, ω_c m of each (or `nothing`), and 1/ε∞."
@inline function node_constants(v::PolesMemory{D,NPOLES}, i, d) where {D,NPOLES}
    md = Int(@inbounds v.medium[d])
    return (ntuple(p -> @inbounds(v.coeff[p, md]), Val(NPOLES)), turning_rates(v.gyration, md, Val(NPOLES)), @inbounds(v.inv_eps[d]))
end
@inline turning_rates(::Union{Nothing,TurningMatrices}, md, ::Val) = nothing          # the matrices act on all nodes of an element together
@inline turning_rates(table::AbstractMatrix, md, ::Val{NPOLES}) where {NPOLES} = ntuple(p -> @inbounds(table[p, md]), Val(NPOLES))

@inline function node_rates(::PolesMemory{D,NPOLES}, (poles, turn, ie), u, m) where {D,NPOLES}
    n = D * NPOLES
    rates = ntuple(Val(n)) do j
        c, p = component_and_pole(j, Val(D))
        @inbounds pole_rates(poles[p], m[j], m[j + n], u[c])
    end
    turned = turned_currents(turn, m, Val(D), Val(NPOLES))
    current(c) = sum(ntuple(p -> @inbounds(rates[c + D * (p - 1)][1]), Val(NPOLES)))
    ∂E = ntuple(c -> -ie * current(c), Val(D))
    ∂P = ntuple(j -> @inbounds(rates[j][1]), Val(n))
    ∂J = ntuple(j -> turned === nothing ? @inbounds(rates[j][2]) : @inbounds(rates[j][2] + turned[j]), Val(n))
    return with_magnetic_zeros(∂E), (∂P..., ∂J...)
end
@inline with_magnetic_zeros((x, y)::NTuple{2,Any}) = (x, y, zero(x))
@inline with_magnetic_zeros((x, y, z)::NTuple{3,Any}) = (x, y, z, zero(x), zero(x), zero(x))

"ω_c m × J̃ of every pole, in the order of the variables."
@inline turned_currents(::Nothing, m, vd, vp) = nothing
@inline function turned_currents(turn::Tuple, m, ::Val{D}, ::Val{NPOLES}) where {D,NPOLES}
    n = D * NPOLES
    return ntuple(Val(n)) do j
        c, p = component_and_pole(j, Val(D))
        first = n + D * (p - 1)
        @inbounds cross3(turn[p], (m[first + 1], m[first + 2], D == 3 ? m[first + 3] : zero(m[1])))[c]
    end
end

# With a magnetization that varies in space the currents at all nodes of an element turn together (`GyrationMatrices`).
const TurnedPoles{D,NPOLES} = PolesMemory{D,NPOLES,<:Any,<:Any,<:TurningMatrices}
@inline nshared(::TurnedPoles{D,NPOLES}) where {D,NPOLES} = Val(D * NPOLES)
@inline shared_values(::TurnedPoles{D,NPOLES}, m) where {D,NPOLES} = ntuple(j -> @inbounds(m[j + D * NPOLES]), Val(D * NPOLES))
@inline with_shared(::TurnedPoles{D,NPOLES}, ∂m, turned) where {D,NPOLES} =
    ntuple(j -> j ≤ D * NPOLES ? @inbounds(∂m[j]) : @inbounds(∂m[j] + turned[j - D * NPOLES]), Val(2 * D * NPOLES))

@inline function shared_rates!(G, v::TurnedPoles{D,NPOLES}, Y, d, ::Val{NP}) where {D,NPOLES,NP}
    (; rate, K, slot) = v.gyration
    @inbounds begin
        md, s, J = Int(v.medium[d]), Int(slot[d]), D * NPOLES * NP                       # J̃ stands behind P
        for p in 1:NPOLES
            ω, o = rate[p, md], D * (p - 1) * NP
            iszero(ω) && continue
            for l in 1:NP
                Jx, Jy, Jz = Y[l + o + J], Y[l + o + NP + J], D == 3 ? Y[l + o + 2NP + J] : zero(ω)
                @simd ivdep for i in 1:NP
                    x, y, z = cross3((ω * K[i, l, 1, s], ω * K[i, l, 2, s], ω * K[i, l, 3, s]), (Jx, Jy, Jz))
                    G[i + o] += x
                    G[i + o + NP] += y
                    D == 3 && (G[i + o + 2NP] += z)
                end
            end
        end
    end
    return nothing
end

@inline function shared_rates_at(v::TurnedPoles{D,NPOLES}, V, i, e, d, ::Val{NP}) where {D,NPOLES,NP}
    (; rate, K, slot) = v.gyration
    md, s = Int(@inbounds v.medium[d]), Int(@inbounds slot[d])
    rates = ntuple(p -> @inbounds(rate[p, md]), Val(NPOLES))
    turned = ntuple(_ -> zero(eltype(K)), Val(D * NPOLES))
    for l in 1:NP
        turned = add_turned(turned, rates, (@inbounds(K[i, l, 1, s]), @inbounds(K[i, l, 2, s]), @inbounds(K[i, l, 3, s])), V, l, e, Val(D))
    end
    return turned
end
@inline function add_turned(turned::NTuple{M,Any}, rates, k, V, l, e, ::Val{D}) where {M,D}
    return ntuple(Val(M)) do j
        c, p = component_and_pole(j, Val(D))
        o = D * (p - 1)
        J = @inbounds (V[o + 1, l, e], V[o + 2, l, e], D == 3 ? V[o + 3, l, e] : zero(turned[1]))
        @inbounds muladd(rates[p], cross3(k, J)[c], turned[j])
    end
end
