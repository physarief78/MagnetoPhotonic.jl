@doc raw"""
    DispersivePoles(; damping_scale = nothing)

The pole currents of every dispersive medium in the scene. In internal units
(``ε_0 = μ_0 = c_0 = 1``) each pole of a medium obeys

```math
∂_t P = J, \qquad ∂_t J = S E - ω_0^2 P - γ J ,
```

with ``S = ω_p^2, ω_0 = 0`` for a Drude pole and ``S = Δε\, ω_0^2`` for a Lorentz pole.
On an E site that a medium fills to the fraction ``f``, its currents enter Ampère's law
as ``ε_∞ ∂_t E = ∇ × H - \sum f J``.

Stored energy ``\sum f (J^2 + ω_0^2 P^2) / 2S``; dissipated power ``\sum f γ J^2 / S``,
which other terms can read as `:absorbed_power`, one value per (site, medium) entry.

`damping_scale = :name` multiplies the damping γ of every pole of an entry by a factor that
another term provides as `:name`, taken from the previous step.
"""
Base.@kwdef struct DispersivePoles <: AbstractTerm
    damping_scale::Union{Nothing,Symbol} = nothing
end

acts_on(::DispersivePoles) = (EStep(),)
reports_energy(::DispersivePoles) = true
provides(::DispersivePoles) = (:absorbed_power,)
needs(t::DispersivePoles) = t.damping_scale === nothing ? () : (Lagged(t.damping_scale),)

# ---------------------------------------------------------------------------------------
# Physics of one pole, discretized with the trapezoidal (Crank–Nicolson) rule:
#
#     J⁺ = a J⁻ + b (E⁺ + E⁻) − c P⁻,        P⁺ = P⁻ + Δt (J⁺ + J⁻) / 2,
#
# which, with Ampère's law also trapezoidal in E, keeps the Yee scheme's exact discrete
# energy balance. (⁻ is the value at t, ⁺ at t + Δt.)

"Coefficients of one pole for the time step `dt`; see [`pole_coefficients`](@ref)."
struct PoleCoefficients{T}
    a::T
    b::T
    c::T
    S::T
    ω₀²::T
    γ::T
    dt::T
end

"""
    pole_coefficients(S, ω₀², γ, dt)

Trapezoidal update of ∂ₜP = J, ∂ₜJ = S E − ω₀² P − γ J, solved for J⁺:
with d = 1 + Δt²ω₀²/4 + Δtγ/2, a = (1 − Δt²ω₀²/4 − Δtγ/2)/d, b = ΔtS/2d, c = Δtω₀²/d.
"""
function pole_coefficients(S, ω₀², γ, dt)
    d = 1 + dt^2 * ω₀² / 4 + dt * γ / 2
    a = (1 - dt^2 * ω₀² / 4 - dt * γ / 2) / d
    return PoleCoefficients(a, dt * S / (2d), dt * ω₀² / d, S, ω₀², γ, dt)
end

"The same pole with its damping multiplied by σ (no change for σ = `nothing`)."
@inline with_damping(c::PoleCoefficients, σ) = pole_coefficients(c.S, c.ω₀², c.γ * σ, c.dt)
@inline with_damping(c::PoleCoefficients, ::Nothing) = c

"""
    pole_share(c, J⁻, P⁻, E⁻) -> (numerator, denominator)

What one pole adds to the local solve of Ampère's law,
E⁺ (ε∞ + Σ f b Δt/2) = ε∞ E_curl − Σ f Δt/2 [(1 + a) J⁻ + b E⁻ − c P⁻],
where E_curl = E⁻ + Δt ε∞⁻¹ ∇×H is the field after the curl update alone.
"""
@inline pole_share(c, J⁻, P⁻, E⁻) = (c.dt / 2 * ((1 + c.a) * J⁻ + c.b * E⁻ - c.c * P⁻), c.dt / 2 * c.b)

"""
    pole_advance(c, J⁻, P⁻, E⁻, E⁺) -> (J⁺, P⁺, dissipated power)

Advance one pole once E⁺ is known. The dissipated power is γ J̄²/S with J̄ = (J⁺ + J⁻)/2.
"""
@inline function pole_advance(c, J⁻, P⁻, E⁻, E⁺)
    J⁺ = c.a * J⁻ + c.b * (E⁺ + E⁻) - c.c * P⁻
    P⁺ = P⁻ + c.dt / 2 * (J⁺ + J⁻)
    J̄ = (J⁺ + J⁻) / 2
    return J⁺, P⁺, c.γ * J̄^2 / c.S
end

# ---------------------------------------------------------------------------------------
# State on the Yee grid. A site is an E site (one component at one place) covered by at
# least one dispersive medium; an entry is one (site, medium) pair with its fill fraction.
# The entries of site s are entry_first[s]:entry_first[s+1]-1. Sites are sorted by their
# media, then by place, so the tables do not depend on the order in which shapes were added.

struct DispersivePolesState{A,Acc,I,M,Cf,D,K,KG}
    site_index::I       # linear index of each site into the E array
    site_eps::A         # ε∞ at each site
    site_volume::Vector{Float64}  # volume of each site (host), for the energy
    entry_first::I      # first entry of each site, plus one past the end
    entry_medium::I     # medium of each entry (column of coeff)
    entry_fill::A       # fill fraction f of each entry
    npoles::I           # number of poles of each medium
    coeff::Cf           # PoleCoefficients{T}, poles × media
    J::M                # pole currents, poles × entries
    P::M                # pole polarizations, poles × entries
    E_prev::A           # E at each site after the previous step
    p_abs::A            # dissipated power of each entry (provided as :absorbed_power)
    q::Acc              # dissipated energy of each entry so far (Taccum)
    damping::D          # nothing, or Val(name) of the damping-scale quantity
    update!::K
    gather!::KG
end

function instantiate_term(t::DispersivePoles, grid::YeeGrid, ctx)
    T, Tacc = field_type(ctx.precision), accum_type(ctx.precision)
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
    coeff = fill(pole_coefficients(1.0, 0.0, 0.0, grid.dt), K, length(r.media))
    for (id, m) in enumerate(r.media), (k, law) in enumerate(m.poles)
        (; S, ω₀², γ) = pole_parameters(law)
        coeff[k, id] = pole_coefficients(S * T₀^2, ω₀² * T₀^2, γ * T₀, grid.dt)
    end
    coeffT = [PoleCoefficients{T}(c.a, c.b, c.c, c.S, c.ω₀², c.γ, c.dt) for c in coeff]

    ne = length(entry_medium)
    eps_inf = [sum(f * r.media[id].eps_inf for (id, f) in fills[s]) for s in sites]
    volume = [(I = place[s]; site_volume(grid, :E, I[4], Tuple(I)[1:3])) for s in sites]
    damping = t.damping_scale === nothing ? nothing : Val(t.damping_scale)
    return DispersivePolesState(
        to_device(backend, Int32.(sites)), to_device(backend, T.(eps_inf)), volume,
        to_device(backend, entry_first), to_device(backend, entry_medium),
        to_device(backend, T.(entry_fill)), to_device(backend, npoles), to_device(backend, coeffT),
        device_zeros(backend, T, K, ne), device_zeros(backend, T, K, ne),
        device_zeros(backend, T, length(sites)), device_zeros(backend, T, ne),
        device_zeros(backend, Tacc, ne), damping, update_poles!(backend), gather_sites!(backend))
end

provided(s::DispersivePolesState) = (; absorbed_power = s.p_abs)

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
            power = zero(E⁺)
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
    J, P, coeff, fill = Array(s.J), Array(s.P), Array(s.coeff), Array(s.entry_fill)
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
                stored += fill[e] * (Float64(J[k, e])^2 + c.ω₀² * Float64(P[k, e])^2) / (2 * c.S) * V
            end
            dissipated += Float64(q[e]) * V
        end
    end
    return (; stored, dissipated)
end
