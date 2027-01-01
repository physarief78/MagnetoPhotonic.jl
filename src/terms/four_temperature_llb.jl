@doc raw"""
    FourTemperatureLLB(medium; easy_axis, magnet = Ferrimagnet(), cell = 10e-9, every = 8, step = 1e-16,
                       initial = :up, noise = false, seed = 1, smooth = false)

Heat and magnetization of a ferrimagnet under light. The light absorbed by the poles of `medium`
heats the electrons, and the Landau–Lifshitz–Bloch (LLB) equation describes how the
magnetizations ``m_i`` of the two sublattices (i = TM, RE) respond to the resulting temperatures.

The electrons, the lattice and the spins of each sublattice have their own temperatures. With the
absorbed power p per volume,

```math
∂_t \tfrac{γ_e T_e^2}{2} = p - G_{el}(T_e - T_l) - \sum_i G_{es,i}(T_e - T_{s,i}), \qquad
C_l ∂_t T_l = G_{el}(T_e - T_l) - C_l \frac{T_l - T_0}{τ_\mathrm{sub}}, \qquad
C_{s,i} ∂_t T_{s,i} = G_{es,i}(T_e - T_{s,i}) + K_i ∂_t m_{i,x}^2 .
```

The last term is the heat released by the anisotropy energy ``-K m_x^2``, where x is the easy axis.
Each sublattice obeys

```math
∂_t m = -γ\, m × H + Λ\, m + γ α_∥ \frac{(m·H) m}{m^2} - γ α_⊥ \frac{m × (m × H)}{m^2} + R\,(t - m)
```

in the field H, which comprises the exchange with the other sublattice, fading as the electrons pass ``0.92\,T_C``, the anisotropy, and an
[`InverseFaradayTorque`](@ref) in the same model. Λ drives |m| to its mean-field value at the temperature of the spins, no faster than the times of
the [`Ferrimagnet`](@ref) permit. The last term is a calibrated rule for the all-optical switching of GdFeCo. Once hot electrons have quenched the TM
sublattice while the RE sublattice retains its order, it drives the TM sublattice into the direction of the RE one and then the RE sublattice into the
opposite direction. It does not follow from a microscopic theory, and `Ferrimagnet(switching = false)` disables it.

The magnet is divided into boxes of the size `cell` (m, one number or three), the same for every grid and mesh, and [`VolumeEnergyMap`](@ref)
distributes the absorbed energy among them without loss. The boxes exchange neither heat nor magnetization. Every `every` steps of the light, the
equations advance in steps of at most `step` (s), in Float64. While a magnet cools after a pulse, [`evolve!`](@ref) can use steps of up to 4 fs.
[`VoigtGyrotropy`](@ref)`()` couples the changing magnetization back to the light.

- `easy_axis`: `:x`, `:y` or `:z`, the normal of the film for perpendicular anisotropy.
- `initial`: `:up` or `:down`, the equilibrium at the ambient temperature with the TM sublattice parallel or antiparallel to the easy axis;
  `:demagnetized`, m = 0 apart from small random values; a function of the position (m) that returns one of these; or a [`MagneticState`](@ref) from a
  previous run.
- `noise`: whether the heat bath of the spins also changes the direction and the length of each ``m_i`` at random, with the strength at which the damping
  terms lead to thermal equilibrium ([`thermal_kick`](@ref)). The random numbers are determined by the `seed`, the cell and the step, on every
  backend.
- `smooth`: whether the thresholds of the model, such as ``T_C``, take effect within a step, at the moment at which they are crossed. A magnetization near
  zero then requires short steps. The results change by some 10⁻⁴ and vary smoothly with the light and with the parameters of the magnet, which
  [`design_gradient`](@ref) requires. The part of a run spent on the magnet takes two to four times as long.

[`magnetic_state`](@ref) returns the state of the magnet, and the monitor [`MagnetTrace`](@ref) records
its history.
"""
struct FourTemperatureLLB{I} <: AbstractTerm
    medium::Medium
    magnet::Ferrimagnet
    easy_axis::Int
    cell::NTuple{3,Float64}
    every::Int
    step::Float64
    initial::I
    noise::Bool
    seed::UInt64
    smooth::Bool
end

function FourTemperatureLLB(medium::Medium; easy_axis, magnet::Ferrimagnet = Ferrimagnet(), cell = 10e-9, every::Integer = 8, step = 1e-16,
                            initial = :up, noise::Bool = false, seed::Integer = 1, smooth::Bool = false)
    check_ferrimagnet(magnet)
    every ≥ 1 || throw(ArgumentError("FourTemperatureLLB every must be positive; got $every"))
    width = cell isa Tuple ? map(w -> to_si(w, Length()), cell) : ntuple(_ -> to_si(cell, Length()), 3)
    length(width) == 3 || throw(ArgumentError("the cell of a FourTemperatureLLB has one size or three; got $cell"))
    initial isa Symbol && check_start(initial)
    return FourTemperatureLLB(medium, magnet, axis_index(easy_axis), width, Int(every), checked_step(step), initial, noise, UInt64(seed), smooth)
end

function checked_step(step)
    dt = to_si(step, Time())
    isfinite(dt) && dt > 0 || throw(ArgumentError("the step of the LLB equation must be positive; got $step"))
    return dt
end

check_start(s) = s in (:up, :down, :demagnetized) ? s :
    throw(ArgumentError("a magnet starts :up, :down or :demagnetized, or from a MagneticState; got $(repr(s))"))

acts_on(::FourTemperatureLLB) = (EndStep(),)
runs_in_stages(::FourTemperatureLLB) = false
needs(::FourTemperatureLLB) = (:pole_currents,)
provides(::FourTemperatureLLB) = (:magnetization,)
uses(::FourTemperatureLLB) = (:optomagnetic_field,)
supports_dg(::FourTemperatureLLB) = true

function validate_term(t::FourTemperatureLLB, model, grid)
    t.medium == model.scene.background || any(s -> s.medium == t.medium, model.scene.shapes) ||
        throw(ArgumentError("the scene has no shape of the magnet $(t.medium) of the FourTemperatureLLB"))
    is_dispersive(t.medium) || throw(ArgumentError("$(t.medium) has no poles, so it absorbs no light that could heat it"))
    any(x -> x isa DispersivePoles, all_terms(model)) || throw(ArgumentError("FourTemperatureLLB needs DispersivePoles() in terms"))
    return nothing
end

# ---------------------------------------------------------------------------------------
# Physics of one cell. Pairs hold the values of (TM, RE), and the first component of a vector
# is along the easy axis. The scheme and its constants are those of version 0.3.0.

"""
    MagnetCell{T}

The state of one magnetic cell in numbers of the type T: the temperatures (K) of the electrons, the lattice and the spins of each
sublattice; the magnetizations `m` of the sublattices; `sense`, the direction (±1) into which the switching
rule drives the TM sublattice, or 0 while it does not act; and the heat (J/m³) that the cell has
`absorbed` from the light and `lost` to the substrate.
"""
struct MagnetCell{T<:Real}
    Te::T
    Tl::T
    Ts::NTuple{2,T}
    m::NTuple{2,NTuple{3,T}}
    sense::Float64
    absorbed::T
    lost::T
end

"From 0 far below x₀ to 1 far above it, over a few times the `width`."
@inline smooth_step(x, x₀, width) = 1 / (1 + exp(-(x - x₀) / width))

"""
    Branches

What the model decides about a step from the state of the cell before it: the direction (±1) into which the switching rule drives the
TM sublattice, or 0 while it does not act; whether the spins are below T_C, on average (`ordered`) and those of each sublattice (`cool`); and
whether a switched TM sublattice has `kept` its order.
"""
struct Branches
    sense::Float64
    ordered::Bool
    cool::NTuple{2,Bool}
    kept::Bool
end

"How far the state of a cell is above the threshold of each decision. The switching rule sets in once all four numbers of `rule` are positive."
@inline function margins(g, m, Te, Ts)
    T_C, TM, RE = g.curie_temperature, sqrt(dot3(m[1], m[1])), abs(m[2][1])
    return (; rule = (Te - T_C, 0.25 - TM, RE - 0.30, 0.35RE - TM), ordered = T_C - (Ts[1] + Ts[2]) / 2, cool = 1 .- Ts ./ T_C)
end
@inline kept_margin(sense, m) = sense * m[1][1] - 0.020

@inline function branches(g, m, sense, Te, Ts)
    (; rule, ordered, cool) = margins(g, m, Te, Ts)
    g.switching && sense == 0 && all(map(>(0), rule)) && (sense = m[2][1] ≥ 0 ? 1.0 : -1.0)
    return Branches(sense, ordered > 0, map(>(0), cool), kept_margin(sense, m) > 0)
end
branches(g, c::MagnetCell) = branches(g, c.m, c.sense, c.Te, c.Ts)

"""
    switching_rule(m, sense, Te, Ts, T_C) -> (target, rate)

The calibrated rule: the easy-axis components `target` towards which it drives the sublattices, and its
rates (1/s). It sets in once the electrons are above T_C and the TM sublattice has lost its order while the
RE one keeps its own, whose direction becomes the `sense`.
"""
@inline function switching_rule(m, sense, Te, Ts, T_C)
    hot = (smooth_step(Te, 0.92T_C, 40.0), smooth_step(Ts[2], 0.95T_C, 75.0))
    cool = (1 - smooth_step(Ts[1], 0.90T_C, 55.0), 1 - smooth_step(Ts[2], 0.88T_C, 75.0))
    RE = abs(m[2][1])
    crossed = smooth_step(sense * m[1][1], 0.006, 0.010)                   # whether m_TM points into the new direction
    before, after = max(RE, 0.28hot[1] * (1 - 0.5hot[2]), 0.16hot[1]), 0.50 + 0.49cool[1]
    turned = crossed * hot[2]
    target = (sense * ((1 - crossed) * before + crossed * after), (1 - turned) * m[2][1] - turned * sense * (0.18 + 0.80cool[2]))
    rate = ((1 - crossed) * 10e12 * hot[1] + crossed * (1.15e12 * hot[1] + 0.24e12 * cool[1]), 0.45e12 * hot[2] + 0.25e12 * cool[2])
    return target, abs(sense) .* rate
end

"""
    llb_step(g, table, m, b::Branches, Te, Ts, B, bath, dt, smooth) -> (m, w)

One step of the LLB equation for both sublattices in the external field `B` (T), with the `bath` of [`heat_bath`](@ref) for
each. `table` is the [`equilibrium_table`](@ref) of the magnet `g`. `smooth = Val(true)` takes care of a magnetization that comes [near zero](@ref near_zero), and w tells
how much of the step that was, from 0 to 1.
"""
@inline function llb_step(g, table, m, b::Branches, Te, Ts, B, bath, dt, smooth)
    T_C = g.curie_temperature
    J = softened_exchange(g, Te, 0.35)
    m₀ = (equilibrium(table, 1, Ts[1]), equilibrium(table, 2, Ts[2]))
    m_eq = b.ordered ? mean_field(g, mean_field(g, m₀, J, Ts), J, Ts) : m₀    # two iterations with the exchange at Te
    target, rate = g.switching ? switching_rule(m, b.sense, Te, Ts, T_C) : (zero.(Ts), zero.(Ts))
    exchange = 12J * (1 - smooth_step(Te, 0.92T_C, 40.0))                   # hot electrons take the sublattices apart
    θ = Ts ./ T_C
    α = ntuple(i -> dampings(g, i, θ[i], b.cool[i]), Val(2))
    b₁, b₂ = exchange / (g.moment[1] * μ_B), exchange / (g.moment[2] * μ_B)     # the exchange fields (T) are b₁ m₂ and b₂ m₁
    F = weak_fields(g, m, B)
    H = (b₁ .* m[2] .+ F[1], b₂ .* m[1] .+ F[2])
    m₁, m₂ = ntuple(i -> stretch(g, i, m[i], H[i], α[i][1], m_eq[i], b, θ[i], target[i], rate[i], dt), Val(2))

    # The exchange fields, up to 3000 T, turn m by half a radian in 1 fs. As m × m = 0, both sublattices may as well turn in S = b₂ m₁ + b₁ m₂, a
    # vector that stays in their mutual precession. Only the damping and the weak fields F move it, so their torque gives S at the middle
    # of the step, and each sublattice makes one turn in S + F. The slow motion of the pair is then right for steps far longer than that precession.
    S = b₂ .* m₁ .+ b₁ .* m₂
    S̄ = S .- (γ_e * dt / 2) .* (b₂ .* slow_torque(m₁, S, F[1], α[1][2]) .+ b₁ .* slow_torque(m₂, S, F[2], α[2][2]))
    turned = (turn_about(m₁, S̄ .+ F[1], α[1][2], dt), turn_about(m₂, S̄ .+ F[2], α[2][2], dt))
    done, w = near_zero(smooth, turned, m, (m₁, m₂), H, (S̄ .+ F[1], S̄ .+ F[2]), α, dt)
    return ntuple(i -> at_most(LARGEST_ORDER[i], thermal_kick(done[i], α[i][1], α[i][2], bath[i], dt)), Val(2)), w
end

"""
    near_zero(turned, m, stretched, H, H̄, (α_∥, α_⊥), dt) -> (m⁺, w)

What becomes of the magnetization m of a sublattice in a step: `turned`, unless the step changes it by a large part of its length, or the damping alone would (w > 0). Near
zero the change of its length by the damping and the torque of the damping become each other, and only their sum stays the same,

    γ α_⊥ H + γ (α_∥ − α_⊥) (m · H) m/m² .

So the sum is taken at the start of the step, and only the precession, in the field H̄, comes after it. Its second part depends on the direction of m, however short m is. Where
it holds another force in balance, m would come to rest at zero, with a direction that changes from step to step. So it fades out over the length by which the damping can move
m in the step.
"""
@inline function near_zero(turned, m, stretched, H, H̄, (α_par, α_perp), dt)
    square, along, reach = dot3(m, m) + 1e-30, dot3(m, H), (γ_e * α_perp * dt)^2 * dot3(H, H)
    moved = stretched .+ (γ_e * dt) .* (α_perp .* H .+ ((α_par - α_perp) * along / (square + reach) - α_par * along / square) .* m)
    change = moved .- m
    w = large_part((dot3(change, change) + reach) / square)
    return (w > 0 ? (1 - w) .* turned .+ w .* turn_about(moved, H̄, zero(α_perp), dt) : turned), w
end
@inline near_zero(::Val{false}, turned, m, stretched, H, H̄, α, dt) = turned, zero(dt)
@inline function near_zero(::Val{true}, turned, m, stretched, H, H̄, α, dt)
    x₁, w₁ = near_zero(turned[1], m[1], stretched[1], H[1], H̄[1], α[1], dt)
    x₂, w₂ = near_zero(turned[2], m[2], stretched[2], H[2], H̄[2], α[2], dt)
    return (x₁, x₂), max(w₁, w₂)
end

"From 0 for a change of m by 5 % of its length to 1 for one by 10 %, given the `square` of this part."
@inline large_part(square) = (x = clamp((square - 0.05^2) / (0.1^2 - 0.05^2), 0, 1); x^2 * (3 - 2x))
@inline large_change(m, m⁺) = (change = m⁺ .- m; large_part(dot3(change, change) / (dot3(m, m) + 1e-30)))

"The fields (T) of the anisotropy on both sublattices, with the external field B."
@inline weak_fields(g, m, B) = ntuple(i -> along_axis(2 * g.anisotropy[i] / g.saturation[i] * m[i][1]) .+ B, Val(2))
"The vector with the component x along the easy axis."
@inline along_axis(x) = (x, zero(x), zero(x))

"The part of the torque on m in the field S + F that does not come from a precession about S: m × F + α_⊥ m × (m × (S + F))/m²."
@inline slow_torque(m, S, F, α_perp) = cross3(m, F) .+ (α_perp / (dot3(m, m) + 1e-30)) .* cross3(m, cross3(m, S .+ F))

"The damping of sublattice i along m and across it, (α_∥, α_⊥), at the temperature θ in units of T_C; `cool` below 1."
@inline dampings(g, i, θ, cool) = (α = g.damping[i] * one(θ); cool ? (α * 2 * max(θ, 0.01) / 3, α * (1 - max(θ, 0.01) / 3)) : (α, α))

"The magnetization m of sublattice i after what changes its length in a step dt, in the field H at the temperature θ in units of T_C."
@inline function stretch(g, i, m, H, α_par, m_eq, b::Branches, θ, target, rate, dt)
    χ = g.damping[i] / (g.curie_temperature * max(abs(1 - θ), 0.01))
    square = dot3(m, m)
    order = sqrt(square)
    growth = b.ordered ? (abs(m_eq) - order) / (2χ * max(abs(m_eq), 0.01)) : -order / 2χ
    Λ = clamp(γ_e * growth, -1 / g.demagnetization_time[i], 1 / g.recovery_time[i])
    ∂m = γ_e * α_par * dot3(m, H) / (square + 1e-30) .* m .+ rate .* (along_axis(target) .- m)

    # Close to full order nothing raises |m| further, while m still turns. A switched TM sublattice keeps its order.
    fading = clamp((FULL_ORDER[i] - order) / FADING_RANGE[i], 0.0, 1.0)
    held = (1 - fading) * max(dot3(m, ∂m), 0.0) / (square + 1e-30)
    Λ_slowed = Λ > 0 ? fading * Λ : i == 1 && b.kept ? zero(Λ) : Λ
    return exp(clamp(Λ_slowed * dt, -20.0, 20.0)) .* m .+ dt .* (∂m .- held .* m)
end

"""
    turn_about(m, H, α_⊥, dt) -> m⁺

The midpoint rule for ∂ₜm = −γ m × H − γ α_⊥ m × (m × H)/m² in a field H during a time dt: with q = γ|H| dt/2, m goes around H by the
angle 2 atan q, while its own angle ϑ to H falls as tan(ϑ/2) ∝ exp(−γ α_⊥ |H| dt/(|m| (1 + q²))). |m| stays, for any dt.
"""
@inline function turn_about(m, H, α_perp, dt)
    size_H = sqrt(dot3(H, H))
    h = H ./ (size_H + 1e-300)
    along = dot3(m, h)
    across = m .- along .* h
    p = sqrt(dot3(across, across) + 1e-300)                                # the root has no derivative at zero
    ℓ = sqrt(along^2 + p^2)
    q = γ_e * size_H * dt / 2
    c, s = along ≥ 0 ? (ℓ + along, p) : (p, ℓ - along)                      # cos ϑ/2 and sin ϑ/2, both times one number
    s *= exp(-2q * α_perp / ((ℓ + 1e-300) * (1 + q^2)))
    whole = c^2 + s^2 + 1e-300
    return (ℓ * (c^2 - s^2) / whole) .* h .+ (2ℓ * (c / whole) * (s / (p + 1e-300)) / (1 + q^2)) .* ((1 - q^2) .* across .+ 2q .* cross3(h, across))
end

"The vector m, shortened to the length `limit` if it is longer."
@inline at_most(limit, m) = (length_ = sqrt(dot3(m, m)); length_ > limit ? limit / length_ .* m : m)

"""
    heat_step(g, Te, Tl, Ts, p, released, dt) -> (Te, Tl, Ts, lost)

One step of the four temperatures with the absorbed power p (W/m³) and the heat `released` (J/m³) by the
anisotropy energy of each sublattice; `lost` is what the substrate takes (J/m³). What one bath gives, another gets.
"""
@inline function heat_step(g, Te, Tl, Ts, p, released, dt)
    to_lattice = g.electron_lattice * (Te - Tl)
    to_spins = ntuple(i -> g.spin_heat[i] / g.demagnetization_time[i] * (Te - Ts[i]), Val(2))
    u = g.electron_heat * Te^2 / 2 + dt * (p - to_lattice - to_spins[1] - to_spins[2])
    lost = dt * g.lattice_heat * (Tl - g.ambient_temperature) / g.cooling_time
    return (sqrt(2 * max(u, g.electron_heat / 2) / g.electron_heat),
            Tl + (dt * to_lattice - lost) / g.lattice_heat,
            ntuple(i -> max(1.0, Ts[i] + (dt * to_spins[i] + released[i]) / g.spin_heat[i]), Val(2)),
            lost)
end

"The cell after a time step dt (s) with the absorbed power p (W/m³), in the external field B (T) and the heat `bath`."
@inline next_cell(g, table, c::MagnetCell, p, B, bath, dt, ::Val{false} = Val(false)) = first(part_step(g, table, c, branches(g, c), p, B, bath, dt, Val(false)))
"The same for a step or a part of it with the decisions b, and the w of [`llb_step`](@ref)."
@inline function part_step(g, table, c::MagnetCell, b::Branches, p, B, bath, dt, smooth)
    m, w = llb_step(g, table, c.m, b, c.Te, c.Ts, B, bath, dt, smooth)
    released = ntuple(i -> g.anisotropy[i] * (m[i][1]^2 - c.m[i][1]^2), Val(2))
    Te, Tl, Ts, lost = heat_step(g, c.Te, c.Tl, c.Ts, p, released, dt)
    return MagnetCell(Te, Tl, Ts, m, b.sense, c.absorbed + p * dt, c.lost + lost), w
end

"The numbers of a cell one after the other, without its `sense`."
@inline cell_numbers(c::MagnetCell) = (c.Te, c.Tl, c.Ts..., c.m[1]..., c.m[2]..., c.absorbed, c.lost)
@inline MagnetCell(x::NTuple{12,T}, sense) where {T} =
    MagnetCell{T}(x[1], x[2], (x[3], x[4]), ((x[5], x[6], x[7]), (x[8], x[9], x[10])), sense, x[11], x[12])

# Smooth steps. A decision of the model holds for a whole step, so a run crosses a threshold up to one step late, and when the magnetization of a
# sublattice passes zero, its direction can turn within one step. Both change the results by some 10⁻⁴, by an amount that jumps about when the pulse
# changes a little, and would spoil derivatives. A smooth step has one part before a threshold and one behind it, each with its own decisions.

const MOST_CROSSINGS, SHORT_STEPS = 6, 32

@inline function next_cell(g, table, start::MagnetCell, p, B, bath, dt, ::Val{true})
    θ = start.Ts ./ g.curie_temperature
    b, left, c = branches(g, start), dt * one(start.Te), start
    α = (zero.(θ), zero.(θ))                                                # the mean over the step, for the heat bath
    for _ in 1:MOST_CROSSINGS
        whole = resolved_step(g, table, c, b, p, B, left)
        i, s = first_crossing(g, c, whole, b)
        i == 0 && return kicked(g, whole, add_damping(g, α, θ, b, left / dt), bath, dt)
        # The straight line between both ends gives s, and what is left of the margin there corrects it.
        y = margin(g, resolved_step(g, table, c, b, p, B, s * left), b, i)
        s = clamp(s - y / (margin(g, whole, b, i) - margin(g, c, b, i)), zero(s), one(s))
        there = resolved_step(g, table, c, b, p, B, s * left)
        α = add_damping(g, α, θ, b, s * left / dt)
        b, left, c = other_side(b, there, i), (1 - s) * left, there
    end
    return kicked(g, resolved_step(g, table, c, b, p, B, left), add_damping(g, α, θ, b, left / dt), bath, dt)
end
@inline add_damping(g, α, θ, b, part) = (α[1] .+ part .* dampings(g, 1, θ[1], b.cool[1]), α[2] .+ part .* dampings(g, 2, θ[2], b.cool[2]))

"The cell c after what the heat bath does to it in a step dt, where α are the dampings (α_∥, α_⊥) of both sublattices."
@inline kicked(g, c, α, ::Tuple{Nothing,Nothing}, dt) = c
@inline function kicked(g, c, α, bath, dt)
    m = ntuple(i -> at_most(LARGEST_ORDER[i], thermal_kick(c.m[i], α[i][1], α[i][2], bath[i], dt)), Val(2))
    Ts = ntuple(i -> max(one(c.Te), c.Ts[i] + g.anisotropy[i] * (m[i][1]^2 - c.m[i][1]^2) / g.spin_heat[i]), Val(2))
    return MagnetCell(c.Te, c.Tl, Ts, m, c.sense, c.absorbed, c.lost)
end

"""
The cell after a step dt with the decisions b, in short steps where a magnetization changes by a large part of its length or comes near zero. A kernel holds this function
and the step in it only once: with derivatives, the step written out at each of its places is more than the compilers can take.
"""
@noinline function resolved_step(g, table, c, b, p, B, dt)
    x, whole, w = c, c, zero(dt)
    for k in 0:SHORT_STEPS
        x, near = part_step(g, table, x, b, p, B, (nothing, nothing), k == 0 ? dt : dt / SHORT_STEPS, Val(true))
        k == 0 || continue
        whole, w, x = x, max(near, large_change(c.m[1], x.m[1]), large_change(c.m[2], x.m[2])), c
        w > 0 || return whole
    end
    return MagnetCell(cell_numbers(whole) .+ w .* (cell_numbers(x) .- cell_numbers(whole)), whole.sense)
end

"""
    margin(g, c, b, i) -> x

How far the cell c is above the threshold i of a step with the decisions b: that of the switching rule, then those of `ordered`, of both `cool`, and of `kept`.
"""
@inline function margin(g, c, b::Branches, i)
    (; rule, ordered, cool) = margins(g, c.m, c.Te, c.Ts)
    # The switching rule needs all of its four conditions.
    return i == 1 ? minimum(rule) : i == 2 ? ordered : i == 3 ? cool[1] : i == 4 ? cool[2] : kept_margin(b.sense, c.m)
end
@inline decision(g, b::Branches, i) = i == 1 ? !g.switching || b.sense != 0 : i == 2 ? b.ordered : i == 3 ? b.cool[1] : i == 4 ? b.cool[2] : b.kept

"The number of the first threshold that a cell crosses in a step from c to c⁺ with the decisions b, or 0, and after which fraction of the step."
@inline function first_crossing(g, c, c⁺, b)
    first, earliest = 0, one(c⁺.Te)
    for i in 1:5
        decided = decision(g, b, i)
        i == 1 && decided && continue                                      # the rule acts until the end of a run
        x, y = margin(g, c, b, i), margin(g, c⁺, b, i)
        (y > 0) == decided && continue
        s = clamp(x / (x - y), zero(x), one(x))
        s < earliest && ((first, earliest) = (i, s))
    end
    return first, earliest
end

"The decisions b with the other one at threshold i, for the cell c there."
@inline function other_side(b::Branches, c, i)
    sense = i == 1 ? (c.m[2][1] ≥ 0 ? 1.0 : -1.0) : b.sense
    kept = i == 1 ? kept_margin(sense, c.m) > 0 : b.kept
    return Branches(sense, b.ordered ⊻ (i == 2), (b.cool[1] ⊻ (i == 3), b.cool[2] ⊻ (i == 4)), kept ⊻ (i == 5))
end

"The energy (J/m³) that a cell has taken up, less what it has given away: constant in time."
heat_balance(g::Ferrimagnet, c::MagnetCell) =
    g.electron_heat * c.Te^2 / 2 + g.lattice_heat * c.Tl + sum(g.spin_heat .* c.Ts) - sum(g.anisotropy .* first.(c.m) .^ 2) + c.lost - c.absorbed

"""
    heat_bath(g, Ts, V, ξ) -> ((D, ξ), (D, ξ))

What the heat bath of each sublattice needs in a cell with the volume V (m³) of magnet: ``D = γ k_B T_{s,i}/(M_{s,i} V)`` (1/s) and three of
the six normal numbers ξ.
"""
@inline function heat_bath(g, Ts, V, ξ)
    return ntuple(Val(2)) do i
        moment = max(g.saturation[i] * V, g.moment[i] * μ_B)
        γ_e * k_B * max(Ts[i], 1.0) / moment, (ξ[3i - 2], ξ[3i - 1], ξ[3i])
    end
end

"""
    thermal_kick(m, α_∥, α_⊥, (D, ξ), dt) -> m⁺

Add the effect of the heat bath on m during a step dt. Its random part has the variance ``2 α_⊥ D\\,dt`` normal to m and ``2 α_∥ D\\,dt`` along it.
The mean ``2 (α_∥ - α_⊥) D\\,dt\\,m/m^2`` arises because these variances depend on m. Together with the damping terms, this leads to the
distribution ``\\exp(-V F/k_B T)`` of the energy density F (Evans et al., Phys. Rev. B 85, 014433 (2012)). Without a bath (`nothing`), m
remains unchanged.
"""
@inline thermal_kick(m, α_par, α_perp, ::Nothing, dt) = m
@inline function thermal_kick(m, α_par, α_perp, bath::Tuple, dt)
    D, ξ = bath
    square = dot3(m, m) + 1e-30
    along = dot3(m, ξ) / square .* m
    drift = clamp(2 * (α_par - α_perp) * D * dt / square, -0.5, 0.5)
    return m .+ sqrt(2 * D * dt) .* (sqrt(α_perp) .* (ξ .- along) .+ sqrt(α_par) .* along) .+ drift .* m
end

"""
    advance(g, table, cell, power, B, steps, dt, noise, smooth = Val(false)) -> cell

The cell after `steps` steps in the external field B (T), with `power(s)` (W/m³) in step s. `noise` is `nothing`, or a function of the
step that returns six normal numbers together with the volume (m³) of the magnet in the cell.
"""
@inline function advance(g, table, cell::MagnetCell, power::P, B, steps, dt, noise::R, smooth = Val(false)) where {P,R}
    for s in 1:steps
        cell = next_cell(g, table, cell, power(s), B, bath_of(g, cell, noise, s), dt, smooth)
    end
    return cell
end
@inline bath_of(g, cell, ::Nothing, s) = (nothing, nothing)
@inline function bath_of(g, cell, noise::R, s) where {R}
    ξ, V = noise(s)
    return heat_bath(g, cell.Ts, V, ξ)
end

"The magnetization that turns the light: the sublattices with their `optical_weight`, 1 at the ambient temperature."
function optical_weights(g::Ferrimagnet, table = equilibrium_table(g))
    whole = sum(g.optical_weight .* ambient_equilibrium(g, table))
    abs(whole) > 1e-3 || throw(ArgumentError("the sublattices of the Ferrimagnet cancel at the ambient temperature with optical_weight = $(g.optical_weight)"))
    return g.optical_weight ./ whole
end
@inline optical_magnetization(w, m) = w[1] .* m[1] .+ w[2] .* m[2]

magnetization_bound(t::FourTemperatureLLB) = largest_optical(t.magnet)
largest_optical(g::Ferrimagnet) = sum(abs.(optical_weights(g)) .* LARGEST_ORDER)

"""
    first_cell(g, table, start, number, seed) -> MagnetCell

A cell at the ambient temperature that starts `:up`, `:down` or `:demagnetized`.
"""
function first_cell(g::Ferrimagnet, table, start, number, seed)
    T = g.ambient_temperature
    m = if start === :demagnetized
        ξ = clamp.(1e-3 .* normals(seed, number, typemax(UInt64)), -1e-3, 1e-3)
        (ξ[1:3], ξ[4:6])
    else
        sign_ = start === :up ? 1.0 : -1.0
        map(x -> (sign_ * x, 0.0, 1e-4), ambient_equilibrium(g, table))     # a small tilt, from which m can turn
    end
    return MagnetCell(T, T, (T, T), m, 0.0, 0.0, 0.0)
end

# ---------------------------------------------------------------------------------------
# The term, the same on a grid and on a mesh.

mutable struct FourTemperatureLLBState{L<:FourTemperatureLLB,C,M,T,H,V,I,O,Z,S,K}
    const term::L
    const grid::MagneticCells
    const heat::H                    # the VolumeEnergyMap
    const cells::C                   # a MagnetCell for each cell
    const m::M                       # the magnetization that turns the light, 3 × cells, along the axes of the scene
    const table::T
    const absorbed::V                # energy per volume (J/m³) that each cell has taken: now, …
    const taken::V                   # … and up to the last advance
    const volume::V                  # of the magnet in each cell (m³)
    const number::I
    const optical::O                 # the field of an InverseFaradayTorque in the cells (T), or nothing
    const weights::NTuple{2,Float64}
    const noise::Z                   # Val(true) with the thermal field
    const smooth::S                  # Val(true) for smooth steps
    const advance!::K
    done::Int                        # steps of the light that the magnet has followed
    substeps::Int                    # its own steps so far
end

function instantiate_term(t::FourTemperatureLLB, grid, ctx)
    (; backend, model) = ctx
    N = length(model.scene.size)
    periodic = periodic_axes(model, Val(N))
    cells = MagneticCells(model.scene, t.medium, t.cell, ntuple(a -> a ≤ N && periodic[a], 3))
    heat = VolumeEnergyMap(cells, t.medium, grid, ctx)
    table = equilibrium_table(t.magnet)
    start = first_cells(t, cells, heat.number, table, N)
    device(x) = to_device(backend, x)
    n = length(heat.number)
    s = FourTemperatureLLBState(t, cells, heat, device(start), device_zeros(backend, field_type(ctx.precision), 3, n), device(table),
                                device_zeros(backend, Float64, n), device_zeros(backend, Float64, n), device(heat.volume),
                                device(Int32.(heat.number)), optical_field_for(heat.number, ctx), optical_weights(t.magnet, table),
                                Val(t.noise), Val(t.smooth), advance_cells!(backend), 0, 0)
    follow_light!(s, 0, 0.0)
    return s
end

# It changes no field, and the energy it takes over is what the poles report as dissipated.
changes_inside(::FourTemperatureLLBState, box) = false

provided(s::FourTemperatureLLBState) = (; magnetization = s.m)
magnet_columns(s::FourTemperatureLLBState) = CellColumns(s.grid, Dict(c => i for (i, c) in enumerate(s.heat.number)), s.term.medium, nothing)

"The cells at the start, in the order of their `number`s."
function first_cells(t::FourTemperatureLLB, grid::MagneticCells, number, table, N)
    t.initial isa MagneticState && return cells_from(t.initial, t, grid, number)
    start(c) = t.initial isa Symbol ? t.initial : check_start(t.initial(cell_centre(grid, c)[1:N]...))
    return [first_cell(t.magnet, table, start(c), c, t.seed) for c in number]
end

@kernel function advance_cells!(cells, m, taken, @Const(absorbed), optical, @Const(volume), @Const(number), @Const(table), g, weights, axis, whole, dt, steps,
                                done, seed, ::Val{noise}, smooth) where {noise}
    c = @index(Global)
    @inbounds begin
        cell = cells[c]
        p = steps > 0 ? (absorbed[c] - taken[c]) / (steps * dt) : 0.0
        B = whole .* along_easy_axis(optical_field(optical, c), axis)
        random = noise ? (s -> (normals(seed, number[c], done + s), volume[c])) : nothing
        cell = advance(g, table, cell, s -> p, B, steps, dt, random, smooth)
        cells[c] = cell
        taken[c] = absorbed[c]
        total = optical_magnetization(weights, cell.m)
        for a in 1:3
            m[mod1(axis + a - 1, 3), c] = total[a]
        end
    end
end

function apply_term!(s::FourTemperatureLLBState, ws, ::EndStep, info)
    n = info.n + 1
    sample_heat!(s.heat, ws, n, info.dt)
    n % s.term.every == 0 && follow_light!(s, n, si(ws.units, info.dt, Time()))
    return nothing
end

"Let the magnet follow the light up to step n of length dt (s)."
function follow_light!(s::FourTemperatureLLBState, n, dt)
    absorbed_energy!(s.absorbed, s.heat)
    s.substeps += follow_light!(s.cells, s.m, s.taken, s.absorbed, s, n, dt)
    s.done = n
    return nothing
end

"The same for the `cells` and `m` given, which have already `taken` some of the energy `absorbed`. Returns the number of their steps."
function follow_light!(cells, m, taken, absorbed, s::FourTemperatureLLBState, n, dt)
    t, window = s.term, (n - s.done) * dt
    steps = ceil(Int, window / t.step - 1e-9)
    whole = n > s.done ? t.every / (n - s.done) : 1.0       # the optical field is the sum over the steps of the light, divided by `every`
    s.advance!(cells, m, taken, absorbed, s.optical, s.volume, s.number, s.table, t.magnet, s.weights, t.easy_axis, whole,
               steps > 0 ? window / steps : 0.0, steps, s.substeps, t.seed, s.noise, s.smooth; ndrange = length(cells))
    return steps
end

just_updated(s::FourTemperatureLLBState, info) = s.done == info.n + 1
refresh_term!(s::FourTemperatureLLBState, ws) = sample_heat!(s.heat, ws, 0, 0.0)
