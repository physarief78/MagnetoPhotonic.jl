@doc raw"""
    FourTemperatureLLB(medium; easy_axis, magnet = Ferrimagnet(), cell = 10e-9, every = 8, step = 1e-16,
                       initial = :up, noise = false, seed = 1)

Heat and magnetization of a ferrimagnet under light: the light that the poles of `medium` absorb
heats the electrons, and the Landau–Lifshitz–Bloch (LLB) equation moves the magnetizations m_i of
the two sublattices (i = TM, RE) at the temperatures that follow.

The electrons, the lattice and the spins of each sublattice have their own temperatures. With the
absorbed power p per volume,

```math
∂_t \tfrac{γ_e T_e^2}{2} = p - G_{el}(T_e - T_l) - \sum_i G_{es,i}(T_e - T_{s,i}), \qquad
C_l ∂_t T_l = G_{el}(T_e - T_l) - C_l \frac{T_l - T_0}{τ_\mathrm{sub}}, \qquad
C_{s,i} ∂_t T_{s,i} = G_{es,i}(T_e - T_{s,i}) + K_i ∂_t m_{i,x}^2 .
```

The last term is the heat that the anisotropy energy −K m_x² gives back; x is the easy axis. Each
sublattice obeys

```math
∂_t m = -γ\, m × H + Λ\, m + γ α_∥ \frac{(m·H) m}{m^2} - γ α_⊥ \frac{m × (m × H)}{m^2} + R\,(t - m)
```

in the field H of the exchange with the other sublattice, which fades as the electrons pass
0.92 T_C, of the anisotropy, and of an [`InverseFaradayTorque`](@ref) in the same model. Λ takes |m| to its mean-field value at the temperature of the
spins, no faster than the times of the [`Ferrimagnet`](@ref) allow. The last term is a calibrated
rule for the all-optical switching of GdFeCo: where hot electrons have quenched the TM sublattice
and the RE one still has its order, it drives the TM sublattice into the direction of the RE one
and then the RE sublattice into the opposite one. It does not follow from a microscopic theory;
`Ferrimagnet(switching = false)` leaves it out.

The magnet is divided into boxes of the size `cell` (m, one number or three), the same for every grid
and mesh ([`VolumeEnergyMap`](@ref) shares the absorbed energy among them without loss). They exchange
no heat and no magnetization. Every `every` steps of the light the equations advance in steps of at most
`step` (s), in Float64. While a magnet cools after a pulse, [`evolve!`](@ref) can take steps of up to 4 fs. [`VoigtGyrotropy`](@ref)`()` turns the light with the changing magnetization.

- `easy_axis`: `:x`, `:y` or `:z`, the normal of the film for perpendicular anisotropy.
- `initial`: `:up` or `:down`, the equilibrium at the ambient temperature with the TM sublattice along the
  easy axis or against it; `:demagnetized`, m = 0 but for small random values; a function of the position
  (m) that returns one of these; or a [`MagneticState`](@ref) that another run has left.
- `noise`: whether the heat bath of the spins also turns and stretches each m_i at random, with the strength at which
  the damping terms lead to thermal equilibrium ([`thermal_kick`](@ref)). The random numbers belong to the `seed`, the cell and
  the step, on every backend.

[`magnetic_state`](@ref) gives the state of the magnet, and the monitor [`MagnetTrace`](@ref) its history.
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
end

function FourTemperatureLLB(medium::Medium; easy_axis, magnet::Ferrimagnet = Ferrimagnet(), cell = 10e-9, every::Integer = 8, step = 1e-16,
                            initial = :up, noise::Bool = false, seed::Integer = 1)
    check_ferrimagnet(magnet)
    every ≥ 1 || throw(ArgumentError("FourTemperatureLLB every must be positive; got $every"))
    width = cell isa Tuple ? map(w -> to_si(w, Length()), cell) : ntuple(_ -> to_si(cell, Length()), 3)
    length(width) == 3 || throw(ArgumentError("the cell of a FourTemperatureLLB has one size or three; got $cell"))
    initial isa Symbol && check_start(initial)
    return FourTemperatureLLB(medium, magnet, axis_index(easy_axis), width, Int(every), checked_step(step), initial, noise, UInt64(seed))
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
    MagnetCell

The state of one magnetic cell: the temperatures (K) of the electrons, the lattice and the spins of each
sublattice; the magnetizations `m` of the sublattices; `sense`, the direction (±1) into which the switching
rule drives the TM sublattice, or 0 while it does not act; and the heat (J/m³) that the cell has
`absorbed` from the light and `lost` to the substrate.
"""
struct MagnetCell
    Te::Float64
    Tl::Float64
    Ts::NTuple{2,Float64}
    m::NTuple{2,NTuple{3,Float64}}
    sense::Float64
    absorbed::Float64
    lost::Float64
end

"From 0 far below x₀ to 1 far above it, over a few times the `width`."
@inline smooth_step(x, x₀, width) = 1 / (1 + exp(-(x - x₀) / width))

"""
    switching_rule(m, sense, Te, Ts, T_C) -> (sense, target, rate)

The calibrated rule: the easy-axis components `target` towards which it drives the sublattices, and its
rates (1/s). It sets in once the electrons are above T_C and the TM sublattice has lost its order while the
RE one keeps its own, whose direction becomes the `sense`.
"""
@inline function switching_rule(m, sense, Te, Ts, T_C)
    hot = (smooth_step(Te, 0.92T_C, 40.0), smooth_step(Ts[2], 0.95T_C, 75.0))
    cool = (1 - smooth_step(Ts[1], 0.90T_C, 55.0), 1 - smooth_step(Ts[2], 0.88T_C, 75.0))
    TM, RE = sqrt(dot3(m[1], m[1])), abs(m[2][1])
    if sense == 0 && hot[1] > 0.5 && Te > T_C && TM < 0.25 && RE > 0.30 && TM < 0.35RE
        sense = m[2][1] ≥ 0 ? 1.0 : -1.0
    end
    crossed = smooth_step(sense * m[1][1], 0.006, 0.010)                   # whether m_TM points into the new direction
    before, after = max(RE, 0.28hot[1] * (1 - 0.5hot[2]), 0.16hot[1]), 0.50 + 0.49cool[1]
    turned = crossed * hot[2]
    target = (sense * ((1 - crossed) * before + crossed * after), (1 - turned) * m[2][1] - turned * sense * (0.18 + 0.80cool[2]))
    rate = ((1 - crossed) * 10e12 * hot[1] + crossed * (1.15e12 * hot[1] + 0.24e12 * cool[1]), 0.45e12 * hot[2] + 0.25e12 * cool[2])
    return sense, target, abs(sense) .* rate
end

"""
    llb_step(g, table, m, sense, Te, Ts, B, bath, dt) -> (m, sense)

One step of the LLB equation for both sublattices in the external field `B` (T), with the `bath` of [`heat_bath`](@ref) for
each. `table` is the [`equilibrium_table`](@ref) of the magnet `g`.
"""
@inline function llb_step(g::Ferrimagnet, table, m, sense, Te, Ts, B, bath, dt)
    T_C = g.curie_temperature
    J = softened_exchange(g, Te, 0.35)
    ordered = (Ts[1] + Ts[2]) / 2 < T_C
    m₀ = (equilibrium(table, 1, Ts[1]), equilibrium(table, 2, Ts[2]))
    m_eq = ordered ? mean_field(g, mean_field(g, m₀, J, Ts), J, Ts) : m₀    # two iterations with the exchange at Te
    new_sense, target, rate = g.switching ? switching_rule(m, sense, Te, Ts, T_C) : (sense, (0.0, 0.0), (0.0, 0.0))
    exchange = 12J * (1 - smooth_step(Te, 0.92T_C, 40.0))                   # hot electrons take the sublattices apart
    θ = Ts ./ T_C
    α = ntuple(i -> dampings(g, i, θ[i]), Val(2))
    b₁, b₂ = exchange / (g.moment[1] * μ_B), exchange / (g.moment[2] * μ_B)     # the exchange fields (T) are b₁ m₂ and b₂ m₁
    F = weak_fields(g, m, B)
    H = (b₁ .* m[2] .+ F[1], b₂ .* m[1] .+ F[2])
    m₁, m₂ = ntuple(i -> stretch(g, i, m[i], H[i], α[i][1], m_eq[i], ordered, θ[i], target[i], rate[i], new_sense, dt), Val(2))

    # The exchange fields, up to 3000 T, turn m by half a radian in 1 fs. As m × m = 0, both sublattices may as well turn in S = b₂ m₁ + b₁ m₂, a
    # vector that stays in their mutual precession. Only the damping and the weak fields F move it, so their torque gives S at the middle
    # of the step, and each sublattice makes one turn in S + F. The slow motion of the pair is then right for steps far longer than that precession.
    S = b₂ .* m₁ .+ b₁ .* m₂
    S̄ = S .- (γ_e * dt / 2) .* (b₂ .* slow_torque(m₁, S, F[1], α[1][2]) .+ b₁ .* slow_torque(m₂, S, F[2], α[2][2]))
    turned = (turn_about(m₁, S̄ .+ F[1], α[1][2], dt), turn_about(m₂, S̄ .+ F[2], α[2][2], dt))
    return ntuple(i -> at_most(LARGEST_ORDER[i], thermal_kick(turned[i], α[i][1], α[i][2], bath[i], dt)), Val(2)), new_sense
end

"The fields (T) of the anisotropy on both sublattices, with the external field B."
@inline weak_fields(g::Ferrimagnet, m, B) = ntuple(i -> (2 * g.anisotropy[i] / g.saturation[i] * m[i][1], 0.0, 0.0) .+ B, Val(2))

"The part of the torque on m in the field S + F that does not come from a precession about S: m × F + α_⊥ m × (m × (S + F))/m²."
@inline slow_torque(m, S, F, α_perp) = cross3(m, F) .+ (α_perp / (dot3(m, m) + 1e-30)) .* cross3(m, cross3(m, S .+ F))

"The damping of sublattice i along m and across it, (α_∥, α_⊥), at the temperature θ in units of T_C."
@inline dampings(g::Ferrimagnet, i, θ) = (α = g.damping[i]; θ < 1 ? (α * 2 * max(θ, 0.01) / 3, α * (1 - max(θ, 0.01) / 3)) : (α, α))

"The magnetization m of sublattice i after what changes its length in a step dt, in the field H at the temperature θ in units of T_C."
@inline function stretch(g::Ferrimagnet, i, m, H, α_par, m_eq, ordered, θ, target, rate, sense, dt)
    χ = g.damping[i] / (g.curie_temperature * max(abs(1 - θ), 0.01))
    square = dot3(m, m)
    order = sqrt(square)
    growth = ordered ? (abs(m_eq) - order) / (2χ * max(abs(m_eq), 0.01)) : -order / 2χ
    Λ = clamp(γ_e * growth, -1 / g.demagnetization_time[i], 1 / g.recovery_time[i])
    ∂m = γ_e * α_par * dot3(m, H) / (square + 1e-30) .* m .+ rate .* ((target, 0.0, 0.0) .- m)

    # Close to full order nothing raises |m| further, while m still turns. A switched TM sublattice keeps its order.
    fading = clamp((FULL_ORDER[i] - order) / FADING_RANGE[i], 0.0, 1.0)
    held = (1 - fading) * max(dot3(m, ∂m), 0.0) / (square + 1e-30)
    Λ_slowed = Λ > 0 ? fading * Λ : i == 1 && sense * m[1] > 0.020 ? 0.0 : Λ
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
    p = sqrt(dot3(across, across))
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
@inline function heat_step(g::Ferrimagnet, Te, Tl, Ts, p, released, dt)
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
@inline function next_cell(g::Ferrimagnet, table, c::MagnetCell, p, B, bath, dt)
    m, sense = llb_step(g, table, c.m, c.sense, c.Te, c.Ts, B, bath, dt)
    released = ntuple(i -> g.anisotropy[i] * (m[i][1]^2 - c.m[i][1]^2), Val(2))
    Te, Tl, Ts, lost = heat_step(g, c.Te, c.Tl, c.Ts, p, released, dt)
    return MagnetCell(Te, Tl, Ts, m, sense, c.absorbed + p * dt, c.lost + lost)
end

"The energy (J/m³) that a cell has taken up, less what it has given away: constant in time."
heat_balance(g::Ferrimagnet, c::MagnetCell) =
    g.electron_heat * c.Te^2 / 2 + g.lattice_heat * c.Tl + sum(g.spin_heat .* c.Ts) - sum(g.anisotropy .* first.(c.m) .^ 2) + c.lost - c.absorbed

"""
    heat_bath(g, Ts, V, ξ) -> ((D, ξ), (D, ξ))

What the heat bath of each sublattice needs in a cell with the volume V (m³) of magnet: ``D = γ k_B T_{s,i}/(M_{s,i} V)`` (1/s) and three of
the six normal numbers ξ.
"""
@inline function heat_bath(g::Ferrimagnet, Ts, V, ξ)
    return ntuple(Val(2)) do i
        moment = max(g.saturation[i] * V, g.moment[i] * μ_B)
        γ_e * k_B * max(Ts[i], 1.0) / moment, (ξ[3i - 2], ξ[3i - 1], ξ[3i])
    end
end

"""
    thermal_kick(m, α_∥, α_⊥, (D, ξ), dt) -> m⁺

Add what the heat bath does to m in a step dt. Its random part has the variance 2 α_⊥ D dt normal to m and 2 α_∥ D dt along it. The mean
2 (α_∥ − α_⊥) D dt m/m² is there because these depend on m. Together with the damping terms this leads to the distribution
exp(−V F/k_B T) of the energy density F (Evans et al., Phys. Rev. B 85, 014433 (2012)). Without a bath (`nothing`), m stays.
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
    advance(g, table, cell, power, B, steps, dt, noise) -> cell

The cell after `steps` steps in the external field B (T), with `power(s)` (W/m³) in step s. `noise` is `nothing`, or a function of the
step that returns six normal numbers together with the volume (m³) of the magnet in the cell.
"""
@inline function advance(g::Ferrimagnet, table, cell::MagnetCell, power::P, B, steps, dt, noise::R) where {P,R}
    for s in 1:steps
        cell = next_cell(g, table, cell, power(s), B, bath_of(g, cell, noise, s), dt)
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

magnetization_bound(t::FourTemperatureLLB) = sum(abs.(optical_weights(t.magnet)) .* LARGEST_ORDER)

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

mutable struct FourTemperatureLLBState{L<:FourTemperatureLLB,C,M,T,H,V,I,O,Z,K}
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
                                Val(t.noise), advance_cells!(backend), 0, 0)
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
                                done, seed, ::Val{noise}) where {noise}
    c = @index(Global)
    @inbounds begin
        cell = cells[c]
        p = steps > 0 ? (absorbed[c] - taken[c]) / (steps * dt) : 0.0
        B = whole .* along_easy_axis(optical_field(optical, c), axis)
        random = noise ? (s -> (normals(seed, number[c], done + s), volume[c])) : nothing
        cell = advance(g, table, cell, s -> p, B, steps, dt, random)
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
               steps > 0 ? window / steps : 0.0, steps, s.substeps, t.seed, s.noise; ndrange = length(cells))
    return steps
end

just_updated(s::FourTemperatureLLBState, info) = s.done == info.n + 1
refresh_term!(s::FourTemperatureLLBState, ws) = sample_heat!(s.heat, ws, 0, 0.0)
