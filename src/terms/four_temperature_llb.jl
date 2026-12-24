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
0.92 T_C, and of the anisotropy. Λ takes |m| to its mean-field value at the temperature of the
spins, no faster than the times of the [`Ferrimagnet`](@ref) allow. The last term is a calibrated
rule for the all-optical switching of GdFeCo: where hot electrons have quenched the TM sublattice
and the RE one still has its order, it drives the TM sublattice into the direction of the RE one
and then the RE sublattice into the opposite one. It does not follow from a microscopic theory;
`Ferrimagnet(switching = false)` leaves it out.

The magnet is divided into boxes of the size `cell` (m, one number or three), the same for every grid
and mesh ([`VolumeEnergyMap`](@ref) shares the absorbed energy among them without loss). They exchange
no heat and no magnetization. Every `every` steps of the light the equations advance in steps of at most
`step` (s), in Float64. [`VoigtGyrotropy`](@ref)`()` turns the light with the changing magnetization.

- `easy_axis`: `:x`, `:y` or `:z`, the normal of the film for perpendicular anisotropy.
- `initial`: `:up` or `:down`, the equilibrium at the ambient temperature with the TM sublattice along the
  easy axis or against it; `:demagnetized`, m = 0 but for small random values; a function of the position
  (m) that returns one of these; or a [`MagneticState`](@ref) that another run has left.
- `noise`: whether the thermal field of the stochastic LLB equation acts. Its random numbers belong to the
  `seed`, the cell and the step, on every backend.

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
    llb_step(g, table, m, sense, Te, Ts, h, dt) -> (m, sense)

One step of the LLB equation for both sublattices in the thermal field `h` (T). `table` is the
[`equilibrium_table`](@ref) of the magnet `g`.
"""
@inline function llb_step(g::Ferrimagnet, table, m, sense, Te, Ts, h, dt)
    T_C = g.curie_temperature
    J = softened_exchange(g, Te, 0.35)
    ordered = (Ts[1] + Ts[2]) / 2 < T_C
    m₀ = (equilibrium(table, 1, Ts[1]), equilibrium(table, 2, Ts[2]))
    m_eq = ordered ? mean_field(g, mean_field(g, m₀, J, Ts), J, Ts) : m₀    # two iterations with the exchange at Te
    new_sense, target, rate = g.switching ? switching_rule(m, sense, Te, Ts, T_C) : (sense, (0.0, 0.0), (0.0, 0.0))
    exchange = 12J * (1 - smooth_step(Te, 0.92T_C, 40.0))                   # hot electrons take the sublattices apart
    H₁ = effective_field(g, 1, m, exchange, h)
    H₂ = effective_field(g, 2, m, exchange, h)
    return (sublattice_step(g, 1, m[1], H₁, m_eq[1], ordered, Ts[1] / T_C, target[1], rate[1], new_sense, dt),
            sublattice_step(g, 2, m[2], H₂, m_eq[2], ordered, Ts[2] / T_C, target[2], rate[2], new_sense, dt)), new_sense
end

"The field (T) on sublattice i: the exchange with the other one, the anisotropy and the thermal field."
@inline effective_field(g::Ferrimagnet, i, m, exchange, h) =
    exchange / (g.moment[i] * μ_B) .* m[3 - i] .+ (2 * g.anisotropy[i] / g.saturation[i] * m[i][1], 0.0, 0.0) .+ h[i]

"The magnetization m of sublattice i after a step dt in the field H, at the temperature θ in units of T_C."
@inline function sublattice_step(g::Ferrimagnet, i, m, H, m_eq, ordered, θ, target, rate, sense, dt)
    α = g.damping[i]
    α_par = θ < 1 ? α * 2 * max(θ, 0.01) / 3 : α
    α_perp = θ < 1 ? α * (1 - max(θ, 0.01) / 3) : α
    χ = α / (g.curie_temperature * max(abs(1 - θ), 0.01))
    square = dot3(m, m)
    order = sqrt(square)
    growth = ordered ? (abs(m_eq) - order) / (2χ * max(abs(m_eq), 0.01)) : -order / 2χ
    Λ = clamp(γ_e * growth, -1 / g.demagnetization_time[i], 1 / g.recovery_time[i])

    torque, s = cross3(m, H), γ_e / (square + 1e-30)
    ∂m = .-γ_e .* torque .+ s * α_par * dot3(m, H) .* m .- s * α_perp .* cross3(m, torque) .+ rate .* ((target, 0.0, 0.0) .- m)

    # Close to full order nothing raises |m| further. A switched TM sublattice keeps its order.
    fading = clamp((FULL_ORDER[i] - order) / FADING_RANGE[i], 0.0, 1.0)
    slowed = dot3(m, ∂m) > 0 ? fading : 1.0
    Λ_slowed = Λ > 0 ? fading * Λ : i == 1 && sense * m[1] > 0.020 ? 0.0 : Λ
    m⁺ = exp(clamp(Λ_slowed * dt, -20.0, 20.0)) .* m .+ dt * slowed .* ∂m
    order⁺ = sqrt(dot3(m⁺, m⁺))
    return order⁺ > LARGEST_ORDER[i] ? LARGEST_ORDER[i] / order⁺ .* m⁺ : m⁺
end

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

"The cell after a time step dt (s) with the absorbed power p (W/m³) and the thermal field h (T)."
@inline function next_cell(g::Ferrimagnet, table, c::MagnetCell, p, h, dt)
    m, sense = llb_step(g, table, c.m, c.sense, c.Te, c.Ts, h, dt)
    released = ntuple(i -> g.anisotropy[i] * (m[i][1]^2 - c.m[i][1]^2), Val(2))
    Te, Tl, Ts, lost = heat_step(g, c.Te, c.Tl, c.Ts, p, released, dt)
    return MagnetCell(Te, Tl, Ts, m, sense, c.absorbed + p * dt, c.lost + lost)
end

"The energy (J/m³) that a cell has taken up, less what it has given away: constant in time."
heat_balance(g::Ferrimagnet, c::MagnetCell) =
    g.electron_heat * c.Te^2 / 2 + g.lattice_heat * c.Tl + sum(g.spin_heat .* c.Ts) - sum(g.anisotropy .* first.(c.m) .^ 2) + c.lost - c.absorbed

"""
    thermal_field(g, Ts, V, dt, ξ) -> h

The random field (T) on each sublattice of a cell with the volume V (m³) of magnet during a step dt, from six
normal numbers ξ.
"""
@inline function thermal_field(g::Ferrimagnet, Ts, V, dt, ξ)
    return ntuple(Val(2)) do i
        moment = max(g.saturation[i] * V, g.moment[i] * μ_B)
        σ = sqrt(2 * g.damping[i] * k_B * max(Ts[i], 1.0) / (γ_e * moment * dt))
        ntuple(a -> clamp(σ * ξ[3(i - 1) + a], -250.0, 250.0), Val(3))
    end
end

"""
    advance(g, table, cell, power, steps, dt, noise) -> cell

The cell after `steps` steps, with `power(s)` (W/m³) in step s. `noise` is `nothing`, or a function of the step that
returns six normal numbers together with the volume (m³) of the magnet in the cell.
"""
@inline function advance(g::Ferrimagnet, table, cell::MagnetCell, power::P, steps, dt, noise::R) where {P,R}
    for s in 1:steps
        h = random_field(g, cell, dt, noise, s)
        cell = next_cell(g, table, cell, power(s), h, dt)
    end
    return cell
end
@inline random_field(g, cell, dt, ::Nothing, s) = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
@inline function random_field(g, cell, dt, noise::R, s) where {R}
    ξ, V = noise(s)
    return thermal_field(g, cell.Ts, V, dt, ξ)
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

mutable struct FourTemperatureLLBState{L<:FourTemperatureLLB,C,M,T,H,V,I,Z,K}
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
                                device(Int32.(heat.number)), optical_weights(t.magnet, table), Val(t.noise), advance_cells!(backend), 0, 0)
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

@kernel function advance_cells!(cells, m, taken, @Const(absorbed), @Const(volume), @Const(number), @Const(table), g, weights, axis, dt, steps, done, seed, ::Val{noise}) where {noise}
    c = @index(Global)
    @inbounds begin
        cell = cells[c]
        p = steps > 0 ? (absorbed[c] - taken[c]) / (steps * dt) : 0.0
        random = noise ? (s -> (normals(seed, number[c], done + s), volume[c])) : nothing
        cell = advance(g, table, cell, s -> p, steps, dt, random)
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
    s.advance!(cells, m, taken, absorbed, s.volume, s.number, s.table, t.magnet, s.weights, t.easy_axis, steps > 0 ? window / steps : 0.0,
               steps, s.substeps, t.seed, s.noise; ndrange = length(cells))
    return steps
end

just_updated(s::FourTemperatureLLBState, info) = s.done == info.n + 1
refresh_term!(s::FourTemperatureLLBState, ws) = sample_heat!(s.heat, ws, 0, 0.0)
