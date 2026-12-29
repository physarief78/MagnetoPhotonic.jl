# The way back of the light on a Yee grid, through a magnet that changed during the run.
#
# A step of the run takes y = (E, H, J, P), the fields with the currents and polarizations of the poles, through linear substeps: the curl of E, the curl
# of H, the trapezoidal rule of the poles, and the turn of J about m. If λ holds the derivatives of an objective by y after a substep A(m), those before it are Aᵀλ.
# With the weights
#
#     W = ε∞V for E,     −V for H,     −fV/S for J,     +fω₀²V/S for P,          λ = W μ ,
#
# the transposed substeps are the program's own: W⁻¹ A(m)ᵀ W = A(−m), where the curls of E and H change places. So μ is light that takes the steps in the reverse
# order through the magnet with −m, and with −k in a Bloch-periodic cell. The magnet drives it, by what it has taken from the light of the run:
#
#     from the heat q = Σ Δt f γ/S J̄² of an entry of the poles, with the slope κ = ∂f/∂q:        μ_J −= κ Δt γ J̄/V,     J̄ = (J⁻ + J⁺)/2 ,
#     from the field of the inverse Faraday effect, B = Σ_n E⁻ × E⁺, with β = ∂f/∂B:             μ_E += (β × E⁻)/ε∞V after a step, (E⁺ × β)/ε∞V before it.
#
# The turn dJ = Δt ω_c dm × J, taken in its middle, gives the derivatives by m. They are off by (ω_c Δt|m|)²/24 of their size, some 10⁻⁷.
#
# A critical point has no such weights, but beside the magnet it only answers to E, and does so in both directions of time alike. In J = K + S₁E its K follows the
# trapezoidal rule and E jumps by what the curl brings. In the reverse order the poles do not see these jumps, so J gets S₁ times each of them.

"The magnet of the light that goes back: its magnetization comes from the record of the run."
struct PlayedMagnet{C<:CellColumns} <: AbstractTerm
    columns::C
    cells::Int
    bound::Float64
end
acts_on(::PlayedMagnet) = ()
runs_in_stages(::PlayedMagnet) = false
provides(::PlayedMagnet) = (:magnetization,)
magnetization_bound(t::PlayedMagnet) = t.bound

struct PlayedMagnetState{C,M}
    columns::C
    m::M                             # 3 × cells
end
instantiate_term(t::PlayedMagnet, grid, ctx) = PlayedMagnetState(t.columns, device_zeros(ctx.backend, field_type(ctx.precision), 3, t.cells))
runs_at(::PlayedMagnetState, phase) = false
provided(s::PlayedMagnetState) = (; magnetization = s.m)
magnet_columns(s::PlayedMagnetState) = s.columns
just_updated(::PlayedMagnetState, info) = false

"Number of magnetic cells in a magnet state."
magnet_count(s::FourTemperatureLLBState) = length(s.cells)
magnet_count(s::DynamicLLGState) = length(s.spins.m)

"The model of the light that goes back through the magnet with the state `s`. Without `reverse` it keeps k and other magnetizations as they are, for a test."
function played_model(model, s::Union{FourTemperatureLLBState,DynamicLLGState}; reverse = true)
    played = PlayedMagnet(magnet_columns(s), magnet_count(s), magnetization_bound(s.term))
    turn = reverse ? reversed_term : identity
    terms = map(filter(t -> !(t isa InverseFaradayTorque), model.terms)) do t
        t isa Union{FourTemperatureLLB,DynamicLLG} ? played : t isa LiveGyrotropy ? t : turn(t)
    end
    return MaxwellModel(model.scene; terms, boundaries = map(turn, model.boundaries))
end

# ---------------------------------------------------------------------------------------
# The light of the run in the magnet.

"""
    LightRecord

The light of a run in its magnet at some consecutive levels of time: the currents of the poles, poles × entries × levels, of complex fields the complex
conjugates; and with an [`InverseFaradayTorque`](@ref) the field E, sites × levels. On a mesh they are those at the nodes of the elements (design/mesh_light_back.jl).
"""
struct LightRecord{A,E,I,S,K1,K2}
    currents::A
    field::E
    entry::I                         # the entries, or elements, of the magnet among those of the poles
    site::S
    keep_currents!::K1
    keep_field!::K2
end

@kernel function keep_currents!(record, @Const(J), @Const(entry), l)
    p, r = @index(Global, NTuple)
    @inbounds record[p, r, l] = conj(J[p, entry[r]])
end

@kernel function keep_field!(record, @Const(E), @Const(site), l)
    s = @index(Global)
    @inbounds record[s, l] = E[site[s]]
end

"The part of an [`InverseFaradayTorque`](@ref) on a Yee grid that tells where its light is, or nothing."
function spin_light(states)
    i = findfirst(s -> s isa InverseFaradayState, states)
    return i === nothing ? nothing : only(states[i].parts)
end

magnet_entries(ws, medium) = PoleEntries(pole_state(ws), ws.raster, findall(==(medium), ws.raster.media))
function maybe_pole_state(ws::YeeWorkspace)
    i = findfirst(s -> s isa DispersivePolesState, ws.states)
    return i === nothing ? nothing : ws.states[i]
end
pole_state(ws) = only(s for s in ws.states if s isa DispersivePolesState)

"Whether a run needs to keep pole currents for the light that goes back."
needs_currents(ws, ::FourTemperatureLLBState) = true
needs_currents(ws, ::DynamicLLGState) =
    any(s -> s isa Union{VoigtGyrotropyYeeState,VoigtGyrotropyDGState} && s.provider !== nothing, ws.states)

"The bytes that a [`LightRecord`](@ref) takes for each level."
function level_size(ws::YeeWorkspace, medium; need_currents::Bool = true)
    poles, spin = maybe_pole_state(ws), spin_light(ws.states)
    cbytes = if need_currents && poles !== nothing
        J = pole_currents(ws)
        sizeof(eltype(J)) * size(J, 1) * length(magnet_entries(ws, medium).entry)
    else
        0
    end
    return cbytes + (spin === nothing ? 0 : sizeof(eltype(ws.E)) * length(spin.meter.site))
end

function LightRecord(ws::YeeWorkspace, medium, levels; need_currents::Bool = true)
    (; backend) = ws
    poles, spin = maybe_pole_state(ws), spin_light(ws.states)
    entry = need_currents && poles !== nothing ? magnet_entries(ws, medium).entry : Int[]
    currents = if need_currents && poles !== nothing && !isempty(entry)
        J = pole_currents(ws)
        device_zeros(backend, eltype(J), size(J, 1), length(entry), levels)
    else
        nothing
    end
    site = spin === nothing ? nothing : spin.meter.site
    return LightRecord(currents,
                       site === nothing ? nothing : device_zeros(backend, eltype(ws.E), length(site), levels),
                       to_device(backend, Int32.(entry)), site, keep_currents!(backend), keep_field!(backend))
end

"Keep the light of a workspace as level l."
function record!(r::LightRecord, ws::YeeWorkspace, l)
    r.currents === nothing || r.keep_currents!(r.currents, pole_currents(ws), r.entry, l; ndrange = size(r.currents)[1:2])
    r.field === nothing || r.keep_field!(r.field, ws.E, r.site, l; ndrange = length(r.site))
    return nothing
end

# ---------------------------------------------------------------------------------------
# What drives the light that goes back.

"The inverse Faraday effect backwards: from the derivatives by the field B in the cells to E at the sites of the octants."
struct SpinBack{R,B,C,I,W,S,K1,K2}
    from_cells::R                    # SparseRows, octants × cells
    by_octant::B                     # β, 3 × octants
    corner::C                        # the three sites of each octant
    first::I                         # the octants of site s: octant[first[s]:first[s + 1] - 1]
    octant::I
    component::I                     # of E at each site
    weight::W                        # 1/ε∞V of each site
    site::S
    to_octants!::K1
    drive!::K2
end

@kernel function drive_field!(μ, @Const(site), @Const(component), @Const(first), @Const(octant), @Const(corner), @Const(by_octant), @Const(field), l, @Const(weight), sign)
    s = @index(Global)
    @inbounds begin
        total = zero(eltype(by_octant))
        for k in first[s]:first[s + 1]-1
            o = octant[k]
            E = ntuple(a -> (i = corner[a, o]; i > 0 ? field[i, l] : zero(eltype(field))), Val(3))
            total += cross3((by_octant[1, o], by_octant[2, o], by_octant[3, o]), E)[component[s]]
        end
        μ[site[s]] += sign * weight[s] * total
    end
end

SpinBack(::Nothing, ws, run) = nothing
function SpinBack(spin::LightSpin, ws, run)
    (; backend, grid) = run
    state = only(s for s in run.states if s isa InverseFaradayState)
    T, device = accum_type(run.precision), x -> to_device(backend, x)
    corner, site = Array(spin.meter.corner), Int.(Array(spin.meter.site))
    place = [Tuple(I) for I in CartesianIndices(size(run.E))[site]]
    ε = run.material.eps_inf[Int.(Array(run.material.class)[site])]
    scale = state.scale / (sin(state.ω₀ * grid.dt) * state.every)
    rows = host_rows(spin.rows)
    from_cells = transposed(SparseRows(rows.first, rows.col, scale .* rows.weight), size(corner, 2))
    of_site = [Tuple{Int,Float64}[] for _ in site]
    for o in axes(corner, 2), a in 1:3
        corner[a, o] > 0 && push!(of_site[corner[a, o]], (o, 1.0))
    end
    octants = SparseRows(of_site)
    weight = [1 / (site_volume(grid, :E, I[4], I[1:3]) * e) for (I, e) in zip(place, ε)]
    return SpinBack(on_device(from_cells, backend, Float64), device_zeros(backend, T, 3, size(corner, 2)), spin.meter.corner, device(Int32.(octants.first)),
                    device(Int32.(octants.col)), device(Int32.(last.(place))), device(T.(weight)), spin.meter.site, sparse_product!(backend),
                    drive_field!(backend))
end

host_rows(s::SparseRows) = SparseRows(Int.(Array(s.first)), Int.(Array(s.col)), Array(s.weight))

"""
    YeeLightBack(model, run, settings, options; reverse = true)

The light that goes back through the magnet of the workspace `run` of a `model`.
"""
struct YeeLightBack{W,P,G,C,I,R,A,V,B,M,S1,S2,Q,S3,K<:NamedTuple}
    ws::W                            # the light μ, with −m and −k and without sources
    poles::P
    gyrotropy::G                     # what turns the currents of the poles, or nothing
    curl::C                          # what runs in each phase but the poles and the turn
    entry::I                         # the entries of the magnet among those of the poles
    medium::Int
    half::R                          # half the angle of the turn in a step, poles × media
    currents::A                      # of the run after the step, poles × entries of the workspace
    E_after::V                       # E at the sites of the poles before their step
    volume::Q                        # f V of each entry
    by_value::B                      # derivatives by the values of a turn that follows the magnet,
    by_m::M                          # and by the magnetization of its cells, 3 × cells
    to_m::S1                         # SparseRows, numbers of m × values
    heat::Q                          # κ Δt/V of each entry
    from_cells::S2                   # SparseRows, entries × cells
    follows_jumps::Bool              # whether a medium has a critical point with S₁ ≠ 0
    spin::S3
    kernels::K
end

function YeeLightBack(model, run::YeeWorkspace, settings, options; reverse = true)
    (; backend, precision) = run
    magnet = magnet_of(run.states)
    ws = discretize(played_model(model, magnet; reverse), settings; options.backend, options.precision, options.units, verbose = false)
    ws.grid.dt == run.grid.dt || error("the light that goes back has other time steps than the run")
    poles, medium, is_llb = maybe_pole_state(ws), magnet.term.medium, magnet isa FourTemperatureLLBState
    ncells_m = magnet_count(magnet)
    device(x) = to_device(backend, x)
    F = eltype(ws.E)
    if poles !== nothing
        entries, fill = magnet_entries(ws, medium), host64(poles.entry_fill)
        entry_ids = entries.entry
        med_id = isempty(entries.medium) ? 0 : entries.medium[1]
        vol_entries = entries.volume
        if is_llb
            site_volumes = [V / fill[e] for (V, e) in zip(entries.volume, entries.entry)]
            shares = transposed(host_rows(only(magnet.heat.parts).rows), length(fill))
            from_cells = on_device(SparseRows([[(shares.col[k], shares.weight[k] * ws.grid.dt / V) for k in shares.first[e]:shares.first[e + 1]-1]
                                               for (e, V) in zip(entries.entry, site_volumes)]), backend, Float64)
        else
            from_cells = nothing
        end
        currents_buf = device_zeros(backend, F, size(poles.J)...)
        E_after_buf = device_zeros(backend, F, length(poles.site_index))
        follows_jumps = any(c -> c.S₁ != 0, Array(poles.coeff))
    else
        entry_ids, med_id, vol_entries = Int[], 0, Float64[]
        from_cells, currents_buf, E_after_buf, follows_jumps = nothing, nothing, nothing, false
    end

    i = findfirst(s -> s isa VoigtGyrotropyYeeState, ws.states)
    gyrotropy = i === nothing ? nothing : ws.states[i]
    to_m = turns_with_magnet(gyrotropy) ? transposed(host_rows(gyrotropy.weights), 3 * ncells_m) : SparseRows([Tuple{Int,Float64}[]])
    values = turns_with_magnet(gyrotropy) ? length(gyrotropy.partner) : 0
    light(entry) = !(first(entry) isa Union{DispersivePolesState,VoigtGyrotropyYeeState})
    accurate = F <: Complex ? ComplexF64 : Float64
    kernels = (; columns! = optical_columns!(backend), spin_columns! = spin_optical_columns!(backend),
               load! = load_currents!(backend), slopes! = turn_slopes!(backend), to_m! = magnetization_slopes!(backend),
               heat! = drive_currents!(backend), between! = middle_field!(backend), put! = put_sites!(backend),
               from_cells! = collect_energy!(backend), jump! = follow_jumps!(backend))
    return YeeLightBack(ws, poles, gyrotropy, map(entries -> filter(light, entries), ws.schedule), device(Int32.(entry_ids)), med_id,
                        gyrotropy === nothing ? nothing : gyrotropy.rate ./ 2, currents_buf, E_after_buf,
                        device(vol_entries), device_zeros(backend, accurate, values), device_zeros(backend, Float64, 3, ncells_m),
                        SparseRows(device(Int32.(to_m.first)), device(Int32.(to_m.col)), device(accurate.(to_m.weight))),
                        device_zeros(backend, Float64, length(entry_ids)), from_cells, follows_jumps,
                        SpinBack(spin_light(run.states), ws, run), kernels)
end

"The light that goes back through the magnet of a run of `nsteps` steps, for the solver of the run."
light_back(model, run::YeeWorkspace, nsteps, settings, options; reverse = true) = YeeLightBack(model, run, settings, options; reverse)

turns_with_magnet(::Nothing) = false
turns_with_magnet(s::VoigtGyrotropyYeeState) = s.provider !== nothing

@kernel function load_currents!(J, @Const(record), @Const(entry), l)
    p, r = @index(Global, NTuple)
    @inbounds J[p, entry[r]] = record[p, r, l]
end

# With both currents in the middle of the turn, dJ = ω_c Δt dm × J changes the objective by Σ λ_J dJ = −Σ fV/S μ_J dJ.
@kernel function turn_slopes!(by_value, @Const(μ), @Const(J), @Const(entry), @Const(medium), @Const(first), @Const(partner), @Const(rate), @Const(volume), @Const(coeff))
    r = @index(Global)
    @inbounds for k in first[r]:first[r + 1]-1
        total = zero(eltype(by_value))
        for p in axes(rate, 1)
            ω = rate[p, medium[r]]
            iszero(ω) && continue
            total += ω / coeff[p, medium[r]].S * conj(μ[p, entry[r]]) * J[p, entry[partner[k]]]
        end
        by_value[k] -= volume[r] * total
    end
end

@kernel function magnetization_slopes!(by_m, @Const(first), @Const(col), @Const(weight), @Const(by_value))
    c = @index(Global)
    @inbounds begin
        total = zero(eltype(by_m))
        for k in first[c]:first[c + 1]-1
            total += real(weight[k] * by_value[col[k]])
        end
        by_m[c] = total
    end
end

# μ_J −= κ Δt γ J̄/V with J̄ = (J⁻ + J⁺)/2, half of it for complex fields, whose heat is Σ Δt f γ/S |J̄|²/2.
@kernel function drive_currents!(μ, @Const(after), @Const(before), @Const(entry), @Const(heat), @Const(coeff), medium, l, part)
    r = @index(Global)
    @inbounds begin
        e = entry[r]
        for p in axes(after, 1)
            μ[p, e] -= part * heat[r] * coeff[p, medium].γ * (after[p, e] + before[p, r, l])
        end
    end
end

# E has changed by E − E_prev since the last step of the poles.
@kernel function follow_jumps!(J, @Const(E), @Const(E_prev), @Const(site), @Const(first), @Const(medium), @Const(coeff))
    s = @index(Global)
    @inbounds begin
        jump = E[site[s]] - E_prev[s]
        for e in first[s]:first[s + 1]-1, p in axes(J, 1)
            J[p, e] += coeff[p, medium[e]].S₁ * jump
        end
    end
end

@kernel function middle_field!(E, @Const(after), @Const(before), @Const(site))
    s = @index(Global)
    @inbounds E[site[s]] = (after[s] + before[s]) / 2
end

@kernel function put_sites!(E, @Const(values), @Const(site))
    s = @index(Global)
    @inbounds E[site[s]] = values[s]
end

"""
    set_window!(b, magnet, cells, by_energy, by_field, last_step; reverse = true)

Prepare the light that goes back for the steps up to `last_step` in which the magnet had the state `cells`. `by_energy` and `by_field` are the derivatives of the
objective by the energy that each cell took from the light in these steps, and by the mean field of the inverse Faraday effect.
"""
function set_window!(b::YeeLightBack, magnet::FourTemperatureLLBState, cells, by_energy, by_field, last_step; reverse = true)
    if turns_with_magnet(b.gyrotropy)
        b.kernels.columns!(b.gyrotropy.provider.m, cells, magnet.weights, magnet.term.easy_axis, reverse ? -1.0 : 1.0; ndrange = length(cells))
        set_values!(b.gyrotropy)
        fill!(b.by_value, 0)
    end
    b.kernels.from_cells!(b.heat, b.from_cells, by_energy, false; ndrange = length(b.heat))
    s = b.spin
    s === nothing || s.to_octants!(s.by_octant, s.from_cells.first, s.from_cells.col, s.from_cells.weight, by_field, 0; ndrange = size(s.by_octant))
    return nothing
end

"The derivatives of the objective by the magnetization that turned the light since the last [`set_window!`](@ref), 3 × cells, or nothing."
function magnetization_slopes(b::YeeLightBack)
    turns_with_magnet(b.gyrotropy) || return nothing
    b.kernels.to_m!(b.by_m, b.to_m.first, b.to_m.col, b.to_m.weight, b.by_value; ndrange = length(b.by_m))
    return b.by_m
end

drive_light!(::Nothing, b, record, l, sign) = nothing
drive_light!(s::SpinBack, b, record, l, sign) =
    (s.drive!(b.ws.E, s.site, s.component, s.first, s.octant, s.corner, s.by_octant, record.field, l, s.weight, sign; ndrange = length(s.site)); nothing)

"""
    take_light_back!(b, record, start, from, to, watch)

Take μ back through the steps `from` + 1 to `to` of the run, which are those of the last [`set_window!`](@ref). The `record` begins after the step `start`.
`watch(ws, phase, info)` is called whenever the products of μ with what a source adds in a step can be taken.
"""
function take_light_back!(b::YeeLightBack, record::LightRecord, start, from, to, watch::F) where {F}
    dt = b.ws.grid.dt
    for n in to-1:-1:from
        step_back!(b, record, n - start + 1, StepInfo(n, n * dt, dt), watch)
    end
    return nothing
end

function set_spin_step!(b::YeeLightBack, m_next, reverse::Bool)
    if turns_with_magnet(b.gyrotropy)
        b.kernels.spin_columns!(b.gyrotropy.provider.m, m_next, reverse ? -1.0 : 1.0; ndrange = length(m_next))
        set_values!(b.gyrotropy)
        fill!(b.by_value, 0)
    end
    return nothing
end

function set_spin_field!(b::YeeLightBack, by_field)
    s = b.spin
    s === nothing || s.to_octants!(s.by_octant, s.from_cells.first, s.from_cells.col, s.from_cells.weight, by_field, 0; ndrange = size(s.by_octant))
    return nothing
end

"""
    step_back!(b, record, l, info, watch; on_H = nothing)

Take μ back through the step `info` of the run, between the levels l and l + 1 of its record. It calls `watch` with E for the phase `EStep()`, then with H for `HStep()`.
When `on_H` is given, it runs right after the curl of E (with `ws.H` holding μ_H after `DynamicLLG`) and before `watch(ws, HStep(), info)`.
"""
function step_back!(b::YeeLightBack, record::LightRecord, l, info, watch::F; on_H::G = nothing) where {F,G}
    (; ws, poles, gyrotropy, kernels) = b
    if b.spin !== nothing
        drive_light!(b.spin, b, record, l, 1.0)
        run_phase!(b.curl.End, ws, EndStep(), info)
    end
    has_heat = b.from_cells !== nothing
    if poles !== nothing
        J, rows, sites = poles.J, length(b.entry), length(poles.site_index)
        has_rec = record.currents !== nothing && rows > 0
        has_rec && kernels.load!(b.currents, record.currents, b.entry, l + 1; ndrange = (size(J, 1), rows))
        if gyrotropy !== nothing
            turn_currents!(gyrotropy, J, b.half)
            has_rec && turn_currents!(gyrotropy, b.currents, b.half)
            g = gyrotropy
            turns_with_magnet(g) && has_rec &&
                kernels.slopes!(b.by_value, J, b.currents, g.entry, g.medium, g.first, g.partner, g.rate, b.volume, poles.coeff; ndrange = rows)
            turn_currents!(gyrotropy, J, b.half)
            has_rec && turn_currents!(gyrotropy, b.currents, b.half)
        end
        part = eltype(J) <: Complex ? 0.25 : 0.5
        has_heat && kernels.heat!(J, b.currents, record.currents, b.entry, b.heat, poles.coeff, b.medium, l, part; ndrange = rows)
        b.follows_jumps && kernels.jump!(J, ws.E, poles.E_prev, poles.site_index, poles.entry_first, poles.entry_medium, poles.coeff; ndrange = sites)
        # The poles without what the curl brings. The curl of E then sees the mean of both ends of their step.
        foreach(x -> poles.gather!(x, ws.E, poles.site_index; ndrange = sites), (b.E_after, poles.E_prev))
        poles.update!(ws.E, poles.E_prev, J, poles.P, poles.p_abs, poles.q, poles.site_index, poles.site_eps, poles.entry_first, poles.entry_medium,
                      poles.entry_fill, poles.npoles, poles.coeff, nothing, info.dt; ndrange = sites)
        kernels.between!(ws.E, b.E_after, poles.E_prev, poles.site_index; ndrange = sites)
    end
    watch(ws, EStep(), info)
    run_phase!(b.curl.H, ws, HStep(), info)
    on_H === nothing || on_H(ws)
    watch(ws, HStep(), info)
    poles === nothing || kernels.put!(ws.E, poles.E_prev, poles.site_index; ndrange = length(poles.site_index))
    run_phase!(b.curl.E, ws, EStep(), info)
    run_phase!(b.curl.End, ws, EndStep(), info)
    if has_heat
        part = eltype(poles.J) <: Complex ? 0.25 : 0.5
        kernels.heat!(poles.J, b.currents, record.currents, b.entry, b.heat, poles.coeff, b.medium, l, part; ndrange = length(b.entry))
    end
    if b.spin !== nothing
        drive_light!(b.spin, b, record, l + 1, -1.0)
        run_phase!(b.curl.End, ws, EndStep(), info)
    end
    return nothing
end
