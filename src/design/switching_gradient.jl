# Derivatives of a result by the numbers of the light and of the magnet, for a run in which the light changes the magnet.
#
# The run is a chain of steps: some of the light, one window of the magnet, some of the light, …. Its derivatives go back through the same chain from its end. The magnet
# takes its windows backwards cell by cell (design/magnet_back.jl), and the light takes its steps backwards through the magnet as it was (design/light_back.jl). Both
# need the states in between. The run keeps them for a stretch of steps, as many as fit into the memory of the device, and copies its whole state to the host at the start
# of each stretch. The way back repeats one stretch after the other from these copies, so it costs one more run at most, whatever the number of stretches.

# What an objective can be differentiated by: all numbers of these two monitors.
spectra(s::MagnetTraceState, r) = NamedTuple{trace_names(s.magnet)}(r)
spectra(::MagnetSnapshotState, r) = haskey(r, :Te) ? NamedTuple{SNAPSHOT_NAMES}(r) : NamedTuple{SPIN_SNAPSHOT_NAMES}(r)
const SNAPSHOT_NAMES = (:Te, :Tl, :Ts_TM, :Ts_RE, :m_TM, :m_RE, :m, :absorbed, :lost)
const SPIN_SNAPSHOT_NAMES = (:m, :energy)

"Whether two parts of a model hold the same numbers."
same(a, b) = typeof(a) === typeof(b) && (fieldcount(typeof(a)) == 0 ? isequal(a, b) : all(i -> same(getfield(a, i), getfield(b, i)), 1:fieldcount(typeof(a))))
same(a::Union{Number,AbstractString,Symbol}, b::Union{Number,AbstractString,Symbol}) = isequal(a, b)
same(a::AbstractArray, b::AbstractArray) = typeof(a) === typeof(b) && size(a) == size(b) && (isbitstype(eltype(a)) ? isequal(a, b) : all(splat(same), zip(a, b)))

"The part of the size of a parameter by which `design_gradient` moves it to both sides for centred differences of a source or of a magnet."
const NUMBER_STEP = 1e-6

"""
    parameter_sides(models, x, steps) -> [(; p, width, models), …]

For each number of the parameters x the models at both sides, x + δ and x − δ, and their distance 2δ. Throws an error if they differ in more than the sources, the
constants of the magnet, and the strength of an inverse Faraday effect.
"""
function parameter_sides(models, x, steps)
    here = models(x)
    return map(eachindex(x)) do p
        δ = steps === nothing ? NUMBER_STEP * abs(x[p]) : abs(steps[p])
        steps === nothing && iszero(x[p]) && throw(ArgumentError(
            "the parameter number $p of design_gradient is zero: give the `steps` of the centred differences, in the form of the parameters"))
        width = difference_width(x[p], δ, p)
        two = map(d -> matching_models(here, models(beside(x, p, d))), (δ, -δ))
        foreach((m, m⁺, m⁻) -> foreach(m′ -> check_change(m, m′, p), (m⁺, m⁻)), here, two...)
        return (; p, width, models = two)
    end
end

"Throw an error if a parameter changes something in a model that the way back leaves as it is."
function check_change(a::MaxwellModel, b::MaxwellModel, p)
    keep(what) = throw(ArgumentError("the parameter number $p of design_gradient changes $what. While the light changes the magnet, only the numbers of the sources, those of the " *
                                     "Ferrimagnet or DynamicLLG, and the strength of an InverseFaradayTorque can depend on the parameters"))
    same(a.scene, b.scene) || keep("the scene")
    same(a.boundaries, b.boundaries) || keep("the boundaries")
    same(a.monitors, b.monitors) || keep("a monitor")
    typeof.(a.sources) == typeof.(b.sources) || keep("the kind of a source")
    typeof.(a.terms) == typeof.(b.terms) || keep("the kind of a term")
    for (s, t) in zip(a.sources, b.sources)
        same(source_place(s), source_place(t)) || keep("the place of the $(nameof(typeof(s))), which rounds to whole cells or elements")
    end
    for (s, t) in zip(a.terms, b.terms)
        same(fixed_part(s), fixed_part(t)) || keep("a $(term_name(s))")
        if s isa FourTemperatureLLB
            g, h = s.magnet, t.magnet
            g.curie_temperature == h.curie_temperature && g.switching == h.switching ||
                keep("the Curie temperature or the switching rule of the Ferrimagnet, with which the model jumps")
        elseif s isa DynamicLLG
            couples_cells.(s.law.energies) == couples_cells.(t.law.energies) || keep("which magnetic energies couple neighbouring cells")
            s.law.temperature > 0 && s.initial isa SpinState && s.initial.steps != t.initial.steps &&
                keep("the restart step of the DynamicLLG thermal noise")
            # Compare each side to the centre. For T = x² at zero, both sides agree but √T has a cusp.
            iszero(s.law.temperature) && !iszero(t.law.temperature) && throw(ArgumentError(
                "design_gradient cannot vary the temperature of a DynamicLLG at zero (the thermal field scales as √T)"))
        end
    end
    return nothing
end

"Where a source is, and what else of it is a choice and no number."
source_place(s::PlaneWavePulse) = (s.position, s.axis, s.polarization, s.box, s.sphere)
source_place(s::PointDipole) = (s.position, s.polarization)
source_place(s::ModeSource) = (s.port, s.mode)
source_place(s::HuygensSurfaceSource) = (s.position, s.axis, s.box, s.sphere)

"What the parameters must not change in a term."
fixed_part(t) = t
fixed_part(t::FourTemperatureLLB) = (t.medium, t.easy_axis, t.cell, t.every, t.step, t.initial, t.noise, t.seed, t.smooth)
fixed_part(t::DynamicLLG) = (t.medium, t.cell, t.seed)
fixed_part(t::InverseFaradayTorque) = (t.medium, t.wavelength)

changes_magnet(model) = any(t -> t isa Union{FourTemperatureLLB,DynamicLLG}, all_terms(model))

function check_switching(model)
    has_poles = any(t -> t isa DispersivePoles, model.terms)
    for t in all_terms(model)
        if t isa FourTemperatureLLB
            t.smooth || throw(ArgumentError("the FourTemperatureLLB jumps at the thresholds of its model, so its results have no derivatives: give it smooth = true"))
            any(law -> law isa CriticalPoint, t.medium.poles) &&
                throw(ArgumentError("design_gradient does not take a magnet with a CriticalPoint yet; use Drude and Lorentz poles for $(t.medium)"))
        elseif t isa DynamicLLG
            has_poles && any(law -> law isa CriticalPoint, t.medium.poles) &&
                throw(ArgumentError("design_gradient does not take a magnet with a CriticalPoint yet; use Drude and Lorentz poles for $(t.medium)"))
        end
    end
    changes_magnet(model) || throw(ArgumentError("the models of design_gradient need a FourTemperatureLLB or a DynamicLLG each"))
    foreach(t -> t isa Union{FourTemperatureLLB,DynamicLLG,LiveGyrotropy,InverseFaradayTorque} || reversed_term(t), (model.terms..., model.boundaries...))
    any(m -> m isa Union{MagnetTrace,MagnetSnapshot}, model.monitors) || throw(ArgumentError("design_gradient needs a MagnetTrace or a MagnetSnapshot in the model"))
    return nothing
end

"Throw an error for a solver that the way back cannot follow."
check_solver(::YeeFDTD) = nothing
function check_solver(s::NodalDGTD)
    refuse(what) = throw(ArgumentError("design_gradient does not take $what yet while the light changes the magnet"))
    s.stepper isa RungeKutta || refuse("ADER_LTS")
    s.refinement === nothing || refuse("a RefinementPolicy")
    s.film isa SheetFilmGSTC && refuse("a SheetFilmGSTC")
    return nothing
end

# ---------------------------------------------------------------------------------------
# The run.

"""
    SwitchingRun

A run whose magnet changes, with what the way back needs of it: copies of its state at the steps `starts`, and the record of the last stretch, the cells of the
magnet at the start of its windows and at its end, and the field of the inverse Faraday effect in each window.
"""
struct SwitchingRun{M,W,S,R,C,O}
    model::M
    ws::W
    magnet::S
    nsteps::Int
    starts::Vector{Int}
    state::RunState
    copies::Vector{Checkpoint}
    record::R
    cells::Vector{C}
    optical::Vector{O}
end

"The steps of a workspace up to the time `tstop` (s)."
steps_until(ws, tstop) = max(0, ceil(Int, internal(ws.units, to_si(tstop, Time()), Time()) / time_step(ws) - 1e-9))

"""
    SpinRun

A run with a [`DynamicLLG`](@ref), with copies of its state at `starts` and the record of the last
stretch: the cell magnetizations `m`, the applied fields `applied`, and any `optical` fields.
"""
struct SpinRun{M,W,S,R,V,O,KA}
    model::M
    ws::W
    magnet::S
    nsteps::Int
    step0::Int
    starts::Vector{Int}
    stage_window::Int
    stage_start::Base.RefValue{Int}
    state::RunState
    copies::Vector{Checkpoint}
    sub_copies::Vector{Checkpoint}
    record::R
    m::Vector{V}
    applied::Vector{V}
    optical::Vector{O}
    record_app!::KA
end

SwitchingRun(model, settings, tstop, options, stretch) = magnet_run(model, settings, tstop, options, stretch)

"The adjoint replays the time grid of the base model. Each parameter must preserve that grid."
check_gradient_step(::YeeWorkspace, settings, sides) = nothing
function check_gradient_step(ws::DGWorkspace, settings, sides)
    (; mesh, units) = ws
    for side in sides, model in side.models
        # Reuse the measured Maxwell limit. The pulse bandwidth or a material rate can still constrain dt.
        limits = dg_step_limits(model, mesh, units, mesh.dt_limit, settings.courant, rk_method(ws))
        limits.dt == mesh.dt || throw(ArgumentError(
            "parameter $(side.p) of design_gradient changes the DG time step. Refine the mesh so the same step applies to both perturbations, or compare full forward runs."))
    end
    return nothing
end

function magnet_run(model, settings, tstop, options, stretch, sides = (); stage_window = nothing)
    check_switching(model)
    check_solver(settings)
    ws = discretize(model, settings; options...)
    check_gradient_step(ws, settings, sides)
    collect_memory(options.backend)
    magnet, state = magnet_of(ws.states), RunState(ws)
    check_magnet_place(ws, magnet)
    nsteps = steps_until(ws, tstop)
    nsteps > 0 || throw(ArgumentError("design_gradient needs a tstop later than 0"))
    return magnet isa FourTemperatureLLBState ?
        build_llb_run(model, ws, magnet, state, nsteps, options, stretch) :
        build_spin_run(model, ws, magnet, state, nsteps, options, stretch; stage_window)
end

function build_llb_run(model, ws, magnet::FourTemperatureLLBState, state, nsteps, options, stretch)
    (; every) = magnet.term
    length_ = min(nsteps, stretch === nothing ? stretch_length(ws, magnet, sizeof(state), options) : cld(stretch, every) * every)
    starts = collect(0:length_:nsteps - 1)
    windows = cld(length_, every)
    spin() = magnet.optical === nothing ? nothing : similar(magnet.optical)
    run = SwitchingRun(model, ws, magnet, nsteps, starts, state, Checkpoint[], LightRecord(ws, magnet.term.medium, length_ + 1),
                       [similar(magnet.cells) for _ in 0:windows], [spin() for _ in 1:windows])
    for (i, start) in enumerate(starts)
        i < length(starts) && push!(run.copies, checkpoint(run.state, isempty(run.copies) ? nothing : last(run.copies)))
        i < length(starts) ? foreach(n -> watched_step!(ws, n), start+1:starts[i + 1]) : run_stretch!(run, i, watched_step!)
    end
    return run
end

function spin_stretch_plan(ws, magnet::DynamicLLGState, state, options, stretch; need_currents::Bool = true, stage_window = nothing)
    free = something(free_memory(options.backend), 0.5 * free_host_memory())
    budget = RECORD_SHARE * max(0.0, free - state)
    n = length(magnet.spins.m)
    opt = magnet.optical === nothing ? 0 : 3 * sizeof(field_type(options.precision))
    spin_bytes = n * (2 * sizeof(NTuple{3,Float64}) + opt)
    f_bytes = level_size(ws, magnet.term.medium; need_currents = false)
    c_bytes = need_currents ? level_size(ws, magnet.term.medium; need_currents = true) - f_bytes : 0
    stages = ws isa DGWorkspace && need_currents && c_bytes > 0 ? current_samples(ws) : 1
    if stages > 1
        # Keep DG stage-current buffers bounded while letting outer stretches stay long.
        stage_cap = min(0.5 * budget, max(4.0 * state, 64.0 * 1024 * 1024))
        max_w = max(1, floor(Int, stage_cap / max(1, c_bytes)))
        if stretch === nothing
            full_len = max(1, floor(Int, budget / max(1, f_bytes + c_bytes + spin_bytes)))
            if full_len * c_bytes ≤ stage_cap
                length_, sw = full_len, full_len
            else
                rem_budget = max(0.0, budget - min(stage_cap, max_w * c_bytes))
                length_ = max(full_len, floor(Int, rem_budget / max(1, f_bytes + spin_bytes)))
                sw = min(length_, max_w)
            end
        else
            length_ = max(1, stretch)
            sw = min(length_, max_w)
        end
        stage_window === nothing || (sw = clamp(Int(stage_window), 1, length_))
        return length_, sw
    end
    length_ = stretch === nothing ? max(1, floor(Int, budget / max(1, f_bytes + c_bytes + spin_bytes))) : max(1, stretch)
    return length_, length_
end

function build_spin_run(model, ws, magnet::DynamicLLGState, state, nsteps, options, stretch; stage_window = nothing)
    need_c = needs_currents(ws, magnet)
    raw_len, raw_sw = spin_stretch_plan(ws, magnet, sizeof(state), options, stretch; need_currents = need_c, stage_window)
    length_ = min(nsteps, raw_len)
    sw = min(length_, raw_sw)
    starts = collect(0:length_:nsteps - 1)
    spin() = magnet.optical === nothing ? nothing : similar(magnet.optical)
    rec = ws isa DGWorkspace ?
        LightRecord(ws, magnet.term.medium, length_ + 1; need_currents = need_c, stage_window = sw) :
        LightRecord(ws, magnet.term.medium, length_ + 1; need_currents = need_c)
    step0 = magnet.term.initial isa SpinState ? magnet.term.initial.steps : 0
    run = SpinRun(model, ws, magnet, nsteps, step0, starts, sw, Ref(0), state, Checkpoint[], Checkpoint[], rec,
                  [similar(magnet.spins.m) for _ in 0:length_], [similar(magnet.spins.m) for _ in 1:length_],
                  [spin() for _ in 1:length_], record_applied!(ws.backend))
    for (i, start) in enumerate(starts)
        i < length(starts) && push!(run.copies, checkpoint(run.state, isempty(run.copies) ? nothing : last(run.copies)))
        i < length(starts) ? foreach(n -> watched_step!(ws, n), start+1:starts[i + 1]) : run_stretch!(run, i, watched_step!)
    end
    return run
end

record_spin_level!(r, ws::YeeWorkspace, l) = record!(r, ws, l)

"Record the currents that turn with the spins before each stage, including on checkpoint replay."
function recorded_spin_step!(advance!::F, ws, n, record, k) where {F}
    if ws isa DGWorkspace && record.currents !== nothing
        offset = (k - 1) * length(rk_method(ws).A)
        keep(stage) = record_current!(record, ws, offset + stage)
        advance!(ws, n, keep)
    else
        advance!(ws, n)
    end
    record_spin_level!(record, ws, k + 1)
    return nothing
end

function run_stretch!(run::SpinRun, i, advance!::F) where {F}
    (; ws, magnet, record, stage_window) = run
    (; spins, stray) = magnet
    start, stop = run.starts[i], stretch_end(run, i)
    has_react = !isempty(stray.reaction.col)
    is_yee = magnet.last !== nothing
    use_sub = ws isa DGWorkspace && record.currents !== nothing && stage_window < (stop - start)
    last_sub = use_sub ? start + ((stop - start - 1) ÷ stage_window) * stage_window : start
    stages = use_sub ? length(rk_method(ws).A) : 0
    empty!(run.sub_copies)
    record_spin_level!(record, ws, 1)
    copyto!(run.m[1], spins.m)
    for n in start+1:stop
        k = n - start
        if use_sub && (k - 1) % stage_window == 0 && (n - 1) < last_sub
            push!(run.sub_copies, checkpoint(run.state, isempty(run.sub_copies) ? nothing : last(run.sub_copies)))
        end
        is_yee && run.optical[k] !== nothing && copyto!(run.optical[k], magnet.optical)
        if use_sub
            if n > last_sub
                offset = (n - 1 - last_sub) * stages
                keep(stage) = record_current!(record, ws, offset + stage)
                advance!(ws, n, keep)
            else
                advance!(ws, n)
            end
            record_spin_level!(record, ws, k + 1)
        else
            recorded_spin_step!(advance!, ws, n, record, k)
        end
        copyto!(run.m[k + 1], spins.m)
        !is_yee && run.optical[k] !== nothing && copyto!(run.optical[k], magnet.optical)
        if has_react
            run.record_app!(run.applied[k], spins.field, run.m[k], spins.middle, stray.reaction, spins.law.saturation; ndrange = length(spins.m))
        else
            copyto!(run.applied[k], spins.field)
        end
    end
    run.stage_start[] = last_sub
    KernelAbstractions.synchronize(ws.backend)
    check_finite(ws)
    return nothing
end

"Replay only the active sub-window of `stage_window` steps when reverse stepping crosses a sub-window boundary."
function ensure_stage_currents!(run::SpinRun, start, stop, n)
    (; ws, record, stage_window) = run
    ws isa DGWorkspace && record.currents !== nothing && n < run.stage_start[] || return nothing
    sub_idx = (n - start) ÷ stage_window + 1
    b_start = start + (sub_idx - 1) * stage_window
    b_stop = min(b_start + stage_window, stop)
    stages = length(rk_method(ws).A)
    restore!(run.state, run.sub_copies[sub_idx])
    for m in b_start+1:b_stop
        offset = (m - 1 - b_start) * stages
        keep(stage) = record_current!(record, ws, offset + stage)
        repeated_step!(ws, m, keep)
    end
    run.stage_start[] = b_start
    return nothing
end

function watched_step!(ws, n, before_stage::F = nothing) where {F}
    before_stage === nothing ? step!(ws) : step_with_stages!(ws, before_stage)
    n % 1024 == 0 && check_finite(ws)
    return nothing
end
repeated_step!(ws, n) = (step_unwatched!(ws); nothing)
repeated_step!(ws, n, before_stage::F) where {F} = (step_unwatched!(ws, before_stage); nothing)

"The last step of stretch i of a run."
stretch_end(run, i) = i < length(run.starts) ? run.starts[i + 1] : run.nsteps

"Take the steps of stretch i with `advance!(ws, n)` and keep their record."
function run_stretch!(run::SwitchingRun, i, advance!::F) where {F}
    (; ws, magnet, record) = run
    start, every = run.starts[i], magnet.term.every
    record!(record, ws, 1)
    copyto!(run.cells[1], magnet.cells)
    for n in start+1:stretch_end(run, i)
        advance!(ws, n)
        record!(record, ws, n - start + 1)
        n % every == 0 && keep_window!(run, (n - start) ÷ every)
    end
    n = stretch_end(run, i)
    if n % every != 0                                                       # the magnet as `magnetic_state` sees it
        w = cld(n - start, every)
        copyto!(run.cells[w + 1], to_device(ws.backend, magnetic_state(ws).cells))
        magnet.optical === nothing || copyto!(run.optical[w], magnet.optical)
    end
    KernelAbstractions.synchronize(ws.backend)
    check_finite(ws)
    return nothing
end

function keep_window!(run, w)
    copyto!(run.cells[w + 1], run.magnet.cells)
    run.optical[w] === nothing || copyto!(run.optical[w], run.magnet.optical)
    return nothing
end

"The share of the free memory that the record of a stretch may take."
const RECORD_SHARE = 0.4

"""
How many steps the record of a stretch can hold: a multiple of the steps in a window of the magnet. The light that goes back needs about as much memory as the
`state` of the run.
"""
function stretch_length(ws, magnet::FourTemperatureLLBState, state, options)
    (; every, medium) = magnet.term
    free = something(free_memory(options.backend), 0.5 * free_host_memory())
    cells = length(magnet.cells) * (sizeof(eltype(magnet.cells)) + 3 * sizeof(field_type(options.precision)))
    window = every * level_size(ws, medium) + cells
    return max(1, floor(Int, RECORD_SHARE * max(0.0, free - state) / window)) * every
end

function stretch_length(ws, magnet::DynamicLLGState, state, options; need_currents::Bool = true)
    free = something(free_memory(options.backend), 0.5 * free_host_memory())
    n = length(magnet.spins.m)
    opt = magnet.optical === nothing ? 0 : 3 * sizeof(field_type(options.precision))
    per_step = level_size(ws, magnet.term.medium; need_currents) + n * (2 * sizeof(NTuple{3,Float64}) + opt)
    return max(1, floor(Int, RECORD_SHARE * max(0.0, free - state) / max(1, per_step)))
end

"Warn if the magnet reaches into an absorbing layer of a Yee grid, in which the light that goes back is another one."
function check_magnet_place(ws::YeeWorkspace{N}, magnet::FourTemperatureLLBState) where {N}
    (; grid, model) = ws
    places = magnet_entries(ws, magnet.term.medium).place
    for a in 1:N
        x = [(ax = grid.axes[a]; I[4] == a ? (ax.nodes_si[I[a]] + ax.nodes_si[I[a] + 1]) / 2 : ax.nodes_si[I[a]]) for I in places]
        any(x -> inside_cpml(model, grid, a, x), extrema(x)) && @warn "The magnet reaches into the CPML along :$(AXIS_NAMES[a]). " *
            "The derivatives of design_gradient are only approximate for the light that it absorbs there."
    end
    return nothing
end
function check_magnet_place(ws::YeeWorkspace{N}, magnet::DynamicLLGState) where {N}
    (; grid, model) = ws
    for a in 1:N
        any(c -> inside_cpml(model, grid, a, cell_centre(magnet.grid, c)[a]), magnet.coupling.number) &&
            @warn "The magnet reaches into the CPML along :$(AXIS_NAMES[a]). " *
                  "The derivatives of design_gradient are only approximate for the light that it absorbs there."
    end
    return nothing
end
check_magnet_place(::DGWorkspace, magnet) = nothing

# ---------------------------------------------------------------------------------------
# The way back.

@doc raw"""
    design_gradient(f, model, θ, settings::YeeFDTD; tstop, steps = nothing, backend = CPU(), precision = Float64Precision(), verbose = false)
        ->  (; value, gradient, unsettled, results)

Return the value of an objective and its derivatives with respect to parameters θ of the light and of the magnet, for a run in which light
changes the magnet of a [`FourTemperatureLLB`](@ref) or a [`DynamicLLG`](@ref):

```julia
model(θ) = MaxwellModel(scene;
    terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(), FourTemperatureLLB(gdfeco; easy_axis = :x, smooth = true)),
    sources = (PlaneWavePulse(; wavelength = 800e-9, duration = θ.duration, amplitude = θ.amplitude, position = 0.3e-6),),
    boundaries, monitors = (; final = MagnetSnapshot(after = 1e-12)))
(; value, gradient) = design_gradient(r -> r.final.m_TM[1, 1], model, (amplitude = 2.6e8, duration = 50e-15), YeeFDTD(dx = 2e-9); tstop = 300e-15)
```

`model(θ)` returns the [`MaxwellModel`](@ref), or a tuple of models, for parameters θ, which may be a number, an array, or a tuple or named tuple of
these. They may determine the values of the sources, the strength of an [`InverseFaradayTorque`](@ref) and the parameters of the magnet. For a
[`FourTemperatureLLB`](@ref), these are the constants of its [`Ferrimagnet`](@ref) other than the Curie temperature, with `smooth = true` and a fixed
initial configuration. For a [`DynamicLLG`](@ref), they are the saturation, damping, gyromagnetic ratio, demagnetization factors, positive
temperature, initial magnetization direction, and the parameters of any [`MagneticEnergy`](@ref), whether built-in or custom. For a thermal gradient,
the seed and the step counter of an initial [`SpinState`](@ref) have to be kept fixed, and the derivative then refers to a single realization of the
noise. The rest of the model remains the same. `gradient` has the form of θ. The objective `f` receives the results of the monitors and may use all
values of a [`MagnetTrace`](@ref) and of a [`MagnetSnapshot`](@ref).

The derivatives are propagated backwards through all steps of the run. For the Maxwell equations this relies on reciprocity: light with the
magnetization reversed is driven by the heat or the change of magnetization that the magnet has received. For a [`FourTemperatureLLB`](@ref), each
cell repeats its steps with forward-mode duals. For a [`DynamicLLG`](@ref), the coupled cells use the analytic transpose of the implicit-midpoint LLG
step and nested derivatives of the magnetic energies. The objectives refer to a finite time. `unsettled` is therefore always zero and does not measure
convergence with respect to `tstop` or the time step.

The cost depends on the number of magnetic parameters and on the length of the history that fits in memory. The reverse run of the light
requires a second workspace. By default, the record occupies 40 % of the remaining memory, and longer runs repeat the intervening steps from
checkpoints.

Some picoseconds after a pulse, a cell of a [`FourTemperatureLLB`](@ref) has either switched or not. The mean of m over many cells at late times
therefore resembles a staircase: its derivative stems from the few cells that are close to their threshold and reveals little about larger changes of
the pulse. Temperatures, and m shortly after the pulse, vary more smoothly.

The models for θ ± 10⁻⁶|θ| determine the changes in the sources and the magnetic constants. `steps` specifies other increments and is required if a
parameter is zero. It has to match the structure of θ, including field names and array sizes. The two perturbed values have to be finite and
distinct in Float64.
"""
function design_gradient(f, model, θ, settings::YeeFDTD; tstop, steps = nothing, backend = CPU(), precision::PrecisionPolicy = Float64Precision(),
                         units::OpticalUnits = OpticalUnits(), verbose::Bool = false, ranks = nothing)
    ranks === nothing || throw(ArgumentError("design_gradient does not run on several ranks yet"))
    return switching_gradient(f, model, θ, settings; tstop, steps, options = (; backend, precision, units, verbose))
end

"""
The work of [`design_gradient`](@ref) for a magnet that changes. `stretch` sets the number of steps that the record holds. Without `reverse` the light that goes back
sees m and k as they are, which is wrong.
"""
function switching_gradient(f, model, θ, settings; tstop, steps, options, stretch = nothing, reverse = true, stage_window = nothing)
    check_design_time(tstop)
    x = parameters(θ)
    isempty(x) && throw(ArgumentError("design_gradient needs a parameter"))
    models = design_models(model, θ)
    here = models(x)
    any(changes_magnet, here) || throw(ArgumentError(
        "the derivatives by shapes need a mesh that follows them: use NodalDGTD, or a DesignRegion on the Yee grid. Those by the light need a magnet that it changes, a FourTemperatureLLB or a DynamicLLG"))
    widths = steps === nothing ? nothing : matching_parameters(θ, steps, "the steps of design_gradient")
    sides = parameter_sides(models, x, widths)
    neighbours = ntuple(i -> [(; s.p, s.width, models = map(m -> m[i], s.models)) for s in sides], length(here))
    pending = Union{SwitchingRun,SpinRun}[]
    try
        runs = map(here, neighbours) do model, two
            run = magnet_run(model, settings, tstop, options, stretch, two; stage_window)
            push!(pending, run)
            run
        end
        seen = map(objective_view, runs)
        value, slopes = objective_slopes(f, seen)
        gradient = zeros(length(x))
        for i in eachindex(runs)
            go_back!(gradient, runs[i], seen[i], slopes[i], neighbours[i], settings, options; reverse)
            give_back!(popfirst!(pending))
        end
        all(isfinite, gradient) || throw(ArgumentError("design_gradient produced a nonfinite switching gradient"))
        return (; value, gradient = with_parameters(θ, gradient), unsettled = 0.0, results = map(r -> r.results, seen))
    finally
        # An invalid objective or a failure in a later model must also release earlier device records.
        foreach(give_back!, pending)
    end
end

"What the objective needs of a run. It can use the monitors of the magnet only."
function objective_view(run::Union{SwitchingRun,SpinRun})
    (; ws) = run
    monitors = map(s -> s isa Union{MagnetTraceState,MagnetSnapshotState} ? s : nothing, ws.monitors)
    return (; ws.model, monitors, results = results(ws), ws.units, grid = grid_of(ws), others = "a MagnetTrace or a MagnetSnapshot while the light changes the magnet")
end

"The derivatives of an objective by the cells of a [`MagneticState`](@ref) from those by the [`fields`](@ref) of a snapshot."
function snapshot_slopes(s, state::MagneticState)
    w, axis = optical_weights(state.magnet), state.easy_axis
    column(x, c) = along_easy_axis((x[1, c], x[2, c], x[3, c]), axis)
    return map(eachindex(state.cells)) do c
        m = column(s.m, c)
        CellSlopes((s.Te[c], s.Tl[c], s.Ts_TM[c], s.Ts_RE[c], (column(s.m_TM, c) .+ w[1] .* m)..., (column(s.m_RE, c) .+ w[2] .* m)..., s.absorbed[c], s.lost[c]))
    end
end

"""
    WayBack

What goes back through a [`SwitchingRun`](@ref): its magnet, its light, what the parameters change in the `sources`, and the `traces` with the derivatives of the
objective by their records.
"""
struct WayBack{R,M,L,S,T}
    run::R
    magnet::M
    light::L
    sources::S
    traces::T
end

"The way back of a run, at its end. `gradient` gets what the parameters change after the run."
function WayBack(run::Union{SwitchingRun,SpinRun}, seen, slopes, sides, gradient, settings, options; reverse)
    (; ws, magnet, nsteps) = run
    way = magnet isa FourTemperatureLLBState ? MagnetBack(ws, magnet, sides) : LLGBack(ws, magnet, sides)
    of(kind) = [(seen.monitors[k], slopes[monitor_name(k)]) for k in keys(seen.monitors) if seen.monitors[k] isa kind]
    final = magnetic_state(ws)
    foreach(((s, d),) -> add_snapshot!(way, gradient, final, s, d, ws.backend), of(MagnetSnapshotState))
    return WayBack(run, way, light_back(run.model, ws, nsteps, settings, options; reverse), Tuple(source_changes(ws, sides, nsteps)), Tuple(of(MagnetTraceState)))
end

"Take the way back through window w of a stretch that starts with the step `start` and whose record the run holds."
function take_back!(back::WayBack{<:SwitchingRun}, start, w; reverse = true)
    (; run, magnet, light, sources, traces) = back
    (; ws, nsteps) = run
    every, dt = run.magnet.term.every, time_step(ws)
    a = start + (w - 1) * every
    b = min(a + every, nsteps)
    b % every == 0 && add_traces!(magnet, traces, b, nsteps)
    window_back!(magnet, run.cells[w], run.cells[w + 1], run.optical[w], a, b, si(ws.units, dt, Time()))
    set_window!(light, run.magnet, run.cells[w], magnet.by_energy, magnet.by_field, b; reverse)
    take_light_back!(light, run.record, start, a, b, (ws, phase, info) -> foreach(c -> add_products!(c, ws, phase, info), sources))
    add_turn!(magnet, magnetization_slopes(light), run.cells[w])
    return nothing
end

"Take the way back through step n of a SpinRun stretch starting at `start`."
function take_spin_step_back!(back::WayBack{<:SpinRun,<:LLGBack,<:YeeLightBack}, start, n; reverse = true)
    (; run, magnet, light, sources, traces) = back
    (; ws, nsteps, step0) = run
    dt = time_step(ws)
    dt_si = si(ws.units, dt, Time())
    k = n - start + 1
    set_spin_step!(light, run.m[k], reverse)
    watch(w, phase, info) = foreach(c -> add_products!(c, w, phase, info), sources)
    on_H(w) = begin
        add_traces!(magnet, traces, n + 1, nsteps)
        spin_step_back!(magnet, w.H, run.m[k], run.applied[k], run.optical[k], step0 + n + 1, dt_si)
        add_turn!(magnet, magnetization_slopes(light), run.m[k])
    end
    step_back!(light, run.record, k, StepInfo(n, n * dt, dt), watch; on_H)
    set_spin_field!(light, magnet.by_field)
    return nothing
end

function take_spin_step_back!(back::WayBack{<:SpinRun,<:LLGBack,<:MeshLightBack}, start, n; reverse = true)
    (; run, magnet, light, sources, traces) = back
    (; ws, nsteps, step0) = run
    dt = time_step(ws)
    dt_si = si(ws.units, dt, Time())
    k = n - start + 1
    add_traces!(magnet, traces, n + 1, nsteps)
    spin_step_back!(magnet, light.ws.q, run.m[k], run.applied[k], run.optical[k], step0 + n + 1, dt_si)
    watch(w, phase, info) = foreach(c -> add_products!(c, w, phase, info), sources)
    take_spin_light_back!(light, run.record, start, n, run.m[k], magnet.by_field, watch; reverse, stage_start = run.stage_start[])
    add_turn!(magnet, magnetization_slopes(light), run.m[k])
    return nothing
end

"Give back the memory of the record, a large part of the device's. The run cannot be used for a way back after that."
function give_back!(run::Union{SwitchingRun,SpinRun})
    release(x) = x === nothing || KernelAbstractions.unsafe_free!(x)
    release(run.record.currents)
    release(run.record.field)
    foreach(release, run.optical)
    if run isa SpinRun
        foreach(release, run.m)
        foreach(release, run.applied)
        empty!(run.sub_copies)
    else
        foreach(release, run.cells)
    end
    return nothing
end

"Add the derivatives of the objective by the parameters to `gradient`, given those by the results of a run (`slopes`)."
function go_back!(gradient, run::SwitchingRun, seen, slopes, sides, settings, options; reverse)
    (; ws, starts, nsteps) = run
    back = WayBack(run, seen, slopes, sides, gradient, settings, options; reverse)
    for i in length(starts):-1:1
        if i < length(starts)
            restore!(run.state, run.copies[i])
            run_stretch!(run, i, repeated_step!)
        end
        foreach(w -> take_back!(back, starts[i], w; reverse), cld(stretch_end(run, i) - starts[i], run.magnet.term.every):-1:1)
    end
    add_traces!(back.magnet, back.traces, 0, nsteps)
    add_magnet_changes!(gradient, back.magnet, ws)
    foreach(c -> gradient[c.p] += total_change(c), back.sources)
    return nothing
end

function go_back!(gradient, run::SpinRun, seen, slopes, sides, settings, options; reverse)
    (; ws, starts, nsteps) = run
    back = WayBack(run, seen, slopes, sides, gradient, settings, options; reverse)
    for i in length(starts):-1:1
        if i < length(starts)
            restore!(run.state, run.copies[i])
            run_stretch!(run, i, repeated_step!)
        end
        stop = stretch_end(run, i)
        for n in stop-1:-1:starts[i]
            ensure_stage_currents!(run, starts[i], stop, n)
            take_spin_step_back!(back, starts[i], n; reverse)
        end
    end
    add_traces!(back.magnet, back.traces, 0, nsteps)
    if back.magnet.μ_last !== nothing
        back.magnet.kernels.flush_last!(back.light.ws.H, back.magnet.μ_last, back.magnet.state.coupling.site; ndrange = length(back.magnet.μ_last))
    end
    add_magnet_changes!(gradient, back.magnet, ws)
    foreach(c -> gradient[c.p] += total_change(c), back.sources)
    return nothing
end
