# Derivatives of a result by the numbers of the light and of the magnet, for a run in which the light changes the magnet.
#
# The run is a chain of steps: some of the light, one window of the magnet, some of the light, …. Its derivatives go back through the same chain from its end. The magnet
# takes its windows backwards cell by cell (design/magnet_back.jl), and the light takes its steps backwards through the magnet as it was (design/light_back.jl). Both
# need the states in between. The run keeps them for a stretch of steps, as many as fit into the memory of the device, and copies its whole state to the host at the start
# of each stretch. The way back repeats one stretch after the other from these copies, so it costs one more run at most, whatever the number of stretches.

# What an objective can be differentiated by: all numbers of these two monitors.
spectra(::MagnetTraceState, r) = NamedTuple{TRACE_NAMES}(r)
spectra(::MagnetSnapshotState, r) = NamedTuple{SNAPSHOT_NAMES}(r)
const SNAPSHOT_NAMES = (:Te, :Tl, :Ts_TM, :Ts_RE, :m_TM, :m_RE, :m, :absorbed, :lost)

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
                                     "Ferrimagnet and the strength of an InverseFaradayTorque can depend on the parameters"))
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
        s isa FourTemperatureLLB || continue
        g, h = s.magnet, t.magnet
        g.curie_temperature == h.curie_temperature && g.switching == h.switching ||
            keep("the Curie temperature or the switching rule of the Ferrimagnet, with which the model jumps")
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
fixed_part(t::InverseFaradayTorque) = (t.medium, t.wavelength)

changes_magnet(model) = any(t -> t isa FourTemperatureLLB, all_terms(model))

function check_switching(model)
    for t in all_terms(model)
        t isa DynamicLLG && throw(ArgumentError("design_gradient does not take a DynamicLLG yet, whose cells act on each other"))
        t isa FourTemperatureLLB || continue
        t.smooth || throw(ArgumentError("the FourTemperatureLLB jumps at the thresholds of its model, so its results have no derivatives: give it smooth = true"))
        any(law -> law isa CriticalPoint, t.medium.poles) &&
            throw(ArgumentError("design_gradient does not take a magnet with a CriticalPoint yet; use Drude and Lorentz poles for $(t.medium)"))
    end
    changes_magnet(model) || throw(ArgumentError("the models of design_gradient need a FourTemperatureLLB each"))
    foreach(t -> t isa Union{FourTemperatureLLB,LiveGyrotropy,InverseFaradayTorque} || reversed_term(t), (model.terms..., model.boundaries...))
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

function SwitchingRun(model, settings, tstop, options, stretch)
    check_switching(model)
    check_solver(settings)
    ws = discretize(model, settings; options...)
    collect_memory(options.backend)
    magnet, state = magnet_of(ws.states), RunState(ws)
    check_magnet_place(ws, magnet)
    (; every) = magnet.term
    nsteps = steps_until(ws, tstop)
    nsteps > 0 || throw(ArgumentError("design_gradient needs a tstop later than 0"))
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

function watched_step!(ws, n)
    step!(ws)
    n % 1024 == 0 && check_finite(ws)
    return nothing
end
repeated_step!(ws, n) = (step_unwatched!(ws); nothing)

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
function stretch_length(ws, magnet, state, options)
    (; every, medium) = magnet.term
    free = something(free_memory(options.backend), 0.5 * Sys.free_memory())
    cells = length(magnet.cells) * (sizeof(eltype(magnet.cells)) + 3 * sizeof(field_type(options.precision)))
    window = every * level_size(ws, medium) + cells
    return max(1, floor(Int, RECORD_SHARE * max(0.0, free - state) / window)) * every
end

"Warn if the magnet reaches into an absorbing layer of a Yee grid, in which the light that goes back is another one."
function check_magnet_place(ws::YeeWorkspace{N}, magnet) where {N}
    (; grid, model) = ws
    places = magnet_entries(ws, magnet.term.medium).place
    for a in 1:N
        x = [(ax = grid.axes[a]; I[4] == a ? (ax.nodes_si[I[a]] + ax.nodes_si[I[a] + 1]) / 2 : ax.nodes_si[I[a]]) for I in places]
        any(x -> inside_cpml(model, grid, a, x), extrema(x)) && @warn "The magnet reaches into the CPML along :$(AXIS_NAMES[a]). " *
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

The value of an objective and its derivatives by parameters θ of the light and of the magnet, for a run in which a pulse heats and switches the magnet of a
[`FourTemperatureLLB`](@ref):

```julia
model(θ) = MaxwellModel(scene;
    terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(), FourTemperatureLLB(gdfeco; easy_axis = :x, smooth = true)),
    sources = (PlaneWavePulse(; wavelength = 800e-9, duration = θ.duration, amplitude = θ.amplitude, position = 0.3e-6),),
    boundaries, monitors = (; final = MagnetSnapshot(after = 1e-12)))
(; value, gradient) = design_gradient(r -> r.final.m_TM[1, 1], model, (amplitude = 2.6e8, duration = 50e-15), YeeFDTD(dx = 2e-9); tstop = 300e-15)
```

`model(θ)` returns the [`MaxwellModel`](@ref), or a tuple of models, for parameters θ: a number, an array, or a tuple or named tuple of them. They may set the numbers
of the sources, those of the [`Ferrimagnet`](@ref) but its Curie temperature, and the strength of an [`InverseFaradayTorque`](@ref). The rest of the model stays the same.
`gradient` has the form of θ. The objective `f` takes the results of the monitors, and may use all numbers of a [`MagnetTrace`](@ref) and of a [`MagnetSnapshot`](@ref).

The derivatives go back through all steps of the run. The Maxwell equations do it by reciprocity: light with the magnetization reversed, which the magnet drives in the places and at the
times at which it took heat. For the equations of the magnet, each cell takes its steps again with numbers that carry their derivatives. So the gradient is that of
the numbers which the run returns, to about nine digits, and there is no light `unsettled` at `tstop`. The magnet needs `smooth = true`.

A gradient takes the time of two to three runs with any number of parameters of the light, and a little more for each constant of the magnet. A magnet of many cells costs more: on a
graphics card that is slow in `Float64` (RTX 3050), four runs with 1,800 cells and seven with 14,400, and 0.4 and 0.8 runs for each constant. The light that goes back takes the memory
of a second run, and the record of the run up to 40 % of what is free then.

Some picoseconds after a pulse a cell has either switched or not. So the late mean of m over many cells is nearly a staircase: its derivative comes from the few cells that are close to
their threshold just then, and says little about larger changes of the pulse. Temperatures, or m soon after the pulse, change more evenly.

The models for θ ± 10⁻⁶|θ| give the changes in the sources and magnetic constants. Supply `steps` for other increments or when a parameter is zero.
Match the structure of θ, including field names and array sizes. The two perturbed values must be finite and distinct in Float64.
Keep the initial magnetic configuration fixed, including any function that selects the initial orientation.
"""
function design_gradient(f, model, θ, settings::YeeFDTD; tstop, steps = nothing, backend = CPU(), precision::PrecisionPolicy = Float64Precision(),
                         units::OpticalUnits = OpticalUnits(), verbose::Bool = false)
    return switching_gradient(f, model, θ, settings; tstop, steps, options = (; backend, precision, units, verbose))
end

"""
The work of [`design_gradient`](@ref) for a magnet that changes. `stretch` sets the number of steps that the record holds. Without `reverse` the light that goes back
sees m and k as they are, which is wrong.
"""
function switching_gradient(f, model, θ, settings; tstop, steps, options, stretch = nothing, reverse = true)
    check_design_time(tstop)
    x = parameters(θ)
    isempty(x) && throw(ArgumentError("design_gradient needs a parameter"))
    models = design_models(model, θ)
    here = models(x)
    any(changes_magnet, here) || throw(ArgumentError(
        "the derivatives by shapes need a mesh that follows them: use NodalDGTD, or a DesignRegion on the Yee grid. Those by the light need a magnet that it changes, a FourTemperatureLLB"))
    widths = steps === nothing ? nothing : matching_parameters(θ, steps, "the steps of design_gradient")
    sides = parameter_sides(models, x, widths)
    runs = map(m -> SwitchingRun(m, settings, tstop, options, stretch), here)
    seen = map(objective_view, runs)
    value, slopes = objective_slopes(f, seen)
    gradient = zeros(length(x))
    for i in eachindex(runs)
        beside_ = [(; s.p, s.width, models = map(m -> m[i], s.models)) for s in sides]
        go_back!(gradient, runs[i], seen[i], slopes[i], beside_, settings, options; reverse)
        give_back!(runs[i])
    end
    all(isfinite, gradient) || throw(ArgumentError("design_gradient produced a nonfinite switching gradient"))
    return (; value, gradient = with_parameters(θ, gradient), unsettled = 0.0, results = map(r -> r.results, seen))
end

"What the objective needs of a run. It can use the monitors of the magnet only."
function objective_view(run::SwitchingRun)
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
function WayBack(run::SwitchingRun, seen, slopes, sides, gradient, settings, options; reverse)
    (; ws, magnet, nsteps) = run
    way = MagnetBack(ws, magnet, sides)
    of(kind) = [(seen.monitors[k], slopes[monitor_name(k)]) for k in keys(seen.monitors) if seen.monitors[k] isa kind]
    final = magnetic_state(ws)
    foreach(((s, d),) -> add_snapshot!(way, gradient, final, s, d, ws.backend), of(MagnetSnapshotState))
    return WayBack(run, way, light_back(run.model, ws, nsteps, settings, options; reverse), Tuple(source_changes(ws, sides, nsteps)), Tuple(of(MagnetTraceState)))
end

"Take the way back through window w of a stretch that starts with the step `start` and whose record the run holds."
function take_back!(back::WayBack, start, w; reverse = true)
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

"Give back the memory of the record, a large part of the device's. The run cannot be used for a way back after that."
function give_back!(run::SwitchingRun)
    (; currents, field) = run.record
    foreach(x -> x === nothing || KernelAbstractions.unsafe_free!(x), (currents, field, run.cells..., run.optical...))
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
