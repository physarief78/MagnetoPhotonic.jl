"""
    discretize(model, settings::YeeFDTD; backend = CPU(), precision = Float64Precision(),
               units = OpticalUnits(), verbose = true) -> workspace

Put `model` on a Yee grid: check every term and monitor, paint the scene onto the grid,
order the terms by their couplings, instantiate them in internal units on `backend`, and
print a preflight summary (`verbose = false` silences it). Nothing runs yet; see
[`step!`](@ref) and [`solve!`](@ref).
"""
function discretize(model::MaxwellModel{Scene1D}, settings::YeeFDTD; backend = CPU(),
                    precision::PrecisionPolicy = Float64Precision(), units::OpticalUnits = OpticalUnits(),
                    verbose::Bool = true)
    scene = model.scene
    grid = yee_grid(scene, settings, units)
    terms = all_terms(model)
    for t in terms
        validate_term(t, model, settings)
    end
    for m in model.monitors
        validate_monitor(m, model, settings)
    end
    raster = rasterize(scene, grid)
    check_stability(raster, settings)
    order = execution_order(terms)

    ctx = (; grid, raster, units, precision, backend, model,
           coupling = Dict{Symbol,Any}(), providers = Dict{Symbol,Any}())
    states = Any[]
    for i in order
        state = instantiate_term(terms[i], grid, ctx)
        for (name, array) in pairs(provided(state))
            ctx.coupling[name] = array
            ctx.providers[name] = state
        end
        push!(states, state)
    end
    ordered = [terms[i] for i in order]
    schedule = (H = phase_entries(HStep(), ordered, states),
                E = phase_entries(EStep(), ordered, states),
                End = phase_entries(EndStep(), ordered, states))
    monitors = map(m -> instantiate_monitor(m, grid, ctx), model.monitors)
    names = sort!(collect(keys(ctx.coupling)))
    coupling = NamedTuple{Tuple(names)}(Tuple(ctx.coupling[name] for name in names))

    T = field_type(precision)
    ws = YeeWorkspace1D(model, grid, raster, units, precision, backend,
                        device_zeros(backend, T, grid.nx + 1), device_zeros(backend, T, grid.nx),
                        Tuple(states), [term_name(t) for t in ordered], schedule, monitors, coupling, 0, 0.0)
    verbose && preflight(stdout, ws, settings)
    return ws
end

"The (state, clock) pairs of the terms that run in `phase`, in execution order."
phase_entries(phase, terms, states) =
    Tuple((states[j], clock(terms[j])) for j in eachindex(terms) if phase in acts_on(terms[j]))

function yee_grid(scene::Scene1D, settings::YeeFDTD, units::OpticalUnits)
    nx = round(Int, scene.length / settings.dx)
    abs(nx * settings.dx - scene.length) ≤ 1e-9 * scene.length || throw(ArgumentError(
        "the scene length $(scene.length) m must be a whole number of cells of dx = $(settings.dx) m"))
    dx = internal(units, scene.length / nx, Length())
    return YeeGrid1D(nx, dx, settings.courant * dx)
end

function check_stability(raster::Raster1D, settings::YeeFDTD)
    ε_min = minimum(raster.eps_inf)
    settings.courant ≤ sqrt(ε_min) || throw(ArgumentError(
        "courant = $(settings.courant) is unstable where ε∞ = $ε_min; use courant ≤ $(sqrt(ε_min))"))
    return nothing
end
