"""
    discretize(model, settings::YeeFDTD; backend = CPU(), precision = Float64Precision(),
               units = OpticalUnits(), verbose = true) -> workspace

Put `model` on a Yee grid: build the grid, check every term and monitor, paint the scene
onto the grid, order the terms by their couplings, instantiate them in internal units on
`backend`, and print a preflight summary (`verbose = false` silences it). Nothing runs
yet; see [`step!`](@ref) and [`solve!`](@ref).
"""
function discretize(model::MaxwellModel{<:Scene{N}}, settings::YeeFDTD; backend = CPU(),
                    precision::PrecisionPolicy = Float64Precision(), units::OpticalUnits = OpticalUnits(),
                    verbose::Bool = true) where {N}
    scene = model.scene
    grid = yee_grid(scene, settings, units, periodic_axes(model, Val(N)))
    terms = all_terms(model)
    for t in terms
        validate_term(t, model, grid)
    end
    for m in model.monitors
        validate_monitor(m, model, grid)
    end
    raster = rasterize(scene, grid)
    check_stability(raster, settings)
    T = field_type(precision)
    material = YeeMaterial(raster, backend, T)
    order = execution_order(model)

    ordered = [terms[i] for i in order]
    states = Any[]                        # filled in execution order; monitors see them all
    ctx = (; grid, raster, material, units, precision, backend, model, terms = ordered, states,
           coupling = Dict{Symbol,Any}(), providers = Dict{Symbol,Any}())
    for term in ordered
        state = instantiate_term(term, grid, ctx)
        for (name, array) in pairs(provided(state))
            ctx.coupling[name] = array
            ctx.providers[name] = state
        end
        push!(states, state)
    end
    schedule = (H = phase_entries(HStep(), ordered, states),
                E = phase_entries(EStep(), ordered, states),
                End = phase_entries(EndStep(), ordered, states))
    monitors = map(m -> instantiate_monitor(m, grid, ctx), model.monitors)
    names = sort!(collect(keys(ctx.coupling)))
    coupling = NamedTuple{Tuple(names)}(Tuple(ctx.coupling[name] for name in names))

    sizes = (array_size(grid)..., 3)
    ws = YeeWorkspace(model, grid, raster, material, units, precision, backend,
                      device_zeros(backend, T, sizes...), device_zeros(backend, T, sizes...),
                      Tuple(states), [term_name(t) for t in ordered], schedule, monitors, coupling, 0, 0.0)
    verbose && preflight(stdout, ws, settings)
    return ws
end

"The (state, clock) pairs of the terms that run in `phase`, in execution order."
phase_entries(phase, terms, states) =
    Tuple((states[j], clock(terms[j])) for j in eachindex(terms) if phase in acts_on(terms[j]))

function check_stability(r::Raster, settings::YeeFDTD)
    ε_min = minimum(m.eps_inf for m in r.media)
    settings.courant ≤ sqrt(ε_min) || throw(ArgumentError(
        "courant = $(settings.courant) is unstable where ε∞ = $ε_min; use courant ≤ $(sqrt(ε_min))"))
    return nothing
end
