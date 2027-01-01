"""
    discretize(model, settings::YeeFDTD; backend = CPU(), precision = Float64Precision(),
               units = OpticalUnits(), verbose = true, ranks = nothing, split = nothing) -> workspace

Place `model` on a Yee grid: build the grid, check every term and monitor, transfer the
scene to the grid, order the terms by their couplings, instantiate them in internal units on
`backend`, and print a preflight summary, which `verbose = false` suppresses. A warning is
issued if the arrays occupy more than 95 % of the free memory of the device, or if a curved
metal surface crosses the cells (see [`VolumeAverage`](@ref)). The simulation itself is
started with [`step!`](@ref) or [`solve!`](@ref).

With `ranks = mpi_ranks()`, several processes share the run ([`mpi_ranks`](@ref)). All of them have to call the same functions in
the same order, and each stores and advances one part of the grid. `split = (2, 2, 1)` divides it into 2 × 2 × 1 parts; by
default, the division minimizes the exchange between the ranks. `results` returns the results of the complete run on every rank,
and `fields` the fields in its own part.
"""
function discretize(model::MaxwellModel{<:Scene{N}}, settings::YeeFDTD; backend = CPU(),
                    precision::PrecisionPolicy = Float64Precision(), units::OpticalUnits = OpticalUnits(),
                    verbose::Bool = true, ranks::Union{Nothing,Ranks} = nothing, split = nothing) where {N}
    return with_one_voice(() -> yee_workspace(model, settings, backend, precision, units, verbose, ranks, split), ranks)
end

function yee_workspace(model::MaxwellModel{<:Scene{N}}, settings, backend, precision, units, verbose, ranks, split) where {N}
    split === nothing || ranks !== nothing || throw(ArgumentError("split needs ranks, for example ranks = mpi_ranks()"))
    free = free_memory(backend)           # before anything is put on the device
    grid = yee_grid(model.scene, settings, units, periodic_axes(model, Val(N)), bloch_vector(model, units))
    settings.whole_cell_metals || warn_curved_metal(model.scene, grid)
    given = model
    scene = settings.whole_cell_metals ? whole_cell_scene(model.scene, grid) : model.scene
    model = MaxwellModel(scene, model.terms, model.sources, model.boundaries, model.monitors)
    terms = all_terms(model)
    for t in terms
        validate_term(t, model, grid)
    end
    for m in model.monitors
        validate_monitor(m, model, grid)
    end
    if ranks !== nothing
        check_ranks(model)
        grid = rank_grid(grid, ranks, split, needs_upper_ghosts(settings, terms) ? 1 : 0, settings, given)
    end
    raster = rasterize(scene, grid; normals = settings.subpixel isa AnisotropicSubpixel)
    # A shape completely outside the grid or hidden by another material has no active sites.
    if any(is_gyrotropic, raster.media) || !any(t -> t isa DispersivePoles, terms) && any(is_dispersive, raster.media)
        active = falses(length(raster.media))
        for id in raster.pure
            iszero(id) || (active[id] = true)
        end
        active[raster.mixed_id] .= true
        active = any_rank(ranks, active)
        check_pole_terms(terms, raster.media[active])
    end
    T = field_type(precision)
    material = YeeMaterial(raster, grid, backend, T, settings.subpixel)
    check_stability(raster, material, settings)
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

    field() = device_zeros(backend, field_number(model, precision), array_size(grid)..., 3)
    ws = YeeWorkspace(model, grid, raster, material, units, precision, backend, field(), field(),
                      Tuple(states), [term_name(t) for t in ordered], schedule, monitors, coupling, 0, 0.0)
    foreach(s -> check_time_step(s, ws), ws.states)
    verbose && preflight(is_first(ranks) ? stdout : devnull, ws, settings, free)
    warn_memory(ws, free)
    return ws
end

"Whether a rank needs a ghost cell above its own ones, for sites whose neighbours lie there: those of an ε̃∞⁻¹ or of a gyrotropy."
needs_upper_ghosts(settings, terms) = settings.subpixel isa AnisotropicSubpixel || any(t -> t isa VoigtGyrotropy, terms)

"The (state, clock) pairs of the terms that run in `phase`, in execution order."
phase_entries(phase, terms, states) =
    Tuple((states[j], clock(terms[j])) for j in eachindex(terms) if phase in acts_on(terms[j]) && runs_at(states[j], phase))

"""
    stability_limit(raster, material) -> (courant, reason)

The largest stable courant number: √(min ε∞) over the media, and with smoothed interfaces
also 1/√λmax of ε̃∞⁻¹ ([`tensor_spectrum`](@ref)), which must be positive definite.
"""
function stability_limit(r::Raster, material::YeeMaterial)
    ε_min = minimum(m.eps_inf for m in r.media)
    limit, reason = sqrt(ε_min), "where ε∞ = $ε_min"
    t = material.tensor
    if t !== nothing
        λmin, λmax = tensor_spectrum(t)
        λmin > 0 || throw(ArgumentError("the smoothed ε∞ is not positive definite (smallest eigenvalue of " *
                                        "ε̃∞⁻¹: $λmin); use subpixel = VolumeAverage()"))
        1 / sqrt(λmax) < limit && ((limit, reason) = (1 / sqrt(λmax), "at the smoothed interfaces"))
    end
    return limit, reason
end

function check_stability(r::Raster, material::YeeMaterial, settings::YeeFDTD)
    limit, reason = stability_limit(r, material)
    settings.courant ≤ limit || throw(ArgumentError(
        "courant = $(settings.courant) is unstable $reason; use courant ≤ $(floor(limit; digits = 4))"))
    return nothing
end
