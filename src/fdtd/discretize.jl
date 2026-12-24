"""
    discretize(model, settings::YeeFDTD; backend = CPU(), precision = Float64Precision(),
               units = OpticalUnits(), verbose = true) -> workspace

Put `model` on a Yee grid: build the grid, check every term and monitor, paint the scene
onto the grid, order the terms by their couplings, instantiate them in internal units on
`backend`, and print a preflight summary (`verbose = false` silences it). It warns when
the arrays take more than 95 % of the memory the device had free, and when a curved metal
crosses the cells (see [`VolumeAverage`](@ref)). Nothing runs yet; see [`step!`](@ref) and
[`solve!`](@ref).
"""
function discretize(model::MaxwellModel{<:Scene{N}}, settings::YeeFDTD; backend = CPU(),
                    precision::PrecisionPolicy = Float64Precision(), units::OpticalUnits = OpticalUnits(),
                    verbose::Bool = true) where {N}
    free = free_memory(backend)           # before anything is put on the device
    scene = model.scene
    grid = yee_grid(scene, settings, units, periodic_axes(model, Val(N)), bloch_vector(model, units))
    terms = all_terms(model)
    for t in terms
        validate_term(t, model, grid)
    end
    for m in model.monitors
        validate_monitor(m, model, grid)
    end
    warn_curved_metal(scene)
    raster = rasterize(scene, grid; normals = settings.subpixel isa AnisotropicSubpixel)
    # A shape completely outside the grid or hidden by another material has no active sites.
    if any(is_gyrotropic, raster.media) || !any(t -> t isa DispersivePoles, terms) && any(is_dispersive, raster.media)
        active = falses(length(raster.media))
        for id in raster.pure
            iszero(id) || (active[id] = true)
        end
        active[raster.mixed_id] .= true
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
    verbose && preflight(stdout, ws, settings, free)
    warn_memory(ws, free)
    return ws
end

"Warn when a curved shape is a metal, a medium with a `Drude` pole: see `VolumeAverage`."
function warn_curved_metal(scene)
    metals = unique(s.medium.name for s in scene.shapes if !is_boxlike(s) && any(p -> p isa Drude, s.medium.poles))
    isempty(metals) || @warn "The curved surface of $(join(metals, ", ")) crosses Yee cells, which then mix metal with its " *
                             "surroundings and absorb too much, up to several times for a metal with low loss. Use NodalDGTD, " *
                             "or build the shape from boxes of whole cells; see VolumeAverage."
    return nothing
end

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
