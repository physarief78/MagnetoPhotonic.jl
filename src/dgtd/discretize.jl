"""
    supports_dg(term_or_monitor) -> Bool

Whether [`NodalDGTD`](@ref) can run the term or monitor. At this stage: `LinearMaxwell`,
`DispersivePoles`, `PlaneWavePulse` with a total-field box, `CPML` and `FieldTrace`.
"""
supports_dg(x) = false

"""
    dg_local(state) -> view or nothing

For a term that acts node by node within each element, a view of its arrays that the
element kernels of `LinearMaxwell` apply on the CPU ([`ElementKernels`](@ref)), with a
method of `local_rates!`; `nothing` for the other terms.
"""
dg_local(state) = nothing

"""
    discretize(model, settings::NodalDGTD; backend = CPU(), precision = Float64Precision(),
               units = OpticalUnits(), verbose = true) -> workspace

Put a 2D `model` on the triangles of `settings.mesh`: curve the edges on circles, check
that the mesh follows the interfaces, check every term and monitor, instantiate them in
execution order on `backend`, and print a preflight summary. The fields are Eˣ, Eʸ and Hᶻ.
"""
function discretize(model::MaxwellModel{<:Scene{2}}, settings::NodalDGTD; backend = CPU(),
                    precision::PrecisionPolicy = Float64Precision(), units::OpticalUnits = OpticalUnits(),
                    verbose::Bool = true)
    free = free_memory(backend)
    mesh = dg_mesh(model.scene, settings, units)
    terms = all_terms(model)
    for t in terms
        supports_dg(t) || throw(ArgumentError("$(term_name(t)) is not available with NodalDGTD yet"))
        clock(t) isa EveryStep || throw(ArgumentError("NodalDGTD runs every term at every stage; $(term_name(t)) has $(clock(t))"))
        validate_term(t, model, mesh)
    end
    for m in model.monitors
        supports_dg(m) || throw(ArgumentError("the monitor $(nameof(typeof(m))) is not available with NodalDGTD yet"))
        validate_monitor(m, model, mesh)
    end
    order = execution_order(model)
    ordered = [terms[i] for i in order]
    states = Any[]
    ctx = (; mesh, units, precision, backend, model, terms = ordered, states,
           coupling = Dict{Symbol,Any}(), providers = Dict{Symbol,Any}())
    for term in ordered
        state = instantiate_term(term, mesh, ctx)
        for (name, array) in pairs(provided(state))
            ctx.coupling[name] = array
            ctx.providers[name] = state
        end
        push!(states, state)
    end
    layout = dg_layout(backend)
    fused = layout isa ElementKernels
    schedule = Tuple(s for s in states if runs_at(s, RKStage()) && !(fused && dg_local(s) !== nothing))
    locals = fused ? Tuple(dg_local(s) for s in states if dg_local(s) !== nothing) : ()
    monitors = map(m -> instantiate_monitor(m, mesh, ctx), model.monitors)
    names = sort!(collect(keys(ctx.coupling)))
    coupling = NamedTuple{Tuple(names)}(Tuple(ctx.coupling[name] for name in names))
    T = field_type(precision)
    dims = (mesh.npad, 3, nelements(mesh))
    ws = DGWorkspace(model, mesh, units, precision, backend, layout, device_zeros(backend, T, dims...),
                     device_zeros(backend, T, dims...), Tuple(states),
                     [term_name(t) for t in ordered], schedule, locals, monitors, coupling, rk_update!(backend), 0, 0.0)
    verbose && preflight(stdout, ws, settings, free)
    warn_memory(ws, free)
    return ws
end

discretize(model::MaxwellModel{<:Scene{N}}, ::NodalDGTD; kwargs...) where {N} =
    throw(ArgumentError("NodalDGTD works in 2D scenes so far; this scene is $(N)D"))

supports_dg(::LinearMaxwell) = true
supports_dg(::DispersivePoles) = true
supports_dg(::PlaneWavePulse) = true
supports_dg(::CPML) = true
supports_dg(::FieldTrace) = true
