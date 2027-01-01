"""
    supports_dg(term_or_monitor) -> Bool

Whether [`NodalDGTD`](@ref) can run the term or monitor. It cannot run `MurBoundary`, nor a
term or monitor of your own unless you add a method here.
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
    dg_active_elements(state, K) -> Vector{Int32}

Host list of element indices touched by a non-Maxwell DG term. Used on 3D GPUs so bulk
elements without local terms write `q_next` directly inside `LinearMaxwell`. Any custom
term that does not specialize this defaults to all elements `1:K`.
"""
dg_active_elements(state, K::Int) = Int32.(1:K)
dg_started_mask(state) = 0x01
supports_starts_stage(state) = false
set_starts_stage!(state, ::Bool) = nothing

"Check every term and every monitor of a model against its mesh."
function check_dg_model(model, mesh)
    terms = all_terms(model)
    check_pole_terms(terms, mesh_media(mesh))
    for t in terms
        supports_dg(t) || throw(ArgumentError("$(term_name(t)) is not available with NodalDGTD yet"))
        clock(t) isa EveryStep || !runs_in_stages(t) ||
            throw(ArgumentError("NodalDGTD runs $(term_name(t)) at every stage, but it has $(clock(t))"))
        validate_term(t, model, mesh)
    end
    for m in model.monitors
        supports_dg(m) || throw(ArgumentError("the monitor $(nameof(typeof(m))) is not available with NodalDGTD yet"))
        validate_monitor(m, model, mesh)
    end
    for t in terms, need in needs(t)
        need_name(need) === :absorbed_power && any(x -> x isa DispersivePoles, terms) &&
            throw(ArgumentError("DispersivePoles supplies absorbed_power on Yee grids only"))
    end
    return nothing
end

"""
A workspace for a model on its mesh. With a [`RefinementPolicy`](@ref) `refinement` is its [`Refinement`](@ref) and `place` has the `tree`, the `first_mesh`
and the `leaves` that are the elements of `mesh`. `transposed` layers are for the second run of [`design_gradient`](@ref). On several ranks `mesh` is the
part of this one.
"""
function _build_dg_workspace(model, mesh, settings, backend, precision, units, verbose, free; report = true, levels = nothing,
                             refinement = nothing, place = nothing, transposed = false)
    terms = all_terms(model)
    order = execution_order(model)
    # The film comes last in every stage. The terms that wait for the end of the step follow it.
    ordered = AbstractTerm[terms[i] for i in order if runs_in_stages(terms[i])]
    mesh.film === nothing || push!(ordered, settings.film)
    append!(ordered, terms[i] for i in order if !runs_in_stages(terms[i]))
    layout = dg_layout(backend)
    # Instantiate the terms in execution order. On a 3D GPU the stage schedule and the
    # `has_local` mask of LinearMaxwell are set afterwards, once every term's elements are known.
    states = Any[]
    ctx = (; mesh, units, precision, backend, model, terms = ordered, states, local_steps = levels !== nothing, place,
           coupling = Dict{Symbol,Any}(), providers = Dict{Symbol,Any}())
    for term in ordered
        state = instantiate_term(term, mesh, ctx)
        transposed && (state = transposed_state(state, mesh, field_type(precision), backend))
        for (name, array) in pairs(provided(state))
            ctx.coupling[name] = array
            ctx.providers[name] = state
        end
        push!(states, state)
    end
    fused = layout isa ElementKernels
    schedule = Tuple(s for (s, t) in zip(states, ordered) if runs_in_stages(t) && runs_at(s, RKStage()) && !(fused && dg_local(s) !== nothing))
    ends = Tuple((s, clock(t)) for (s, t) in zip(states, ordered) if !runs_in_stages(t) && runs_at(s, EndStep()))
    locals = fused ? Tuple(dg_local(s) for s in states if dg_local(s) !== nothing) : ()
    monitors = map(m -> instantiate_monitor(m, mesh, ctx), model.monitors)
    names = sort!(collect(keys(ctx.coupling)))
    coupling = NamedTuple{Tuple(names)}(Tuple(ctx.coupling[name] for name in names))
    T = field_type(precision)
    K = nelements(mesh)
    field(columns = K + nghosts(mesh)) = device_zeros(backend, T, mesh.npad, ncomponents(mesh), columns)
    started = falses(K)                                    # the elements in which another term runs before the Maxwell term
    pingpong = mesh isa DGMesh3D && layout isa NodeKernels && levels === nothing
    places = levels === nothing ? (; fields = K + nghosts(mesh), integrals = K) : neighbour_columns(mesh, levels_here(mesh, levels.level))
    q, res = field(places.fields), field(places.integrals)
    steps = levels === nothing ? nothing :
            LocalSteps(levels, mesh, states, layout, backend, T, places, any(samples_fields, monitors) || !isempty(ends) ? field() : similar(q, 0, 0, 0);
                       all_kinds = refinement !== nothing)
    if pingpong
        q_next = field()
        films = Any[s for s in schedule if s isa SheetFilmState]
        non_maxwell = [s for s in schedule if !(s isa Union{LinearMaxwellDG3DState,SheetFilmState})]
        touch = zeros(Int, K)
        mask_host = zeros(UInt8, K)
        for s in non_maxwell
            mbit = dg_started_mask(s)
            for k in dg_active_elements(s, K)
                touch[k] += 1
                mask_host[k] = mbit
            end
        end
        can_fuse = all(supports_starts_stage, non_maxwell) && all(≤(1), touch)
        if can_fuse
            # Every non-Maxwell term owns a disjoint subset of elements: run them first to
            # initialize `res`, then run LinearMaxwell last to finish `res` and write `q_next`
            # for all K elements in one pass (no separate rk_update_subset! launch).
            for s in non_maxwell
                set_starts_stage!(s, true)
            end
            states[1].fused_local[] = true
            copyto!(states[1].has_local, mask_host)
            started .= mask_host .!= 0
            foreach(s -> s.fused[] = true, films)          # a film adds its share to `res` and `q_next`
            schedule = Tuple(vcat(non_maxwell, Any[states[1]], films))
            local_elems_host = Int32[]
        else
            for s in films, k in dg_active_elements(s, K)
                touch[k] += 1
            end
            states[1].fused_local[] = false
            copyto!(states[1].has_local, UInt8.(touch .> 0))
            local_elems_host = Int32.(findall(>(0), touch))
        end
        local_elements = to_device(backend, local_elems_host)
        update! = rk_update_subset!(backend)
    else
        q_next = nothing
        local_elements = Int32[]
        update! = rk_update!(backend)
    end
    ghosts = mesh_halo(mesh, levels === nothing ? nothing : levels.level, places, T, backend)
    levels === nothing && layout isa NodeKernels && (ghosts = with_side_work(ghosts, states[1], mesh, started, backend))
    ws = DGWorkspace(model, mesh, units, precision, backend, layout, q, q_next, res, local_elements,
                     Tuple(states), [term_name(t) for t in ordered], schedule, ends, locals, monitors,
                     coupling, update!, ghosts, steps, refinement, 0, 0.0)
    if report
        prepare_refinement!(refinement, ws, free)
        foreach(s -> check_time_step(s, ws), ws.states)
        verbose && preflight(is_first(ranks_of(ws)) ? stdout : devnull, ws, settings, free)
        warn_memory(ws, free)
    end
    return ws
end

"""
    discretize(model, settings::NodalDGTD; backend = CPU(), precision = Float64Precision(),
               units = OpticalUnits(), verbose = true, ranks = nothing) -> workspace

Place a 2D `model` on a [`TriangleMesh`](@ref) or a 3D `model` on a [`TetrahedronMesh`](@ref): curve the sphere
interfaces, check conformity and media, validate and instantiate every term and monitor on `backend`, and print
a preflight summary. In 3D, the time step of [`RungeKutta`](@ref) is measured on the assembled operator
([`stable_time_step`](@ref)), which takes between a few seconds and a minute.

With `ranks = mpi_ranks()`, several processes share the run ([`mpi_ranks`](@ref)), and all of them have to call the same functions in the same order.
A Hilbert curve through the elements is divided into sections of approximately equal work, one for each rank. Each rank stores the fields of its own
elements only, whereas all ranks hold the whole mesh. `results` returns the results of the complete run on every rank, and `fields` the fields in its
own elements.
"""
discretize(model::MaxwellModel{<:Scene{2}}, settings::NodalDGTD{TriangleMesh}; kwargs...) = dg_discretize(model, settings; kwargs...)
discretize(model::MaxwellModel{<:Scene{3}}, settings::NodalDGTD{TetrahedronMesh}; kwargs...) = dg_discretize(model, settings; kwargs...)

function dg_discretize(model, settings; backend = CPU(), precision::PrecisionPolicy = Float64Precision(), units::OpticalUnits = OpticalUnits(),
                       verbose::Bool = true, ranks::Union{Nothing,Ranks} = nothing, split = nothing)
    split === nothing || throw(ArgumentError("split cuts a Yee grid into parts; NodalDGTD finds the parts of its mesh by itself"))
    return with_one_voice(() -> dg_workspace(model, settings, backend, precision, units, verbose, ranks), ranks)
end

"Check that several ranks can share a run on this mesh."
function check_mesh_ranks(::Ranks, model, mesh)
    check_ranks(model)
    mesh.film === nothing || throw(ArgumentError("SheetFilmGSTC does not run on several ranks yet: use VolumetricFilm"))
    return nothing
end
check_mesh_ranks(::Nothing, model, mesh) = nothing

function dg_workspace(model::MaxwellModel{<:Scene{2}}, settings::NodalDGTD{TriangleMesh}, backend, precision, units, verbose, ranks)
    refuse_design_region(model.scene)
    free = free_memory(backend)
    periodic = periodic_axes(model, Val(2))
    settings = resolve_films(settings, model.scene, periodic)
    settings.refinement === nothing || return adaptive_workspace(model, settings, units, backend, precision, verbose, free, periodic, ranks)
    mesh = dg_mesh(model.scene, settings, units; periodic)
    set_outer_boundary!(mesh, model, settings, units)
    mesh = bloch_mesh(mesh, model, units)
    check_mesh_ranks(ranks, model, mesh)
    check_dg_model(model, mesh)
    levels = plan_steps(settings.stepper, model, mesh, units, settings.courant)
    levels === nothing || return _build_dg_workspace(model, rank_mesh(with_levels(mesh, levels), model, units, ranks; levels), settings, backend, precision,
                                                     units, verbose, free; levels)
    limit = maxwell_step_limit(mesh)
    limits = dg_step_limits(model, mesh, units, limit, settings.courant, rk_method(mesh, precision))
    mesh = rank_mesh(with_time_step(mesh, limit, limits.dt), model, units, ranks)
    return _build_dg_workspace(model, mesh, settings, backend, precision, units, verbose, free)
end

"The settings with the film layers of the mesh filled, if they ask for a [`VolumetricFilm`](@ref)."
function resolve_films(settings::NodalDGTD, scene, periodic)
    settings.film isa VolumetricFilm || return settings
    mesh = fill_film_layers(settings.mesh, scene, settings.film, periodic)
    return with_mesh(settings, mesh; film = nothing)
end

"""
    set_outer_boundary!(mesh, model, settings, units)

Mark outer faces of `mesh`, and the outer edges of its films, absorbing (exterior index −1
instead of 0) as the `boundary` setting of [`NodalDGTD`](@ref) asks: all of them for
`:absorbing`, none for `:conductor`, and for `:auto` those behind an absorbing layer: faces
whose outward normal lies along an axis of a [`CPML`](@ref) (|n_a| > 1/2), and faces at or
beyond the inner radius of a [`SphericalPML`](@ref). The other outer faces stay conductors,
as the side walls of a waveguide must.
"""
function set_outer_boundary!(mesh, model, settings::NodalDGTD, units)
    b = settings.boundary
    b === :conductor && return mesh
    layers = [t for t in all_terms(model) if t isa CPML || t isa SphericalPML]
    b === :auto && isempty(layers) && return mesh
    D = dimension(mesh)
    Nfp = nface_nodes(mesh.ref)
    coords = coordinates(mesh)
    absorbs(centre, normal) = b === :absorbing || any(l -> behind_layer(l, centre, normal, D, units), layers)
    for k in 1:nelements(mesh), f in 1:D+1
        rows = (f - 1) * Nfp + 1:f * Nfp
        mesh.exterior[first(rows), k] == 0 || continue
        nodes = @view mesh.ref.face_nodes[:, f]
        centre = ntuple(a -> sum(coords[a][n, k] for n in nodes) / Nfp, D)
        normal = D == 2 ? (mesh.nx[f, k], mesh.ny[f, k]) : ntuple(a -> mesh.face_n[a, f, k], 3)
        absorbs(centre, normal) && (mesh.exterior[rows, k] .= -1)
    end
    film = mesh.film
    film === nothing && return mesh
    x, Ne = film_positions(mesh), nedge_nodes(film)
    for e in 1:length(film), s in 1:D
        rows = (s - 1) * Ne + 1:s * Ne
        film.exterior[first(rows), e] == 0 || continue
        centre = ntuple(a -> sum(x[a][n, e] for n in film.ref.edge_nodes[rows]) / Ne, D)
        normal = ntuple(a -> a == film.axis ? 0.0 : film.edge_normal[mod1(a - film.axis, 3), s, e], D)
        absorbs(centre, normal) && (film.exterior[rows, e] .= -1)
    end
    return mesh
end

behind_layer(l::CPML, centre, normal, D, units) = any(a -> abs(normal[a]) > 0.5, isempty(l.axes) ? (1:D) : l.axes)
function behind_layer(l::SphericalPML, centre, normal, D, units)
    r = sqrt(sum((centre[a] - internal(units, l.center[a], Length()))^2 for a in 1:D))
    return r ≥ internal(units, l.inner_radius, Length()) * (1 - 1e-9)
end

"""
Largest effective PML damping rate (internal units) of any CPML or SphericalPML in `model` on the
mesh `m`: where layers overlap, the sum of the two strongest.
"""
function pml_sigma_peak(model, m::AbstractDGMesh, units::OpticalUnits)
    smax = 0.0
    for t in all_terms(model)
        if t isa CPML
            index = layer_index(t, m, map(l -> internal(units, l, Length()), model.scene.size), units)
            walls = sort!([wall_sigma(t, units) / minimum(index[a]) for a in covered_axes(t, m)]; rev = true)
            smax = max(smax, sum(first(walls, 2)) + internal(units, t.alpha, Rate()))
        elseif t isa SphericalPML
            smax = max(smax, wall_sigma(t, units) / layer_index(t, m, units) + internal(units, t.alpha, Rate()))
        end
    end
    return smax
end

function dg_workspace(model::MaxwellModel{<:Scene{3}}, settings::NodalDGTD{TetrahedronMesh}, backend, precision, units, verbose, ranks)
    refuse_design_region(model.scene)
    free = free_memory(backend)
    periodic = periodic_axes(model, Val(3))
    settings = resolve_films(settings, model.scene, periodic)
    settings.refinement === nothing || return adaptive_workspace(model, settings, units, backend, precision, verbose, free, periodic, ranks)
    mesh = dg_mesh(model.scene, settings, units; pad = dg_layout(backend) isa ElementKernels, periodic)
    set_outer_boundary!(mesh, model, settings, units)
    mesh = bloch_mesh(mesh, model, units)
    check_mesh_ranks(ranks, model, mesh)
    check_dg_model(model, mesh)
    levels = plan_steps(settings.stepper, model, mesh, units, settings.courant)
    levels === nothing || return _build_dg_workspace(model, rank_mesh(with_levels(mesh, levels), model, units, ranks; levels), settings, backend, precision,
                                                     units, verbose, free; levels)
    mesh = rank_mesh(mesh, model, units, ranks)
    ws = _build_dg_workspace(model, mesh, settings, backend, precision, units, verbose, free; report = false)
    limit = stable_time_step(ws)
    limits = dg_step_limits(model, whole(mesh), units, limit, settings.courant, rk_method(ws))
    ws = with_mesh(ws, with_time_step(mesh, limit, limits.dt))
    foreach(s -> check_time_step(s, ws), ws.states)
    verbose && preflight(is_first(ranks) ? stdout : devnull, ws, settings, free)
    warn_memory(ws, free)
    return ws
end

discretize(model::MaxwellModel{<:Scene{N}}, settings::NodalDGTD; kwargs...) where {N} =
    throw(ArgumentError("NodalDGTD cannot put a $(N)D scene on a $(nameof(typeof(settings.mesh))): " *
                        "use TriangleMesh in 2D and TetrahedronMesh in 3D"))

supports_dg(::LinearMaxwell) = true
supports_dg(::DispersivePoles) = true
supports_dg(::VoigtGyrotropy) = true
supports_dg(::PlaneWavePulse) = true
supports_dg(::HuygensSurfaceSource) = true
supports_dg(::PointDipole) = true
supports_dg(::ModeSource) = true
supports_dg(::Periodic) = true
supports_dg(::BlochPeriodic) = true
supports_dg(::CPML) = true
supports_dg(::SphericalPML) = true
supports_dg(::FieldTrace) = true
supports_dg(::FieldSpectrum) = true
supports_dg(::FluxSpectrum) = true
supports_dg(::NearToFarMonitor) = true
supports_dg(::EnergyLedger) = true
supports_dg(::SParameterMonitor) = true

function discretize(model::MaxwellModel{<:Scene{N}}, settings::NodalDGTD{GmshMesher}; ranks = nothing, kwargs...) where {N}
    # The mesher puts a vertex at the point of a FieldTrace. A mesh that changes takes the trace there without one, and vertices close to a
    # surface would make its first elements small.
    seen = settings.refinement === nothing ? model : MaxwellModel(model.scene; model.terms, model.sources, model.boundaries, monitors = without_traces(model.monitors))
    mesh = from_first(() -> generate_mesh(seen, settings.mesh; degree = settings.degree, film = settings.film), ranks)
    return discretize(model, with_mesh(settings, mesh); ranks, kwargs...)
end
without_traces(monitors::Tuple) = filter(m -> !(m isa FieldTrace), monitors)
without_traces(monitors::NamedTuple) = (; (name => m for (name, m) in pairs(monitors) if !(m isa FieldTrace))...)
