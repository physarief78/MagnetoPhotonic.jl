# HybridWorkspace: discretization, zero-allocation stepping, monitors, fields, RunState and preflight.

"""
    HybridWorkspace

Runtime state of a [`HybridFDTD_DGTD`](@ref) simulation: the outer [`YeeWorkspace`](@ref),
the inner [`DGWorkspace`](@ref), the two-way `HybridCoupler`, the snapped coupling
box and the even substep ratio `m_sub = 2 m_half`. Made by [`discretize`](@ref).
"""
mutable struct HybridWorkspace{N,Y<:YeeWorkspace{N},D<:DGWorkspace,LM<:LinearMaxwellState,C<:HybridCoupler,MM,Mod}
    const model::Mod
    const yee::Y
    const dg::D
    const lm_yee::LM
    const coupler::C
    const monitor_map::MM            # Vector of (where::Symbol, sub_idx::Int, orig_monitor)
    const box::NTuple{2,NTuple{N,Float64}}
    const hbox::HybridBox{N}
    const m_half::Int
    const m_sub::Int
    n::Int
    t::Float64
end

dimension(::HybridWorkspace{N}) where {N} = N
time_step(ws::HybridWorkspace) = ws.yee.grid.dt

"Split all terms of `model` (excluding sources and boundaries) into Yee and DG tuples."
function split_physics_terms(model::MaxwellModel{<:Scene{N}}, yee_scene::Scene{N}, dg_scene::Scene{N},
                             hbox::HybridBox{N}) where {N}
    yee_media = scene_media(yee_scene)
    dg_media = scene_media(dg_scene)
    yee_terms = AbstractTerm[]
    dg_terms = AbstractTerm[]
    magnet_owner = :none
    for t in model.terms
        if t isa LinearMaxwell
            push!(yee_terms, t)
            push!(dg_terms, t)
        elseif t isa DispersivePoles
            any(is_dispersive, yee_media) && push!(yee_terms, t)
            any(is_dispersive, dg_media) && push!(dg_terms, t)
        elseif t isa VoigtGyrotropy
            any(is_gyrotropic, yee_media) && push!(yee_terms, t)
            any(is_gyrotropic, dg_media) && push!(dg_terms, localize_term(t, hbox))
        elseif t isa Union{FourTemperatureLLB,DynamicLLG}
            magnet_owner === :none || throw(ArgumentError("HybridFDTD_DGTD supports one magnetic dynamics term per model"))
            in_yee = any(==(t.medium), yee_media)
            in_dg = any(==(t.medium), dg_media)
            in_yee && in_dg && throw(ArgumentError(
                "the magnet $(t.medium.name) of $(nameof(typeof(t))) appears in both the Yee and DG regions; " *
                "keep magnetic media strictly inside the DG core or strictly outside the hybrid box"))
            if in_dg
                push!(dg_terms, localize_term(t, hbox))
                magnet_owner = :dg
            elseif in_yee
                push!(yee_terms, t)
                magnet_owner = :yee
            else
                throw(ArgumentError("the scene has no shape of the magnet $(t.medium.name)"))
            end
        elseif t isa InverseFaradayTorque
            in_dg = any(==(t.medium), dg_media)
            in_yee = any(==(t.medium), yee_media)
            if in_dg && !in_yee
                push!(dg_terms, t)
            elseif in_yee && !in_dg
                push!(yee_terms, t)
            else
                throw(ArgumentError("InverseFaradayTorque medium $(t.medium.name) must lie strictly inside the DG core or strictly outside the hybrid box"))
            end
        else
            throw(ArgumentError("HybridFDTD_DGTD does not know how to split the custom term $(nameof(typeof(t))) across Yee and DG"))
        end
    end
    return Tuple(yee_terms), Tuple(dg_terms), magnet_owner
end

"Split boundaries of `model` into outer Yee boundaries and spanned periodic DG boundaries."
function split_boundaries(model::MaxwellModel{<:Scene{N}}, hbox::HybridBox{N}) where {N}
    yee_bdy = AbstractTerm[]
    dg_bdy = AbstractTerm[]
    for b in model.boundaries
        if b isa SphericalPML
            throw(ArgumentError("HybridFDTD_DGTD uses YeeFDTD on the outer domain, which takes CPML instead of SphericalPML"))
        elseif b isa Periodic
            push!(yee_bdy, b)
            spanned = [AXIS_NAMES[a] for a in b.axes if a ≤ N && hbox.spans[a]]
            isempty(spanned) || push!(dg_bdy, Periodic(spanned...))
        elseif b isa BlochPeriodic
            push!(yee_bdy, b)
            # An enclosed patch has no periodic faces, but still needs both
            # copies of the DG fields to receive complex Yee traces.
            keep = findall(a -> a ≤ N && hbox.spans[a], b.axes)
            push!(dg_bdy, BlochPeriodic(b.axes[keep], b.wavevector[keep]))
        else
            push!(yee_bdy, b)
        end
    end
    return Tuple(yee_bdy), Tuple(dg_bdy)
end

# A total-field surface stays clear of the collar. The entire other solver
# therefore sees one side of it. Only closed surfaces can be inside DG.
splits_field(s) = s isa Union{PlaneWavePulse,HuygensSurfaceSource,ModeSource}

function incoming_domains(yee_sources, dg_sources, grid, hbox::HybridBox{N}) where {N}
    lo = ntuple(a -> a ≤ N ? hbox.lo_idx[a] : 1, 3)
    hi = ntuple(a -> a ≤ N ? hbox.hi_idx[a] : 1, 3)
    dg = [field_domain(s, grid, lo, hi) for s in yee_sources if splits_field(s)]
    filter!(!=(:both), dg)
    yee = [:scattered for s in dg_sources if splits_field(s)]
    return (; yee, dg, yee_local = any(splits_field, yee_sources), dg_local = any(splits_field, dg_sources))
end

function local_monitor(m::FluxSpectrum, domains, has_local)
    isempty(domains) && return m
    check_field_domain(m, domains)
    # With no local source surface the subsolver integrates its entire
    # available field. Keep the original declaration on the global model.
    return has_local || m.field_domain === :total ? m : remade(m; field_domain = :total)
end

local_monitor(m::NearToFarMonitor, domains, has_local) =
    remade(m; near = local_monitor(m.near, domains, has_local))
local_monitor(m, domains, has_local) = m

"Build monitor tuples for Yee and DG plus the mapping back to `model.monitors`."
function split_monitors(monitors, hbox::HybridBox{N}, magnet_owner::Symbol, m_sub::Int, domains) where {N}
    yee_list = AbstractMonitor[]
    dg_list = AbstractMonitor[]
    mmap = Tuple{Symbol,Int,AbstractMonitor}[]
    for m in monitors
        where_, routed = route_monitor(m, hbox, magnet_owner, m_sub)
        if where_ === :yee
            push!(yee_list, local_monitor(routed, domains.yee, domains.yee_local))
            push!(mmap, (:yee, length(yee_list), m))
        else
            push!(dg_list, local_monitor(routed, domains.dg, domains.dg_local))
            push!(mmap, (:dg, length(dg_list), m))
        end
    end
    return Tuple(yee_list), Tuple(dg_list), mmap
end

"Discretize a 2D or 3D `MaxwellModel` for the coupled [`HybridFDTD_DGTD`](@ref) solver."
function discretize(model::MaxwellModel{<:Scene{N}}, settings::HybridFDTD_DGTD{<:YeeFDTD,<:NodalDGTD,N};
                    backend = CPU(), precision::PrecisionPolicy = Float64Precision(),
                    units::OpticalUnits = OpticalUnits(), verbose::Bool = true, ranks = nothing, split = nothing) where {N}
    refuse_design_region(model.scene)
    refuse_ranks(ranks, settings)
    split === nothing || throw(ArgumentError("split needs ranks and a YeeFDTD grid"))
    check_hybrid_2d_polarization(model)
    free = free_memory(backend)

    # 1. Build outer Yee grid to snap box to exact Yee nodes and validate clearances.
    periodic_all = periodic_axes(model, Val(N))
    grid = yee_grid(model.scene, settings.yee, units, periodic_all, bloch_vector(model, units))
    hbox = snap_hybrid_box(model, grid, settings)

    magnet_media = Medium[t.medium for t in model.terms if t isa Union{FourTemperatureLLB,DynamicLLG}]
    check_hybrid_collar(model.scene, hbox, settings.dg, magnet_media)

    # 2. Split scene, physics terms, boundaries and sources.
    yee_scene, dg_scene = split_scenes(model.scene, hbox)
    yee_terms, dg_terms, magnet_owner = split_physics_terms(model, yee_scene, dg_scene, hbox)
    yee_bdy, dg_bdy = split_boundaries(model, hbox)

    yee_sources_v, dg_sources_v = AbstractTerm[], AbstractTerm[]
    for s in model.sources
        where_, routed = route_source(s, hbox)
        push!(where_ === :yee ? yee_sources_v : dg_sources_v, routed)
    end
    yee_sources = Tuple(yee_sources_v)
    dg_sources_base = Tuple(dg_sources_v)

    # Route monitors once with m_sub = 1 for Yee & Gmsh geometry cuts.
    domains = incoming_domains(yee_sources, dg_sources_base, grid, hbox)
    yee_mons, dg_mons_pre, _ = split_monitors(model.monitors, hbox, magnet_owner, 1, domains)

    # 3. Build outer Yee workspace.
    yee_model = MaxwellModel(yee_scene; terms = yee_terms, sources = yee_sources,
                             boundaries = yee_bdy, monitors = yee_mons)
    ws_yee = discretize(yee_model, settings.yee; backend, precision, units, verbose = false)
    if N == 2
        for s in ws_yee.states
            s isa ModeSourceYeeState || continue
            md = s.band(s.mode, s.pulse.ω₀)
            if norm(view(md.E, :, 3, 1)) > 1e-6 * norm(md.E)
                throw(ArgumentError(
                    "ModeSource mode $(s.mode) at $(s.section.port) is TM-polarized (Eᶻ), whereas HybridFDTD_DGTD in 2D holds " *
                    "TE (Eˣ, Eʸ, Hᶻ) only; select a TE mode (for example modes = 2, mode = 2)"))
            end
        end
    end

    # 4. Prepare inner DG geometry mesh (Gmsh automatic meshing or localized user mesh).
    dg_model_pre = MaxwellModel(dg_scene; terms = dg_terms, sources = dg_sources_base,
                                boundaries = dg_bdy, monitors = dg_mons_pre)
    dg_settings = settings.dg
    if dg_settings.mesh isa GmshMesher
        raw_mesh = generate_mesh(dg_model_pre, dg_settings.mesh; degree = dg_settings.degree, film = dg_settings.film)
        dg_settings = with_mesh(dg_settings, raw_mesh)
    else
        dg_settings = with_mesh(dg_settings, localize_dg_mesh(dg_settings.mesh, hbox))
    end

    dg_periodic = periodic_axes(dg_model_pre, Val(N))
    dg_settings = resolve_films(dg_settings, dg_scene, dg_periodic)
    dg_mesh_raw = N == 2 ?
        dg_mesh(dg_scene, dg_settings, units; periodic = dg_periodic) :
        dg_mesh(dg_scene, dg_settings, units; pad = dg_layout(backend) isa ElementKernels, periodic = dg_periodic)

    # A GSTC gap traverses the entire mesh even for a finite film. The volume
    # flux below cannot drive the sheet edge. A zero exterior there would
    # otherwise impose a perfect conductor at an artificial interface.
    if dg_mesh_raw.film !== nothing && any(iszero, dg_mesh_raw.film.exterior)
        throw(ArgumentError(
            "SheetFilmGSTC has an open sheet edge at the hybrid interface. " *
            "Span the periodic axes along the film, or use VolumetricFilm() or a resolved mesh for a closed patch."))
    end

    # Mark all non-periodic outer faces as open (-1) so LinearMaxwell evaluates (-E⁻, -H⁻)
    # and HybridBoundaryState adds the exact upwind exterior Yee trace (+E⁺, +H⁺).
    Nfp = nface_nodes(dg_mesh_raw.ref)
    for k in 1:nelements(dg_mesh_raw), f in 1:N+1
        rows = (f - 1) * Nfp + 1:f * Nfp
        dg_mesh_raw.exterior[first(rows), k] == 0 && (dg_mesh_raw.exterior[rows, k] .= -1)
    end
    dg_mesh_bloch = bloch_mesh(dg_mesh_raw, dg_model_pre, units)
    check_dg_model(dg_model_pre, dg_mesh_bloch)

    # 5. Compute DG stability limit and pick the smallest even substep ratio m_sub = 2 * m_half.
    dt_yee = ws_yee.grid.dt
    method = rk_method(dg_mesh_bloch, precision)
    if dg_mesh_bloch isa DGMesh
        dt_limit = maxwell_step_limit(dg_mesh_bloch)
    else
        ws_probe = _build_dg_workspace(dg_model_pre, dg_mesh_bloch, dg_settings, backend, precision, units, false, nothing; report = false)
        dt_limit = stable_time_step(ws_probe)
    end
    limits = dg_step_limits(dg_model_pre, dg_mesh_bloch, units, dt_limit, dg_settings.courant, method)
    m_half = max(1, ceil(Int, 0.5 * dt_yee / limits.dt))
    m_sub = 2 * m_half
    dt_dg = dt_yee / m_sub
    dg_mesh_final = with_time_step(dg_mesh_bloch, dt_limit, dt_dg)

    # 6. Build final inner DG workspace with HybridBoundaryTerm and m_sub-scaled monitors.
    _, dg_mons, mmap = split_monitors(model.monitors, hbox, magnet_owner, m_sub, domains)
    dg_model = MaxwellModel(dg_scene; terms = dg_terms, sources = (dg_sources_base..., HybridBoundaryTerm()),
                            boundaries = dg_bdy, monitors = dg_mons)
    ws_dg = _build_dg_workspace(dg_model, dg_mesh_final, dg_settings, backend, precision, units, false, nothing; report = false)
    foreach(s -> check_time_step(s, ws_dg), ws_dg.states)

    # 7. Build two-way coupler and assemble HybridWorkspace.
    lm_yee = only(s for s in ws_yee.states if s isa LinearMaxwellState)
    coupler = build_hybrid_coupler(ws_yee, ws_dg, hbox)
    ws = HybridWorkspace(model, ws_yee, ws_dg, lm_yee, coupler, mmap,
                         (hbox.lo_si, hbox.hi_si), hbox, m_half, m_sub, 0, 0.0)
    verbose && preflight(stdout, ws, settings, free)
    warn_memory(ws, free)
    return ws
end

discretize(model::MaxwellModel{<:Scene{N}}, settings::HybridFDTD_DGTD{<:YeeFDTD,<:NodalDGTD,M}; kwargs...) where {N,M} =
    throw(ArgumentError("HybridFDTD_DGTD box has dimension $M for a $(N)D scene"))

# ---------------------------------------------------------------------------------------
# Stepping, solving, checking finiteness, initial fields, results, fields, RunState.

"""
    step!(ws::HybridWorkspace)

Advance a hybrid Yee–DG simulation by one outer Yee time step `Δt_yee`, interleaved with
`2 m_half` inner DG substeps and two-way collar coupling. Allocates nothing on the CPU.
"""
function step!(ws::HybridWorkspace)
    if ws.n == 0
        sample_all!(Tuple(ws.yee.monitors), ws.yee)
        sample_all!(Tuple(ws.dg.monitors), ws.dg)
    end
    advance_hybrid!(ws, Val(true))
    sample_all!(Tuple(ws.yee.monitors), ws.yee)
    return ws
end

"Advance a hybrid workspace by one outer Yee step without sampling any monitors."
step_unwatched!(ws::HybridWorkspace) = (advance_hybrid!(ws, Val(false)); ws)

function advance_hybrid!(ws::HybridWorkspace, ::Val{Watch}) where {Watch}
    yee, dg, c, bdy = ws.yee, ws.dg, ws.coupler, ws.coupler.bdy
    t_n = yee.t
    dt_yee = yee.grid.dt
    info = StepInfo(yee.n, t_n, dt_yee)

    # 1. Outer Yee H half-step to t^{n + 1/2}, extract H^{n + 1/2} and lookahead E^{n + 1} on collar.
    run_phase!(yee.schedule.H, yee, HStep(), info)
    extract_yee_H!(c, yee, bdy.H_hist[3])
    lookahead_yee_E!(c, yee, ws.lm_yee, bdy.E_hist[3])

    # 2. First half of DG substeps: t^n -> t^{n + 1/2}.
    bdy.time_window[] = (t_n, dt_yee, 0.0)
    for _ in 1:ws.m_half
        step_unwatched!(dg)
        Watch && sample_all!(Tuple(dg.monitors), dg)
    end

    # 3. Blend DG H(t^{n + 1/2}) into Yee collar, then advance outer Yee E to t^{n + 1}.
    sync_dg_to_yee!(c, yee.H, dg.q, c.sync_H)
    run_phase!(yee.schedule.E, yee, EStep(), info)
    run_phase!(yee.schedule.End, yee, EndStep(), info)

    # 4. Refresh real E^{n + 1} and lookahead H^{n + 3/2} on collar.
    extract_yee_E!(c, yee, bdy.E_hist[3])
    lookahead_yee_H!(c, yee, ws.lm_yee, bdy.H_hist[4])

    # 5. Second half of DG substeps: t^{n + 1/2} -> t^{n + 1}.
    bdy.time_window[] = (t_n, dt_yee, 1.0)
    for _ in (ws.m_half + 1):ws.m_sub
        step_unwatched!(dg)
        Watch && sample_all!(Tuple(dg.monitors), dg)
    end

    # 6. Blend DG E(t^{n + 1}) into Yee collar and shift trace histories.
    sync_dg_to_yee!(c, yee.E, dg.q, c.sync_E)
    copyto!(bdy.E_hist[1], bdy.E_hist[2])
    copyto!(bdy.E_hist[2], bdy.E_hist[3])
    copyto!(bdy.H_hist[1], bdy.H_hist[2])
    copyto!(bdy.H_hist[2], bdy.H_hist[3])

    yee.n += 1
    yee.t = yee.n * dt_yee
    ws.n = yee.n
    ws.t = yee.t
    return nothing
end

function solve!(ws::HybridWorkspace; tstop, checkpoint_path = nothing, checkpoint_every::Integer = 0)
    run_to!(ws, tstop; checkpoint_path, checkpoint_every)
    return results(ws)
end

function run_to!(ws::HybridWorkspace, tstop; checkpoint_path = nothing, checkpoint_every::Integer = 0)
    every = check_checkpoint_args(checkpoint_path, checkpoint_every)
    t_end = internal(ws.yee.units, to_si(tstop, Time()), Time())
    nsteps = max(0, ceil(Int, (t_end - ws.t) / ws.yee.grid.dt - 1e-9))
    last_saved = -1
    for s in 1:nsteps
        step!(ws)
        (s % 1024 == 0 || s == nsteps) && check_finite(ws)
        if checkpoint_path !== nothing && every > 0 && ws.n % every == 0
            save_checkpoint(checkpoint_path, ws)
            last_saved = ws.n
        end
    end
    KernelAbstractions.synchronize(ws.yee.backend)
    if checkpoint_path !== nothing && last_saved != ws.n
        save_checkpoint(checkpoint_path, ws)
    end
    return ws
end

function check_finite(ws::HybridWorkspace)
    check_finite(ws.yee)
    check_finite(ws.dg)
    return nothing
end

function set_initial_field!(ws::HybridWorkspace{N}, Efun; H = nothing) where {N}
    ws.n == 0 || throw(ArgumentError("set_initial_field! works only before the first step"))
    lo = ws.hbox.lo_si
    set_initial_field!(ws.yee, Efun; H)
    set_initial_field!(ws.dg, local_function(Efun, lo); H = H === nothing ? nothing : local_function(H, lo))
    refresh_coupler!(ws.coupler, ws.yee)
    return ws
end

function shift_dg_monitor_result(res, orig::FieldTrace, lo::NTuple{N,Float64}) where {N}
    pos = ntuple(a -> res.position[a] + lo[a], N)
    return merge(res, (; position = pos))
end
function shift_dg_monitor_result(res, orig::MagnetSnapshot, lo::NTuple{N,Float64}) where {N}
    x = res.x .+ lo[1]
    y = N ≥ 2 ? res.y .+ lo[2] : res.y
    z = N ≥ 3 ? res.z .+ lo[3] : res.z
    return merge(res, (; x, y, z))
end
shift_dg_monitor_result(res, orig, lo) = res

function results(ws::HybridWorkspace)
    KernelAbstractions.synchronize(ws.yee.backend)
    r_yee = results(ws.yee)
    r_dg = map(ws.dg.monitors) do state
        state isa NearToFarState ? result(state, ws.dg, ws.hbox.lo_int) : result(state, ws.dg)
    end
    lo = ws.hbox.lo_si
    vals = Tuple(where_ === :yee ? r_yee[idx] : shift_dg_monitor_result(r_dg[idx], orig, lo)
                 for (where_, idx, orig) in ws.monitor_map)
    ws.model.monitors isa NamedTuple && return NamedTuple{keys(ws.model.monitors)}(vals)
    return vals
end

function fields(ws::HybridWorkspace{N}) where {N}
    fy = fields(ws.yee)
    fd = fields(ws.dg)
    lo = ws.hbox.lo_si
    fd_global = N == 2 ?
        merge(fd, (; x = fd.x .+ lo[1], y = fd.y .+ lo[2])) :
        merge(fd, (; x = fd.x .+ lo[1], y = fd.y .+ lo[2], z = fd.z .+ lo[3]))
    return (; t = fy.t, yee = fy, dg = fd_global, box = ws.box)
end

function magnetic_state(ws::HybridWorkspace)
    if magnet_of(ws.dg.states) !== nothing
        return shift_magnet_state(magnetic_state(ws.dg), ws.hbox.lo_si)
    elseif magnet_of(ws.yee.states) !== nothing
        return magnetic_state(ws.yee)
    end
    throw(ArgumentError("the model has no magnet: add a FourTemperatureLLB or a DynamicLLG"))
end

function RunState(ws::HybridWorkspace)
    s = RunState([], Any[ws])
    for sub in (ws.yee, ws.dg)
        push!(s.objects, sub)
        for name in fieldnames(typeof(sub))
            x = getfield(sub, name)
            x isa AbstractArray && isbitstype(eltype(x)) || continue
            isconst(typeof(sub), name) || !ismutable(sub) ? collect_state!(s, x) : push!(s.arrays, ArrayField(sub, Symbol(name)))
        end
        collect_state!(s, sub.states)
    end
    collect_state!(s, ws.coupler.e_col)
    collect_state!(s, ws.coupler.h_col)
    return s
end

# ---------------------------------------------------------------------------------------
# Memory accounting and preflight summary.

function workspace_bytes(ws::HybridWorkspace)
    by, bd = workspace_bytes(ws.yee), workspace_bytes(ws.dg)
    c = ws.coupler
    c_bytes = sizeof(c.e_col) + sizeof(c.h_col) + sizeof(c.e_lin) + sizeof(c.h_lin) +
              sizeof(c.e_ijkc) + sizeof(c.h_ijkc) + array_bytes(c.gather_E) + array_bytes(c.gather_H) +
              array_bytes(c.sync_E) + array_bytes(c.sync_H)
    return (fields = by.fields + bd.fields,
            classes = by.classes + bd.classes,
            terms = by.terms + bd.terms + c_bytes,
            monitors = by.monitors + bd.monitors)
end

function preflight(io::IO, ws::HybridWorkspace{N}, settings::HybridFDTD_DGTD, free = nothing) where {N}
    u, g, m = ws.yee.units, ws.yee.grid, ws.dg.mesh
    backend = backend_name(ws.yee.backend)
    noun = N == 3 ? "tetrahedra" : "triangles"
    println(io, "MagnetoPhotonic ", pkgversion(@__MODULE__), " · HybridFDTD_DGTD $(N)D · ", backend, " · ", ws.yee.precision)
    println(io, "  yee grid  ", join((describe_axis(u, g.axes[a], AXIS_NAMES[a]) for a in 1:N), "; "),
            eltype(ws.yee.E) <: Complex ? "; complex fields" : "")
    lo_s = "(" * join(format_length.(ws.box[1]), ", ") * ")"
    hi_s = "(" * join(format_length.(ws.box[2]), ", ") * ")"
    copies = ncopies(m)
    K, Np = nelements(m) ÷ copies, nnodes(m)
    println(io, "  dg box    ", lo_s, " to ", hi_s, " (padding ", settings.padding, " cells); ",
            K, " ", noun, " of degree ", m.ref.N, " (", K * Np, " nodes, ", length(m.curved) ÷ copies, " curved)")
    println(io, "  time step Δt_yee = ", format_time(si(u, g.dt, Time())), ", Δt_dg = ", format_time(si(u, m.dt, Time())),
            " (substeps ", ws.m_sub, " = 2 × ", ws.m_half, ", ", length(rk_method(ws.dg).A), "-stage RK)")
    println(io, "  coupling  ", length(ws.coupler.bdy.bdy_faces_host), " DG faces (",
            length(ws.coupler.e_lin), " E / ", length(ws.coupler.h_lin), " H collar sites), ",
            length(ws.coupler.sync_E.site), " E / ", length(ws.coupler.sync_H.site), " H sync sites")
    bytes = workspace_bytes(ws)
    println(io, "  memory    fields ", format_bytes(bytes.fields), ", ε∞ classes ", format_bytes(bytes.classes),
            ", terms+coupler ", format_bytes(bytes.terms), ", monitors ", format_bytes(bytes.monitors),
            free === nothing ? "" : "; $(format_bytes(free)) was free on the device")
    w = step_work(ws)
    @printf(io, "  work      %s/step, %.3g GFLOP/step (AI %.2f FLOP/B)\n",
            format_bytes(round(Int, w.bytes)), w.flops / 1e9, w.arithmetic_intensity)
    return nothing
end
