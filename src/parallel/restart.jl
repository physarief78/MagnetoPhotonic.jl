# Restart files of a run on several ranks. The first rank puts the run together in the memory of the host, as a run on one rank, and writes the file of
# that. So the files do not depend on the number of ranks, and any number of them can go on from one.
#
# What a term or monitor saves is a dictionary of arrays (`checkpoint_state`). `rank_layout` tells how the arrays that the ranks
# share lie in those of the whole run; every other entry is the same on all ranks.

"An array on a regular grid: for each dimension the index in the whole array of each index here, those that this rank owns, and the factors of the values."
struct BlockLayout
    at::Vector{Vector{Int}}
    own::Vector{Vector{Int}}
    factor::Vector{Vector{ComplexF64}}
end

"""
An array one of whose dimensions is a list: the key of each entry, the same on all ranks, whether this rank owns it, and the factor of its values. The list
is the dimension `axis`, or the last one if that is 0, of the array in the given `shape`, or in its own.
"""
struct ListLayout
    keys::Vector{Any}
    own::Vector{Bool}
    factor::Vector{ComplexF64}
    axis::Int
    shape::Union{Nothing,Dims}
    function ListLayout(keys, own, factor; axis = 0, shape = nothing)
        seen, numbered = Dict{Any,Int}(), Any[]
        for k in keys                                     # equal keys follow each other in the same order on all ranks
            seen[k] = get(seen, k, 0) + 1
            push!(numbered, (k, seen[k]))
        end
        return new(numbered, own, factor, axis, shape)
    end
end
ListLayout(keys, factor; how...) = ListLayout(keys, fill(true, length(keys)), factor; how...)
ListLayout(keys; how...) = ListLayout(keys, ones(ComplexF64, length(keys)); how...)

"One dimension of a `BlockLayout`: the sites along axis a of a grid, or n places that have nothing to do with the grid."
site_dim(g::YeeGrid, a) = (found = [whole_index(g, a, i) for i in 1:nsites(g.axes[a])]; (first.(found), collect(owned_nodes(g)[a]), ComplexF64.(last.(found))))
plain_dim(at, own = eachindex(at)) = (collect(Int, at), collect(Int, own), ones(ComplexF64, length(at)))
plain_dim(n::Int) = plain_dim(1:n)
block(dims...) = BlockLayout([d[1] for d in dims], [d[2] for d in dims], [d[3] for d in dims])

"The layout of a list with one entry for each of the `sites` of a field; `extra` tells apart several entries at one site."
function site_list(g::YeeGrid, field, sites, extra = nothing)
    at, factor = whole_sites(g, sites)
    return ListLayout(extra === nothing ? at : collect(zip(at, extra)), owned_sites(g, field, sites), factor)
end

"""
    rank_layout(state, ws) -> Dict

The layouts of the entries of `checkpoint_state(state, ws)` that the ranks share, by their names. For a workspace without ranks they
describe the whole arrays.
"""
rank_layout(state, ws) = Dict{String,Any}()

field_layout(g::YeeGrid) = block(site_dim(g, 1), site_dim(g, 2), site_dim(g, 3), plain_dim(3))

function rank_layout(s::LinearMaxwellState, ws)
    g, layout = ws.grid::YeeGrid, Dict{String,Any}()
    t = ws.material.tensor
    t === nothing || (layout["D"] = layout["E_prev"] = site_list(g, :E, Int.(Array(t.site))))
    cpmls = [t for t in all_terms(ws.model) if t isa CPML]
    for (kind, stretch) in ((:H, s.stretch_H), (:E, s.stretch_E)), a in 1:3
        k = findfirst(p -> a in covered_axes(p, whole(g)), cpmls)
        k === nothing && continue
        every = layer_slices(cpmls[k], whole(g), a, Val(kind), ws.units)
        here = findall(>(0), Array(stretch[a].slot))
        at = [searchsortedfirst(every, first(whole_index(g, a, i))) for i in here]
        slices = plain_dim(at, findall(in(owned_nodes(g)[a]), here))
        layout["stretch_$(kind)_$a"] = block(ntuple(b -> b == a ? slices : site_dim(g, b), 3)..., plain_dim(2))
    end
    return layout
end

function rank_layout(s::DispersivePolesState, ws)
    sites, first, medium = Int.(Array(s.site_index)), Array(s.entry_first), Array(s.entry_medium)
    of_entry = [site for (i, site) in enumerate(sites) for _ in first[i]:first[i + 1]-1]
    entries = site_list(ws.grid, :E, of_entry, Int.(medium))
    return Dict{String,Any}("E_prev" => site_list(ws.grid, :E, sites), "J" => entries, "P" => entries, "p_abs" => entries, "q" => entries)
end

rank_layout(s::MurBoundaryState, ws) = Dict{String,Any}("saved" => block(plain_dim(1:4, [i for i in 1:4 if s.ends[cld(i, 2)]]), plain_dim(3)))

function rank_layout(s::PlaneWavePulseState, ws)
    g = ws.grid
    across = map(b -> site_dim(g, b), Tuple(b for b in 1:3 if b != s.axis))
    # The plane of H is a half node, in the cell before the plane of E.
    H, E = s.active && s.i0 - 1 in owned_cells(g)[s.axis], s.active && s.i0 in owned_nodes(g)[s.axis]
    plane(mine) = block(across..., plain_dim(1:1, mine ? [1] : Int[]))
    return Dict{String,Any}("H_prev" => plane(H), "E_prev" => plane(E), "work" => block(across..., plain_dim(1:2, [i for (i, mine) in ((1, H), (2, E)) if mine])))
end

surface_layout(s, ws, names) = Dict{String,Any}("$(field)_$name" => site_list(ws.grid, field, getfield(s, field).host_site) for field in (:H, :E) for name in names)
rank_layout(s::TotalFieldBoxState, ws) = surface_layout(s, ws, ("before", "work"))
rank_layout(s::HuygensYeeState, ws) = surface_layout(s, ws, ("before", "added", "work"))
rank_layout(s::ModeSourceYeeState, ws) = rank_layout(s.surface, ws)

function rank_layout(s::PointDipoleState, ws)
    mine = s.site > 0 && only(owned_sites(ws.grid, :E, [s.site]))
    return Dict{String,Any}(name => ListLayout([1], [mine], [s.phase]) for name in ("E_before", "injected"))
end

function rank_layout(s::DynamicLLGState, ws)
    list = site_list(ws.grid, :H, Int.(Array(s.coupling.site)))
    return Dict{String,Any}("carried" => list, "last" => list)
end
# A rank reads E at the corners of its own cells, and the rank that owns such a corner may have no use for it. So everyone gives what it holds.
rank_layout(s::InverseFaradayState, ws) = Dict{String,Any}("part_$(i)_last" => ListLayout(whole_sites(ws.grid, Int.(Array(p.meter.site)))...) for (i, p) in enumerate(s.parts))

rank_layout(s::FieldTraceState, ws) = Dict{String,Any}("values" => (n = trace_count(s, ws); ListLayout(1:n, fill(!is_elsewhere(s), n), ones(ComplexF64, n))))

function rank_layout(s::FluxSpectrumState, ws)
    return Dict{String,Any}("p_$(p.number)_$name" => block(plain_dim(size(p.Eb, 1)), (plain_dim(p.start[i] .+ (1:size(p.Eb, i + 1))) for i in 1:2)...)
                            for p in s.planes for name in ("Eb", "Ec", "Hb", "Hc"))
end
rank_layout(s::NearToFarState, ws) = rank_layout(s.near, ws)

function rank_layout(s::FieldSpectrumState, ws)
    return Dict{String,Any}("dft" => site_list(ws.grid, :E, Int.(Array(s.spectra.site))))
end

rank_layout(s::SParameterYeeState, ws) = Dict{String,Any}("port_$(i)_$F" => block(plain_dim(size(p.E, 1)), map(plain_dim, p.held)..., plain_dim(2))
                                                          for (i, p) in enumerate(values(s.ports)) for F in (:E, :H))

function rank_layout(s::EnergyLedgerState, ws)
    return Dict{String,Any}("face_$(f.number)_$name" => block((site_dim(ws.grid, b) for b in 1:3 if b != f.axis)..., plain_dim(2))
                            for f in s.faces for name in ("E_prev", "flux"))
end

# ---------------------------------------------------------------------------------------
# DG meshes: lists of elements, of faces and of nodes, with the numbers of the elements in the whole mesh.

elements_of(ws, elements; how...) = ListLayout([whole_element(ws.mesh, k) for k in elements]; how...)
faces_of(ws, faces; how...) = ListLayout(listed_faces(faces, ws.mesh); how...)
function nodes_of(ws, sites; how...)
    m = ws.mesh
    place = CartesianIndices((m.npad, ncomponents(m), nelements(m)))
    return ListLayout([((n, c, k) = Tuple(place[i]); (whole_element(m, k), c, n)) for i in sites]; how...)
end

rank_layout(s::DispersivePolesDGState, ws) = Dict{String,Any}(name => elements_of(ws, Array(s.elements)) for name in ("P", "J"))
rank_layout(s::DispersivePolesDG3DState, ws) = Dict{String,Any}(name => elements_of(ws, Array(s.elements); axis = 2) for name in ("P", "J"))
rank_layout(s::CPMLDGState, ws) = Dict{String,Any}("aux" => elements_of(ws, Array(s.elements)))
rank_layout(s::Union{CPMLDG3DState,SphericalPMLDGState}, ws) = Dict{String,Any}("aux" => elements_of(ws, Array(s.elements); axis = 2))

"The layouts of the last powers and the time integrals of a `PowerIntegral` over the entries of a list."
integral_layouts(name, list) = ("$(name)_samples" => list(; axis = 1), "$(name)_work" => list())

function rank_layout(s::FourTemperatureLLBState, ws::DGWorkspace)
    layout = Dict{String,Any}()
    for (i, part) in enumerate(s.heat.parts)
        h, elements = part.meter, Array(part.meter.state.elements)
        items, first = Array(h.items), Array(h.first)
        pairs = [elements[items[e]] for e in eachindex(items) for _ in first[e]:first[e + 1]-1]
        push!(layout, integral_layouts("heat_$i", (; how...) -> elements_of(ws, pairs; how...))...)
    end
    return layout
end
rank_layout(s::DynamicLLGState, ws::DGWorkspace) = Dict{String,Any}("carried" => nodes_of(ws, Int.(Array(s.coupling.site))))
function rank_layout(s::InverseFaradayState, ws::DGWorkspace)
    layout = Dict{String,Any}()
    for (i, p) in enumerate(s.parts)
        elements = Array(p.meter.elements)
        layout["part_$(i)_last"] = elements_of(ws, elements)
        layout["part_$(i)_product"] = elements_of(ws, elements[Array(p.meter.place)])
    end
    return layout
end

rank_layout(s::FieldSpectrumState, ws::DGWorkspace) = Dict{String,Any}("dft" => nodes_of(ws, Int.(Array(s.spectra.site))))
rank_layout(s::SParameterState, ws) = rank_layout(s.fields, ws)
function rank_layout(s::FluxSpectrumDGState, ws)
    layout = Dict{String,Any}()
    for (i, surface) in enumerate(s.surfaces)
        layout["s_$(i)_u"] = faces_of(ws, surface.faces; axis = 2)
        layout["s_$(i)_dft"] = faces_of(ws, surface.faces; axis = 3, shape = (size(surface.dft, 1), size(surface.u)...))
    end
    return layout
end

rank_layout(s::EnergyLedgerDGState, ws) = Dict{String,Any}(entry for (i, m) in enumerate(s.meters) for entry in meter_layouts(m, "m_$i", ws))
meter_layouts(m, name, ws) = ()
function meter_layouts(m::FieldMeter, name, ws)
    list(; how...) = elements_of(ws, Array(m.elements); how...)
    return (integral_layouts("$(name)_loss", list)..., integral_layouts("$(name)_outflow", list)...)
end
meter_layouts(m::PoleMeter, name, ws) = integral_layouts("$(name)_loss", (; how...) -> elements_of(ws, Array(m.state.elements)[Array(m.items)]; how...))
meter_layouts(m::PulseMeter, name, ws) = integral_layouts("$(name)_injected", (; how...) -> faces_of(ws, m.faces; how...))
meter_layouts(m::ModeMeter, name, ws) = integral_layouts("$(name)_faces", (; how...) -> faces_of(ws, m.faces.faces; how...))
meter_layouts(m::DipoleMeter, name, ws) = integral_layouts("$(name)_injected", (; how...) -> ListLayout(eachindex(m.injected.work); how...))

# ---------------------------------------------------------------------------------------
# From the ranks to the whole run and back.

"The part of an array that this rank owns, with its place in the whole array."
owned_part(l::BlockLayout, A) = (at = map(getindex, l.at, l.own), values = reshape(A, length.(l.at)...)[l.own...])
function owned_part(l::ListLayout, A)
    values = as_columns(l, A)[:, l.own]
    return (at = l.keys[l.own], values = eltype(A) <: Complex ? eltype(A).(values ./ transpose(l.factor[l.own])) : values)
end

"The array A as a matrix with a column for each entry of the list, which shares its memory."
function as_columns(l::ListLayout, A)
    B = l.shape === nothing ? A : reshape(A, l.shape)
    axis = l.axis == 0 ? ndims(B) : l.axis
    others = setdiff(1:ndims(B), axis)
    rows = prod(d -> size(B, d), others; init = 1)                # given, because a rank may have no entry of the list
    return reshape(axis == ndims(B) ? B : PermutedDimsArray(B, (others..., axis)), rows, length(l.keys))
end

"Put the parts of the ranks into the array A of the whole run."
function put_together!(A, l::BlockLayout, parts)
    B, count = reshape(A, length.(l.at)...), 0
    for p in parts
        B[p.at...] = p.values
        count += length(p.values)
    end
    count == length(A) || error("the ranks hold $count of the $(length(A)) values of an array")
    return A
end
function put_together!(A, l::ListLayout, parts)
    B, place = as_columns(l, A), Dict(k => (p.values, i) for p in parts for (i, k) in enumerate(p.at))
    for (j, k) in enumerate(l.keys)
        haskey(place, k) || error("no rank holds the entry $k of a list")
        values, i = place[k]
        B[:, j] = view(values, :, i)
    end
    return A
end

"What a rank asks for, and the answer from the array A of the whole run."
wanted(l::BlockLayout) = l.at
wanted(l::ListLayout) = l.keys
answer(l::BlockLayout, A, at) = reshape(A, length.(l.at)...)[at...]
answer(l::ListLayout, A, keys) = (place = Dict(k => j for (j, k) in enumerate(l.keys)); as_columns(l, A)[:, [place[k] for k in keys]])

"The values that this rank holds, with the Bloch phases of its ghost cells, in the shape of its array A."
function received(l::BlockLayout, values, A)
    eltype(values) <: Complex || return reshape(values, size(A))
    phase = [prod(l.factor[d][I[d]] for d in eachindex(l.factor)) for I in CartesianIndices(values)]
    return reshape(eltype(values).(values .* phase), size(A))
end
function received(l::ListLayout, values, A)
    values = eltype(values) <: Complex ? eltype(values).(values .* transpose(l.factor)) : values
    l.axis == 0 && return reshape(values, size(A))
    B = similar(values, size(A))
    as_columns(l, B) .= values
    return B
end

"The value of `f()` on the first rank, nothing on the others. An error there is an error on all ranks, so that none of them waits for the others."
function on_first(f, ranks::Ranks)
    value, failure = nothing, nothing
    if is_first(ranks)
        try
            value = f()
        catch err
            failure = err
        end
    end
    message = broadcast_object(ranks, failure === nothing ? nothing : sprint(showerror, failure))
    failure === nothing || throw(failure)
    message === nothing || error("the first rank failed: $message")
    return value
end

"The value of `f()` on the first rank, for all ranks."
from_first(f, ::Nothing) = f()
from_first(f, ranks::Ranks) = broadcast_object(ranks, on_first(f, ranks))

"A workspace for the whole run on the first rank, in the memory of the host."
function whole_workspace(ws::YeeWorkspace)
    (; settings, model) = ws.grid.part::GridPart
    build() = yee_workspace(model, settings, CPU(), ws.precision, ws.units, false, nothing, nothing)
    return on_first(() -> Base.CoreLogging.with_logger(build, Base.CoreLogging.NullLogger()), ranks_of(ws)::Ranks)
end

function whole_workspace(ws::DGWorkspace)
    (; model, units, precision) = ws
    function build()
        mesh = whole(ws.mesh)
        npad = padded_nodes(nnodes(mesh))                         # that of the host
        r = on_host(ws.refinement, ws, npad)
        # The settings only choose a film, of which the ranks have none.
        return _build_dg_workspace(model, with_padding(mesh, npad), nothing, CPU(), precision, units, false, nothing; report = false,
                                   levels = ws.steps === nothing ? nothing : ws.steps.levels, refinement = r,
                                   place = r === nothing ? nothing : (; r.tree, r.first_mesh, r.leaves))
    end
    return on_first(() -> Base.CoreLogging.with_logger(build, Base.CoreLogging.NullLogger()), ranks_of(ws)::Ranks)
end

"A copy of a [`Refinement`](@ref) for a workspace of the whole run on the host."
on_host(::Nothing, ws, npad) = nothing
function on_host(r::Refinement, ws, npad)
    first_mesh = with_padding(r.first_mesh, npad)
    own = Refinement(ws.model, r.settings, deepcopy(r.tree), first_mesh, r.rates, r.dt, ws.units, field_type(ws.precision), CPU(),
                     nelements(whole(ws.mesh::AbstractDGMesh)))
    for name in (:looks, :own, :peaks, :amplitude, :slack, :bytes, :memory, :leaves, :rates)
        setfield!(own, name, deepcopy(getfield(r, name)))
    end
    own.mesh = with_padding(r.mesh, npad)
    copyto!(own.recorded, r.recorded)
    append!(own.history, r.history)
    return own
end

"The first rank gets the arrays A of all ranks in its array B of the whole run."
function gather_array!(B, whole_layout, layout, A, ranks::Ranks)
    parts = gather_parts(ranks, owned_part(layout, A))
    # A missing column or inconsistent layout must stop every rank before the next gather.
    on_first(() -> put_together!(B, whole_layout, parts), ranks)
    return nothing
end

"The state of a term or monitor of all ranks into that of the workspace `run` for the whole run."
function gather_state!(run, state_of, ws, ranks::Ranks)
    data, layout = checkpoint_state(state_of(ws), ws), rank_layout(state_of(ws), ws)
    parts = gather_parts(ranks, Dict{String,Any}(name => owned_part(l, data[name]) for (name, l) in layout if haskey(data, name)))
    on_first(ranks) do
        all_data, all_layouts = checkpoint_state(state_of(run), run), rank_layout(state_of(run), run)
        for name in keys(all_data)
            haskey(all_layouts, name) && put_together!(all_data[name], all_layouts[name], [p[name] for p in parts if haskey(p, name)])
        end
        foreach(name -> haskey(all_layouts, name) || haskey(layout, name) || (all_data[name] = data[name]), keys(data))
        restore_checkpoint_state!(state_of(run), all_data, run)
    end
    return nothing
end

"The whole run as a workspace on the first rank, nothing on the others."
function gather_run(ws::YeeWorkspace)
    ranks, run = ranks_of(ws)::Ranks, whole_workspace(ws)
    KernelAbstractions.synchronize(ws.backend)
    is_first(ranks) && ((run.n, run.t) = (ws.n, ws.t))
    layout = field_layout(ws.grid)
    for F in (:E, :H)
        gather_array!(run === nothing ? nothing : getfield(run, F), run === nothing ? nothing : field_layout(run.grid), layout, Array(getfield(ws, F)), ranks)
    end
    foreach(i -> gather_state!(run, w -> w.states[i], ws, ranks), eachindex(ws.states))
    foreach(i -> gather_state!(run, w -> w.monitors[i], ws, ranks), eachindex(ws.monitors))
    return run
end

own_columns(m) = ListLayout([whole_element(m, k) for k in 1:nelements(m)])

function gather_run(ws::DGWorkspace)
    ranks, run, steps = ranks_of(ws)::Ranks, whole_workspace(ws), ws.steps
    # What the monitors see is worked out here, where all ranks take part.
    steps === nothing || isempty(steps.sample) || steps.fresh[] || isnan(steps.reached[]) || sampled_fields(ws)
    KernelAbstractions.synchronize(ws.backend)
    is_first(ranks) && ((run.n, run.t) = (ws.n, ws.t))
    function gather!(name, q)
        q_run = run === nothing ? nothing : name === :q ? run.q : run.steps.sample
        all_of_it = run === nothing ? nothing : extract_dg_fields(q_run, run.mesh)
        gather_array!(all_of_it, run === nothing ? nothing : own_columns(run.mesh), own_columns(ws.mesh), extract_dg_fields(q, ws.mesh), ranks)
        on_first(() -> restore_dg_fields!(q_run, all_of_it, run.mesh), ranks)
    end
    gather!(:q, ws.q)
    if steps !== nothing
        fresh = steps.fresh[] && !isempty(steps.sample)
        fresh && gather!(:sample, steps.sample)
        run === nothing || ((run.steps.fresh[], run.steps.reached[]) = (fresh, steps.reached[]))
    end
    foreach(i -> gather_state!(run, w -> w.states[i], ws, ranks), eachindex(ws.states))
    foreach(i -> gather_state!(run, w -> w.monitors[i], ws, ranks), eachindex(ws.monitors))
    return run
end

function scatter_run!(ws::DGWorkspace, run)
    ranks, layout, m = ranks_of(ws)::Ranks, own_columns(ws.mesh), ws.mesh
    ws.n, ws.t, fresh, reached = scatter_objects(ranks, fill(run === nothing ? nothing :
        (run.n, run.t, run.steps !== nothing && run.steps.fresh[], run.steps === nothing ? NaN : run.steps.reached[]), rank_count(ranks)))
    asked = gather_parts(ranks, wanted(layout))
    function scatter!(q, q_run)
        answers = on_first(ranks) do
            A, columns = extract_dg_fields(q_run(), run.mesh), own_columns(run.mesh)
            [answer(columns, A, at) for at in asked]
        end
        restore_dg_fields!(q, reshape(scatter_parts(ranks, answers), nnodes(m), ncomponents(m), nelements(m)), m)
        fill_halo!(ws, q)
    end
    scatter!(ws.q, () -> run.q)
    zero_array!(ws.res)
    ws.q_next === nothing || zero_array!(ws.q_next)
    if ws.steps !== nothing
        fresh && !isempty(ws.steps.sample) ? scatter!(ws.steps.sample, () -> run.steps.sample) : zero_array!(ws.steps.sample)
        ws.steps.fresh[], ws.steps.reached[] = fresh && !isempty(ws.steps.sample), reached
    end
    foreach(i -> scatter_state!(ws, w -> w.states[i], run, ranks), eachindex(ws.states))
    foreach(s -> post_restore_term!(s, ws), ws.states)
    foreach(i -> scatter_state!(ws, w -> w.monitors[i], run, ranks), eachindex(ws.monitors))
    KernelAbstractions.synchronize(ws.backend)
    return ws
end

"Give every rank its part of the `run` on the first rank."
function scatter_run!(ws::YeeWorkspace, run)
    ranks, layout = ranks_of(ws)::Ranks, field_layout(ws.grid)
    ws.n, ws.t = scatter_objects(ranks, fill(run === nothing ? nothing : (run.n, run.t), rank_count(ranks)))
    asked = gather_parts(ranks, wanted(layout))
    for F in (:E, :H)
        A = getfield(ws, F)
        answers = on_first(ranks) do
            grid_layout = field_layout(run.grid)
            [answer(grid_layout, getfield(run, F), at) for at in asked]
        end
        here = scatter_parts(ranks, answers)
        copy_to_device!(A, received(layout, here, A))
    end
    foreach(i -> scatter_state!(ws, w -> w.states[i], run, ranks), eachindex(ws.states))
    foreach(s -> post_restore_term!(s, ws), ws.states)
    foreach(i -> scatter_state!(ws, w -> w.monitors[i], run, ranks), eachindex(ws.monitors))
    KernelAbstractions.synchronize(ws.backend)
    return ws
end

function scatter_state!(ws, state_of, run, ranks::Ranks)
    data, layout = checkpoint_state(state_of(ws), ws), rank_layout(state_of(ws), ws)
    asked = gather_parts(ranks, Dict{String,Any}(name => wanted(l) for (name, l) in layout if haskey(data, name)))
    answers = on_first(ranks) do
        whole_data, layouts = checkpoint_state(state_of(run), run), rank_layout(state_of(run), run)
        same = Dict{String,Any}(name => x for (name, x) in whole_data if !haskey(layouts, name))
        [merge(same, Dict{String,Any}(name => answer(layouts[name], whole_data[name], at) for (name, at) in list)) for list in asked]
    end
    here = scatter_parts(ranks, answers)
    for (name, l) in layout
        haskey(here, name) && (here[name] = received(l, here[name], data[name]))
    end
    restore_checkpoint_state!(state_of(ws), here, ws)
    return nothing
end

"The restart file of a run on several ranks: every rank calls this, and the first one writes."
function save_on_ranks(path, ws, metadata)
    run = gather_run(ws)
    # The writer resolves relative paths in its working directory.
    return from_first(() -> hdf5_extension().write_checkpoint(path, run, metadata), ranks_of(ws)::Ranks)
end

function load_on_ranks!(ws, path; check_model)
    run, ranks = whole_workspace(ws), ranks_of(ws)::Ranks
    on_first(() -> hdf5_extension().read_checkpoint!(run, path; check_model), ranks)
    (ws isa DGWorkspace && ws.refinement !== nothing) || return scatter_run!(ws, run)
    restore_refinement!(new -> scatter_run!(new, run), ws, from_first(() -> extract_refinement_state(run.refinement), ranks))
    return ws
end
