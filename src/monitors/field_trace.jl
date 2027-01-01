"""
    FieldTrace(; position, component, every = 1, capacity = 2^17)

The time trace of one field component, `:Ex`, `:Ey`, `:Ez`, `:Hx`, `:Hy` or `:Hz`, at the site nearest to `position`
(m) on a fixed grid or mesh. The position has to lie in the scene. With a [`RefinementPolicy`](@ref), the trace
interpolates at that point, which also has to lie in the initial mesh. Values are recorded on the device every
`every` steps, up to `capacity` samples. The result contains the times (s; on a Yee grid H is taken half a step
before E) and the values in V/m or A/m, which are complex with a [`BlochPeriodic`](@ref). On DG meshes both fields
share the same time. `position` is the actual sampled site (m). On DG meshes, `element` and `medium` identify the
trace chosen at a shared node. `truncated` indicates that samples were dropped.
"""
struct FieldTrace <: AbstractMonitor
    position::Vector{Float64}
    field::Symbol
    component::Int
    every::Int
    capacity::Int
    function FieldTrace(position, field, component, every, capacity)
        every > 0 || throw(ArgumentError("FieldTrace every must be positive"))
        capacity > 0 || throw(ArgumentError("FieldTrace capacity must be positive"))
        new(position, field, component, every, capacity)
    end
end

function FieldTrace(; position, component::Symbol, every::Integer = 1, capacity::Integer = 2^17)
    name = string(component)
    length(name) == 2 && name[1] in "EH" && name[2] in "xyz" ||
        throw(ArgumentError("component must be one of :Ex, :Ey, :Ez, :Hx, :Hy, :Hz; got :$component"))
    return FieldTrace(point_si(position), Symbol(name[1]), axis_index(Symbol(name[2])), Int(every), Int(capacity))
end

"Array index of the site a trace records."
function trace_site(m::FieldTrace, grid::YeeGrid{N}) where {N}
    return ntuple(3) do a
        a > N && return 1
        at_half = (m.field === :E) == (a == m.component)
        at_half ? nearest_half_node(grid.axes[a], m.position[a]) : nearest_node(grid.axes[a], m.position[a])
    end
end

"Check the `position` of a monitor at a point."
function check_position(m, model, N)
    name = nameof(typeof(m))
    length(m.position) == N || throw(ArgumentError("a $name in a $(N)D scene needs $N coordinates"))
    rounding = 8 .* eps.(model.scene.size)                        # by which a position computed on the edge may miss it
    all(.-rounding .≤ m.position .≤ model.scene.size .+ rounding) || throw(ArgumentError(
        "the $name at $(m.position) m needs finite coordinates inside the scene"))
    return nothing
end

validate_monitor(m::FieldTrace, model, ::YeeGrid{N}) where {N} = check_position(m, model, N)

struct FieldTraceState{A,K}
    field::Symbol
    site::Int
    whole_site::Int    # its index in the whole grid; `site` is 0 on a rank that does not own it
    twin::Int          # on a DG mesh with complex fields the same site in the copy for the imaginary part, else 0
    every::Int
    values::A
    record!::K
end

function instantiate_monitor(m::FieldTrace, grid::YeeGrid, ctx)
    place = trace_site(m, whole(grid))
    whole_site = LinearIndices((array_size(whole(grid))..., 3))[place..., m.component]
    I = part_index(grid, place)
    site = all(>(0), I) && owns(grid, m.field, m.component, I) ? LinearIndices((array_size(grid)..., 3))[I..., m.component] : 0
    return FieldTraceState(m.field, site, whole_site, 0, m.every, device_zeros(ctx.backend, field_number(ctx), m.capacity),
                           record_site!(ctx.backend))
end

"The value of type T at a site of a field array, or a complex one from it and its twin."
@inline value_at(::Type{T}, F, i, twin) where {T} = @inbounds F[i]
@inline value_at(::Type{T}, F::AbstractArray{<:Real}, i, twin) where {T<:Complex} = @inbounds complex(F[i], F[twin])

@kernel function record_site!(values, @Const(F), i, twin, k)
    @inbounds values[k] = value_at(eltype(values), F, i, twin)
end

function sample!(s::FieldTraceState, ws)
    ws.n % s.every == 0 || return nothing
    k = ws.n ÷ s.every + 1
    1 ≤ k ≤ length(s.values) || return nothing
    s.site == 0 || s.record!(s.values, s.field === :E ? ws.E : ws.H, s.site, s.twin, k; ndrange = 1)
    return nothing
end

function result(s::FieldTraceState, ws::YeeWorkspace{N}) where {N}
    u, g = ws.units, whole(ws.grid)
    count = min(ws.n ÷ s.every + 1, length(s.values))
    shift = s.field === :E ? 0.0 : ws.grid.dt / 2
    t = [si(u, (k - 1) * s.every * ws.grid.dt - shift, Time()) for k in 1:count]
    scale = unit_scale(u, s.field === :E ? ElectricField() : MagneticField())
    index = Tuple(CartesianIndices((array_size(g)..., 3))[s.whole_site])
    r = site_position(g, s.field, index[4], index)
    position = ntuple(a -> si(u, r[a], Length()), N)
    truncated = ws.n ÷ s.every ≥ length(s.values)
    values = all_sum(ranks_of(ws.grid), host64(s.values)[1:count])         # zeros except on the owner
    return (; t, values = values .* scale, position, truncated)
end

# Nodal DGTD: the node nearest to the position, of the first element that has it. E and H
# share the time of the step.

function validate_monitor(m::FieldTrace, model, mesh::DGMesh)
    check_position(m, model, 2)
    (m.field, m.component) in ((:E, 1), (:E, 2), (:H, 3)) || throw(ArgumentError(
        "NodalDGTD in 2D holds Eˣ, Eʸ and Hᶻ; a FieldTrace of $(m.field)$(AXIS_NAMES[m.component]) has nothing to record"))
    return nothing
end

function instantiate_monitor(m::FieldTrace, mesh::DGMesh, ctx)
    ctx.place === nothing || return PointTraceState(m, mesh, ctx)
    check_film_gap(mesh, ctx.units, m.position, "the FieldTrace")
    x, y = (internal(ctx.units, v, Length()) for v in m.position)
    all_of_it = whole(mesh)
    _, i = findmin(@. (all_of_it.x - x)^2 + (all_of_it.y - y)^2)
    return trace_node(m, mesh, Tuple(i)..., m.component, ctx)
end

"The state of a trace of the component c at node n of element k of the whole mesh."
function trace_node(m::FieldTrace, mesh, n, k, c, ctx)
    site(k) = k == 0 ? 0 : n + mesh.npad * (c - 1) + ncomponents(mesh) * mesh.npad * (k - 1)
    own = site(own_element(mesh, k))
    return FieldTraceState(m.field, own, site(k), own == 0 ? 0 : twin_site(mesh, own), m.every, device_zeros(ctx.backend, field_number(ctx), m.capacity),
                           record_site!(ctx.backend))
end

validate_monitor(m::FieldTrace, model, ::DGMesh3D) = check_position(m, model, 3)

function instantiate_monitor(m::FieldTrace, mesh::DGMesh3D, ctx)
    ctx.place === nothing || return PointTraceState(m, mesh, ctx)
    check_film_gap(mesh, ctx.units, m.position, "the FieldTrace")
    x, y, z = (internal(ctx.units, v, Length()) for v in m.position)
    all_of_it = whole(mesh)
    _, i = findmin(@. (all_of_it.x - x)^2 + (all_of_it.y - y)^2 + (all_of_it.z - z)^2)
    return trace_node(m, mesh, Tuple(i)..., m.field === :E ? m.component : m.component + 3, ctx)
end

function sample!(s::FieldTraceState, ws::DGWorkspace)
    ws.n % s.every == 0 || return nothing
    k = ws.n ÷ s.every + 1
    1 ≤ k ≤ length(s.values) || return nothing
    s.site == 0 || s.record!(s.values, ws.q, s.site, s.twin, k; ndrange = 1)
    return nothing
end

"""
    PointTraceState

A [`FieldTrace`](@ref) on a mesh that changes. It stays at its position, in the element that holds this point now; `basis` has the values of the nodal basis there.
At a node of the first mesh it is in the first element that has it, as on a fixed mesh.
"""
struct PointTraceState{A,V,K}
    field::Symbol
    component::Int             # of the field array
    element::Int               # 0 on a rank that does not own it
    whole_element::Int         # its number in the whole mesh
    twin::Int                  # the element in the copy for the imaginary part of complex fields, else 0
    position::Vector{Float64}  # internal units
    every::Int
    basis::A
    values::V
    record!::K
end

function PointTraceState(m::FieldTrace, mesh::AbstractDGMesh{D}, ctx) where {D}
    (; tree, first_mesh, leaves) = ctx.place
    T, backend, x, nodes = field_type(ctx.precision), ctx.backend, coordinates(first_mesh), barycentric_nodes(mesh.ref)
    r = [internal(ctx.units, l, Length()) for l in m.position]
    apart, i = findmin(sum((x[a] .- r[a]) .^ 2 for a in 1:D))
    if apart ≤ (64eps(maximum(abs, r) + first_mesh.size[i[2]]))^2
        root, at = i[2], nodes[i[1], :]
    else
        found = locate(first_mesh, r)
        found === nothing && throw(ArgumentError("the FieldTrace at $(m.position) m is outside the initial DG mesh"))
        root, φ = found
        at = nodes' * φ
    end
    leaf, λ = leaf_at(tree, root, Tuple(at))
    in_whole, basis = something(findfirst(==(leaf), leaves)), vec(basis_at(mesh.ref, reduce(hcat, λ)))
    element = own_element(mesh, in_whole)
    return PointTraceState(m.field, m.field === :E || D == 2 ? m.component : m.component + 3, element, in_whole,
                           ncopies(mesh) == 1 || element == 0 ? 0 : element + nelements(mesh) ÷ 2, r, m.every, to_device(backend, T.(basis)),
                           device_zeros(backend, field_number(ctx), m.capacity), record_point!(backend))
end

@kernel function record_point!(values, @Const(q), @Const(basis), c, element, twin, sample)
    @inbounds begin
        re, im = zero(eltype(q)), zero(eltype(q))
        for i in eachindex(basis)
            re = muladd(basis[i], q[i, c, element], re)
            twin > 0 && (im = muladd(basis[i], q[i, c, twin], im))
        end
        values[sample] = number_of(eltype(values), re, im)
    end
end
@inline number_of(::Type{<:Real}, re, im) = re
@inline number_of(::Type{<:Complex}, re, im) = complex(re, im)

function sample!(s::PointTraceState, ws)
    ws.n % s.every == 0 || return nothing
    k = ws.n ÷ s.every + 1
    1 ≤ k ≤ length(s.values) || return nothing
    s.element == 0 || s.record!(s.values, ws.q, s.basis, s.component, s.element, s.twin, k; ndrange = 1)
    return nothing
end

function result(s::PointTraceState, ws)
    u, m = ws.units, whole(ws.mesh)
    count = min(ws.n ÷ s.every + 1, length(s.values))
    scale = unit_scale(u, s.field === :E ? ElectricField() : MagneticField())
    return (; t = [si(u, (k - 1) * s.every * m.dt, Time()) for k in 1:count], values = all_sum(ranks_of(ws), host64(s.values)[1:count]) .* scale,
            position = Tuple(si(u, x, Length()) for x in s.position), element = s.whole_element, medium = m.media[m.medium[s.whole_element]].name,
            truncated = ws.n ÷ s.every ≥ length(s.values))
end

function result(s::FieldTraceState, ws::DGWorkspace)
    u = ws.units
    count = min(ws.n ÷ s.every + 1, length(s.values))
    t = [si(u, (k - 1) * s.every * ws.mesh.dt, Time()) for k in 1:count]
    scale = unit_scale(u, s.field === :E ? ElectricField() : MagneticField())
    m = whole(ws.mesh)
    n = mod1(s.whole_site, m.npad)
    element = cld(s.whole_site, m.npad * ncomponents(m))
    medium = m.media[m.medium[element]].name
    r = m isa DGMesh ? (m.x[n, element], m.y[n, element]) :
                       (m.x[n, element], m.y[n, element], m.z[n, element])
    position = map(x -> si(u, x, Length()), r)
    truncated = ws.n ÷ s.every ≥ length(s.values)
    return (; t, values = all_sum(ranks_of(ws), host64(s.values)[1:count]) .* scale, position, element, medium, truncated)
end
