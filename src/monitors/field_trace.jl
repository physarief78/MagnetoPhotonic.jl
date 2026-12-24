"""
    FieldTrace(; position, component, every = 1, capacity = 2^17)

The time trace of one field component, `:Ex`, `:Ey`, `:Ez`, `:Hx`, `:Hy` or `:Hz`, at the
site nearest to `position` (m), recorded on the device every `every` steps, at most
`capacity` samples. The result holds the times (s; H is taken half a step before E) and
the values in V/m or A/m, complex with a [`BlochPeriodic`](@ref). Both fields share the same timestamp on DG meshes.
`position` is the actual sampled site (m). On DG meshes `element` and `medium`
identify the chosen trace at a shared node. `truncated` flags dropped samples.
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

function validate_monitor(m::FieldTrace, model, grid::YeeGrid{N}) where {N}
    length(m.position) == N || throw(ArgumentError("a FieldTrace in a $(N)D scene needs $N coordinates"))
    return nothing
end

struct FieldTraceState{A,K}
    field::Symbol
    site::Int
    twin::Int          # on a DG mesh with complex fields the same site in the copy for the imaginary part, else 0
    every::Int
    values::A
    record!::K
end

function instantiate_monitor(m::FieldTrace, grid::YeeGrid, ctx)
    I = trace_site(m, grid)
    site = LinearIndices((array_size(grid)..., 3))[I..., m.component]
    return FieldTraceState(m.field, site, 0, m.every, device_zeros(ctx.backend, field_number(ctx), m.capacity),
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
    s.record!(s.values, s.field === :E ? ws.E : ws.H, s.site, s.twin, k; ndrange = 1)
    return nothing
end

function result(s::FieldTraceState, ws::YeeWorkspace{N}) where {N}
    u = ws.units
    count = min(ws.n ÷ s.every + 1, length(s.values))
    shift = s.field === :E ? 0.0 : ws.grid.dt / 2
    t = [si(u, (k - 1) * s.every * ws.grid.dt - shift, Time()) for k in 1:count]
    scale = unit_scale(u, s.field === :E ? ElectricField() : MagneticField())
    index = Tuple(CartesianIndices((array_size(ws.grid)..., 3))[s.site])
    r = site_position(ws.grid, s.field, index[4], index)
    position = ntuple(a -> si(u, r[a], Length()), N)
    truncated = ws.n ÷ s.every ≥ length(s.values)
    return (; t, values = host64(s.values)[1:count] .* scale, position, truncated)
end

# Nodal DGTD: the node nearest to the position, of the first element that has it. E and H
# share the time of the step.

function validate_monitor(m::FieldTrace, model, mesh::DGMesh)
    length(m.position) == 2 || throw(ArgumentError("a FieldTrace in a 2D scene needs 2 coordinates"))
    (m.field, m.component) in ((:E, 1), (:E, 2), (:H, 3)) || throw(ArgumentError(
        "NodalDGTD in 2D holds Eˣ, Eʸ and Hᶻ; a FieldTrace of $(m.field)$(AXIS_NAMES[m.component]) has nothing to record"))
    return nothing
end

function instantiate_monitor(m::FieldTrace, mesh::DGMesh, ctx)
    check_film_gap(mesh, ctx.units, m.position, "the FieldTrace")
    x, y = (internal(ctx.units, v, Length()) for v in m.position)
    _, i = findmin(@. (mesh.x - x)^2 + (mesh.y - y)^2)
    n, k = Tuple(i)
    Np = mesh.npad
    site = n + Np * (m.component - 1) + 3Np * (k - 1)
    return FieldTraceState(m.field, site, twin_site(mesh, site), m.every, device_zeros(ctx.backend, field_number(ctx), m.capacity),
                           record_site!(ctx.backend))
end

function validate_monitor(m::FieldTrace, model, mesh::DGMesh3D)
    length(m.position) == 3 || throw(ArgumentError("a FieldTrace in a 3D scene needs 3 coordinates"))
    return nothing
end

function instantiate_monitor(m::FieldTrace, mesh::DGMesh3D, ctx)
    check_film_gap(mesh, ctx.units, m.position, "the FieldTrace")
    x, y, z = (internal(ctx.units, v, Length()) for v in m.position)
    _, i = findmin(@. (mesh.x - x)^2 + (mesh.y - y)^2 + (mesh.z - z)^2)
    n, k = Tuple(i)
    Np = mesh.npad
    comp = m.field === :E ? m.component : m.component + 3
    site = n + Np * (comp - 1) + 6Np * (k - 1)
    return FieldTraceState(m.field, site, twin_site(mesh, site), m.every, device_zeros(ctx.backend, field_number(ctx), m.capacity),
                           record_site!(ctx.backend))
end

function sample!(s::FieldTraceState, ws::DGWorkspace)
    ws.n % s.every == 0 || return nothing
    k = ws.n ÷ s.every + 1
    1 ≤ k ≤ length(s.values) || return nothing
    s.record!(s.values, ws.q, s.site, s.twin, k; ndrange = 1)
    return nothing
end

function result(s::FieldTraceState, ws::DGWorkspace)
    u = ws.units
    count = min(ws.n ÷ s.every + 1, length(s.values))
    t = [si(u, (k - 1) * s.every * ws.mesh.dt, Time()) for k in 1:count]
    scale = unit_scale(u, s.field === :E ? ElectricField() : MagneticField())
    m = ws.mesh
    n = mod1(s.site, m.npad)
    element = cld(s.site, m.npad * ncomponents(m))
    medium = m.media[m.medium[element]].name
    r = m isa DGMesh ? (m.x[n, element], m.y[n, element]) :
                       (m.x[n, element], m.y[n, element], m.z[n, element])
    position = map(x -> si(u, x, Length()), r)
    truncated = ws.n ÷ s.every ≥ length(s.values)
    return (; t, values = host64(s.values)[1:count] .* scale, position, element, medium, truncated)
end
