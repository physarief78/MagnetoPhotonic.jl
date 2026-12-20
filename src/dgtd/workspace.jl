"""
    RKStage()

The phase of a [`NodalDGTD`](@ref) step: one stage of the low-storage Runge–Kutta method.
Every term of a DG workspace runs in every stage.
"""
struct RKStage end

"""
    StageInfo(n, t, dt, a, b)

What `apply_term!` learns about a Runge–Kutta stage: the step index `n`, the time `t` of
the stage, the time step and the coefficients of the low-storage update

    r ← a r + Δt f(t, u),    u ← u + b r,

applied to the fields and to every variable of the terms. `LinearMaxwell` runs first and
forms a r + Δt (∇× terms); the other terms add Δt times their own rates to r.
"""
struct StageInfo
    n::Int
    t::Float64
    dt::Float64
    a::Float64
    b::Float64
end

# Carpenter and Kennedy (1994), five stages, fourth order: the solution 3 of their table.
const LSRK_A = (0.0, -567301805773 / 1357537059087, -2404267990393 / 2016746695238,
                -3550918686646 / 2091501179385, -1275806237668 / 842570457699)
const LSRK_B = (1432997174477 / 9575080441755, 5161836677717 / 13612068292357, 1720146321549 / 2090206949498,
                3134564353537 / 4481467310338, 2277821191437 / 14882151754819)
const LSRK_C = (0.0, 1432997174477 / 9575080441755, 2526269341429 / 6820363962896,
                2006345519317 / 3224310063776, 2802321613138 / 2924317926251)

"One work-item per element (CPU) or per node/block (GPU); see [`dg_layout`](@ref)."
struct ElementKernels end
struct NodeKernels end

"""
    dg_layout(backend)

How the DG kernels share out the work. On the CPU (KernelAbstractions' POCL backend) one
work-item per element, with the nodes in SIMD lanes and the node-local terms fused in. On
a GPU, parallel work-groups over nodes/blocks.
"""
dg_layout(backend) = backend isa typeof(KernelAbstractions.CPU()) ? ElementKernels() : NodeKernels()

"""
    DGWorkspace

Everything a [`NodalDGTD`](@ref) simulation needs at run time: the 2D or 3D mesh, the
fields in internal units on the backend, the Runge–Kutta register, the term states in
execution order, the monitors and the coupling quantities. Made by [`discretize`](@ref).

In 2D, `q` has size `(npad, 3, K)` for `(Eˣ, Eʸ, Hᶻ)`. In 3D, `q` has size `(npad, 6, K)`
for `(Eˣ, Eʸ, Eᶻ, Hˣ, Hʸ, Hᶻ)`. The nodal values sit in the first Np of the `npad` rows
([`padded_nodes`](@ref) on the CPU; `npad == Np` on a 3D GPU). E and H share the time `t`.

With [`ElementKernels`](@ref) (the CPU) the terms that act node by node (poles, absorbing
layers, the source's faces) do not run on their own: `locals` holds their arrays, and the
element kernels of `LinearMaxwell` apply them, so each stage reads and writes every element
once before the fields update.

On 3D GPUs a second field buffer `q_next` lets bulk elements fuse `q_next = q + b res` into
the Maxwell stage kernel, swapping `(q, q_next)` after each stage so `ws.q` always holds the
live field after any step (odd or even).
"""
mutable struct DGWorkspace{M<:AbstractDGMesh,L,P<:PrecisionPolicy,B,A,QN,LE,St<:Tuple,Sc<:Tuple,Lo<:Tuple,Mo,C<:NamedTuple,Mod,U}
    const model::Mod
    const mesh::M
    const units::OpticalUnits
    const precision::P
    const backend::B
    const layout::L
    q::A
    q_next::QN
    const res::A
    const local_elements::LE
    const states::St
    const term_names::Vector{String}
    const schedule::Sc
    const locals::Lo
    const monitors::Mo
    const coupling::C
    const update!::U
    n::Int
    t::Float64
end

dimension(ws::DGWorkspace) = dimension(ws.mesh)

"The workspace `ws` with its mesh replaced by `mesh` (same arrays and states)."
with_mesh(ws::DGWorkspace, mesh) =
    DGWorkspace(ws.model, mesh, ws.units, ws.precision, ws.backend, ws.layout, ws.q, ws.q_next, ws.res,
                ws.local_elements, ws.states, ws.term_names, ws.schedule, ws.locals, ws.monitors,
                ws.coupling, ws.update!, ws.n, ws.t)

@kernel function rk_update!(q, @Const(res), b)
    i = @index(Global)
    @inbounds q[i] += b * res[i]
end

@kernel function rk_update_subset!(qn, @Const(q), @Const(res), @Const(elements), b)
    i, c, e = @index(Global, NTuple)
    @inbounds begin
        k = Int(elements[e])
        qn[i, c, k] = muladd(b, res[i, c, k], q[i, c, k])
    end
end

@inline function finish_rk_stage!(ws::DGWorkspace{M,L,P,B,A,Nothing}, b) where {M,L,P,B,A<:AbstractArray}
    ws.update!(ws.q, ws.res, b; ndrange = length(ws.q))
    return nothing
end

@inline function finish_rk_stage!(ws::DGWorkspace{M,L,P,B,A,A}, b) where {M,L,P,B,A<:AbstractArray}
    if !isempty(ws.local_elements)
        ws.update!(ws.q_next, ws.q, ws.res, ws.local_elements, b;
                   ndrange = (size(ws.q, 1), size(ws.q, 2), length(ws.local_elements)))
    end
    ws.q, ws.q_next = ws.q_next, ws.q
    return nothing
end

"""
    step!(ws::DGWorkspace)

Advance by one time step: five Runge–Kutta stages, each running the terms in execution
order and updating the fields; then the monitors sample. Allocates nothing on the CPU.
"""
function step!(ws::DGWorkspace)
    ws.n == 0 && sample_all!(Tuple(ws.monitors), ws)
    dt = ws.mesh.dt
    for stage in 1:5
        info = StageInfo(ws.n, ws.t + LSRK_C[stage] * dt, dt, LSRK_A[stage], LSRK_B[stage])
        run_stage!(ws.schedule, ws, info)
        finish_rk_stage!(ws, eltype(ws.q)(info.b))
    end
    ws.n += 1
    ws.t = ws.n * dt
    sample_all!(Tuple(ws.monitors), ws)
    return ws
end

@inline run_stage!(::Tuple{}, ws, info) = nothing
@inline function run_stage!(states::Tuple, ws, info)
    apply_term!(first(states), ws, RKStage(), info)
    return run_stage!(Base.tail(states), ws, info)
end

"""
    solve!(ws::DGWorkspace; tstop)

Step until the time reaches `tstop` (s) and return the monitor results in SI units. Every
1024 steps, and at the end, the fields are checked for values that are not finite.
"""
function solve!(ws::DGWorkspace; tstop)
    t_end = internal(ws.units, to_si(tstop, Time()), Time())
    nsteps = max(0, ceil(Int, (t_end - ws.t) / ws.mesh.dt - 1e-9))
    for s in 1:nsteps
        step!(ws)
        (s % 1024 == 0 || s == nsteps) && check_finite(ws)
    end
    KernelAbstractions.synchronize(ws.backend)
    return results(ws)
end

const DG_COMPONENTS_2D = ("Ex", "Ey", "Hz")
const DG_COMPONENTS_3D = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")

function check_finite(ws::DGWorkspace{DGMesh})
    all(isfinite, ws.q) && return nothing
    q = Array(ws.q)
    I = CartesianIndices(q)[findfirst(!isfinite, q)]
    n, c, k = Tuple(I)
    u = ws.units
    x, y = si(u, ws.mesh.x[n, k], Length()), si(u, ws.mesh.y[n, k], Length())
    error("$(DG_COMPONENTS_2D[c]) is $(q[I]) at x = $(format_length(x)), y = $(format_length(y)) (triangle $k) " *
          "after step $(ws.n) (t = $(format_time(si(u, ws.t, Time())))): the simulation is unstable or a source is not finite")
end

function check_finite(ws::DGWorkspace{DGMesh3D})
    all(isfinite, ws.q) && return nothing
    q = Array(ws.q)
    I = CartesianIndices(q)[findfirst(!isfinite, q)]
    n, c, k = Tuple(I)
    u = ws.units
    x = si(u, ws.mesh.x[n, k], Length())
    y = si(u, ws.mesh.y[n, k], Length())
    z = si(u, ws.mesh.z[n, k], Length())
    error("$(DG_COMPONENTS_3D[c]) is $(q[I]) at x = $(format_length(x)), y = $(format_length(y)), z = $(format_length(z)) " *
          "(tetrahedron $k) after step $(ws.n) (t = $(format_time(si(u, ws.t, Time())))): the simulation is unstable or a source is not finite")
end

function results(ws::DGWorkspace)
    KernelAbstractions.synchronize(ws.backend)
    return map(m -> result(m, ws), ws.monitors)
end

"""
    fields(ws::DGWorkspace)

Copies of the fields in SI units at the time `t` (s). In 2D: `(; t, x, y, E = (x, y), H = (; z))`.
In 3D: `(; t, x, y, z, E = (x, y, z), H = (x, y, z))`.
"""
function fields(ws::DGWorkspace{DGMesh})
    KernelAbstractions.synchronize(ws.backend)
    u, m = ws.units, ws.mesh
    q = Float64.(Array(ws.q))[1:nnodes(m), :, :]
    sE, sH = unit_scale(u, ElectricField()), unit_scale(u, MagneticField())
    sL = unit_scale(u, Length())
    return (; t = si(u, ws.t, Time()), x = m.x .* sL, y = m.y .* sL,
            E = (x = q[:, 1, :] .* sE, y = q[:, 2, :] .* sE), H = (; z = q[:, 3, :] .* sH))
end

function fields(ws::DGWorkspace{DGMesh3D})
    KernelAbstractions.synchronize(ws.backend)
    u, m = ws.units, ws.mesh
    q = Float64.(Array(ws.q))[1:nnodes(m), :, :]
    sE, sH = unit_scale(u, ElectricField()), unit_scale(u, MagneticField())
    sL = unit_scale(u, Length())
    return (; t = si(u, ws.t, Time()), x = m.x .* sL, y = m.y .* sL, z = m.z .* sL,
            E = (x = q[:, 1, :] .* sE, y = q[:, 2, :] .* sE, z = q[:, 3, :] .* sE),
            H = (x = q[:, 4, :] .* sH, y = q[:, 5, :] .* sH, z = q[:, 6, :] .* sH))
end

"""
    set_initial_field!(ws::DGWorkspace, E; H = nothing)

Set the fields before the first step: `E(r...)` returns `(Eˣ, Eʸ, Eᶻ)` in V/m and `H(r...)`
returns `(Hˣ, Hʸ, Hᶻ)` in A/m, both at time 0 and evaluated at every node. In 2D, `r` is
`(x, y)` and only Eˣ, Eʸ and Hᶻ exist: the other components must be zero. In 3D, `r` is
`(x, y, z)`.
"""
function set_initial_field!(ws::DGWorkspace{DGMesh}, Efun; H = nothing)
    ws.n == 0 || throw(ArgumentError("set_initial_field! works only before the first step"))
    u, m = ws.units, ws.mesh
    q = zeros(eltype(ws.q), size(ws.q))
    for k in axes(q, 3), n in 1:nnodes(m)
        r = (si(u, m.x[n, k], Length()), si(u, m.y[n, k], Length()))
        e = Efun(r...)
        to_si(e[3], ElectricField()) == 0 || throw(ArgumentError("NodalDGTD in 2D holds Eˣ, Eʸ and Hᶻ: Eᶻ must be zero"))
        q[n, 1, k] = internal(u, to_si(e[1], ElectricField()), ElectricField())
        q[n, 2, k] = internal(u, to_si(e[2], ElectricField()), ElectricField())
        if H !== nothing
            h = H(r...)
            to_si(h[1], MagneticField()) == 0 && to_si(h[2], MagneticField()) == 0 ||
                throw(ArgumentError("NodalDGTD in 2D holds Eˣ, Eʸ and Hᶻ: Hˣ and Hʸ must be zero"))
            q[n, 3, k] = internal(u, to_si(h[3], MagneticField()), MagneticField())
        end
    end
    copyto!(ws.q, q)
    for s in ws.states
        refresh_term!(s, ws)
    end
    return ws
end

function set_initial_field!(ws::DGWorkspace{DGMesh3D}, Efun; H = nothing)
    ws.n == 0 || throw(ArgumentError("set_initial_field! works only before the first step"))
    u, m = ws.units, ws.mesh
    q = zeros(eltype(ws.q), size(ws.q))
    for k in axes(q, 3), n in 1:nnodes(m)
        r = (si(u, m.x[n, k], Length()), si(u, m.y[n, k], Length()), si(u, m.z[n, k], Length()))
        e = Efun(r...)
        q[n, 1, k] = internal(u, to_si(e[1], ElectricField()), ElectricField())
        q[n, 2, k] = internal(u, to_si(e[2], ElectricField()), ElectricField())
        q[n, 3, k] = internal(u, to_si(e[3], ElectricField()), ElectricField())
        if H !== nothing
            h = H(r...)
            q[n, 4, k] = internal(u, to_si(h[1], MagneticField()), MagneticField())
            q[n, 5, k] = internal(u, to_si(h[2], MagneticField()), MagneticField())
            q[n, 6, k] = internal(u, to_si(h[3], MagneticField()), MagneticField())
        end
    end
    copyto!(ws.q, q)
    for s in ws.states
        refresh_term!(s, ws)
    end
    return ws
end

"""
    field_energy(ws::DGWorkspace) -> W

The discrete electromagnetic energy in internal units (per unit length in 2D, total in 3D),
measured with [`mass_matrix`](@ref): ½ Σₖ (ε∞ Eᵀ Mₖ E + Hᵀ Mₖ H). With upwind fluxes and
perfect-conductor walls, W never grows in a closed source-free domain.
"""
function field_energy(ws::DGWorkspace{DGMesh})
    m = ws.mesh
    q = Float64.(Array(ws.q))[1:nnodes(m), :, :]
    W = 0.0
    for k in axes(q, 3)
        M = mass_matrix(m, k)
        ε = m.media[m.medium[k]].eps_inf
        Ex, Ey, Hz = view(q, :, 1, k), view(q, :, 2, k), view(q, :, 3, k)
        W += (ε * (dot(Ex, M, Ex) + dot(Ey, M, Ey)) + dot(Hz, M, Hz)) / 2
    end
    return W
end

function field_energy(ws::DGWorkspace{DGMesh3D})
    m = ws.mesh
    q = Float64.(Array(ws.q))[1:nnodes(m), :, :]
    W = 0.0
    for k in axes(q, 3)
        M = mass_matrix(m, k)
        ε = m.media[m.medium[k]].eps_inf
        We = dot(view(q, :, 1, k), M, view(q, :, 1, k)) +
             dot(view(q, :, 2, k), M, view(q, :, 2, k)) +
             dot(view(q, :, 3, k), M, view(q, :, 3, k))
        Wh = dot(view(q, :, 4, k), M, view(q, :, 4, k)) +
             dot(view(q, :, 5, k), M, view(q, :, 5, k)) +
             dot(view(q, :, 6, k), M, view(q, :, 6, k))
        W += (ε * We + Wh) / 2
    end
    return W
end
