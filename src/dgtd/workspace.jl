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

"One work-item per element (CPU) or per node (GPU); see [`dg_layout`](@ref)."
struct ElementKernels end
struct NodeKernels end

"""
    dg_layout(backend)

How the DG kernels share out the work. On the CPU (KernelAbstractions' POCL backend) one
work-item per element, with the nodes in SIMD lanes and the node-local terms fused in: 3
times faster than one work-item per node on the gold pair. On a GPU one per node.
"""
dg_layout(backend) = backend isa typeof(KernelAbstractions.CPU()) ? ElementKernels() : NodeKernels()

"""
    DGWorkspace

Everything a [`NodalDGTD`](@ref) simulation needs at run time: the mesh, the fields in
internal units on the backend, the Runge–Kutta register, the term states in execution
order, the monitors and the coupling quantities. Made by [`discretize`](@ref).

`q` has the size `(npad, 3, K)`: the nodal values of Eˣ, Eʸ and Hᶻ on each element, in the
first Np of the `npad` rows ([`padded_nodes`](@ref)). E and H share the time `t`.

With [`ElementKernels`](@ref) (the CPU) the terms that act node by node (poles, absorbing
layers, the source's faces) do not run on their own: `locals` holds their arrays, and the
element kernels of `LinearMaxwell` apply them, so each stage reads and writes every element
once before the fields update.
"""
mutable struct DGWorkspace{L,P<:PrecisionPolicy,B,A,St<:Tuple,Sc<:Tuple,Lo<:Tuple,Mo,C<:NamedTuple,Mod,U}
    const model::Mod
    const mesh::DGMesh
    const units::OpticalUnits
    const precision::P
    const backend::B
    const layout::L
    const q::A
    const res::A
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

dimension(::DGWorkspace) = 2

@kernel function rk_update!(q, @Const(res), b)
    i = @index(Global)
    @inbounds q[i] += b * res[i]
end

"""
    step!(ws::DGWorkspace)

Advance by one time step: five Runge–Kutta stages, each running the terms in execution
order and updating the fields; then the monitors sample. Allocates nothing.
"""
function step!(ws::DGWorkspace)
    ws.n == 0 && sample_all!(Tuple(ws.monitors), ws)
    dt = ws.mesh.dt
    for stage in 1:5
        info = StageInfo(ws.n, ws.t + LSRK_C[stage] * dt, dt, LSRK_A[stage], LSRK_B[stage])
        run_stage!(ws.schedule, ws, info)
        ws.update!(ws.q, ws.res, eltype(ws.q)(info.b); ndrange = length(ws.q))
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

const DG_COMPONENTS = ("Ex", "Ey", "Hz")

function check_finite(ws::DGWorkspace)
    all(isfinite, ws.q) && return nothing
    q = Array(ws.q)
    I = CartesianIndices(q)[findfirst(!isfinite, q)]
    n, c, k = Tuple(I)
    u = ws.units
    x, y = si(u, ws.mesh.x[n, k], Length()), si(u, ws.mesh.y[n, k], Length())
    error("$(DG_COMPONENTS[c]) is $(q[I]) at x = $(format_length(x)), y = $(format_length(y)) (triangle $k) " *
          "after step $(ws.n) (t = $(format_time(si(u, ws.t, Time())))): the simulation is unstable or a source is not finite")
end

function results(ws::DGWorkspace)
    KernelAbstractions.synchronize(ws.backend)
    return map(m -> result(m, ws), ws.monitors)
end

"""
    fields(ws::DGWorkspace) -> (; t, x, y, E, H)

Copies of the fields in SI units at the time `t` (s): `E.x`, `E.y` (V/m) and `H.z` (A/m),
each an Np × K array of nodal values, with the node positions `x`, `y` (m).
"""
function fields(ws::DGWorkspace)
    KernelAbstractions.synchronize(ws.backend)
    u, m = ws.units, ws.mesh
    q = Float64.(Array(ws.q))[1:nnodes(m), :, :]
    sE, sH = unit_scale(u, ElectricField()), unit_scale(u, MagneticField())
    return (; t = si(u, ws.t, Time()), x = m.x .* unit_scale(u, Length()), y = m.y .* unit_scale(u, Length()),
            E = (x = q[:, 1, :] .* sE, y = q[:, 2, :] .* sE), H = (; z = q[:, 3, :] .* sH))
end

"""
    set_initial_field!(ws::DGWorkspace, E; H = nothing)

Set the fields before the first step: `E(x, y)` returns (Eˣ, Eʸ, Eᶻ) in V/m and `H(x, y)`
returns (Hˣ, Hʸ, Hᶻ) in A/m, both at the time 0 and evaluated at every node. Only Eˣ, Eʸ and
Hᶻ exist in this discretization; the other components must be zero.
"""
function set_initial_field!(ws::DGWorkspace, Efun; H = nothing)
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

"""
    field_energy(ws::DGWorkspace) -> W

The discrete electromagnetic energy (internal units, per unit length):
½ Σₖ (ε∞ Eˣᵀ Mₖ Eˣ + ε∞ Eʸᵀ Mₖ Eʸ + Hᶻᵀ Mₖ Hᶻ), with the mass matrices of
[`mass_matrix`](@ref). The upwind flux and the perfect conductors only remove energy, so
in a closed domain without sources it never grows.
"""
function field_energy(ws::DGWorkspace)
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
