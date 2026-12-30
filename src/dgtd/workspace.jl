"""
    RKStage()

The phase of a [`NodalDGTD`](@ref) step: one stage of the low-storage Runge–Kutta method. Every
term of a DG workspace runs in every stage, except those that wait for the end of the step
([`runs_in_stages`](@ref)).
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

# Low-storage Runge–Kutta methods in Williamson's 2N form: per stage the register
# r ← A r + Δt L(q, t + C Δt) and the fields q ← q + B r.
#
# 2D: Carpenter and Kennedy (1994), five stages, fourth order (solution 3 of their table).
const LSRK5 = (A = (0.0, -567301805773 / 1357537059087, -2404267990393 / 2016746695238,
                    -3550918686646 / 2091501179385, -1275806237668 / 842570457699),
               B = (1432997174477 / 9575080441755, 5161836677717 / 13612068292357, 1720146321549 / 2090206949498,
                    3134564353537 / 4481467310338, 2277821191437 / 14882151754819),
               C = (0.0, 1432997174477 / 9575080441755, 2526269341429 / 6820363962896,
                    2006345519317 / 3224310063776, 2802321613138 / 2924317926251))

# 3D in Float64: Niegemann, Diehl and Busch (2012), J. Comput. Phys. 231, 364, fourteen
# stages, fourth order, with a stability region shaped for upwind DG Maxwell spectra. On the
# gold-sphere meshes its stable step is 4.0 times that of the five-stage method for 2.8 times
# the stages. Its coefficients are large (|A| up to 7.1) and the register values they build
# nearly cancel; with Float32 fields that cancellation leaves rounding noise 100 times that of
# the five-stage method, so MixedPrecision keeps the five-stage method.
const LSRK14 = (A = (0.0, -0.718801210867241, -0.778533117342157, -0.0053282796654044, -0.8552979934029281,
                     -3.9564138245774565, -1.5780575380587385, -2.0837094552574054, -0.748333418276161,
                     -0.7032861106563359, 0.0013917096117681, -0.093207536963746, -0.9514200470875948,
                     -7.1151571693922548),
                B = (0.0367762454319673, 0.3136296607553959, 0.1531848691869027, 0.0030097086818182,
                     0.332629379064611, 0.2440251405350864, 0.3718879239592277, 0.6204126221582444,
                     0.1524043173028741, 0.0760894927419266, 0.0077604214040978, 0.0024647284755382,
                     0.0780348340049386, 5.5059777270269628),
                C = (0.0, 0.0367762454319673, 0.1249685262725025, 0.2446177702277698, 0.247614953107042,
                     0.2969311120382472, 0.3978149645802642, 0.5270854589440328, 0.6981269994175695,
                     0.8190890835352128, 0.8527059887098624, 0.8604711817462826, 0.8627060376969976,
                     0.8734213127600976))

"""
    rk_method(mesh, precision)
    rk_method(ws::DGWorkspace)

The Runge–Kutta method of a DG workspace: `LSRK14` for 3D meshes with Float64 fields (as in
[`Float64Precision`](@ref)), `LSRK5` otherwise.
"""
rk_method(::AbstractDGMesh, ::PrecisionPolicy) = LSRK5
rk_method(::AbstractDGMesh{3}, ::PrecisionPolicy{Float64}) = LSRK14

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

"Items per workgroup of kernels that do one element or face each: a CPU thread takes one, a GPU fills its lanes."
element_group(backend) = dg_layout(backend) isa ElementKernels ? 1 : 64

"""
    DGWorkspace

Everything a [`NodalDGTD`](@ref) simulation needs at run time: the 2D or 3D mesh, the
fields in internal units on the backend, the Runge–Kutta register, the term states in
execution order, the monitors and the coupling quantities. Made by [`discretize`](@ref).

In 2D, `q` has size `(npad, 3, K)` for `(Eˣ, Eʸ, Hᶻ)`. In 3D, `q` has size `(npad, 6, K)`
for `(Eˣ, Eʸ, Eᶻ, Hˣ, Hʸ, Hᶻ)`. The nodal values sit in the first Np of the `npad` rows
([`padded_nodes`](@ref) on the CPU; `npad == Np` on a 3D GPU). E and H share the time `t`.
With a [`BlochPeriodic`](@ref) K counts the elements for the real part of the fields and then those
for the imaginary part, and `q` has ghost elements behind them (`dgtd/bloch.jl`).

With [`ElementKernels`](@ref) (the CPU) the terms that act node by node (poles, absorbing
layers, the source's faces) do not run on their own: `locals` holds their arrays, and the
element kernels of `LinearMaxwell` apply them, so each stage reads and writes every element
once before the fields update. `schedule` holds the states that run in every stage, and `ends`
those that run after the last one, with their clocks.

On 3D GPUs a second field buffer `q_next` lets bulk elements fuse `q_next = q + b res` into
the Maxwell stage kernel, swapping `(q, q_next)` after each stage so `ws.q` always holds the
live field after any step (odd or even).

With [`ADER_LTS`](@ref) `steps` holds its [`LocalSteps`](@ref), and `res` the time integrals of the fields with some more
columns for neighbours of another step (`dgtd/local_steps.jl`). With [`RungeKutta`](@ref) `steps` is `nothing`.

With a [`RefinementPolicy`](@ref) `refinement` holds its [`Refinement`](@ref), and a change of the mesh replaces the mesh and all that
belongs to it (`dgtd/refinement.jl`).
"""
mutable struct DGWorkspace{M<:AbstractDGMesh,L,P<:PrecisionPolicy,B,A,QN,LE,St<:Tuple,Sc<:Tuple,En<:Tuple,Lo<:Tuple,Mo,C<:NamedTuple,Mod,U,G,LS,R}
    const model::Mod
    mesh::M
    const units::OpticalUnits
    const precision::P
    const backend::B
    const layout::L
    q::A
    q_next::QN
    res::A
    local_elements::LE
    states::St
    const term_names::Vector{String}
    schedule::Sc
    ends::En
    locals::Lo
    monitors::Mo
    coupling::C
    const update!::U
    ghosts::G
    steps::LS
    const refinement::R
    n::Int
    t::Float64
end

dimension(ws::DGWorkspace) = dimension(ws.mesh)

"The workspace `ws` with its mesh replaced by `mesh` (same arrays and states)."
with_mesh(ws::DGWorkspace, mesh) =
    DGWorkspace(ws.model, mesh, ws.units, ws.precision, ws.backend, ws.layout, ws.q, ws.q_next, ws.res,
                ws.local_elements, ws.states, ws.term_names, ws.schedule, ws.ends, ws.locals, ws.monitors,
                ws.coupling, ws.update!, ws.ghosts, ws.steps, ws.refinement, ws.n, ws.t)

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
    ws.update!(ws.q, ws.res, b; ndrange = length(ws.res))
    fill_halo!(ws)
    return nothing
end

@inline function finish_rk_stage!(ws::DGWorkspace{M,L,P,B,A,A}, b) where {M,L,P,B,A<:AbstractArray}
    if !isempty(ws.local_elements)
        ws.update!(ws.q_next, ws.q, ws.res, ws.local_elements, b;
                   ndrange = (size(ws.q, 1), size(ws.q, 2), length(ws.local_elements)))
    end
    ws.q, ws.q_next = ws.q_next, ws.q
    fill_halo!(ws)
    return nothing
end

rk_method(ws::DGWorkspace) = rk_method(ws.mesh, ws.precision)

"""
    step!(ws::DGWorkspace)

Advance by one time step: the stages of the low-storage Runge–Kutta method (14 in 3D with
Float64 fields, 5 otherwise; `rk_method`), each running the terms in execution order and
updating the fields; then the terms that wait for the end of the step; then the monitors sample.
With [`ADER_LTS`](@ref) it is the longest of the local steps, after which all elements meet again.
Allocates nothing on the CPU, except where a [`RefinementPolicy`](@ref) looks at the fields before the step.
"""
step!(ws::DGWorkspace) = step_with_stages!(ws, nothing)

# A recorder can observe the inputs of each Runge–Kutta stage. Ordinary solves specialize it away.
function step_with_stages!(ws::DGWorkspace, before_stage::F) where {F}
    ws.n == 0 && sample_all!(Tuple(ws.monitors), ws)
    refine!(ws, ws.refinement)
    step_unwatched!(ws, before_stage)
    sample_all!(Tuple(ws.monitors), ws)
    return ws
end

"The step without the monitors, on the mesh as it is."
function step_unwatched!(ws::DGWorkspace, before_stage::F = nothing) where {F}
    before_stage === nothing ? advance!(ws, ws.steps) : advance!(ws, ws.steps, before_stage)
    return finish_dg_step!(ws)
end

function finish_dg_step!(ws)
    dt = ws.mesh.dt
    run_phase!(ws.ends, ws, EndStep(), StepInfo(ws.n, ws.t, dt))
    ws.n += 1
    ws.t = ws.n * dt
    return ws
end

"""
    advance!(ws, steps)

The fields and the variables of the terms one time step on, by the Runge–Kutta method or the [`LocalSteps`](@ref).
"""
function advance!(ws, ::Nothing, before_stage::F = nothing) where {F}
    dt = ws.mesh.dt
    (; A, B, C) = rk_method(ws)
    for stage in eachindex(A)
        info = StageInfo(ws.n, ws.t + C[stage] * dt, dt, A[stage], B[stage])
        before_stage === nothing || before_stage(stage)
        run_stage!(ws.schedule, ws, info)
        finish_rk_stage!(ws, eltype(ws.q)(info.b))
    end
    return nothing
end

@inline run_stage!(::Tuple{}, ws, info) = nothing
@inline function run_stage!(states::Tuple, ws, info)
    apply_term!(first(states), ws, RKStage(), info)
    return run_stage!(Base.tail(states), ws, info)
end

"""
    solve!(ws::DGWorkspace; tstop, checkpoint_path = nothing, checkpoint_every = 0)

Step until the time reaches `tstop` (s) and return the monitor results in SI units. Every
1024 steps, and at the end, the fields are checked for values that are not finite.

If `checkpoint_path` is given (requires `using HDF5`), an atomic HDF5 checkpoint is saved
every `checkpoint_every` steps (when `checkpoint_every > 0`) and at the end of the run.
"""
function solve!(ws::DGWorkspace; tstop, checkpoint_path = nothing, checkpoint_every::Integer = 0)
    run_to!(ws, tstop; checkpoint_path, checkpoint_every)
    return results(ws)
end

"Step until the time reaches `tstop` (s), optionally saving periodic and final HDF5 checkpoints."
function run_to!(ws::DGWorkspace, tstop; checkpoint_path = nothing, checkpoint_every::Integer = 0)
    every = check_checkpoint_args(checkpoint_path, checkpoint_every)
    t_end = internal(ws.units, to_si(tstop, Time()), Time())
    nsteps = max(0, ceil(Int, (t_end - ws.t) / ws.mesh.dt - 1e-9))
    last_saved = -1
    for s in 1:nsteps
        step!(ws)
        (s % 1024 == 0 || s == nsteps) && check_finite(ws)
        if checkpoint_path !== nothing && every > 0 && ws.n % every == 0
            save_checkpoint(checkpoint_path, ws)
            last_saved = ws.n
        end
    end
    KernelAbstractions.synchronize(ws.backend)
    if checkpoint_path !== nothing && last_saved != ws.n
        save_checkpoint(checkpoint_path, ws)
    end
    return ws
end

const DG_COMPONENTS_2D = ("Ex", "Ey", "Hz")
const DG_COMPONENTS_3D = ("Ex", "Ey", "Ez", "Hx", "Hy", "Hz")

function check_finite(ws::DGWorkspace{DGMesh})
    all(isfinite, ws.q) && return nothing
    q = Array(ws.q)
    I = CartesianIndices(q)[findfirst(!isfinite, q)]
    n, c, k = min.(Tuple(I), (nnodes(ws.mesh), size(q, 2), nelements(ws.mesh)))
    u = ws.units
    x, y = si(u, ws.mesh.x[n, k], Length()), si(u, ws.mesh.y[n, k], Length())
    error("$(DG_COMPONENTS_2D[c]) is $(q[I]) at x = $(format_length(x)), y = $(format_length(y)) (triangle $k) " *
          "after step $(ws.n) (t = $(format_time(si(u, ws.t, Time())))): the simulation is unstable or a source is not finite")
end

function check_finite(ws::DGWorkspace{DGMesh3D})
    all(isfinite, ws.q) && return nothing
    q = Array(ws.q)
    I = CartesianIndices(q)[findfirst(!isfinite, q)]
    n, c, k = min.(Tuple(I), (nnodes(ws.mesh), size(q, 2), nelements(ws.mesh)))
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

"The fields at the nodes of the elements in double precision, complex with a [`BlochPeriodic`](@ref)."
host_fields(ws::DGWorkspace) = joined_copies(host64(ws.q)[1:nnodes(ws.mesh), :, 1:nelements(ws.mesh)], ws.mesh)

"""
    fields(ws::DGWorkspace)

Copies of the fields in SI units at the time `t` (s). In 2D: `(; t, x, y, E = (x, y), H = (; z))`.
In 3D: `(; t, x, y, z, E = (x, y, z), H = (x, y, z))`. With a [`BlochPeriodic`](@ref) the
fields are complex.
"""
function fields(ws::DGWorkspace{DGMesh})
    KernelAbstractions.synchronize(ws.backend)
    u, m, q, K = ws.units, ws.mesh, host_fields(ws), 1:nelements(ws.mesh) ÷ ncopies(ws.mesh)
    sE, sH = unit_scale(u, ElectricField()), unit_scale(u, MagneticField())
    sL = unit_scale(u, Length())
    return (; t = si(u, ws.t, Time()), x = m.x[:, K] .* sL, y = m.y[:, K] .* sL,
            E = (x = q[:, 1, :] .* sE, y = q[:, 2, :] .* sE), H = (; z = q[:, 3, :] .* sH))
end

function fields(ws::DGWorkspace{DGMesh3D})
    KernelAbstractions.synchronize(ws.backend)
    u, m, q, K = ws.units, ws.mesh, host_fields(ws), 1:nelements(ws.mesh) ÷ ncopies(ws.mesh)
    sE, sH = unit_scale(u, ElectricField()), unit_scale(u, MagneticField())
    sL = unit_scale(u, Length())
    return (; t = si(u, ws.t, Time()), x = m.x[:, K] .* sL, y = m.y[:, K] .* sL, z = m.z[:, K] .* sL,
            E = (x = q[:, 1, :] .* sE, y = q[:, 2, :] .* sE, z = q[:, 3, :] .* sE),
            H = (x = q[:, 4, :] .* sH, y = q[:, 5, :] .* sH, z = q[:, 6, :] .* sH))
end

function initial_fields_2d(Efun, H, r)
    e = Efun(r...)
    h = H === nothing ? (0.0, 0.0, 0.0) : H(r...)
    iszero(to_si(e[3], ElectricField())) ||
        throw(ArgumentError("NodalDGTD in 2D holds Eˣ, Eʸ and Hᶻ: Eᶻ must be zero"))
    iszero(to_si(h[1], MagneticField())) && iszero(to_si(h[2], MagneticField())) ||
        throw(ArgumentError("NodalDGTD in 2D holds Eˣ, Eʸ and Hᶻ: Hˣ and Hʸ must be zero"))
    return e, h
end

"Component c at node n of element k of a host field array takes the value v; a complex one with two copies of the scene."
function set_node!(q, m, n, c, k, v)
    ncopies(m) == 1 && return q[n, c, k] = v
    q[n, c, k], q[n, c, k + nelements(m) ÷ 2] = reim(v)
end

"""
    set_initial_field!(ws::DGWorkspace, E; H = nothing, pml_initialization = :zero)

Set the fields before the first step: `E(r...)` returns `(Eˣ, Eʸ, Eᶻ)` in V/m and `H(r...)`
returns `(Hˣ, Hʸ, Hᶻ)` in A/m, both at time 0 and evaluated at every node. In 2D, `r` is
`(x, y)` and only Eˣ, Eʸ and Hᶻ exist: the other components must be zero. In 3D, `r` is
`(x, y, z)`. On an interface between two media the elements on both sides get the same
value, so a field that jumps there, such as a guided mode, starts with a small error.

With a [`BlochPeriodic`](@ref) both functions may return complex amplitudes.

By default the absorber starts with zero memory. For a pre-existing field that extends
into a single-axis Cartesian CPML with `alpha > 0`, `pml_initialization = :normal`
initializes its normal memory to U/(σ + α) wherever σ > 0. This cancels the local
zero-curl startup drive and leaves tangential memories at zero. It does not project
the initial field onto a divergence-free space or fix under-resolved layers.
"""
function set_initial_field!(ws::DGWorkspace{DGMesh}, Efun; H = nothing, pml_initialization = :zero)
    ws.n == 0 || throw(ArgumentError("set_initial_field! works only before the first step"))
    u, m = ws.units, ws.mesh
    q = zeros(eltype(ws.q), size(ws.q))
    for k in 1:nelements(m) ÷ ncopies(m), n in 1:nnodes(m)
        r = (si(u, m.x[n, k], Length()), si(u, m.y[n, k], Length()))
        e, h = initial_fields_2d(Efun, H, r)
        set_node!(q, m, n, 1, k, internal(u, to_si(e[1], ElectricField()), ElectricField()))
        set_node!(q, m, n, 2, k, internal(u, to_si(e[2], ElectricField()), ElectricField()))
        set_node!(q, m, n, 3, k, internal(u, to_si(h[3], MagneticField()), MagneticField()))
    end
    initialize_dg_pml!(ws, q, pml_initialization)
    copyto!(ws.q, q)
    fill_halo!(ws)
    forget_sample!(ws)
    initialize_film!(ws, Efun, H, pml_initialization)
    refine_start!(ws, ws.refinement) && return set_initial_field!(ws, Efun; H, pml_initialization)
    for s in ws.states
        refresh_term!(s, ws)
    end
    return ws
end

function set_initial_field!(ws::DGWorkspace{DGMesh3D}, Efun; H = nothing, pml_initialization = :zero)
    ws.n == 0 || throw(ArgumentError("set_initial_field! works only before the first step"))
    u, m = ws.units, ws.mesh
    q = zeros(eltype(ws.q), size(ws.q))
    for k in 1:nelements(m) ÷ ncopies(m), n in 1:nnodes(m)
        r = (si(u, m.x[n, k], Length()), si(u, m.y[n, k], Length()), si(u, m.z[n, k], Length()))
        e = Efun(r...)
        for c in 1:3
            set_node!(q, m, n, c, k, internal(u, to_si(e[c], ElectricField()), ElectricField()))
        end
        H === nothing && continue
        h = H(r...)
        for c in 1:3
            set_node!(q, m, n, 3 + c, k, internal(u, to_si(h[c], MagneticField()), MagneticField()))
        end
    end
    initialize_dg_pml!(ws, q, pml_initialization)
    copyto!(ws.q, q)
    fill_halo!(ws)
    forget_sample!(ws)
    initialize_film!(ws, Efun, H, pml_initialization)
    refine_start!(ws, ws.refinement) && return set_initial_field!(ws, Efun; H, pml_initialization)
    for s in ws.states
        refresh_term!(s, ws)
    end
    return ws
end

"""
    field_energy(ws::DGWorkspace) -> W

The discrete electromagnetic energy in internal units (per unit length in 2D, total in 3D),
measured with [`mass_matrix`](@ref): ½ Σₖ (ε∞ Eᵀ Mₖ E + Hᵀ Mₖ H), and that of the fields in
the films of [`SheetFilmGSTC`](@ref). With upwind fluxes and perfect-conductor walls, W never
grows in a closed source-free domain. Of complex fields it is the energy of their real part,
averaged over the phase.
"""
function field_energy(ws::DGWorkspace{DGMesh})
    m = ws.mesh
    q = host64(ws.q)[1:nnodes(m), :, :]
    W = 0.0
    for k in 1:nelements(m)
        M = mass_matrix(m, k)
        ε = m.media[m.medium[k]].eps_inf
        Ex, Ey, Hz = view(q, :, 1, k), view(q, :, 2, k), view(q, :, 3, k)
        W += (ε * (dot(Ex, M, Ex) + dot(Ey, M, Ey)) + dot(Hz, M, Hz)) / 2
    end
    return W / ncopies(m) + film_energy(ws)
end

function field_energy(ws::DGWorkspace{DGMesh3D})
    m = ws.mesh
    q = host64(ws.q)[1:nnodes(m), :, :]
    W = 0.0
    for k in 1:nelements(m)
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
    return W / ncopies(m) + film_energy(ws)
end
