# Analytical step-work models, STREAM bandwidth microbenchmark, and Roofline telemetry.

"""
    RooflineReport

Measured Roofline performance and memory summary returned by [`roofline_report`](@ref).

Fields:
- `solver`: solver label (`"YeeFDTD"`, `"NodalDGTD"`, `"HybridFDTD_DGTD"`).
- `dimension`: spatial dimension (1, 2, or 3).
- `device_name`: hardware label from `device_name(backend)`.
- `precision`: active `PrecisionPolicy`.
- `field_type`: element type of the field arrays.
- `steps_per_batch`, `batches`: batching parameters used to keep GPU clocks boosted.
- `step_time_s`, `step_time_iqr_s`, `step_time_min_s`: median, interquartile range, and minimum time per step (s).
- `bytes_per_step`: modeled per-step traffic in bytes. See [`step_work`](@ref) for scope.
- `bytes_with_exterior`: DG traffic including uncached exterior face-trace reads (equals `bytes_per_step` for Yee).
- `flops_per_step`: analytical floating-point operations per step.
- `dofs`: primary electromagnetic degrees of freedom (`6 * cells` for Yee, `ncomp * Np * K` for DG).
- `arithmetic_intensity`: `flops_per_step / bytes_per_step` (FLOP/byte).
- `effective_bandwidth_gbs`: `bytes_per_step / step_time_s / 1e9` (GB/s).
- `effective_bandwidth_ext_gbs`: `bytes_with_exterior / step_time_s / 1e9` (GB/s).
- `peak_bandwidth_gbs`: theoretical hardware peak bandwidth (GB/s), or `NaN` if unavailable.
- `stream_bandwidth_gbs`: empirical STREAM Triad bandwidth (GB/s), or `NaN` if not measured.
- `bandwidth_fraction`: `effective_bandwidth_gbs / peak_bandwidth_gbs` (using `peak_bandwidth_gbs` if finite, else `stream_bandwidth_gbs`).
- `effective_gflops`: `flops_per_step / step_time_s / 1e9` (GFLOP/s).
- `peak_gflops`: nominal throughput for `field_type` (GFLOP/s), or `NaN` if unavailable.
  Uses the typical device clock on CUDA. Boost and model approximations can give ratios above one.
- `compute_fraction`: `effective_gflops / peak_gflops` (or `NaN`).
- `roofline_bound`: `:memory`, `:compute`, or `:unknown` based on the device ridge point `peak_gflops / peak_bandwidth_gbs`.
- `roofline_efficiency`: achieved performance divided by the Roofline ceiling at `arithmetic_intensity` (or `NaN`).
- `dofs_per_second`: `dofs / step_time_s`.
- `host_alloc_bytes`: Julia host heap allocations during one timed step (bytes).
- `workspace_bytes`: preflight estimate of field, material, term, and monitor array storage
  (bytes). Excludes setup geometry, some shared operators, and temporary allocations.
- `device_used_bytes`, `device_free_bytes`: memory snapshot after stepping, before STREAM.
  On CUDA these are allocator usage and estimated allocatable bytes.
- `device_peak_used_bytes`: high water mark of live pool allocations during the measurement
  when requested and supported, otherwise `nothing`.
"""
struct RooflineReport{P<:PrecisionPolicy}
    solver::String
    dimension::Int
    device_name::String
    precision::P
    field_type::DataType
    steps_per_batch::Int
    batches::Int
    step_time_s::Float64
    step_time_iqr_s::Float64
    step_time_min_s::Float64
    bytes_per_step::Float64
    bytes_with_exterior::Float64
    flops_per_step::Float64
    dofs::Int
    arithmetic_intensity::Float64
    effective_bandwidth_gbs::Float64
    effective_bandwidth_ext_gbs::Float64
    peak_bandwidth_gbs::Float64
    stream_bandwidth_gbs::Float64
    bandwidth_fraction::Float64
    effective_gflops::Float64
    peak_gflops::Float64
    compute_fraction::Float64
    roofline_bound::Symbol
    roofline_efficiency::Float64
    dofs_per_second::Float64
    host_alloc_bytes::Int
    workspace_bytes::Int
    device_used_bytes::Union{Nothing,Int}
    device_free_bytes::Union{Nothing,Int}
    device_peak_used_bytes::Union{Nothing,Int}
end

function Base.show(io::IO, r::RooflineReport)
    println(io, "RooflineReport · ", r.solver, " ", r.dimension, "D · ", r.device_name, " · ", r.precision)
    @printf(io, "  step time    median %.3f ms (IQR %.3f ms, min %.3f ms, %d batches × %d steps)\n",
            r.step_time_s * 1e3, r.step_time_iqr_s * 1e3, r.step_time_min_s * 1e3, r.batches, r.steps_per_batch)
    @printf(io, "  work (est.)  %s/step, %.3g GFLOP/step (AI = %.2f FLOP/B, %d DOFs)\n",
            format_bytes(round(Int, r.bytes_per_step)), r.flops_per_step / 1e9, r.arithmetic_intensity, r.dofs)
    if isfinite(r.peak_bandwidth_gbs)
        @printf(io, "  bandwidth    T_eff = %.2f GB/s (%.1f%% of %.2f GB/s peak",
                r.effective_bandwidth_gbs, 100 * r.effective_bandwidth_gbs / r.peak_bandwidth_gbs, r.peak_bandwidth_gbs)
        if r.bytes_with_exterior > r.bytes_per_step * 1.001
            @printf(io, "; %.2f GB/s / %.1f%% w/ext",
                    r.effective_bandwidth_ext_gbs, 100 * r.effective_bandwidth_ext_gbs / r.peak_bandwidth_gbs)
        end
        isfinite(r.stream_bandwidth_gbs) && @printf(io, "; STREAM %.2f GB/s", r.stream_bandwidth_gbs)
        println(io, ")")
    elseif isfinite(r.stream_bandwidth_gbs)
        @printf(io, "  bandwidth    T_eff = %.2f GB/s (%.1f%% of %.2f GB/s STREAM)\n",
                r.effective_bandwidth_gbs, 100 * r.effective_bandwidth_gbs / r.stream_bandwidth_gbs, r.stream_bandwidth_gbs)
    else
        @printf(io, "  bandwidth    T_eff = %.2f GB/s\n", r.effective_bandwidth_gbs)
    end
    if isfinite(r.peak_gflops)
        @printf(io, "  compute      %.1f GFLOP/s (%.1f%% of %.1f GFLOP/s nominal",
                r.effective_gflops, 100 * r.compute_fraction, r.peak_gflops)
        if r.roofline_bound !== :unknown
            @printf(io, ", %s-bound, %.1f%% Roofline", string(r.roofline_bound), 100 * r.roofline_efficiency)
        end
        println(io, ")")
    else
        @printf(io, "  compute      %.1f GFLOP/s\n", r.effective_gflops)
    end
    @printf(io, "  throughput   %.3f GDOF/s | host alloc %d B/step | est. workspace %s",
            r.dofs_per_second / 1e9, r.host_alloc_bytes, format_bytes(r.workspace_bytes))
    if r.device_used_bytes !== nothing && r.device_free_bytes !== nothing
        @printf(io, " (allocator used %s, available %s)", format_bytes(r.device_used_bytes), format_bytes(r.device_free_bytes))
    end
    if r.device_peak_used_bytes !== nothing
        print(io, " | peak pool use ", format_bytes(r.device_peak_used_bytes))
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# Pure-Base median & IQR helper (avoids adding Statistics to core [deps]).

function _sorted_quantile(sorted::Vector{Float64}, p::Float64)
    n = length(sorted)
    n == 0 && return NaN
    n == 1 && return sorted[1]
    idx = 1.0 + p * (n - 1)
    lo = floor(Int, idx)
    hi = ceil(Int, idx)
    frac = idx - lo
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac
end

function _median_iqr(xs::Vector{Float64})
    s = sort(xs)
    q25 = _sorted_quantile(s, 0.25)
    q50 = _sorted_quantile(s, 0.50)
    q75 = _sorted_quantile(s, 0.75)
    return q50, q75 - q25, s[1]
end

# ---------------------------------------------------------------------------------------
# STREAM Copy & Triad microbenchmark on any KernelAbstractions backend.

@kernel function _stream_copy_kernel!(b, @Const(a))
    i = @index(Global)
    @inbounds b[i] = a[i]
end

@kernel function _stream_triad_kernel!(c, @Const(a), @Const(b), s)
    i = @index(Global)
    @inbounds c[i] = muladd(s, b[i], a[i])
end

function _timing_parameters(is_cpu, warmup_seconds, batch_seconds, batches)
    batches >= 1 || throw(ArgumentError("batches must be at least 1"))
    min_warm = warmup_seconds === nothing ? (is_cpu ? 0.05 : 0.25) : Float64(warmup_seconds)
    min_batch = batch_seconds === nothing ? (is_cpu ? 0.02 : 0.05) : Float64(batch_seconds)
    isfinite(min_warm) && min_warm >= 0 || throw(ArgumentError("warmup_seconds must be finite and nonnegative"))
    isfinite(min_batch) && min_batch >= 0 || throw(ArgumentError("batch_seconds must be finite and nonnegative"))
    return min_warm, min_batch
end

function _warm_and_time(backend, f::F; min_warmup_s::Float64, min_batch_s::Float64, batches::Int) where {F}
    # Compile and execute once before starting the warmup clock so JIT time does not
    # disguise a GPU sitting in an idle power state.
    f()
    KernelAbstractions.synchronize(backend)
    t0 = time_ns()
    nwarm = 1
    while true
        # Run small bursts without per-step host sync so GPU queues stay saturated and boost to P0.
        for _ in 1:4
            f()
        end
        KernelAbstractions.synchronize(backend)
        nwarm += 4
        elapsed = (time_ns() - t0) * 1e-9
        if nwarm >= 4 && elapsed >= min_warmup_s
            break
        end
    end
    n_probe = max(1, min(8, nwarm))
    t_probe = time_device(backend, () -> begin
        for _ in 1:n_probe
            f()
        end
    end)
    dt_est = t_probe / n_probe
    reps = max(1, ceil(Int, min_batch_s / max(dt_est, 1e-6)))
    times = Vector{Float64}(undef, batches)
    for b in 1:batches
        tb = time_device(backend, () -> begin
            for _ in 1:reps
                f()
            end
        end)
        isfinite(tb) && tb > 0 || error("Invalid device timing. Increase batch_seconds and retry.")
        times[b] = tb / reps
    end
    med, iqr, tmin = _median_iqr(times)
    return med, iqr, tmin, reps
end

"""
    stream_bandwidth(backend, T = Float32; n = nothing, warmup_seconds = nothing, batch_seconds = nothing, batches = 5)

Measure empirical sustainable global-memory bandwidth (GB/s) on `backend` using STREAM Copy
(`b[i] = a[i]`) and Triad (`c[i] = a[i] + s * b[i]`) kernels sized above L2/L3 cache.
Returns `(; copy_gbs, triad_gbs, peak_gbs, eltype, length)`.
"""
function stream_bandwidth(backend, ::Type{T} = Float32; n::Union{Nothing,Int} = nothing,
                          warmup_seconds::Union{Nothing,Real} = nothing,
                          batch_seconds::Union{Nothing,Real} = nothing,
                          batches::Int = 5) where {T<:AbstractFloat}
    is_cpu = backend isa typeof(KernelAbstractions.CPU())
    # Default: 64 MiB per array in Float32 / 128 MiB in Float64 (exceeds L2/L3 caches).
    len = n === nothing ? (16_777_216) : n
    len > 0 || throw(ArgumentError("stream_bandwidth length `n` must be positive"))
    min_warm, min_batch = _timing_parameters(is_cpu, warmup_seconds, batch_seconds, batches)
    a = KernelAbstractions.ones(backend, T, len)
    b = KernelAbstractions.zeros(backend, T, len)
    c = KernelAbstractions.zeros(backend, T, len)
    wg = is_cpu ? 1024 : 256
    kcopy = _stream_copy_kernel!(backend, wg)
    ktriad = _stream_triad_kernel!(backend, wg)
    s = T(2.5)
    t_copy, t_triad = try
        tc, _, _, _ = _warm_and_time(backend, () -> kcopy(b, a; ndrange = len);
                                     min_warmup_s = min_warm, min_batch_s = min_batch, batches = batches)
        tt, _, _, _ = _warm_and_time(backend, () -> ktriad(c, a, b, s; ndrange = len);
                                     min_warmup_s = min_warm, min_batch_s = min_batch, batches = batches)
        tc, tt
    finally
        KernelAbstractions.unsafe_free!(a)
        KernelAbstractions.unsafe_free!(b)
        KernelAbstractions.unsafe_free!(c)
    end
    copy_gbs = 2.0 * len * sizeof(T) / t_copy / 1e9
    triad_gbs = 3.0 * len * sizeof(T) / t_triad / 1e9
    return (; copy_gbs, triad_gbs, peak_gbs = max(copy_gbs, triad_gbs), eltype = T, length = len)
end

# ---------------------------------------------------------------------------------------
# Analytical per-step traffic and FLOP models.

# Per-term contributions for YeeWorkspace: (bytes, flops).
term_step_work(state, ws::YeeWorkspace) = (0.0, 0.0)

function term_step_work(s::LinearMaxwellState, ws::YeeWorkspace)
    T = eltype(ws.E)
    nb = Float64(sizeof(T))
    cscale = T <: Complex ? 2.0 : 1.0
    N = Float64(size(ws.E, 1) * size(ws.E, 2) * size(ws.E, 3))
    # Two sweeps, each with three components read, updated and stored.
    # E uses the device material classes (UInt16 or UInt32). The UInt8
    # identifiers of the host raster never enter the stepping kernel.
    bytes = 18.0 * N * nb + sizeof(ws.material.class)
    flops = N * 39.0 * cscale
    for st in s.stretch_H
        npsi = Float64(length(st.ψ))
        bytes += 2.0 * npsi * nb
        flops += 4.0 * npsi * cscale
    end
    for st in s.stretch_E
        npsi = Float64(length(st.ψ))
        bytes += 2.0 * npsi * nb
        flops += 4.0 * npsi * cscale
    end
    t = ws.material.tensor
    if t !== nothing && !isempty(s.D)
        nt = Float64(length(s.D))
        nnz = Float64(length(t.col))
        # D accumulation and the tensor product each read the site index.
        bytes += 7.0 * nt * nb + 2 * sizeof(t.site) + sizeof(t.first) + sizeof(t.diag) +
                 sizeof(t.col) + sizeof(t.value)
        flops += (3.0 * nt + 2.0 * nnz) * cscale
    end
    return bytes, flops
end

function term_step_work(s::DispersivePolesState, ws::YeeWorkspace)
    ns = Float64(length(s.site_index))
    ns == 0 && return (0.0, 0.0)
    ne = Float64(length(s.entry_medium))
    nb = Float64(sizeof(eltype(s.J)))
    nt = Float64(sizeof(eltype(s.p_abs)))
    na = Float64(sizeof(eltype(s.q)))
    cscale = eltype(s.J) <: Complex ? 2.0 : 1.0
    np_est = Float64(s.active_poles)
    bytes = ns * (4.0 * nb + 8.0 + nt) + ne * (4.0 + nt + nt + 2.0 * na) + 4.0 * np_est * nb
    flops = (6.0 * ns + 18.0 * np_est) * cscale
    return bytes, flops
end

function term_step_work(s::DynamicLLGState, ws::YeeWorkspace)
    nc = Float64(length(s.spins.m))
    ns = Float64(length(s.coupling.site))
    nb = Float64(sizeof(eltype(ws.H)))
    if s.uniform !== nothing
        # Structured uniform box access: zero CSR reads, direct 3D H/carried/last indexing
        r = s.uniform.ratio
        nnz_est = nc * Float64((r[1] + 1) * r[2] * r[3] + r[1] * (r[2] + 1) * r[3] + r[1] * r[2] * (r[3] + 1))
        bytes = nc * (8.0 * 24.0 + 3.0 * 8.0) + ns * (3.0 * nb + 2.0 * 8.0)
        flops = 220.0 * nc + 4.0 * nnz_est
        return bytes, flops
    end
    nnz_g = Float64(length(s.coupling.gather.col))
    nnz_s = Float64(length(s.coupling.spread.col))
    nnz_r = Float64(length(s.stray.reaction.col))
    # estimate_middle + turn_cells + follow_magnetization (+ optional react_to_turn)
    bytes = nc * (8.0 * 24.0 + 3.0 * 8.0) + ns * (3.0 * nb + 2.0 * 8.0 + 8.0) +
            (nnz_g + nnz_s + nnz_r) * 12.0
    flops = 220.0 * nc + 4.0 * (nnz_g + nnz_s + nnz_r)
    return bytes, flops
end

function _ife_meter_work(m::OctantLight, p, nb::Float64)
    ns = Float64(length(m.site))
    if m.uniform !== nothing
        ncells_yee = Float64(prod(m.uniform.count) * prod(m.uniform.ratio))
        return ns * (3.0 * nb + 4.0), 36.0 * ncells_yee
    end
    noct = Float64(size(m.corner, 2))
    nnz = Float64(length(p.rows.col))
    return ns * (3.0 * nb + 4.0) + noct * 12.0 + nnz * (4.0 + nb), 9.0 * noct + 6.0 * nnz
end
_ife_meter_work(m, p, nb::Float64) = (0.0, 0.0)

function term_step_work(s::InverseFaradayState, ws::YeeWorkspace)
    nc = Float64(length(s.number))
    T = eltype(s.field)
    nb = Float64(sizeof(T))
    bytes = 2.0 * 3.0 * nc * nb
    flops = 6.0 * nc
    for p in s.parts
        b, f = _ife_meter_work(p.meter, p, nb)
        bytes += b
        flops += f
    end
    return bytes, flops
end

function term_step_work(s::FourTemperatureLLBState, ws::YeeWorkspace)
    # Runs every `s.term.every` steps; amortize over steps.
    nc = Float64(length(s.cells))
    inv_ev = 1.0 / max(1, s.term.every)
    return (nc * 256.0 * inv_ev, nc * 300.0 * inv_ev)
end

"""
    step_work(ws)

Estimate the field and material work of one step without advancing `ws`. The result contains
`bytes`, `bytes_with_exterior` (which adds uncached DG neighbour reads), `flops`, `dofs`,
`cells`, `stages` and `arithmetic_intensity`. The counts derive from a model rather than
from hardware counters, and they omit cache effects, sources, monitors and terms without a
cost model. For Yee grids, the stored dimensions include the boundary planes. For DG,
traffic and work are based on the padded operator sizes and `dofs` on the unpadded nodes.
For straight tetrahedra, the model assumes one read of the geometry per stage, with eight
scalars per face for the packed GPU frames and six for the original flux.

Magnetic updates, films, hybrid transfers and ADER local stepping are approximated. For
ADER, representative Maxwell work is scaled by the number of local updates and the Taylor
order, without material-specific memory recurrences, and `stages` counts the substeps of the
finest level. Hybrid work includes all DG subcycles of a Yee step.
"""
function step_work(ws::YeeWorkspace{N}) where {N}
    bytes = 0.0
    flops = 0.0
    for s in ws.states
        b, f = term_step_work(s, ws)
        bytes += b
        flops += f
    end
    cells = size(ws.E, 1) * size(ws.E, 2) * size(ws.E, 3)
    dofs = 6 * cells
    ai = bytes > 0 ? flops / bytes : 0.0
    return (; bytes, bytes_with_exterior = bytes, flops, dofs, cells, stages = 1, arithmetic_intensity = ai)
end

# Per-stage contributions for DGWorkspace: (bytes_ideal, bytes_with_ext, flops).
term_stage_work(state, ws::DGWorkspace, stages::Int) = (0.0, 0.0, 0.0)

function _dg_field_passes(ws::DGWorkspace, stages::Int)
    # Unfused Maxwell reads q and reads/writes res even when a == 0.
    # rk_update! then reads q and res and writes q.
    ws.q_next === nothing && return 6.0 * stages
    # The 3D GPU kernel writes q_next directly and skips the first bulk res read.
    # Elements finished by rk_update_subset! need two additional reads per stage.
    local_fraction = length(ws.local_elements) / nelements(ws.mesh)
    return (4.0 + 2.0 * local_fraction) * stages - 1.0
end

function term_stage_work(s::LinearMaxwellDG3DState, ws::DGWorkspace, stages::Int)
    T = eltype(ws.q)
    nb = Float64(sizeof(T))
    Np = Float64(size(ws.q, 1))
    Nfp = Float64(nface_nodes(ws.mesh.ref))
    Ns = Float64(length(s.straight))
    Kc = Float64(length(s.curved))
    Nq = Float64(size(s.invJq, 1))
    Nfq = Float64(size(s.sJq, 1) ÷ 4)
    passes = _dg_field_passes(ws, stages)
    st_f = Float64(stages)
    # Straight tetrahedra
    straight_field = passes * 6.0 * Np * nb
    framed = !isempty(s.frame)
    face_bytes = framed ? 2 * sizeof(eltype(s.frame)) : 6 * nb
    straight_meta = st_f * (11.0 * nb + 4.0 * face_bytes + 1.0 + 4.0 * Nfp * 4.0)
    straight_ext = st_f * (4.0 * Nfp * 6.0 * nb)
    # The curl, its two changes of coordinates and the update, then the faces: six flux components
    # on the CPU and at degree 1, two numbers along the tangents in the GPU kernel (`face_frames`).
    face_flops = framed ? 128.0 * Nfp + 16.0 * Np * Nfp + 96.0 * Np : 168.0 * Nfp + 48.0 * Np * Nfp
    straight_flops = st_f * (30.0 * Np + 24.0 * Np * Np + 54.0 * Np + face_flops)
    # Curved WADG tetrahedra
    curved_field = passes * 6.0 * Np * nb
    curved_meta = st_f * ((3.0 * Np * Np + Nq + 16.0 * Nfq + 13.0) * nb + 1.0 + 4.0 * Nfp * 4.0)
    curved_ext = st_f * (4.0 * Nfp * 6.0 * nb)
    curved_flops = st_f * (48.0 * Nfq * Nfp + 192.0 * Nfq + 48.0 * Nq * Nfq + 12.0 * Np * Nq + 24.0 * Np * Np + 24.0 * Np)
    b_ideal = Ns * (straight_field + straight_meta) + Kc * (curved_field + curved_meta)
    b_ext = b_ideal + Ns * straight_ext + Kc * curved_ext
    flops = Ns * straight_flops + Kc * curved_flops
    return b_ideal, b_ext, flops
end

function term_stage_work(s::LinearMaxwellDGState, ws::DGWorkspace, stages::Int)
    T = eltype(ws.q)
    nb = Float64(sizeof(T))
    Np = Float64(size(ws.q, 1))
    Nfp = Float64(nface_nodes(ws.mesh.ref))
    Ns = Float64(length(s.straight))
    Kc = Float64(length(s.curved))
    Nq = Float64(size(s.VqDr, 1))
    Nfq = Float64(size(s.Vf, 1))
    passes = _dg_field_passes(ws, stages)
    st_f = Float64(stages)
    straight_meta = st_f * ((4.0 + 15.0 + 2.0) * nb + 3.0 * Nfp * 4.0)
    curved_meta = st_f * ((4.0 * Nq + Np * Np + 9.0 * Nfq + 8.0) * nb + 3.0 * Nfp * 4.0)
    b_ideal = Ns * (passes * 3.0 * Np * nb + straight_meta) + Kc * (passes * 3.0 * Np * nb + curved_meta)
    b_ext = b_ideal + st_f * (Ns + Kc) * (3.0 * Nfp * 3.0 * nb)
    straight_flops = st_f * (10.0 * Np * Np + 18.0 * Np * Nfp + 36.0 * Nfp + 24.0 * Np)
    curved_flops = st_f * (12.0 * Nq * Np + 18.0 * Np * Nq + 18.0 * Nfq * Nfp + 18.0 * Np * Nfq + 6.0 * Np * Np + 24.0 * Np)
    return b_ideal, b_ext, Ns * straight_flops + Kc * curved_flops
end

function term_stage_work(s::Union{CPMLDGState,CPMLDG3DState}, ws::DGWorkspace, stages::Int)
    # Array lengths account for both the 2D and 3D layouts and CFS overlaps.
    N = Float64(stages) * size(ws.q, 1) * length(s.elements)
    nc = ncomponents(ws.mesh)
    aux = Float64(stages) * length(s.aux)
    profile = Float64(stages) * length(s.σ)
    b = (3 * nc * N + 4 * aux + profile) * sizeof(eltype(ws.q))
    f = 8 * aux + 6 * nc * N
    return b, b, f
end

function term_stage_work(s::SphericalPMLDGState, ws::DGWorkspace, stages::Int)
    Kp = Float64(length(s.elements_host))
    Kp == 0 && return (0.0, 0.0, 0.0)
    Np = Float64(size(ws.q, 1))
    nb = Float64(sizeof(eltype(ws.q)))
    naux = Float64(size(s.aux, 3))
    b = Float64(stages) * Kp * Np * (18.0 + 4.0 * naux + 5.0) * nb
    f = Float64(stages) * Kp * Np * (10.0 * naux + 48.0)
    return b, b, f
end

function term_stage_work(s::Union{DispersivePolesDGState,DispersivePolesDG3DState}, ws::DGWorkspace, stages::Int)
    isempty(s.elements) && return (0.0, 0.0, 0.0)
    m = ws.mesh
    D = dimension(ws)
    # Count pole variables on the host. Only 3D elides P and rP for a Drude pole.
    variables = map(m.media) do medium
        sum(p -> D == 3 && iszero(pole_parameters(p).ω₀²) ? 1 : 2, medium.poles; init = 0)
    end
    nv = sum(id -> variables[id], m.medium)
    nodes = Float64(size(ws.q, 1)) * D
    # For each variable read/write its value and RK register. The 3D GPU
    # skips register reads at the first stage.
    passes = 4 * stages - (ws.q_next !== nothing)
    b = nodes * (3 * stages * length(s.elements) + passes * nv) * sizeof(eltype(ws.q))
    f = nodes * stages * (2 * length(s.elements) + 10 * nv)
    return b, b, f
end

function term_stage_work(s::SheetFilmState, ws::DGWorkspace, stages::Int)
    F = Float64(length(s.mesh))
    F == 0 && return (0.0, 0.0, 0.0)
    Nfp = Float64(size(s.fields.u, 1))
    Np = Float64(size(ws.q, 1))
    np = sum(id -> length(s.mesh.media[id].poles), s.mesh.medium) / F
    nb = Float64(sizeof(eltype(ws.q)))
    # Mean + slope u(12), r(12), poles(12*np), plus two side element res/q_next updates
    b = Float64(stages) * F * ((36.0 + 24.0 * np) * Nfp + 16.0 * Np) * nb
    f = Float64(stages) * F * (24.0 * Nfp * Nfp + 16.0 * Np * Nfp + 48.0 * np * Nfp + 200.0 * Nfp)
    return b, b, f
end

function step_work(ws::DGWorkspace)
    m = ws.mesh
    K = nelements(m)
    Np = nnodes(m)
    Ncomp = ncomponents(m)
    dofs = K * Np * Ncomp
    if ws.steps === nothing
        stages = length(rk_method(ws).A)
        b_ideal = 0.0
        b_ext = 0.0
        flops = 0.0
        for s in ws.states
            bi, be, fl = term_stage_work(s, ws, stages)
            b_ideal += bi
            b_ext += be
            flops += fl
        end
        ai = b_ideal > 0 ? flops / b_ideal : 0.0
        return (; bytes = b_ideal, bytes_with_exterior = b_ext, flops, dofs, cells = K, stages, arithmetic_intensity = ai)
    else
        # ADER_LTS: scale per-element work by exact level update multiplicity 2^level[k] and Taylor order N+1.
        levels = ws.steps.levels
        mult = sum(exp2, levels.level)
        ratio = mult / max(1, K)
        # Approximate using 1-stage Maxwell work scaled by Taylor order (N+1) + exchange pass.
        lm = ws.states[1]
        bi1, be1, fl1 = term_stage_work(lm, ws, 1)
        ord = Float64(m.ref.N + 1)
        b_ideal = bi1 * ratio * 1.5
        b_ext = be1 * ratio * 1.5
        flops = fl1 * ratio * (0.5 * ord + 1.0)
        ai = b_ideal > 0 ? flops / b_ideal : 0.0
        return (; bytes = b_ideal, bytes_with_exterior = b_ext, flops, dofs, cells = K,
                stages = round(Int, exp2(maximum(levels.level))), arithmetic_intensity = ai)
    end
end

function step_work(ws::HybridWorkspace)
    wy = step_work(ws.yee)
    wd = step_work(ws.dg)
    c = ws.coupler
    nb = Float64(sizeof(eltype(ws.yee.E)))
    # Collar lookahead/copy + gather + DG->Yee sync per outer Yee step
    b_coup = Float64(length(c.e_lin) + length(c.h_lin)) * 12.0 * nb +
             Float64(length(c.sync_E.site) + length(c.sync_H.site)) * Float64(size(c.sync_E.phi, 1) + 2) * nb
    f_coup = Float64(length(c.e_lin) + length(c.h_lin)) * 12.0 +
             Float64(length(c.sync_E.site) + length(c.sync_H.site)) * 2.0 * Float64(size(c.sync_E.phi, 1))
    ms = Float64(ws.m_sub)
    bytes = wy.bytes + ms * wd.bytes + b_coup
    bytes_ext = wy.bytes_with_exterior + ms * wd.bytes_with_exterior + b_coup
    flops = wy.flops + ms * wd.flops + f_coup
    dofs = wy.dofs + wd.dofs
    ai = bytes > 0 ? flops / bytes : 0.0
    return (; bytes, bytes_with_exterior = bytes_ext, flops, dofs,
            cells = wy.cells + wd.cells, stages = ws.m_sub * wd.stages, arithmetic_intensity = ai)
end

# ---------------------------------------------------------------------------------------
# End-to-end Roofline measurement harness.

_ws_backend(ws::YeeWorkspace) = ws.backend
_ws_backend(ws::DGWorkspace) = ws.backend
_ws_backend(ws::HybridWorkspace) = ws.yee.backend
_ws_precision(ws::YeeWorkspace) = ws.precision
_ws_precision(ws::DGWorkspace) = ws.precision
_ws_precision(ws::HybridWorkspace) = ws.yee.precision
_ws_field_type(ws::YeeWorkspace) = eltype(ws.E)
_ws_field_type(ws::DGWorkspace) = eltype(ws.q)
_ws_field_type(ws::HybridWorkspace) = eltype(ws.yee.E)
_ws_solver_name(::YeeWorkspace) = "YeeFDTD"
_ws_solver_name(::DGWorkspace) = "NodalDGTD"
_ws_solver_name(::HybridWorkspace) = "HybridFDTD_DGTD"

"""
    roofline_report(ws; warmup_seconds = nothing, batch_seconds = nothing, batches = 5,
                    include_monitors = false, measure_stream = false, measure_peak = false,
                    io = nothing) -> RooflineReport

Benchmark `ws` on its active backend (`CPU()` or `CUDABackend()`) and return a
[`RooflineReport`](@ref) with median/IQR step times, effective global-memory bandwidth
`T_eff` (GB/s and fraction of device peak or STREAM bandwidth), effective compute rate
(GFLOP/s), Roofline bound (`:memory`, `:compute`, or `:unknown`), host allocations, and
workspace/device memory footprint.

The benchmark warms up for at least `warmup_seconds` (by default `0.25 s` on a GPU, so that
the clocks leave the idle P-states, and `0.05 s` on a CPU). It then targets `batch_seconds`
per batch, based on a timing probe and `time_device` (hardware events on CUDA). STREAM alone
yields a bandwidth fraction, whereas the classification of the bound also requires a compute
ceiling.

On CUDA, `measure_peak = true` resets the high water mark of used memory in the active pool.
The peak includes existing allocations, the warmup and other work that shares the pool, but
excludes the subsequent finite-field check and the STREAM benchmark. By default the pool
statistics remain unchanged. A disabled pool or an unsupported backend returns `nothing`.

`roofline_report` advances `ws` in place (`step_unwatched!` by default, or `step!` when
`include_monitors = true`). Adaptive DG workspaces require the default, which keeps the mesh
fixed. To preserve the state of a simulation, use a separate workspace for the benchmark or
save and restore it with [`save_checkpoint`](@ref).
"""
function roofline_report(ws::Union{YeeWorkspace,DGWorkspace,HybridWorkspace};
                         warmup_seconds::Union{Nothing,Real} = nothing,
                         batch_seconds::Union{Nothing,Real} = nothing,
                         batches::Int = 5,
                         include_monitors::Bool = false,
                         measure_stream::Bool = false,
                         measure_peak::Bool = false,
                         io::Union{Nothing,IO} = nothing)
    ranks_of(ws) === nothing || throw(ArgumentError(
        "roofline_report steps until enough time has passed, which differs between ranks: use examples/scaling_benchmark.jl"))
    backend = _ws_backend(ws)
    is_cpu = backend isa typeof(KernelAbstractions.CPU())
    min_warm, min_batch = _timing_parameters(is_cpu, warmup_seconds, batch_seconds, batches)

    if include_monitors && ws isa DGWorkspace && ws.refinement !== nothing
        throw(ArgumentError("Timing step! with adaptive refinement changes the work per step. Use include_monitors=false for a fixed mesh."))
    end
    stepper = include_monitors ? step! : step_unwatched!
    measure_peak && KernelAbstractions.synchronize(backend)
    peak_measurement = measure_peak ? start_memory_peak!(backend) : nothing
    med_s, iqr_s, min_s, reps = _warm_and_time(backend, () -> stepper(ws);
                                               min_warmup_s = min_warm, min_batch_s = min_batch, batches = batches)

    # Measure single-step host allocations after warmup (excluding synchronization allocations).
    stepper(ws)
    KernelAbstractions.synchronize(backend)
    host_alloc = Int(@allocated stepper(ws))
    KernelAbstractions.synchronize(backend)

    peak = memory_peak(peak_measurement)
    used, free = device_used_memory(backend), free_memory(backend)
    check_finite(ws)
    w = step_work(ws)
    ft = _ws_field_type(ws)
    real_ft = real(ft)
    peak_bw_raw = device_peak_bandwidth(backend)
    peak_bw_gbs = peak_bw_raw === nothing ? NaN : peak_bw_raw / 1e9
    stream_gbs = NaN
    if measure_stream
        sb = stream_bandwidth(backend, real_ft === Float32 ? Float32 : Float64;
                              warmup_seconds = min_warm, batch_seconds = min_batch, batches = min(batches, 5))
        stream_gbs = sb.triad_gbs
    end
    ref_bw_gbs = isfinite(peak_bw_gbs) ? peak_bw_gbs : stream_gbs

    teff_gbs = w.bytes / med_s / 1e9
    teff_ext_gbs = w.bytes_with_exterior / med_s / 1e9
    bw_frac = isfinite(ref_bw_gbs) && ref_bw_gbs > 0 ? teff_gbs / ref_bw_gbs : NaN

    peak_fl_raw = device_peak_flops(backend, real_ft)
    peak_gflops = peak_fl_raw === nothing ? NaN : peak_fl_raw / 1e9
    eff_gflops = w.flops / med_s / 1e9
    comp_frac = isfinite(peak_gflops) && peak_gflops > 0 ? eff_gflops / peak_gflops : NaN

    bound = :unknown
    roof_eff = NaN
    if isfinite(ref_bw_gbs) && isfinite(peak_gflops) && ref_bw_gbs > 0 && peak_gflops > 0
        ridge = peak_gflops / ref_bw_gbs
        bound = w.arithmetic_intensity < ridge ? :memory : :compute
        ceiling_gflops = min(peak_gflops, ref_bw_gbs * w.arithmetic_intensity)
        roof_eff = ceiling_gflops > 0 ? eff_gflops / ceiling_gflops : NaN
    end

    ws_bytes = sum(workspace_bytes(ws))
    report = RooflineReport(
        _ws_solver_name(ws), dimension(ws), device_name(backend), _ws_precision(ws), ft,
        reps, batches, med_s, iqr_s, min_s,
        w.bytes, w.bytes_with_exterior, w.flops, w.dofs, w.arithmetic_intensity,
        teff_gbs, teff_ext_gbs, peak_bw_gbs, stream_gbs, bw_frac,
        eff_gflops, peak_gflops, comp_frac, bound, roof_eff,
        w.dofs / med_s, host_alloc, ws_bytes,
        used, free, peak
    )
    io !== nothing && println(io, report)
    return report
end
