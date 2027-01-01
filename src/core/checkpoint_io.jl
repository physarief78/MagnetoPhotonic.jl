# Persistent HDF5 checkpointing and restart protocol (schema v1).
#
# Core serialization logic lives here with zero extra core dependencies; the actual HDF5
# file I/O lives in the weak extension `ext/MagnetoPhotonicHDF5Ext.jl` (loaded by `using HDF5`).
#
# All DG arrays are stored in canonical unpadded layout (1:Np, excluding trailing Bloch ghosts
# and ADER_LTS neighbour columns), complex arrays as explicit (re, im) pairs, and transient
# Runge–Kutta stage registers are zeroed on restore so checkpoints are compact and portable
# across CPU and GPU backends.

const CHECKPOINT_FORMAT = "MagnetoPhotonic.Checkpoint"
const CHECKPOINT_SCHEMA_VERSION = Int32(1)

const Checkpointable = Union{YeeWorkspace,DGWorkspace,HybridWorkspace,MagneticState,SpinState}

function hdf5_extension()
    ext = Base.get_extension(@__MODULE__, :MagnetoPhotonicHDF5Ext)
    isnothing(ext) && throw(ArgumentError(
        "Checkpoint I/O requires HDF5: install HDF5 and run `using HDF5` before calling " *
        "save_checkpoint, load_checkpoint!, load_checkpoint, resume_from, or checkpoint_info."))
    return ext
end

function check_checkpoint_args(checkpoint_path, checkpoint_every::Integer)
    every = Int(checkpoint_every)
    every ≥ 0 || throw(ArgumentError("checkpoint_every must be nonnegative; got $every"))
    every > 0 && checkpoint_path === nothing &&
        throw(ArgumentError("checkpoint_every > 0 requires checkpoint_path"))
    if checkpoint_path !== nothing
        checkpoint_path isa AbstractString && !isempty(checkpoint_path) ||
            throw(ArgumentError("checkpoint_path must be a nonempty file path"))
        isdir(checkpoint_path) && throw(ArgumentError("checkpoint_path is a directory: $checkpoint_path"))
        hdf5_extension()  # Fail before advancing the simulation, even with a long interval.
    end
    return every
end

# ---------------------------------------------------------------------------------------
# Public user-facing checkpoint API (dispatches to MagnetoPhotonicHDF5Ext).

"""
    save_checkpoint(path, state; metadata = nothing) -> String

Write an atomic, schema-versioned HDF5 checkpoint of a [`YeeWorkspace`](@ref),
[`DGWorkspace`](@ref), [`HybridWorkspace`](@ref), [`MagneticState`](@ref) or
[`SpinState`](@ref) to `path` and return the resolved file path. Requires `using HDF5`. In a
distributed workspace, every rank calls this function; the first rank assembles and writes
the checkpoint, and all ranks receive the path as resolved by the writer.

The file records provenance, simulation clock, geometry summary, canonical unpadded fields,
adaptive mesh refinement state (if active), all term states (including exact stochastic
counters and magnetic sub-states) and all monitor states. Static discretization operators
are omitted and reconstructed on [`resume_from`](@ref). Optional `metadata` may be a
`Dict` or `NamedTuple` of string, numeric, boolean, or numeric-array values.
"""
function save_checkpoint(path::AbstractString, obj::Checkpointable; metadata = nothing)
    obj isa Union{YeeWorkspace,DGWorkspace} && ranks_of(obj) !== nothing && return save_on_ranks(String(path), obj, metadata)
    return hdf5_extension().write_checkpoint(String(path), obj, metadata)
end

"""
    load_checkpoint!(target, path; check_model = true) -> target

Restore a checkpoint written by [`save_checkpoint`](@ref) in place into an existing
[`YeeWorkspace`](@ref), [`DGWorkspace`](@ref), [`HybridWorkspace`](@ref),
[`MagneticState`](@ref) or [`SpinState`](@ref). Requires `using HDF5`.

By default, the model parameters, the precision and the grid or root mesh are compared. CPU
and CUDA workspaces may exchange files without relaxing `check_model`. The manifest digest
is informational. Changes inside user-defined functions cannot be detected.

`check_model = false` should be used only after compatibility has been verified
independently, for example when early schema-v1 files without a mesh hash are migrated. For
workspaces, the solver kind, dimension, units, time step, real or complex mode and field
shapes still have to agree. All reading and layout checks precede the replacement of the
fields. If a custom restore hook or a device transfer fails, discard the target and repeat
the operation with a new workspace.
"""
function load_checkpoint!(obj::Checkpointable, path::AbstractString; check_model::Bool = true)
    obj isa Union{YeeWorkspace,DGWorkspace} && ranks_of(obj) !== nothing && return load_on_ranks!(obj, String(path); check_model)
    return hdf5_extension().read_checkpoint!(obj, String(path); check_model)
end

"""
    load_checkpoint(path) -> MagneticState or SpinState

Load a self-contained [`MagneticState`](@ref) or [`SpinState`](@ref) checkpoint from `path`
without reconstructing a workspace. Requires `using HDF5`.

For workspace checkpoints (`yee`, `dg`, or `hybrid`), use [`resume_from`](@ref) or
[`load_checkpoint!`](@ref).
"""
function load_checkpoint(path::AbstractString)
    return hdf5_extension().read_standalone_checkpoint(String(path))
end

"""
    resume_from(path, model, settings; backend = CPU(), precision = nothing,
                units = nothing, verbose = false, check_model = true, ranks = nothing, split = nothing) -> workspace

Discretize `model` with `settings` and restore the checkpoint at `path` into the resulting
workspace, which can then be advanced with [`step!`](@ref) or [`solve!`](@ref). Requires
`using HDF5`.

If `precision` or `units` is `nothing`, it is read from the `/provenance` group of the checkpoint. A different `backend`
(for example `CUDABackend()` or `CPU()`) moves the run to other hardware. The `ranks` ([`mpi_ranks`](@ref)) may also differ
from those that wrote the file, since its content does not depend on their number. Only the first rank reads it.
"""
function resume_from(path::AbstractString, model::MaxwellModel, settings;
                     backend = CPU(), precision::Union{Nothing,PrecisionPolicy} = nothing,
                     units::Union{Nothing,OpticalUnits} = nothing,
                     verbose::Bool = false, check_model::Bool = true, ranks::Union{Nothing,Ranks} = nothing, split = nothing)
    split === nothing || ranks !== nothing || throw(ArgumentError("split needs ranks, for example ranks = mpi_ranks()"))
    info = info_for(ranks, path)
    info.kind in ("yee", "dg", "hybrid") || throw(ArgumentError(
        "$(path) holds a $(info.kind) checkpoint, not a simulation workspace; call load_checkpoint(path) instead"))
    prec = precision === nothing ? precision_from_name(info.precision) : precision
    u = units === nothing ? OpticalUnits(L₀ = info.units_L0, E₀ = info.units_E0) : units
    distribution = ranks === nothing ? (;) : split === nothing ? (; ranks) : (; ranks, split)
    ws = discretize(model, settings; backend, precision = prec, units = u, verbose, distribution...)
    return load_checkpoint!(ws, path; check_model)
end
info_for(::Nothing, path) = checkpoint_info(path)
info_for(ranks::Ranks, path) = from_first(() -> checkpoint_info(path), ranks)

"""
    checkpoint_info(path) -> NamedTuple

Inspect a checkpoint's provenance, clock, solver fingerprint, active terms/monitors,
adaptive-refinement flag and user metadata without loading field arrays. The manifest
hash identifies the active Julia environment when a manifest is available. The mesh
hash describes the original grid or root mesh. Requires `using HDF5`.
"""
function checkpoint_info(path::AbstractString)
    return hdf5_extension().inspect_checkpoint(String(path))
end

# ---------------------------------------------------------------------------------------
# Pure-Julia provenance utilities (zero extra dependencies, zero subprocesses).

const SHA256_K = (
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
)

@inline rotr32(x::UInt32, n::Int) = (x >>> n) | (x << (32 - n))

"FIPS 180-4 SHA-256 hex digest in pure Julia."
function sha256_hex(data::AbstractVector{UInt8})
    n = length(data)
    bitlen = UInt64(n) * 8
    pad_zeros = mod(55 - n, 64)
    msg = Vector{UInt8}(undef, n + 1 + pad_zeros + 8)
    @inbounds begin
        copyto!(msg, 1, data, 1, n)
        msg[n + 1] = 0x80
        for i in (n + 2):(n + 1 + pad_zeros)
            msg[i] = 0x00
        end
        for k in 0:7
            msg[end - k] = UInt8((bitlen >>> (8 * k)) & 0xff)
        end
    end
    h0, h1, h2, h3 = 0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a
    h4, h5, h6, h7 = 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
    w = Vector{UInt32}(undef, 64)
    @inbounds for blk in 1:64:length(msg)
        for i in 0:15
            j = blk + 4 * i
            w[i + 1] = (UInt32(msg[j]) << 24) | (UInt32(msg[j + 1]) << 16) |
                       (UInt32(msg[j + 2]) << 8) | UInt32(msg[j + 3])
        end
        for i in 17:64
            s0 = rotr32(w[i - 15], 7) ⊻ rotr32(w[i - 15], 18) ⊻ (w[i - 15] >>> 3)
            s1 = rotr32(w[i - 2], 17) ⊻ rotr32(w[i - 2], 19) ⊻ (w[i - 2] >>> 10)
            w[i] = w[i - 16] + s0 + w[i - 7] + s1
        end
        a, b, c, d, e, f, g, h = h0, h1, h2, h3, h4, h5, h6, h7
        for i in 1:64
            S1 = rotr32(e, 6) ⊻ rotr32(e, 11) ⊻ rotr32(e, 25)
            ch = (e & f) ⊻ ((~e) & g)
            t1 = h + S1 + ch + SHA256_K[i] + w[i]
            S0 = rotr32(a, 2) ⊻ rotr32(a, 13) ⊻ rotr32(a, 22)
            maj = (a & b) ⊻ (a & c) ⊻ (b & c)
            t2 = S0 + maj
            h = g; g = f; f = e; e = d + t1
            d = c; c = b; b = a; a = t1 + t2
        end
        h0 += a; h1 += b; h2 += c; h3 += d
        h4 += e; h5 += f; h6 += g; h7 += h
    end
    return join(string.(UInt32[h0, h1, h2, h3, h4, h5, h6, h7]; base = 16, pad = 8))
end
sha256_hex(s::AbstractString) = sha256_hex(codeunits(String(s)))

"Current UTC timestamp in ISO-8601 format (`YYYY-MM-DDTHH:MM:SSZ`) without external deps."
function utc_timestamp_iso8601(epoch::Real = time())
    secs = floor(Int64, epoch)
    days = fld(secs, 86400)
    rem = mod(secs, 86400)
    hh = div(rem, 3600)
    mm = div(mod(rem, 3600), 60)
    ss = mod(rem, 60)
    # Civil date from days since 1970-01-01 (Howard Hinnant).
    z = days + 719468
    era = fld(z, 146097)
    doe = z - era * 146097
    yoe = div(doe - div(doe, 1460) + div(doe, 36524) - div(doe, 146096), 365)
    y = yoe + era * 400
    doy = doe - (365 * yoe + div(yoe, 4) - div(yoe, 100))
    mp = div(5 * doy + 2, 153)
    dd = doy - div(153 * mp + 2, 5) + 1
    mo = mp < 10 ? mp + 3 : mp - 9
    yr = y + (mo ≤ 2 ? 1 : 0)
    return @sprintf("%04d-%02d-%02dT%02d:%02d:%02dZ", yr, mo, dd, hh, mm, ss)
end

"Read the current git commit SHA from `.git/HEAD` (supporting worktrees) without subprocesses."
function package_git_sha()
    root = pkgdir(@__MODULE__)
    root === nothing && return "unknown"
    dir = abspath(root)
    gitdir = nothing
    for _ in 1:8
        cand = joinpath(dir, ".git")
        if isdir(cand)
            gitdir = cand
            break
        elseif isfile(cand)
            line = strip(read(cand, String))
            if startswith(line, "gitdir:")
                target = strip(line[8:end])
                gitdir = isabspath(target) ? target : normpath(joinpath(dir, target))
                break
            end
        end
        parent = dirname(dir)
        parent == dir && break
        dir = parent
    end
    gitdir === nothing && return "unknown"
    head_file = joinpath(gitdir, "HEAD")
    isfile(head_file) || return "unknown"
    head = strip(read(head_file, String))
    if !startswith(head, "ref:")
        return isempty(head) ? "unknown" : lowercase(head)
    end
    ref = strip(head[5:end])
    # Worktrees may store loose/packed refs under commondir.
    commondir = gitdir
    cdfile = joinpath(gitdir, "commondir")
    if isfile(cdfile)
        rel = strip(read(cdfile, String))
        commondir = isabspath(rel) ? rel : normpath(joinpath(gitdir, rel))
    end
    for base in (gitdir, commondir)
        rf = joinpath(base, ref)
        if isfile(rf)
            sha = strip(read(rf, String))
            isempty(sha) || return lowercase(sha)
        end
        pf = joinpath(base, "packed-refs")
        if isfile(pf)
            for line in eachline(pf)
                s = strip(line)
                (isempty(s) || startswith(s, "#") || startswith(s, "^")) && continue
                parts = split(s)
                length(parts) ≥ 2 && parts[2] == ref && return lowercase(parts[1])
            end
        end
    end
    return "unknown"
end

function package_version_string()
    v = pkgversion(@__MODULE__)
    return v === nothing ? "unknown" : string(v)
end

precision_name(::PrecisionPolicy{Float64,Float64,Float64,Float64}) = "Float64Precision"
precision_name(::PrecisionPolicy{Float32,Float32,Float64,Float64}) = "MixedPrecision"
precision_name(p::PrecisionPolicy) = string(typeof(p))

function precision_from_name(name::AbstractString)
    name == "Float64Precision" && return Float64Precision()
    name == "MixedPrecision" && return MixedPrecision()
    throw(ArgumentError("unsupported precision policy in checkpoint: $(repr(name))"))
end

workspace_kind(::YeeWorkspace) = "yee"
workspace_kind(::DGWorkspace) = "dg"
workspace_kind(::HybridWorkspace) = "hybrid"
workspace_kind(::MagneticState) = "magnetic_state"
workspace_kind(::SpinState) = "spin_state"

workspace_complex_fields(ws::YeeWorkspace) = eltype(ws.E) <: Complex
workspace_complex_fields(ws::DGWorkspace) = ncopies(ws.mesh) == 2
workspace_complex_fields(ws::HybridWorkspace) = workspace_complex_fields(ws.yee)

monitor_keys(monitors::NamedTuple) = String[string(k) for k in keys(monitors)]
monitor_keys(monitors::Tuple) = String[string(i) for i in eachindex(monitors)]

# ---------------------------------------------------------------------------------------
# Structural solver fingerprints (backend-agnostic so CPU <-> CUDA resume checks pass).

# Most material maps and DG boundary masks are uniform over long runs.
# Encode their exact run ends in the fingerprint only, keeping raw bytes
# when that is shorter. The HDF5 datasets themselves are unchanged.
function write_mask!(io::IO, a::Array{UInt8})
    n = length(a)
    runs = 1
    @inbounds for i in 2:n
        runs += a[i] != a[i-1]
    end
    if runs ≥ cld(n, sizeof(Int64) + sizeof(UInt8))
        write(io, 0x00, a)
    else
        write(io, 0x01)
        @inbounds for i in 1:n
            if i == n || a[i] != a[i+1]
                write(io, Int64(i), a[i])
            end
        end
    end
    return nothing
end

# Encode the SI model, not device kernels, pointers, mutable solver state or display
# summaries. A field name and a length distinguish nested values and ordered sequences.
function write_config!(io::IO, x, depth = 0)
    @nospecialize x
    depth < 64 || throw(ArgumentError("checkpoint model contains cyclic or deeply nested data"))
    T = typeof(x)
    if x isa Union{Number,Symbol,AbstractString,Char,Type,Module,Enum}
        println(io, T, " ", repr(x))
    elseif x isa AbstractArray
        println(io, "array ", eltype(x), " ", size(x))
        a = x isa Array ? x : Array(x)
        if a isa Array{UInt8}
            write_mask!(io, a)
        elseif isbitstype(eltype(a)) && eltype(a) <: Union{Float32,Float64,Int,ComplexF64,ComplexF32,
                                                           NTuple{2,Float64},NTuple{3,Float64},NTuple{3,Int},NTuple{4,Int}}
            write(io, a)
        else
            for v in a
                write_config!(io, v, depth + 1)
            end
        end
    elseif x isa AbstractDict
        println(io, "dict ", length(x))
        for k in sort!(collect(keys(x)); by = repr)
            write_config!(io, k, depth + 1)
            write_config!(io, x[k], depth + 1)
        end
    else
        println(io, parentmodule(T), ".", nameof(T), " ", fieldcount(T))
        iszero(fieldcount(T)) && println(io, T)
        for k in fieldnames(T)
            println(io, k)
            write_config!(io, getfield(x, k), depth + 1)
        end
    end
    return nothing
end

# A refined checkpoint must match a fresh coarse workspace. The refinement
# group contains the later split history and the active curved coordinates.
checkpoint_mesh(ws::DGWorkspace) = ws.refinement === nothing ? ws.mesh : ws.refinement.first_mesh

function write_mesh!(io::IO, ws::YeeWorkspace)
    for axis in ws.grid.axes
        write_config!(io, axis.nodes_si)
    end
end

function write_mesh!(io::IO, ws::DGWorkspace)
    m = checkpoint_mesh(ws)
    write_config!(io, (m.ref.N, m.mesh, m.curved))
    for x in coordinates(m)
        write_config!(io, x[:, m.curved])
    end
    if m.film !== nothing
        f = m.film
        write_config!(io, (f.axis, f.element, f.face, f.thickness))
    end
    return nothing
end

function write_mesh!(io::IO, ws::HybridWorkspace)
    write_config!(io, ws.box)
    write_mesh!(io, ws.yee)
    write_mesh!(io, ws.dg)
end

function write_mesh!(io::IO, s::Union{MagneticState,SpinState})
    write_config!(io, (s.grid, s.number, s.volume))
end

function write_fingerprint!(io::IO, ws::YeeWorkspace)
    write_config!(io, (ws.model, ws.units, ws.precision, ws.raster, ws.material.tensor !== nothing))
    write_config!(io, map(a -> (a.periodic, a.wrap), ws.grid.axes))
end

function write_fingerprint!(io::IO, ws::DGWorkspace)
    m = checkpoint_mesh(ws)
    write_config!(io, (ws.model, ws.units, ws.precision, m.medium, m.media, m.periodic, ncopies(ws.mesh)))
    # Positive neighbour indices include device padding. Connectivity is in the
    # simplices above, so only encode the boundary condition on each face.
    write_config!(io, UInt8.(m.exterior .< 0))
    m.film === nothing || write_config!(io, (m.film.medium, m.film.media))
    if ws.refinement !== nothing
        write_config!(io, (ws.refinement.policy, ws.refinement.settings.stepper))
    elseif ws.steps !== nothing
        write_config!(io, ws.steps.levels.level)
    end
    return nothing
end

function write_fingerprint!(io::IO, ws::HybridWorkspace)
    write_config!(io, (ws.model, ws.m_half, ws.m_sub))
    write_fingerprint!(io, ws.yee)
    write_fingerprint!(io, ws.dg)
end

write_fingerprint!(io::IO, s::MagneticState) = write_config!(io, (s.magnet, s.medium, s.easy_axis, s.seed))
write_fingerprint!(io::IO, s::SpinState) = write_config!(io, (s.law, s.medium, s.seed))

function checkpoint_fingerprints(obj::Checkpointable)
    io = IOBuffer()
    println(io, workspace_kind(obj))
    write_mesh!(io, obj)
    mesh_hash = sha256_hex(take!(io))
    println(io, mesh_hash)
    write_fingerprint!(io, obj)
    return (; mesh_hash, solver_fingerprint = sha256_hex(take!(io)))
end

solver_fingerprint(obj::Checkpointable) = checkpoint_fingerprints(obj).solver_fingerprint

# ---------------------------------------------------------------------------------------
# Device copy, zeroing and canonical DG padding helpers.

zero_array!(a::AbstractArray) = (fill!(a, zero(eltype(a))); a)
zero_array!(a::PermutedDimsArray) = (fill!(parent(a), zero(eltype(a))); a)

function copy_to_device!(dst::AbstractArray, src::AbstractArray)
    size(dst) == size(src) || throw(ArgumentError(
        "checkpoint array size mismatch: file has $(size(src)), target expects $(size(dst))"))
    T = eltype(dst)
    if eltype(src) === T
        copyto!(dst, src)
    else
        copyto!(dst, T.(src))
    end
    return dst
end

"Host-resident array for read-only I/O without copying an existing CPU `Array`."
host_array(a::Array) = a
host_array(a::AbstractArray) = Array(a)

"Slice a DG nodal array along dimension 1 (nodes 1:Np) and materialize on host."
function unpad_dg_nodes(a::AbstractArray, Np::Int; alias::Bool = false)
    host = alias ? host_array(a) : Array(a)
    size(host, 1) == Np && return host
    return copy(selectdim(host, 1, 1:Np))
end

"Copy an unpadded DG nodal host array (first axis 1:Np) into a possibly padded/permuted target array."
function copy_unpadded_dg!(dst::AbstractArray, src::AbstractArray, Np::Int)
    size(src, 1) == Np || throw(ArgumentError(
        "checkpoint DG node count mismatch: file has $(size(src, 1)), target mesh expects $Np"))
    Base.tail(size(dst)) == Base.tail(size(src)) || throw(ArgumentError(
        "checkpoint DG array trailing shape mismatch: file has $(size(src)), target expects $(size(dst))"))
    T = eltype(dst)
    if dst isa Array || (dst isa PermutedDimsArray && parent(dst) isa Array)
        zero_array!(dst)
        selectdim(dst, 1, 1:Np) .= (eltype(src) === T ? src : T.(src))
        return dst
    end
    host = zeros(T, size(dst))
    dst_slice = selectdim(host, 1, 1:Np)
    dst_slice .= (eltype(src) === T ? src : T.(src))
    copyto!(dst, host)
    return dst
end

"Extract canonical unpadded DG fields `q[1:Np, :, 1:K]` (excluding Bloch ghosts and LTS columns)."
function extract_dg_fields(q::AbstractArray, m::AbstractDGMesh; alias::Bool = false)
    Np, K = nnodes(m), nelements(m)
    host = alias ? host_array(q) : Array(q)
    size(host, 1) == Np && size(host, 3) == K && return host
    return copy(view(host, 1:Np, :, 1:K))
end

"Restore canonical unpadded DG fields `src` `(Np, ncomp, K)` into `dst` (zeroing padding & extra columns)."
function restore_dg_fields!(dst::AbstractArray, src::AbstractArray, m::AbstractDGMesh)
    Np, ncomp, K = nnodes(m), ncomponents(m), nelements(m)
    size(src) == (Np, ncomp, K) || throw(ArgumentError(
        "checkpoint DG field shape mismatch: file has $(size(src)), target expects $((Np, ncomp, K))"))
    T = eltype(dst)
    if dst isa Array
        fill!(dst, zero(T))
        view(dst, 1:Np, :, 1:K) .= (eltype(src) === T ? src : T.(src))
        return dst
    end
    host = zeros(T, size(dst))
    view(host, 1:Np, :, 1:K) .= (eltype(src) === T ? src : T.(src))
    copyto!(dst, host)
    return dst
end

# ---------------------------------------------------------------------------------------
# Packing helpers for composite magnetic and material types.

function pack_magnet_cells(cells::AbstractVector{MagnetCell{Float64}})
    n = length(cells)
    Te = Vector{Float64}(undef, n)
    Tl = Vector{Float64}(undef, n)
    Ts = Matrix{Float64}(undef, 2, n)
    m = Array{Float64,3}(undef, 3, 2, n)
    sense = Vector{Float64}(undef, n)
    absorbed = Vector{Float64}(undef, n)
    lost = Vector{Float64}(undef, n)
    @inbounds for i in 1:n
        c = cells[i]
        Te[i] = c.Te
        Tl[i] = c.Tl
        Ts[1, i], Ts[2, i] = c.Ts[1], c.Ts[2]
        m[1, 1, i], m[2, 1, i], m[3, 1, i] = c.m[1]
        m[1, 2, i], m[2, 2, i], m[3, 2, i] = c.m[2]
        sense[i] = c.sense
        absorbed[i] = c.absorbed
        lost[i] = c.lost
    end
    return Dict{String,Any}("Te" => Te, "Tl" => Tl, "Ts" => Ts, "m" => m,
                            "sense" => sense, "absorbed" => absorbed, "lost" => lost)
end

function unpack_magnet_cells(d::AbstractDict)
    Te = Vector{Float64}(d["Te"])
    Tl = Vector{Float64}(d["Tl"])
    Ts = Matrix{Float64}(d["Ts"])
    m = Array{Float64,3}(d["m"])
    sense = Vector{Float64}(d["sense"])
    absorbed = Vector{Float64}(d["absorbed"])
    lost = Vector{Float64}(d["lost"])
    n = length(Te)
    length(Tl) == length(sense) == length(absorbed) == length(lost) == n &&
        size(Ts) == (2, n) && size(m) == (3, 2, n) ||
        throw(ArgumentError("inconsistent magnetic cell array sizes in checkpoint"))
    out = Vector{MagnetCell{Float64}}(undef, n)
    @inbounds for i in 1:n
        out[i] = MagnetCell{Float64}(
            Te[i], Tl[i], (Ts[1, i], Ts[2, i]),
            ((m[1, 1, i], m[2, 1, i], m[3, 1, i]), (m[1, 2, i], m[2, 2, i], m[3, 2, i])),
            sense[i], absorbed[i], lost[i])
    end
    return out
end

function pack_vec3(v::AbstractVector{NTuple{3,Float64}})
    n = length(v)
    out = Matrix{Float64}(undef, 3, n)
    @inbounds for i in 1:n
        out[1, i], out[2, i], out[3, i] = v[i]
    end
    return out
end

function unpack_vec3(M::AbstractMatrix)
    size(M, 1) == 3 || throw(ArgumentError("expected 3 × N matrix for 3-vector array; got $(size(M))"))
    n = size(M, 2)
    out = Vector{NTuple{3,Float64}}(undef, n)
    @inbounds for i in 1:n
        out[i] = (Float64(M[1, i]), Float64(M[2, i]), Float64(M[3, i]))
    end
    return out
end

function pack_pole(p::Drude)
    return Dict{String,Any}("kind" => "Drude", "omega_p" => p.omega_p, "gamma" => p.gamma, "omega_c" => p.omega_c)
end
function pack_pole(p::Lorentz)
    return Dict{String,Any}("kind" => "Lorentz", "delta_eps" => p.delta_eps, "omega_0" => p.omega_0,
                            "gamma" => p.gamma, "omega_c" => p.omega_c)
end
function pack_pole(p::CriticalPoint)
    return Dict{String,Any}("kind" => "CriticalPoint", "amplitude" => p.amplitude, "phase" => p.phase,
                            "omega" => p.omega, "gamma" => p.gamma)
end
function unpack_pole(d::AbstractDict)
    k = String(d["kind"])
    k == "Drude" && return Drude(Float64(d["omega_p"]), Float64(d["gamma"]), Float64(d["omega_c"]))
    k == "Lorentz" && return Lorentz(Float64(d["delta_eps"]), Float64(d["omega_0"]), Float64(d["gamma"]), Float64(d["omega_c"]))
    k == "CriticalPoint" && return CriticalPoint(Float64(d["amplitude"]), Float64(d["phase"]), Float64(d["omega"]), Float64(d["gamma"]))
    throw(ArgumentError("unsupported pole law kind in checkpoint: $(repr(k))"))
end

function pack_medium(m::Medium)
    return Dict{String,Any}("name" => m.name, "eps_inf" => m.eps_inf,
                            "poles" => [pack_pole(p) for p in m.poles])
end
function unpack_medium(d::AbstractDict)
    poles = PoleLaw[unpack_pole(p) for p in d["poles"]]
    return Medium(String(d["name"]), Float64(d["eps_inf"]), poles)
end

function pack_ferrimagnet(g::Ferrimagnet)
    return Dict{String,Any}(
        "curie_temperature" => g.curie_temperature,
        "ambient_temperature" => g.ambient_temperature,
        "electron_heat" => g.electron_heat,
        "lattice_heat" => g.lattice_heat,
        "spin_heat" => Float64[g.spin_heat...],
        "electron_lattice" => g.electron_lattice,
        "demagnetization_time" => Float64[g.demagnetization_time...],
        "recovery_time" => Float64[g.recovery_time...],
        "cooling_time" => g.cooling_time,
        "saturation" => Float64[g.saturation...],
        "moment" => Float64[g.moment...],
        "spin" => Float64[g.spin...],
        "damping" => Float64[g.damping...],
        "exchange" => Float64[g.exchange...],
        "anisotropy" => Float64[g.anisotropy...],
        "optical_weight" => Float64[g.optical_weight...],
        "switching" => g.switching,
    )
end

function unpack_ferrimagnet(d::AbstractDict)
    t2(v) = (Float64(v[1]), Float64(v[2]))
    t3(v) = (Float64(v[1]), Float64(v[2]), Float64(v[3]))
    return Ferrimagnet(
        curie_temperature = Float64(d["curie_temperature"]),
        ambient_temperature = Float64(d["ambient_temperature"]),
        electron_heat = Float64(d["electron_heat"]),
        lattice_heat = Float64(d["lattice_heat"]),
        spin_heat = t2(d["spin_heat"]),
        electron_lattice = Float64(d["electron_lattice"]),
        demagnetization_time = t2(d["demagnetization_time"]),
        recovery_time = t2(d["recovery_time"]),
        cooling_time = Float64(d["cooling_time"]),
        saturation = t2(d["saturation"]),
        moment = t2(d["moment"]),
        spin = t2(d["spin"]),
        damping = t2(d["damping"]),
        exchange = t3(d["exchange"]),
        anisotropy = t2(d["anisotropy"]),
        optical_weight = t2(d["optical_weight"]),
        switching = Bool(d["switching"]),
    )
end

pack_magnetic_energy(e::Zeeman) = Dict{String,Any}("kind" => "Zeeman", "field" => Float64[e.field...])
pack_magnetic_energy(e::UniaxialAnisotropy) = Dict{String,Any}("kind" => "UniaxialAnisotropy", "K" => e.K, "axis" => Float64[e.axis...])
pack_magnetic_energy(e::Exchange) = Dict{String,Any}("kind" => "Exchange", "A" => e.A)
pack_magnetic_energy(e::MagneticEnergy) = Dict{String,Any}("kind" => "Custom", "type_name" => string(typeof(e)))

function unpack_magnetic_energy(d::AbstractDict)
    k = String(d["kind"])
    k == "Zeeman" && return Zeeman(Tuple(Float64.(d["field"])))
    k == "UniaxialAnisotropy" && return UniaxialAnisotropy(Val(:normalized), Float64(d["K"]), Tuple(Float64.(d["axis"])))
    k == "Exchange" && return Exchange(Float64(d["A"]))
    throw(ArgumentError(
        "checkpoint contains a custom MagneticEnergy ($(get(d, "type_name", "unknown"))); " *
        "restore into an existing SpinState with load_checkpoint!(state, path) instead of load_checkpoint(path)"))
end

# ---------------------------------------------------------------------------------------
# Term and monitor checkpoint protocol (public hooks for custom terms/monitors + built-ins).

"""
    checkpoint_state(state, ws) -> Dict{String,Any}

Return the mutable state of a term or monitor `state` in workspace `ws` as a dictionary that
maps field names to host arrays or to scalar numbers, booleans or strings. Built-in terms
and monitors have their own methods. Custom ones use an automatic fallback for numeric
arrays compatible with HDF5, mutable scalar fields and scalar references. Nested states and
custom value types require both hooks to be implemented.
"""
function checkpoint_state(state, ws)
    return default_checkpoint_state(state)
end

"""
    restore_checkpoint_state!(state, data::AbstractDict{String}, ws)

Restore the mutable state of a term or monitor `state` in workspace `ws` from `data`
(previously produced by [`checkpoint_state`](@ref)).
"""
function restore_checkpoint_state!(state, data::AbstractDict{String}, ws)
    return default_restore_checkpoint_state!(state, data)
end

"Post-restore hook called on every term after all term states have been restored."
post_restore_term!(state, ws) = nothing

function default_checkpoint_state(state)
    out = Dict{String,Any}()
    T = typeof(state)
    for fname in fieldnames(T)
        isdefined(state, fname) || continue
        v = getfield(state, fname)
        key = string(fname)
        if v isa AbstractArray && isbitstype(eltype(v))
            out[key] = Array(v)
        elseif v isa Base.RefValue && isbitstype(typeof(v[]))
            out[key] = v[]
        elseif ismutabletype(T) && !isconst(T, fname) && isbitstype(fieldtype(T, fname))
            out[key] = v
        end
    end
    return out
end

# Numeric tuples travel as vectors in HDF5. The destination provides the tuple type.
checkpoint_scalar(T, x) = convert(T, x)
checkpoint_scalar(::Type{T}, x::AbstractVector) where {T<:Tuple} = convert(T, Tuple(x))

function default_restore_checkpoint_state!(state, data::AbstractDict{String})
    T = typeof(state)
    for fname in fieldnames(T)
        key = string(fname)
        haskey(data, key) || continue
        isdefined(state, fname) || continue
        v = getfield(state, fname)
        if v isa AbstractArray && isbitstype(eltype(v))
            copy_to_device!(v, data[key])
        elseif v isa Base.RefValue && isbitstype(typeof(v[]))
            v[] = checkpoint_scalar(typeof(v[]), data[key])
        elseif ismutabletype(T) && !isconst(T, fname) && isbitstype(fieldtype(T, fname))
            setfield!(state, fname, checkpoint_scalar(fieldtype(T, fname), data[key]))
        end
    end
    return nothing
end

# ---- Built-in stateless terms ----

const StatelessTermState = Union{
    LinearMaxwellDGState,
    LinearMaxwellDG3DState,
    CPMLState,
    PeriodicState,
    PlaneWavePulseDGState,
    PlaneWavePulseDG3DState,
    HuygensDGState,
    ModeSourceDGState,
    PointDipoleDGState,
    VoigtGyrotropyYeeState,
    VoigtGyrotropyDGState,
}

checkpoint_state(::StatelessTermState, ws) = Dict{String,Any}()
restore_checkpoint_state!(::StatelessTermState, data::AbstractDict{String}, ws) = nothing

# Derived live-magnetization gyrotropy arrays are recomputed from the restored magnet state.
post_restore_term!(s::VoigtGyrotropyYeeState, ws) = (s.provider === nothing || set_values!(s); nothing)
post_restore_term!(s::VoigtGyrotropyDGState, ws) = (s.provider === nothing || set_values!(s); nothing)

"Read-only checkpoint state view for immediate HDF5 serialization (avoids redundant CPU copies)."
checkpoint_state_io(state, ws) = checkpoint_state(state, ws)

# ---- Yee LinearMaxwell (subpixel tensor + CPML psi memories) ----

function checkpoint_state(s::LinearMaxwellState, ws)
    return _linear_maxwell_checkpoint(s, Array)
end
checkpoint_state_io(s::LinearMaxwellState, ws) = _linear_maxwell_checkpoint(s, host_array)
function _linear_maxwell_checkpoint(s::LinearMaxwellState, to_host::F) where {F}
    d = Dict{String,Any}()
    isempty(s.D) || (d["D"] = to_host(s.D))
    isempty(s.E_prev) || (d["E_prev"] = to_host(s.E_prev))
    for a in 1:3
        isempty(s.stretch_H[a].ψ) || (d["stretch_H_$a"] = to_host(s.stretch_H[a].ψ))
        isempty(s.stretch_E[a].ψ) || (d["stretch_E_$a"] = to_host(s.stretch_E[a].ψ))
    end
    return d
end

function restore_checkpoint_state!(s::LinearMaxwellState, d::AbstractDict{String}, ws)
    if !isempty(s.D)
        haskey(d, "D") || throw(ArgumentError("checkpoint is missing AnisotropicSubpixel tensor state `D`"))
        copy_to_device!(s.D, d["D"])
    end
    if !isempty(s.E_prev)
        haskey(d, "E_prev") || throw(ArgumentError("checkpoint is missing AnisotropicSubpixel tensor state `E_prev`"))
        copy_to_device!(s.E_prev, d["E_prev"])
    end
    for a in 1:3
        if !isempty(s.stretch_H[a].ψ)
            haskey(d, "stretch_H_$a") || throw(ArgumentError("checkpoint is missing CPML H memory along axis $a"))
            copy_to_device!(s.stretch_H[a].ψ, d["stretch_H_$a"])
        end
        if !isempty(s.stretch_E[a].ψ)
            haskey(d, "stretch_E_$a") || throw(ArgumentError("checkpoint is missing CPML E memory along axis $a"))
            copy_to_device!(s.stretch_E[a].ψ, d["stretch_E_$a"])
        end
    end
    return nothing
end

# ---- DispersivePoles (Yee, DG 2D, DG 3D) ----

function checkpoint_state(s::DispersivePolesState, ws)
    return _poles_yee_checkpoint(s, Array)
end
checkpoint_state_io(s::DispersivePolesState, ws) = _poles_yee_checkpoint(s, host_array)
function _poles_yee_checkpoint(s::DispersivePolesState, to_host::F) where {F}
    return Dict{String,Any}(
        "J" => to_host(s.J), "P" => to_host(s.P), "E_prev" => to_host(s.E_prev),
        "p_abs" => to_host(s.p_abs), "q" => to_host(s.q),
    )
end

function restore_checkpoint_state!(s::DispersivePolesState, d::AbstractDict{String}, ws)
    copy_to_device!(s.J, d["J"])
    copy_to_device!(s.P, d["P"])
    copy_to_device!(s.E_prev, d["E_prev"])
    copy_to_device!(s.p_abs, d["p_abs"])
    copy_to_device!(s.q, d["q"])
    return nothing
end

function checkpoint_state(s::Union{DispersivePolesDGState,DispersivePolesDG3DState}, ws)
    Np = nnodes(ws.mesh)
    return Dict{String,Any}("P" => unpad_dg_nodes(s.P, Np), "J" => unpad_dg_nodes(s.J, Np))
end
function checkpoint_state_io(s::Union{DispersivePolesDGState,DispersivePolesDG3DState}, ws)
    Np = nnodes(ws.mesh)
    return Dict{String,Any}("P" => unpad_dg_nodes(s.P, Np; alias = true), "J" => unpad_dg_nodes(s.J, Np; alias = true))
end

function restore_checkpoint_state!(s::Union{DispersivePolesDGState,DispersivePolesDG3DState}, d::AbstractDict{String}, ws)
    Np = nnodes(ws.mesh)
    copy_unpadded_dg!(s.P, d["P"], Np)
    copy_unpadded_dg!(s.J, d["J"], Np)
    zero_array!(s.rP)
    zero_array!(s.rJ)
    return nothing
end

# ---- SheetFilmGSTC ----

film_layer_raw(layer::TransposedFilmLayer) = layer.layer
film_layer_raw(layer) = layer

function checkpoint_state(s::SheetFilmState, ws)
    return _sheet_film_checkpoint(s, Array)
end
checkpoint_state_io(s::SheetFilmState, ws) = _sheet_film_checkpoint(s, host_array)
function _sheet_film_checkpoint(s::SheetFilmState, to_host::F) where {F}
    d = Dict{String,Any}("u" => to_host(s.fields.u), "P" => to_host(s.fields.P), "J" => to_host(s.fields.J))
    if s.film.layer !== nothing
        d["layer_memory"] = to_host(film_layer_raw(s.film.layer).memory)
    end
    return d
end

function restore_checkpoint_state!(s::SheetFilmState, d::AbstractDict{String}, ws)
    copy_to_device!(s.fields.u, d["u"])
    copy_to_device!(s.fields.P, d["P"])
    copy_to_device!(s.fields.J, d["J"])
    zero_array!(s.fields.r)
    zero_array!(s.fields.rP)
    zero_array!(s.fields.rJ)
    if s.film.layer !== nothing
        layer = film_layer_raw(s.film.layer)
        copy_to_device!(layer.memory, d["layer_memory"])
        zero_array!(layer.register)
    end
    return nothing
end

# ---- DG CPML & SphericalPML ----

function checkpoint_state(s::Union{CPMLDGState,CPMLDG3DState,SphericalPMLDGState}, ws)
    return Dict{String,Any}("aux" => unpad_dg_nodes(s.aux, nnodes(ws.mesh)))
end
function checkpoint_state_io(s::Union{CPMLDGState,CPMLDG3DState,SphericalPMLDGState}, ws)
    return Dict{String,Any}("aux" => unpad_dg_nodes(s.aux, nnodes(ws.mesh); alias = true))
end

function restore_checkpoint_state!(s::Union{CPMLDGState,CPMLDG3DState,SphericalPMLDGState}, d::AbstractDict{String}, ws)
    copy_unpadded_dg!(s.aux, d["aux"], nnodes(ws.mesh))
    zero_array!(s.r)
    return nothing
end

# ---- Yee MurBoundary & Sources ----

checkpoint_state(s::MurBoundaryState, ws) = Dict{String,Any}("saved" => Array(s.saved))
restore_checkpoint_state!(s::MurBoundaryState, d::AbstractDict{String}, ws) = (copy_to_device!(s.saved, d["saved"]); nothing)

function checkpoint_state(s::PlaneWavePulseState, ws)
    return Dict{String,Any}("H_prev" => Array(s.H_prev), "E_prev" => Array(s.E_prev), "work" => Array(s.work))
end
function restore_checkpoint_state!(s::PlaneWavePulseState, d::AbstractDict{String}, ws)
    copy_to_device!(s.H_prev, d["H_prev"])
    copy_to_device!(s.E_prev, d["E_prev"])
    copy_to_device!(s.work, d["work"])
    return nothing
end

function checkpoint_state(s::TotalFieldBoxState, ws)
    return Dict{String,Any}(
        "line_u" => Array(s.line.u), "line_before" => Array(s.line.before), "line_v" => Array(s.line.v),
        "line_psiu" => Array(s.line.ψu), "line_psiv" => Array(s.line.ψv),
        "H_before" => Array(s.H.before), "H_work" => Array(s.H.work),
        "E_before" => Array(s.E.before), "E_work" => Array(s.E.work),
    )
end
function restore_checkpoint_state!(s::TotalFieldBoxState, d::AbstractDict{String}, ws)
    copy_to_device!(s.line.u, d["line_u"])
    copy_to_device!(s.line.before, d["line_before"])
    copy_to_device!(s.line.v, d["line_v"])
    copy_to_device!(s.line.ψu, d["line_psiu"])
    copy_to_device!(s.line.ψv, d["line_psiv"])
    copy_to_device!(s.H.before, d["H_before"])
    copy_to_device!(s.H.work, d["H_work"])
    copy_to_device!(s.E.before, d["E_before"])
    copy_to_device!(s.E.work, d["E_work"])
    return nothing
end

function checkpoint_state(s::HuygensYeeState, ws)
    return Dict{String,Any}(
        "H_before" => Array(s.H.before), "H_added" => Array(s.H.added), "H_work" => Array(s.H.work),
        "E_before" => Array(s.E.before), "E_added" => Array(s.E.added), "E_work" => Array(s.E.work),
    )
end
function restore_checkpoint_state!(s::HuygensYeeState, d::AbstractDict{String}, ws)
    copy_to_device!(s.H.before, d["H_before"])
    copy_to_device!(s.H.added, d["H_added"])
    copy_to_device!(s.H.work, d["H_work"])
    copy_to_device!(s.E.before, d["E_before"])
    copy_to_device!(s.E.added, d["E_added"])
    copy_to_device!(s.E.work, d["E_work"])
    return nothing
end

checkpoint_state(s::ModeSourceYeeState, ws) = checkpoint_state(s.surface, ws)
restore_checkpoint_state!(s::ModeSourceYeeState, d::AbstractDict{String}, ws) = restore_checkpoint_state!(s.surface, d, ws)

function checkpoint_state(s::PointDipoleState, ws)
    return Dict{String,Any}("E_before" => Array(s.E_before), "injected" => Array(s.injected))
end
function restore_checkpoint_state!(s::PointDipoleState, d::AbstractDict{String}, ws)
    copy_to_device!(s.E_before, d["E_before"])
    copy_to_device!(s.injected, d["injected"])
    return nothing
end

# ---- Magneto-photonic terms (FourTemperatureLLB, DynamicLLG, InverseFaradayTorque) ----

function checkpoint_state(s::FourTemperatureLLBState, ws)
    d = pack_magnet_cells(Array(s.cells))
    d["done"] = Int64(s.done)
    d["substeps"] = Int64(s.substeps)
    d["mag_m"] = Array(s.m)
    d["cell_absorbed"] = Array(s.absorbed)
    d["taken"] = Array(s.taken)
    for (i, part) in enumerate(s.heat.parts)
        if part.meter isa ElementHeat
            d["heat_$(i)_samples"] = Array(part.meter.integral.samples)
            d["heat_$(i)_work"] = Array(part.meter.integral.work)
        end
    end
    return d
end

function restore_checkpoint_state!(s::FourTemperatureLLBState, d::AbstractDict{String}, ws)
    s.done = Int(d["done"])
    s.substeps = Int(d["substeps"])
    copy_to_device!(s.cells, unpack_magnet_cells(d))
    copy_to_device!(s.m, d["mag_m"])
    copy_to_device!(s.absorbed, d["cell_absorbed"])
    copy_to_device!(s.taken, d["taken"])
    for (i, part) in enumerate(s.heat.parts)
        if part.meter isa ElementHeat
            copy_to_device!(part.meter.integral.samples, d["heat_$(i)_samples"])
            copy_to_device!(part.meter.integral.work, d["heat_$(i)_work"])
        end
    end
    return nothing
end

function checkpoint_state(s::DynamicLLGState, ws)
    d = Dict{String,Any}(
        "steps" => Int64(s.steps),
        "spins_m" => pack_vec3(Array(s.spins.m)),
        "spins_middle" => pack_vec3(Array(s.spins.middle)),
        "spins_field" => pack_vec3(Array(s.spins.field)),
        "spins_lost" => Array(s.spins.lost),
        "spins_shown" => Array(s.spins.shown),
        "carried" => Array(s.carried),
    )
    s.last === nothing || (d["last"] = Array(s.last))
    return d
end

function restore_checkpoint_state!(s::DynamicLLGState, d::AbstractDict{String}, ws)
    s.steps = Int(d["steps"])
    copy_to_device!(s.spins.m, unpack_vec3(d["spins_m"]))
    copy_to_device!(s.spins.middle, unpack_vec3(d["spins_middle"]))
    copy_to_device!(s.spins.field, unpack_vec3(d["spins_field"]))
    copy_to_device!(s.spins.lost, d["spins_lost"])
    copy_to_device!(s.spins.shown, d["spins_shown"])
    copy_to_device!(s.carried, d["carried"])
    s.last === nothing || copy_to_device!(s.last, d["last"])
    return nothing
end

function checkpoint_state(s::InverseFaradayState, ws)
    d = Dict{String,Any}("field" => all_sum(ranks_of(ws), Array(s.own)))        # the part of a window that the ranks have added up
    for (i, part) in enumerate(s.parts)
        d["part_$(i)_product"] = Array(part.product)
        d["part_$(i)_last"] = Array(part.meter.last)
    end
    return d
end

function restore_checkpoint_state!(s::InverseFaradayState, d::AbstractDict{String}, ws)
    copy_to_device!(s.field, d["field"])
    s.own === s.field || copy_to_device!(s.own, is_first(ranks_of(ws)) ? d["field"] : zero(d["field"]))
    for (i, part) in enumerate(s.parts)
        copy_to_device!(part.product, d["part_$(i)_product"])
        copy_to_device!(part.meter.last, d["part_$(i)_last"])
    end
    return nothing
end

# ---- Hybrid FDTD–DGTD boundary term ----

function checkpoint_state(s::HybridBoundaryState, ws)
    d = Dict{String,Any}(
        "flux" => Array(s.flux),
        "time_window" => Float64[s.time_window[]...],
    )
    for i in 1:3
        d["E_hist_$i"] = Array(s.E_hist[i])
    end
    for i in 1:4
        d["H_hist_$i"] = Array(s.H_hist[i])
    end
    return d
end

function restore_checkpoint_state!(s::HybridBoundaryState, d::AbstractDict{String}, ws)
    copy_to_device!(s.flux, d["flux"])
    tw = Vector{Float64}(d["time_window"])
    s.time_window[] = (tw[1], tw[2], tw[3])
    for i in 1:3
        copy_to_device!(s.E_hist[i], d["E_hist_$i"])
    end
    for i in 1:4
        copy_to_device!(s.H_hist[i], d["H_hist_$i"])
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# Built-in monitor state serialization and restoration.

function checkpoint_state(s::Union{FieldTraceState,PointTraceState}, ws)
    count = trace_count(s, ws)
    return Dict{String,Any}("count" => Int64(count), "values" => shared_values(s, ws, Array(s.values)[1:count]))
end
shared_values(s, ws, values) = values
shared_values(::PointTraceState, ws, values) = all_sum(ranks_of(ws), values)     # on a mesh that changes the point may have been on several ranks

"Whether a trace is that of a point on another rank."
is_elsewhere(s::FieldTraceState) = s.site == 0
is_elsewhere(s::PointTraceState) = s.element == 0
trace_count(s, ws) = ws.n == 0 ? 0 : min(ws.n ÷ s.every + 1, length(s.values))

function restore_checkpoint_state!(s::Union{FieldTraceState,PointTraceState}, d::AbstractDict{String}, ws)
    ranks_of(ws) !== nothing && is_elsewhere(s) && return (zero_array!(s.values); nothing)            # another rank keeps the values
    vals = d["values"]
    n = length(vals)
    n ≤ length(s.values) || throw(ArgumentError(
        "FieldTrace checkpoint has $n samples, exceeding target capacity $(length(s.values))"))
    T = eltype(s.values)
    host = zeros(T, length(s.values))
    if n > 0
        host[1:n] .= (eltype(vals) === T ? vals : T.(vals))
    end
    copyto!(s.values, host)
    return nothing
end

function checkpoint_state(s::FluxSpectrumState, ws)
    d = Dict{String,Any}()
    for p in s.planes
        i = p.number
        d["p_$(i)_Eb"] = Array(p.Eb)
        d["p_$(i)_Ec"] = Array(p.Ec)
        d["p_$(i)_Hb"] = Array(p.Hb)
        d["p_$(i)_Hc"] = Array(p.Hc)
    end
    return d
end

function restore_checkpoint_state!(s::FluxSpectrumState, d::AbstractDict{String}, ws)
    for p in s.planes
        i = p.number
        copy_to_device!(p.Eb, d["p_$(i)_Eb"])
        copy_to_device!(p.Ec, d["p_$(i)_Ec"])
        copy_to_device!(p.Hb, d["p_$(i)_Hb"])
        copy_to_device!(p.Hc, d["p_$(i)_Hc"])
    end
    return nothing
end

function checkpoint_state(s::FluxSpectrumDGState, ws)
    d = Dict{String,Any}("phase" => Array(s.phase))
    for (i, surf) in enumerate(s.surfaces)
        d["s_$(i)_u"] = Array(surf.u)
        d["s_$(i)_dft"] = Array(surf.dft)
    end
    return d
end

function restore_checkpoint_state!(s::FluxSpectrumDGState, d::AbstractDict{String}, ws)
    copy_to_device!(s.phase, d["phase"])
    for (i, surf) in enumerate(s.surfaces)
        copy_to_device!(surf.u, d["s_$(i)_u"])
        copy_to_device!(surf.dft, d["s_$(i)_dft"])
    end
    return nothing
end

function checkpoint_state(s::FieldSpectrumState, ws)
    return Dict{String,Any}("phase" => Array(s.spectra.phase), "dft" => Array(s.spectra.dft))
end

function restore_checkpoint_state!(s::FieldSpectrumState, d::AbstractDict{String}, ws)
    copy_to_device!(s.spectra.phase, d["phase"])
    copy_to_device!(s.spectra.dft, d["dft"])
    return nothing
end

checkpoint_state(s::NearToFarState, ws) = checkpoint_state(s.near, ws)
restore_checkpoint_state!(s::NearToFarState, d::AbstractDict{String}, ws) = restore_checkpoint_state!(s.near, d, ws)

function checkpoint_state(s::SParameterYeeState, ws)
    d = Dict{String,Any}()
    for (i, p) in enumerate(values(s.ports))
        d["port_$(i)_E"] = Array(p.E)
        d["port_$(i)_H"] = Array(p.H)
    end
    return d
end

function restore_checkpoint_state!(s::SParameterYeeState, d::AbstractDict{String}, ws)
    for (i, p) in enumerate(values(s.ports))
        copy_to_device!(p.E, d["port_$(i)_E"])
        copy_to_device!(p.H, d["port_$(i)_H"])
    end
    return nothing
end

function checkpoint_state(s::SParameterState, ws)
    d = checkpoint_state(s.fields, ws)
    d["spectrum"] = copy(s.spectrum)
    return d
end

function restore_checkpoint_state!(s::SParameterState, d::AbstractDict{String}, ws)
    restore_checkpoint_state!(s.fields, d, ws)
    copy_to_device!(s.spectrum, d["spectrum"])
    return nothing
end

function pack_ledger_history(s)
    nr = length(s.reporting)
    stored = isempty(s.stored) ? zeros(Float64, nr, 0) : Matrix{Float64}(reduce(hcat, s.stored))
    dissipated = isempty(s.dissipated) ? zeros(Float64, nr, 0) : Matrix{Float64}(reduce(hcat, s.dissipated))
    return Dict{String,Any}("t" => copy(s.t), "outflow" => copy(s.outflow),
                            "stored" => stored, "dissipated" => dissipated)
end

function unpack_ledger_history!(s, d::AbstractDict{String})
    t = Vector{Float64}(d["t"])
    outflow = Vector{Float64}(d["outflow"])
    stored = Matrix{Float64}(d["stored"])
    dissipated = Matrix{Float64}(d["dissipated"])
    length(t) == length(outflow) == size(stored, 2) && size(dissipated) == size(stored) ||
        throw(ArgumentError("inconsistent EnergyLedger history lengths in checkpoint"))
    size(stored, 1) == length(s.reporting) || throw(ArgumentError(
        "EnergyLedger term count mismatch: file has $(size(stored, 1)), target expects $(length(s.reporting))"))
    empty!(s.t); append!(s.t, t)
    empty!(s.outflow); append!(s.outflow, outflow)
    empty!(s.stored)
    empty!(s.dissipated)
    for j in axes(stored, 2)
        push!(s.stored, Vector{Float64}(stored[:, j]))
        push!(s.dissipated, Vector{Float64}(dissipated[:, j]))
    end
    return nothing
end

function checkpoint_state(s::EnergyLedgerState, ws)
    d = pack_ledger_history(s)
    for f in s.faces
        i = f.number
        d["face_$(i)_E_prev"] = Array(f.E_prev)
        d["face_$(i)_flux"] = Array(f.flux)
    end
    return d
end

function restore_checkpoint_state!(s::EnergyLedgerState, d::AbstractDict{String}, ws)
    unpack_ledger_history!(s, d)
    for f in s.faces
        i = f.number
        copy_to_device!(f.E_prev, d["face_$(i)_E_prev"])
        copy_to_device!(f.flux, d["face_$(i)_flux"])
    end
    return nothing
end

pack_meter!(d, i, m::Union{FieldMeter,FilmMeter}) = begin
    d["m_$(i)_loss_samples"] = Array(m.loss.samples)
    d["m_$(i)_loss_work"] = Array(m.loss.work)
    d["m_$(i)_outflow_samples"] = Array(m.outflow.samples)
    d["m_$(i)_outflow_work"] = Array(m.outflow.work)
end
pack_meter!(d, i, m::PoleMeter) = begin
    d["m_$(i)_loss_samples"] = Array(m.loss.samples)
    d["m_$(i)_loss_work"] = Array(m.loss.work)
end
pack_meter!(d, i, m::Union{PulseMeter,DipoleMeter}) = begin
    d["m_$(i)_injected_samples"] = Array(m.injected.samples)
    d["m_$(i)_injected_work"] = Array(m.injected.work)
end
pack_meter!(d, i, m::ModeMeter) = begin
    d["m_$(i)_faces_samples"] = Array(m.faces.injected.samples)
    d["m_$(i)_faces_work"] = Array(m.faces.injected.work)
    if m.edges !== nothing
        d["m_$(i)_edges_samples"] = Array(m.edges.injected.samples)
        d["m_$(i)_edges_work"] = Array(m.edges.injected.work)
    end
end
pack_meter!(d, i, ::TermMeter) = nothing

unpack_meter!(m::Union{FieldMeter,FilmMeter}, i, d) = begin
    copy_to_device!(m.loss.samples, d["m_$(i)_loss_samples"])
    copy_to_device!(m.loss.work, d["m_$(i)_loss_work"])
    copy_to_device!(m.outflow.samples, d["m_$(i)_outflow_samples"])
    copy_to_device!(m.outflow.work, d["m_$(i)_outflow_work"])
end
unpack_meter!(m::PoleMeter, i, d) = begin
    copy_to_device!(m.loss.samples, d["m_$(i)_loss_samples"])
    copy_to_device!(m.loss.work, d["m_$(i)_loss_work"])
end
unpack_meter!(m::Union{PulseMeter,DipoleMeter}, i, d) = begin
    copy_to_device!(m.injected.samples, d["m_$(i)_injected_samples"])
    copy_to_device!(m.injected.work, d["m_$(i)_injected_work"])
end
unpack_meter!(m::ModeMeter, i, d) = begin
    copy_to_device!(m.faces.injected.samples, d["m_$(i)_faces_samples"])
    copy_to_device!(m.faces.injected.work, d["m_$(i)_faces_work"])
    if m.edges !== nothing
        copy_to_device!(m.edges.injected.samples, d["m_$(i)_edges_samples"])
        copy_to_device!(m.edges.injected.work, d["m_$(i)_edges_work"])
    end
end
unpack_meter!(::TermMeter, i, d) = nothing

function checkpoint_state(s::EnergyLedgerDGState, ws)
    d = pack_ledger_history(s)
    for (i, m) in enumerate(s.meters)
        pack_meter!(d, i, m)
    end
    return d
end

function restore_checkpoint_state!(s::EnergyLedgerDGState, d::AbstractDict{String}, ws)
    unpack_ledger_history!(s, d)
    for (i, m) in enumerate(s.meters)
        unpack_meter!(m, i, d)
    end
    return nothing
end

function checkpoint_state(s::MagnetTraceState, ws)
    ncols = length(trace_names(s.magnet))
    rows = Matrix{Float64}(undef, ncols, length(s.rows))
    @inbounds for (j, r) in enumerate(s.rows), i in 1:ncols
        rows[i, j] = r[i]
    end
    return Dict{String,Any}("t" => copy(s.t), "rows" => rows)
end

function restore_checkpoint_state!(s::MagnetTraceState{S,V,R}, d::AbstractDict{String}, ws) where {S,V,R}
    t = Vector{Float64}(d["t"])
    rows = Matrix{Float64}(d["rows"])
    ncols = length(trace_names(s.magnet))
    size(rows, 2) == length(t) || throw(ArgumentError("inconsistent MagnetTrace history lengths in checkpoint"))
    size(rows, 1) == ncols || throw(ArgumentError(
        "MagnetTrace column mismatch: file has $(size(rows, 1)), target expects $ncols"))
    empty!(s.t); append!(s.t, t)
    empty!(s.rows)
    for j in axes(rows, 2)
        push!(s.rows, R(ntuple(i -> rows[i, j], Val(fieldcount(R)))))
    end
    return nothing
end

checkpoint_state(::MagnetSnapshotState, ws) = Dict{String,Any}()
restore_checkpoint_state!(::MagnetSnapshotState, d::AbstractDict{String}, ws) = nothing

# ---------------------------------------------------------------------------------------
# Adaptive ElementTree / RefinementPolicy extraction and exact reconstruction.

function extract_refinement_state(r::Refinement)
    tree = r.tree
    split_order = Int64[tree.nodes[c].parent for c in (tree.roots + 1):2:length(tree.nodes)]
    d = Dict{String,Any}(
        "roots" => Int64(tree.roots),
        "looks" => Int64(r.looks),
        "amplitude" => r.amplitude,
        "slack" => r.slack,
        "window" => Int64(r.window),
        "split_order" => split_order,
        "leaves" => Int64.(r.leaves),
        "own" => copy(r.own),
        "peaks" => copy(r.peaks),
        "rates_faces" => copy(r.rates.faces),
        "rates_layers" => copy(r.rates.layers),
        "history_n" => Int64[h.n for h in r.history],
        "history_t" => Float64[h.t for h in r.history],
        "history_before" => Int64[h.before for h in r.history],
        "history_elements" => Int64[h.elements for h in r.history],
        "has_curved" => !isempty(r.mesh.curved),
    )
    if !isempty(r.mesh.curved)
        m = r.mesh
        D = dimension(m)
        coords = coordinates(m)
        Kc = length(m.curved)
        cc = Array{Float64,3}(undef, nnodes(m), D, Kc)
        for (j, k) in enumerate(m.curved), a in 1:D
            cc[:, a, j] .= view(coords[a], :, k)
        end
        d["curved_coords"] = cc
    end
    return d
end

"Overwrite curved element coordinates and recompute exact curved geometric factors."
function apply_curved_coords(mesh::DGMesh, cc::Array{Float64,3}, tree::ElementTree, leaves::Vector{Int}, units::OpticalUnits)
    curved = mesh.curved
    Kc = length(curved)
    size(cc) == (nnodes(mesh), 2, Kc) || throw(ArgumentError("curved_coords size mismatch in refinement checkpoint"))
    x, y = copy(mesh.x), copy(mesh.y)
    cx, cy = cc[:, 1, :], cc[:, 2, :]
    x[:, curved] .= cx
    y[:, curved] .= cy
    inv_L₀ = 1 / unit_scale(units, Length())
    factors = leaf_factors(mesh.ref, (cx, cy), trues(Kc), [tree.nodes[leaves[k]].places for k in curved], inv_L₀)
    rx, sx, ry, sy, J = copy(mesh.rx), copy(mesh.sx), copy(mesh.ry), copy(mesh.sy), copy(mesh.J)
    nx, ny, fscale, sz = copy(mesh.nx), copy(mesh.ny), copy(mesh.fscale), copy(mesh.size)
    rx[curved] .= factors.rx; sx[curved] .= factors.sx
    ry[curved] .= factors.ry; sy[curved] .= factors.sy
    J[curved] .= factors.J; sz[curved] .= factors.size
    nx[:, curved] .= factors.nx; ny[:, curved] .= factors.ny; fscale[:, curved] .= factors.fscale
    return remade(mesh; x, y, rx, sx, ry, sy, J, nx, ny, fscale, size = sz,
                  Gq = factors.Gq, Wk = factors.Wk, nq = factors.nq, sJq = factors.sJq)
end

function apply_curved_coords(mesh::DGMesh3D, cc::Array{Float64,3}, tree::ElementTree, leaves::Vector{Int}, units::OpticalUnits)
    curved = mesh.curved
    Kc = length(curved)
    size(cc) == (nnodes(mesh), 3, Kc) || throw(ArgumentError("curved_coords size mismatch in refinement checkpoint"))
    x, y, z = copy(mesh.x), copy(mesh.y), copy(mesh.z)
    cx, cy, cz = cc[:, 1, :], cc[:, 2, :], cc[:, 3, :]
    x[:, curved] .= cx
    y[:, curved] .= cy
    z[:, curved] .= cz
    inv_L₀ = 1 / unit_scale(units, Length())
    factors = leaf_factors(mesh.ref, (cx, cy, cz), trues(Kc), [tree.nodes[leaves[k]].places for k in curved], inv_L₀)
    vol, J, face_n, fscale, sz = copy(mesh.vol), copy(mesh.J), copy(mesh.face_n), copy(mesh.fscale), copy(mesh.size)
    vol[:, curved] .= factors.vol; J[curved] .= factors.J; sz[curved] .= factors.size
    face_n[:, :, curved] .= factors.face_n; fscale[:, curved] .= factors.fscale
    return remade(mesh; x, y, z, vol, J, face_n, fscale, size = sz,
                  invJq = factors.invJq, nq = factors.nq, sJq = factors.sJq)
end

function restore_refinement!(restore!, ws::DGWorkspace, d::AbstractDict{String})
    r = ws.refinement
    r isa Refinement || throw(ArgumentError("checkpoint has refinement state but target DGWorkspace has no RefinementPolicy"))
    roots = r.tree.roots
    Int(d["roots"]) == roots || throw(ArgumentError("refinement root element count mismatch"))
    Int(d["window"]) == r.window || throw(ArgumentError("refinement window mismatch"))
    split_order = Vector{Int}(d["split_order"])
    leaves = Vector{Int}(d["leaves"])
    rates = ElementRates(Vector{Float64}(d["rates_faces"]), Vector{Float64}(d["rates_layers"]))
    own, peaks = Matrix{Float64}(d["own"]), Matrix{Float64}(d["peaks"])
    looks, amplitude, slack = Int(d["looks"]), Float64(d["amplitude"]), Float64(d["slack"])
    K = length(leaves)
    length(rates.faces) == length(rates.layers) == K && size(own) == size(peaks) == (2, K) ||
        throw(ArgumentError("inconsistent element counts in refinement checkpoint"))
    hn, ht = Vector{Int}(d["history_n"]), Vector{Float64}(d["history_t"])
    hb, he = Vector{Int}(d["history_before"]), Vector{Int}(d["history_elements"])
    length(hn) == length(ht) == length(hb) == length(he) ||
        throw(ArgumentError("inconsistent refinement history lengths"))
    history = MeshRecord.(hn, ht, hb, he)

    # Never replay into the live tree. Even a late error in a monitor must leave
    # the original leaf numbering and its field arrays in agreement.
    tree = deepcopy(r.tree)
    root_ids = collect(1:roots)
    restore_tree!(tree, root_ids, (roots, length(tree.uses) - length(tree.middle)))
    for p in split_order
        1 ≤ p ≤ length(tree.nodes) && iszero(tree.child[p]) ||
            throw(ArgumentError("invalid refinement split at element $p"))
        halves_of!(tree, p)
    end
    for e in root_ids
        set_leaf!(tree, e, false)
    end
    for e in leaves
        1 ≤ e ≤ length(tree.nodes) && !tree.leaf[e] ||
            throw(ArgumentError("invalid refinement leaf $e"))
        set_leaf!(tree, e, true)
    end
    # Walk only active branches. Inactive children may remain after coarsening.
    stack = reverse(root_ids)
    pos = 1
    while !isempty(stack)
        e = pop!(stack)
        if tree.leaf[e]
            pos ≤ K && leaves[pos] == e || throw(ArgumentError("invalid refinement leaf order"))
            pos += 1
        else
            child = tree.child[e]
            child > 0 || throw(ArgumentError("incomplete refinement partition"))
            push!(stack, child + 1, child)
        end
    end
    pos == K + 1 || throw(ArgumentError("overlapping refinement leaves"))

    mesh = if leaves == root_ids && isempty(split_order)
        r.first_mesh
    else
        rebuilt = leaf_mesh(r.first_mesh, r.first_mesh, tree, root_ids, leaves, r.halving, ws.units).mesh
        isempty(rebuilt.curved) ? rebuilt :
            apply_curved_coords(rebuilt, Array{Float64,3}(d["curved_coords"]), tree, leaves, ws.units)
    end
    all_of_it = bloch_mesh(mesh, ws.model, ws.units)
    levels = plan_steps(r.settings.stepper::ADER_LTS, ws.model, all_of_it, ws.units, r.settings.courant;
                        rates = all_copies(rates, ncopies(all_of_it)), r.dt)
    here = rank_mesh(with_levels(all_of_it, levels), ws.model, ws.units, ranks_of(ws); levels)
    new = Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
        _build_dg_workspace(ws.model, here, r.settings, ws.backend, ws.precision, ws.units,
                            false, nothing; report = false, levels, refinement = r,
                            place = (; tree, r.first_mesh, leaves))
    end
    squares = similar(r.squares, 3, nelements(here))
    restore!(new)
    KernelAbstractions.synchronize(ws.backend)

    old = map(f -> getfield(ws, f), REPLACED)
    for key in (:nodes, :child, :leaf, :middle, :uses, :cut)
        copy!(getfield(r.tree, key), getfield(tree, key))
    end
    copy!(r.history, history)
    r.leaves, r.mesh, r.rates, r.squares = leaves, mesh, rates, squares
    r.looks, r.amplitude, r.slack, r.own, r.peaks = looks, amplitude, slack, own, peaks
    foreach(f -> setfield!(ws, f, getfield(new, f)), REPLACED)
    ws.n, ws.t = new.n, new.t
    free_arrays!(old, new)
    return nothing
end
