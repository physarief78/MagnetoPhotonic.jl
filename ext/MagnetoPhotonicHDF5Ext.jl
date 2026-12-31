"""
HDF5 weak extension for persistent, atomic, schema-versioned MagnetoPhotonic checkpoints.
Activated automatically when the user runs `using HDF5`.
"""
module MagnetoPhotonicHDF5Ext

using HDF5
using MagnetoPhotonic
using MagnetoPhotonic.KernelAbstractions: synchronize

const MP = MagnetoPhotonic

# ---------------------------------------------------------------------------------------
# Atomic file write and portable HDF5 value encoding.

function write_atomic_hdf5(f::Function, path::AbstractString)
    dest = abspath(path)
    isdir(dest) && throw(ArgumentError("checkpoint destination is a directory: $dest"))
    dir = dirname(dest)
    mkpath(dir)
    tmp, handle = mktemp(dir; cleanup = false)
    try
        close(handle)
        HDF5.h5open(f, tmp, "w")
        # Both paths are on the same filesystem. mv(force=true) can delete the
        # destination or fall back to a copy after a failed rename.
        Base.Filesystem.rename(tmp, dest)
    catch
        rm(tmp; force = true)
        rethrow()
    end
    return dest
end

function eltype_tag(::Type{T}) where {T}
    T === Float64 && return "Float64"
    T === Float32 && return "Float32"
    T === ComplexF64 && return "ComplexF64"
    T === ComplexF32 && return "ComplexF32"
    T === Int64 && return "Int64"
    T === Int32 && return "Int32"
    T === UInt64 && return "UInt64"
    T === UInt32 && return "UInt32"
    T === UInt8 && return "UInt8"
    T === Bool && return "Bool"
    return string(T)
end

function parse_eltype_tag(tag::AbstractString)
    tag == "Float64" && return Float64
    tag == "Float32" && return Float32
    tag == "ComplexF64" && return ComplexF64
    tag == "ComplexF32" && return ComplexF32
    tag == "Int64" && return Int64
    tag == "Int32" && return Int32
    tag == "UInt16" && return UInt16
    tag == "Int8" && return Int8
    tag == "Int16" && return Int16
    tag == "UInt64" && return UInt64
    tag == "UInt32" && return UInt32
    tag == "UInt8" && return UInt8
    tag == "Bool" && return Bool
    throw(ArgumentError("unsupported empty array eltype tag in checkpoint: $(repr(tag))"))
end

function set_dataset_kind!(parent, name::AbstractString, kind::String)
    ds = parent[name]
    try
        HDF5.attrs(ds)["mp_kind"] = kind
    finally
        close(ds)
    end
    return nothing
end

function write_value!(parent, name::AbstractString, val)
    (isempty(name) || name in (".", "..") || occursin('/', name) || occursin('\0', name)) &&
        throw(ArgumentError("checkpoint key must be one nonempty HDF5 name, got $(repr(name))"))
    if val isa AbstractArray
        arr = val isa Array ? val : Array(val)
        if isempty(arr)
            g = HDF5.create_group(parent, name)
            try
                HDF5.attrs(g)["mp_kind"] = "EmptyArray"
                tag = eltype_tag(eltype(arr))
                parse_eltype_tag(tag)  # Never emit an empty array that cannot be restored.
                HDF5.attrs(g)["eltype"] = tag
                HDF5.attrs(g)["dims"] = Int64[size(arr)...]
            finally
                close(g)
            end
        elseif eltype(arr) <: Complex
            g = HDF5.create_group(parent, name)
            try
                HDF5.attrs(g)["mp_kind"] = "ComplexArray"
                g["re"] = real(arr)
                g["im"] = imag(arr)
            finally
                close(g)
            end
        elseif eltype(arr) === Bool
            parent[name] = UInt8.(arr)
            set_dataset_kind!(parent, name, "BoolArray")
        elseif isbitstype(eltype(arr))
            parent[name] = arr
            set_dataset_kind!(parent, name, "Array")
        else
            throw(ArgumentError("unsupported array element type $(eltype(arr)) for checkpoint key $(repr(name))"))
        end
    elseif val isa Bool
        parent[name] = UInt8(val)
        set_dataset_kind!(parent, name, "Bool")
    elseif val isa Complex
        g = HDF5.create_group(parent, name)
        try
            HDF5.attrs(g)["mp_kind"] = "ComplexScalar"
            g["re"] = real(val)
            g["im"] = imag(val)
        finally
            close(g)
        end
    elseif val isa Real && isbitstype(typeof(val))
        parent[name] = val
        set_dataset_kind!(parent, name, "Scalar")
    elseif val isa AbstractString
        parent[name] = String(val)
        set_dataset_kind!(parent, name, "String")
    elseif val isa Tuple && all(x -> x isa Real && isbitstype(typeof(x)), val)
        write_value!(parent, name, collect(val))
    else
        throw(ArgumentError("unsupported value type $(typeof(val)) for checkpoint key $(repr(name))"))
    end
    return nothing
end

function read_value(parent, name::AbstractString)
    obj = parent[name]
    try
        kind = haskey(HDF5.attrs(obj), "mp_kind") ? String(HDF5.read_attribute(obj, "mp_kind")) : "Array"
        if kind == "EmptyArray"
            T = parse_eltype_tag(String(HDF5.read_attribute(obj, "eltype")))
            dims = Tuple(Int.(HDF5.read_attribute(obj, "dims")))
            all(≥(0), dims) && any(iszero, dims) ||
                throw(ArgumentError("invalid empty array dimensions for checkpoint key $name"))
            return Array{T}(undef, dims...)
        elseif kind == "ComplexArray"
            re = read(obj["re"])
            im_ = read(obj["im"])
            size(re) == size(im_) || throw(ArgumentError("complex array shape mismatch for checkpoint key $name"))
            return complex.(re, im_)
        elseif kind == "BoolArray"
            return Bool.(read(obj))
        elseif kind == "Bool"
            return read(obj) != 0
        elseif kind == "ComplexScalar"
            return complex(read(obj["re"]), read(obj["im"]))
        else
            return read(obj)
        end
    finally
        close(obj)
    end
end

# Keep a compact description of each payload so a missing key or truncated array
# can be rejected before applying any component, including a user-defined one.
function payload_layout(d)
    io = IOBuffer()
    for k in sort!(collect(keys(d)))
        v = d[k]
        shape = v isa AbstractArray ? size(v) : v isa Tuple ? (length(v),) : ()
        println(io, repr(k), " ", shape)
    end
    return String(take!(io))
end

function write_dict!(group, d::AbstractDict{String})
    isempty(d) || (HDF5.attrs(group)["payload_layout"] = payload_layout(d))
    for k in sort!(collect(keys(d)))
        write_value!(group, k, d[k])
    end
    return nothing
end

function read_dict(group)
    d = Dict{String,Any}()
    for k in keys(group)
        d[k] = read_value(group, k)
    end
    if haskey(HDF5.attrs(group), "payload_layout")
        String(HDF5.read_attribute(group, "payload_layout")) == payload_layout(d) ||
            throw(ArgumentError("missing or misshapen checkpoint data in $(HDF5.name(group))"))
    end
    return d
end

function write_metadata!(file, metadata)
    metadata === nothing && return nothing
    mg = HDF5.create_group(file, "metadata")
    if metadata isa NamedTuple
        for (k, v) in pairs(metadata)
            write_value!(mg, string(k), v)
        end
    elseif metadata isa AbstractDict
        for (k, v) in pairs(metadata)
            write_value!(mg, string(k), v)
        end
    else
        throw(ArgumentError("checkpoint metadata must be nothing, a NamedTuple, or an AbstractDict; got $(typeof(metadata))"))
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# Provenance, clock, geometry, terms, monitors and refinement writers.

function write_root_header!(file, kind::String)
    HDF5.attrs(file)["format"] = MP.CHECKPOINT_FORMAT
    HDF5.attrs(file)["schema_version"] = MP.CHECKPOINT_SCHEMA_VERSION
    HDF5.attrs(file)["kind"] = kind
    return nothing
end

# The active environment may be a workspace or use a version-specific manifest.
# Record only its digest. Different CPU/GPU environments can share a checkpoint.
function manifest_hash()
    project = Base.active_project()
    project === nothing && return "unknown"
    manifest = Base.project_file_manifest_path(project)
    return manifest === nothing ? "unknown" : MP.sha256_hex(read(manifest))
end

function write_provenance!(file, obj; backend_name::String, precision_str::String,
                           field_type_str::String, accum_type_str::String,
                           complex_flag::Bool, units_L0::Float64, units_E0::Float64, dim::Int)
    pg = HDF5.create_group(file, "provenance")
    a = HDF5.attrs(pg)
    a["package_version"] = MP.package_version_string()
    a["git_sha"] = MP.package_git_sha()
    a["julia_version"] = string(VERSION)
    a["timestamp_utc"] = MP.utc_timestamp_iso8601()
    a["backend"] = backend_name
    a["precision"] = precision_str
    a["field_type"] = field_type_str
    a["accum_type"] = accum_type_str
    a["complex_fields"] = UInt8(complex_flag)
    a["units_L0"] = units_L0
    a["units_E0"] = units_E0
    a["dimension"] = Int64(dim)
    hashes = MP.checkpoint_fingerprints(obj)
    a["manifest_hash"] = manifest_hash()
    a["mesh_hash"] = hashes.mesh_hash
    a["solver_fingerprint"] = hashes.solver_fingerprint
    a["mpi_ranks"] = Int64(1)
    return nothing
end

function write_clock!(file; step::Int, t_internal::Float64, t_si::Float64,
                      dt_internal::Float64, dt_si::Float64,
                      dg_step::Union{Nothing,Int} = nothing,
                      dg_t_internal::Union{Nothing,Float64} = nothing,
                      dg_dt_internal::Union{Nothing,Float64} = nothing)
    cg = HDF5.create_group(file, "clock")
    a = HDF5.attrs(cg)
    a["step"] = Int64(step)
    a["t_internal"] = t_internal
    a["t_si"] = t_si
    a["dt_internal"] = dt_internal
    a["dt_si"] = dt_si
    if dg_step !== nothing
        a["dg_step"] = Int64(dg_step)
        a["dg_t_internal"] = Float64(dg_t_internal)
        a["dg_dt_internal"] = Float64(dg_dt_internal)
    end
    return nothing
end

function write_yee_geometry!(gg, ws::MP.YeeWorkspace{N}) where {N}
    g = ws.grid
    a = HDF5.attrs(gg)
    a["dimension"] = Int64(N)
    a["ncells"] = Int64[MP.ncells(g)...]
    a["nsites"] = Int64[map(MP.nsites, g.axes)...]
    a["periodic"] = UInt8[MP.periodic_axes(g)...]
    a["dt_internal"] = g.dt
    a["has_tensor"] = UInt8(ws.material.tensor !== nothing)
    gg["nodes_x"] = copy(g.axes[1].nodes)
    gg["nodes_y"] = copy(g.axes[2].nodes)
    gg["nodes_z"] = copy(g.axes[3].nodes)
    return nothing
end

function write_dg_geometry!(gg, ws::MP.DGWorkspace)
    m = ws.mesh
    a = HDF5.attrs(gg)
    a["dimension"] = Int64(MP.dimension(m))
    a["degree"] = Int64(m.ref.N)
    a["nnodes"] = Int64(MP.nnodes(m))
    a["nelements"] = Int64(MP.nelements(m))
    a["ncopies"] = Int64(MP.ncopies(m))
    a["nghosts"] = Int64(MP.nghosts(m))
    a["has_film"] = UInt8(m.film !== nothing)
    a["has_local_steps"] = UInt8(ws.steps !== nothing)
    a["has_refinement"] = UInt8(ws.refinement !== nothing)
    a["dt_internal"] = m.dt
    return nothing
end

# Periodic saves may fall between the solver's scheduled stability checks.
# Check the canonical host data here to avoid another device transfer or kernel.
function checked_field(key, a)
    eltype(a) <: Union{Float32,Float64,ComplexF32,ComplexF64} && all(isfinite, a) ||
        throw(ArgumentError("checkpoint field $key has nonfinite values or an invalid element type"))
    return a
end

function write_yee_fields!(fg, ws::MP.YeeWorkspace)
    write_value!(fg, "E", checked_field("E", MP.host_array(ws.E)))
    write_value!(fg, "H", checked_field("H", MP.host_array(ws.H)))
    return nothing
end

function write_dg_fields!(fg, ws::MP.DGWorkspace)
    write_value!(fg, "q", checked_field("q", MP.extract_dg_fields(ws.q, ws.mesh; alias = true)))
    if ws.steps !== nothing
        s = ws.steps
        has_sample = !isempty(s.sample)
        if has_sample && !s.fresh[] && !isnan(s.reached[])
            MP.sampled_fields(ws)
            synchronize(ws.backend)
        end
        fresh = has_sample && s.fresh[]
        HDF5.attrs(fg)["local_steps_fresh"] = UInt8(fresh)
        HDF5.attrs(fg)["local_steps_reached"] = s.reached[]
        if fresh
            sample = MP.extract_dg_fields(s.sample, ws.mesh; alias = true)
            write_value!(fg, "local_steps_sample", checked_field("local_steps_sample", sample))
        end
    end
    return nothing
end

function write_terms!(tg, ws)
    HDF5.attrs(tg)["count"] = Int64(length(ws.states))
    for (i, s) in enumerate(ws.states)
        sub = HDF5.create_group(tg, lpad(i, 3, '0'))
        HDF5.attrs(sub)["index"] = Int64(i)
        HDF5.attrs(sub)["name"] = ws.term_names[i]
        HDF5.attrs(sub)["state_type"] = string(nameof(typeof(s)))
        write_dict!(sub, MP.checkpoint_state_io(s, ws))
    end
    return nothing
end

function write_monitors!(mg, ws)
    mnames = MP.monitor_keys(ws.monitors)
    mons = Tuple(ws.monitors)
    HDF5.attrs(mg)["count"] = Int64(length(mons))
    for (i, m) in enumerate(mons)
        sub = HDF5.create_group(mg, lpad(i, 3, '0'))
        HDF5.attrs(sub)["index"] = Int64(i)
        HDF5.attrs(sub)["name"] = mnames[i]
        HDF5.attrs(sub)["state_type"] = string(nameof(typeof(m)))
        write_dict!(sub, MP.checkpoint_state(m, ws))
    end
    return nothing
end

function write_medium_group!(parent, name::AbstractString, m::MP.Medium)
    g = HDF5.create_group(parent, name)
    d = MP.pack_medium(m)
    HDF5.attrs(g)["name"] = d["name"]
    HDF5.attrs(g)["eps_inf"] = d["eps_inf"]
    pg = HDF5.create_group(g, "poles")
    poles = d["poles"]
    HDF5.attrs(pg)["count"] = Int64(length(poles))
    for (i, p) in enumerate(poles)
        write_dict!(HDF5.create_group(pg, lpad(i, 3, '0')), p)
    end
    return nothing
end

function read_medium_group(g)
    name = String(HDF5.read_attribute(g, "name"))
    eps_inf = Float64(HDF5.read_attribute(g, "eps_inf"))
    pg = g["poles"]
    n = Int(HDF5.read_attribute(pg, "count"))
    poles = [read_dict(pg[lpad(i, 3, '0')]) for i in 1:n]
    return MP.unpack_medium(Dict{String,Any}("name" => name, "eps_inf" => eps_inf, "poles" => poles))
end

# ---------------------------------------------------------------------------------------
# Top-level checkpoint writers for all 5 checkpointable types.

function write_checkpoint(path::String, ws::MP.YeeWorkspace{N}, metadata) where {N}
    synchronize(ws.backend)
    return write_atomic_hdf5(path) do file
        write_root_header!(file, "yee")
        write_provenance!(file, ws;
            backend_name = string(nameof(typeof(ws.backend))),
            precision_str = MP.precision_name(ws.precision),
            field_type_str = string(MP.field_type(ws.precision)),
            accum_type_str = string(MP.accum_type(ws.precision)),
            complex_flag = MP.workspace_complex_fields(ws),
            units_L0 = ws.units.L₀,
            units_E0 = ws.units.E₀,
            dim = N)
        write_clock!(file;
            step = ws.n,
            t_internal = ws.t,
            t_si = MP.si(ws.units, ws.t, MP.Time()),
            dt_internal = ws.grid.dt,
            dt_si = MP.si(ws.units, ws.grid.dt, MP.Time()))
        write_yee_geometry!(HDF5.create_group(file, "geometry"), ws)
        write_yee_fields!(HDF5.create_group(file, "fields"), ws)
        write_terms!(HDF5.create_group(file, "terms"), ws)
        write_monitors!(HDF5.create_group(file, "monitors"), ws)
        write_metadata!(file, metadata)
    end
end

function write_checkpoint(path::String, ws::MP.DGWorkspace, metadata)
    synchronize(ws.backend)
    return write_atomic_hdf5(path) do file
        write_root_header!(file, "dg")
        write_provenance!(file, ws;
            backend_name = string(nameof(typeof(ws.backend))),
            precision_str = MP.precision_name(ws.precision),
            field_type_str = string(MP.field_type(ws.precision)),
            accum_type_str = string(MP.accum_type(ws.precision)),
            complex_flag = MP.workspace_complex_fields(ws),
            units_L0 = ws.units.L₀,
            units_E0 = ws.units.E₀,
            dim = MP.dimension(ws))
        write_clock!(file;
            step = ws.n,
            t_internal = ws.t,
            t_si = MP.si(ws.units, ws.t, MP.Time()),
            dt_internal = ws.mesh.dt,
            dt_si = MP.si(ws.units, ws.mesh.dt, MP.Time()))
        write_dg_geometry!(HDF5.create_group(file, "geometry"), ws)
        if ws.refinement !== nothing
            write_dict!(HDF5.create_group(file, "refinement"), MP.extract_refinement_state(ws.refinement))
        end
        write_dg_fields!(HDF5.create_group(file, "fields"), ws)
        write_terms!(HDF5.create_group(file, "terms"), ws)
        write_monitors!(HDF5.create_group(file, "monitors"), ws)
        write_metadata!(file, metadata)
    end
end

function write_checkpoint(path::String, ws::MP.HybridWorkspace{N}, metadata) where {N}
    synchronize(ws.yee.backend)
    return write_atomic_hdf5(path) do file
        write_root_header!(file, "hybrid")
        write_provenance!(file, ws;
            backend_name = string(nameof(typeof(ws.yee.backend))),
            precision_str = MP.precision_name(ws.yee.precision),
            field_type_str = string(MP.field_type(ws.yee.precision)),
            accum_type_str = string(MP.accum_type(ws.yee.precision)),
            complex_flag = MP.workspace_complex_fields(ws),
            units_L0 = ws.yee.units.L₀,
            units_E0 = ws.yee.units.E₀,
            dim = N)
        write_clock!(file;
            step = ws.n,
            t_internal = ws.t,
            t_si = MP.si(ws.yee.units, ws.t, MP.Time()),
            dt_internal = ws.yee.grid.dt,
            dt_si = MP.si(ws.yee.units, ws.yee.grid.dt, MP.Time()),
            dg_step = ws.dg.n,
            dg_t_internal = ws.dg.t,
            dg_dt_internal = ws.dg.mesh.dt)
        gg = HDF5.create_group(file, "geometry")
        ga = HDF5.attrs(gg)
        ga["dimension"] = Int64(N)
        ga["m_half"] = Int64(ws.m_half)
        ga["m_sub"] = Int64(ws.m_sub)
        ga["box_lo_si"] = Float64[ws.box[1]...]
        ga["box_hi_si"] = Float64[ws.box[2]...]
        write_yee_geometry!(HDF5.create_group(gg, "yee"), ws.yee)
        write_dg_geometry!(HDF5.create_group(gg, "dg"), ws.dg)
        fg = HDF5.create_group(file, "fields")
        write_yee_fields!(HDF5.create_group(fg, "yee"), ws.yee)
        write_dg_fields!(HDF5.create_group(fg, "dg"), ws.dg)
        tg = HDF5.create_group(file, "terms")
        write_terms!(HDF5.create_group(tg, "yee"), ws.yee)
        write_terms!(HDF5.create_group(tg, "dg"), ws.dg)
        mg = HDF5.create_group(file, "monitors")
        write_monitors!(HDF5.create_group(mg, "yee"), ws.yee)
        write_monitors!(HDF5.create_group(mg, "dg"), ws.dg)
        write_metadata!(file, metadata)
    end
end

function write_magnetic_grid!(gg, grid::MP.MagneticCells, number::Vector{Int}, volume::Vector{Float64})
    a = HDF5.attrs(gg)
    a["grid_lo"] = Float64[grid.lo...]
    a["grid_width"] = Float64[grid.width...]
    a["grid_count"] = Int64[grid.count...]
    a["grid_period"] = Float64[grid.period...]
    a["ncells"] = Int64(length(number))
    gg["number"] = Int64.(number)
    gg["volume"] = copy(volume)
    return nothing
end

function read_magnetic_grid(gg)
    lo = Tuple(Float64.(HDF5.read_attribute(gg, "grid_lo")))
    width = Tuple(Float64.(HDF5.read_attribute(gg, "grid_width")))
    count = Tuple(Int.(HDF5.read_attribute(gg, "grid_count")))
    period = Tuple(Float64.(HDF5.read_attribute(gg, "grid_period")))
    number = Int.(read(gg["number"]))
    volume = Float64.(read(gg["volume"]))
    grid = MP.MagneticCells(lo, width, count, period)
    all(>(0), count) && all(w -> isfinite(w) && w > 0, width) && !isempty(number) &&
        length(number) == length(volume) == Int(HDF5.read_attribute(gg, "ncells")) &&
        all(n -> 1 ≤ n ≤ length(grid), number) && all(v -> isfinite(v) && v > 0, volume) ||
        throw(ArgumentError("invalid magnetic cell counts, indices or volumes in checkpoint"))
    return grid, number, volume
end

function write_checkpoint(path::String, s::MP.MagneticState, metadata)
    return write_atomic_hdf5(path) do file
        write_root_header!(file, "magnetic_state")
        write_provenance!(file, s;
            backend_name = "Host",
            precision_str = "Float64Precision",
            field_type_str = "Float64",
            accum_type_str = "Float64",
            complex_flag = false,
            units_L0 = 1.0,
            units_E0 = 1.0,
            dim = 3)
        write_clock!(file; step = s.substeps, t_internal = s.t, t_si = s.t, dt_internal = 0.0, dt_si = 0.0)
        write_magnetic_grid!(HDF5.create_group(file, "geometry"), s.grid, s.number, s.volume)
        mg = HDF5.create_group(file, "magnet")
        HDF5.attrs(mg)["easy_axis"] = Int64(s.easy_axis)
        HDF5.attrs(mg)["seed"] = UInt64(s.seed)
        HDF5.attrs(mg)["has_medium"] = UInt8(s.medium !== nothing)
        write_dict!(HDF5.create_group(mg, "ferrimagnet"), MP.pack_ferrimagnet(s.magnet))
        s.medium === nothing || write_medium_group!(mg, "medium", s.medium)
        write_dict!(HDF5.create_group(file, "fields"), MP.pack_magnet_cells(s.cells))
        write_metadata!(file, metadata)
    end
end

function write_checkpoint(path::String, s::MP.SpinState, metadata)
    return write_atomic_hdf5(path) do file
        write_root_header!(file, "spin_state")
        write_provenance!(file, s;
            backend_name = "Host",
            precision_str = "Float64Precision",
            field_type_str = "Float64",
            accum_type_str = "Float64",
            complex_flag = false,
            units_L0 = 1.0,
            units_E0 = 1.0,
            dim = 3)
        write_clock!(file; step = s.steps, t_internal = s.t, t_si = s.t, dt_internal = 0.0, dt_si = 0.0)
        write_magnetic_grid!(HDF5.create_group(file, "geometry"), s.grid, s.number, s.volume)
        mg = HDF5.create_group(file, "magnet")
        HDF5.attrs(mg)["seed"] = UInt64(s.seed)
        HDF5.attrs(mg)["has_medium"] = UInt8(s.medium !== nothing)
        lg = HDF5.create_group(mg, "law")
        la = HDF5.attrs(lg)
        la["saturation"] = s.law.saturation
        la["damping"] = s.law.damping
        la["gyromagnetic_ratio"] = s.law.gyromagnetic_ratio
        la["demagnetization"] = Float64[s.law.demagnetization...]
        la["temperature"] = s.law.temperature
        eg = HDF5.create_group(lg, "energies")
        HDF5.attrs(eg)["count"] = Int64(length(s.law.energies))
        for (i, e) in enumerate(s.law.energies)
            write_dict!(HDF5.create_group(eg, lpad(i, 3, '0')), MP.pack_magnetic_energy(e))
        end
        s.medium === nothing || write_medium_group!(mg, "medium", s.medium)
        fg = HDF5.create_group(file, "fields")
        write_value!(fg, "m", MP.pack_vec3(s.m))
        write_metadata!(file, metadata)
    end
end

# ---------------------------------------------------------------------------------------
# Validation and lightweight inspection (`checkpoint_info`).

function open_checked_hdf5(f::Function, path::String)
    isfile(path) || throw(ArgumentError("checkpoint file does not exist: $(path)"))
    return HDF5.h5open(path, "r") do file
        haskey(HDF5.attrs(file), "format") || throw(ArgumentError("not a MagnetoPhotonic checkpoint file (missing format attribute): $(path)"))
        fmt = String(HDF5.read_attribute(file, "format"))
        fmt == MP.CHECKPOINT_FORMAT || throw(ArgumentError(
            "unexpected checkpoint format $(repr(fmt)) in $(path); expected $(repr(MP.CHECKPOINT_FORMAT))"))
        haskey(HDF5.attrs(file), "schema_version") || throw(ArgumentError("checkpoint file missing schema_version: $(path)"))
        ver = Int(HDF5.read_attribute(file, "schema_version"))
        ver == Int(MP.CHECKPOINT_SCHEMA_VERSION) || throw(ArgumentError(
            "unsupported checkpoint schema_version = $ver in $(path) (supported version is $(MP.CHECKPOINT_SCHEMA_VERSION))"))
        ranks = Int(HDF5.read_attribute(file["provenance"], "mpi_ranks"))
        ranks == 1 || throw(ArgumentError("only single-rank checkpoints are supported, got mpi_ranks = $ranks"))
        clock = HDF5.attrs(file["clock"])
        step = Int(clock["step"])
        t, dt = Float64(clock["t_internal"]), Float64(clock["dt_internal"])
        step ≥ 0 && isfinite(t) && t ≥ 0 && isfinite(dt) && dt ≥ 0 &&
            isfinite(clock["t_si"]) && clock["t_si"] ≥ 0 ||
            throw(ArgumentError("invalid checkpoint clock"))
        kind = String(HDF5.read_attribute(file, "kind"))
        if kind in ("yee", "dg", "hybrid")
            dt > 0 && t == step * dt && isfinite(clock["dt_si"]) && clock["dt_si"] > 0 &&
                isapprox(clock["t_si"], step * clock["dt_si"]; rtol = 1e-12) ||
                throw(ArgumentError("inconsistent checkpoint step, time or time step"))
        elseif kind in ("magnetic_state", "spin_state")
            dt == clock["dt_si"] == 0 && t == clock["t_si"] ||
                throw(ArgumentError("inconsistent standalone checkpoint clock"))
        else
            throw(ArgumentError("unknown checkpoint kind $(repr(kind))"))
        end
        f(file)
    end
end

function inspect_group_entries(g)
    n = Int(HDF5.read_attribute(g, "count"))
    return [string(HDF5.read_attribute(g[lpad(i, 3, '0')], "name"), ":",
                   HDF5.read_attribute(g[lpad(i, 3, '0')], "state_type")) for i in 1:n]
end

function inspect_checkpoint(path::String)
    return open_checked_hdf5(path) do file
        kind = String(HDF5.read_attribute(file, "kind"))
        ver = Int(HDF5.read_attribute(file, "schema_version"))
        pg = file["provenance"]
        cg = file["clock"]
        pa, ca = HDF5.attrs(pg), HDF5.attrs(cg)
        terms = if kind == "hybrid"
            vcat(["yee/" * s for s in inspect_group_entries(file["terms"]["yee"])],
                 ["dg/" * s for s in inspect_group_entries(file["terms"]["dg"])])
        elseif haskey(file, "terms")
            inspect_group_entries(file["terms"])
        else
            String[]
        end
        monitors = if kind == "hybrid"
            vcat(["yee/" * s for s in inspect_group_entries(file["monitors"]["yee"])],
                 ["dg/" * s for s in inspect_group_entries(file["monitors"]["dg"])])
        elseif haskey(file, "monitors")
            inspect_group_entries(file["monitors"])
        else
            String[]
        end
        metadata = haskey(file, "metadata") ? read_dict(file["metadata"]) : Dict{String,Any}()
        return (;
            format = MP.CHECKPOINT_FORMAT,
            schema_version = ver,
            kind,
            dimension = Int(pa["dimension"]),
            package_version = String(pa["package_version"]),
            git_sha = String(pa["git_sha"]),
            julia_version = String(pa["julia_version"]),
            timestamp_utc = String(pa["timestamp_utc"]),
            backend = String(pa["backend"]),
            precision = String(pa["precision"]),
            field_type = String(pa["field_type"]),
            accum_type = String(pa["accum_type"]),
            complex_fields = pa["complex_fields"] != 0,
            units_L0 = Float64(pa["units_L0"]),
            units_E0 = Float64(pa["units_E0"]),
            manifest_hash = haskey(pa, "manifest_hash") ? String(pa["manifest_hash"]) : "unknown",
            mesh_hash = haskey(pa, "mesh_hash") ? String(pa["mesh_hash"]) : "unknown",
            solver_fingerprint = String(pa["solver_fingerprint"]),
            mpi_ranks = Int(pa["mpi_ranks"]),
            step = Int(ca["step"]),
            t = Float64(ca["t_si"]),
            t_internal = Float64(ca["t_internal"]),
            dt = Float64(ca["dt_si"]),
            dt_internal = Float64(ca["dt_internal"]),
            terms,
            monitors,
            refined = haskey(file, "refinement"),
            metadata,
        )
    end
end

function check_workspace_compatibility(file, ws, expected_kind::String, dt_ws::Float64, check_model::Bool)
    kind = String(HDF5.read_attribute(file, "kind"))
    kind == expected_kind || throw(ArgumentError(
        "checkpoint kind mismatch: file holds $(repr(kind)), target workspace is $(repr(expected_kind))"))
    pg = file["provenance"]
    cg = file["clock"]
    saved_dim = Int(HDF5.read_attribute(pg, "dimension"))
    ws_dim = MP.dimension(ws)
    saved_dim == ws_dim || throw(ArgumentError(
        "checkpoint dimension mismatch: file is $(saved_dim)D, target workspace is $(ws_dim)D"))
    saved_cplx = HDF5.read_attribute(pg, "complex_fields") != 0
    ws_cplx = MP.workspace_complex_fields(ws)
    saved_cplx == ws_cplx || throw(ArgumentError(
        "checkpoint field-type mismatch: file has $(saved_cplx ? "complex (Bloch)" : "real") fields, " *
        "target workspace has $(ws_cplx ? "complex (Bloch)" : "real") fields"))
    saved_L0 = Float64(HDF5.read_attribute(pg, "units_L0"))
    saved_E0 = Float64(HDF5.read_attribute(pg, "units_E0"))
    u = ws isa MP.HybridWorkspace ? ws.yee.units : ws.units
    (isapprox(saved_L0, u.L₀; rtol = 1e-12) && isapprox(saved_E0, u.E₀; rtol = 1e-12)) || throw(ArgumentError(
        "checkpoint OpticalUnits mismatch: file has (L₀ = $saved_L0, E₀ = $saved_E0), target has (L₀ = $(u.L₀), E₀ = $(u.E₀))"))

    saved_dt = Float64(HDF5.read_attribute(cg, "dt_internal"))
    isapprox(saved_dt, dt_ws; rtol = 1e-12, atol = 0.0) || throw(ArgumentError(
        "checkpoint time-step mismatch: file has Δt = $saved_dt (internal), target has $dt_ws; " *
        "ensure the model, discretization settings and Courant factor match"))
    check_model || return nothing

    haskey(HDF5.attrs(pg), "mesh_hash") || throw(ArgumentError(
        "this early schema-v1 checkpoint lacks a mesh hash. Verify its original inputs before using check_model = false"))
    hashes = MP.checkpoint_fingerprints(ws)
    String(HDF5.read_attribute(pg, "mesh_hash")) == hashes.mesh_hash ||
        throw(ArgumentError("checkpoint grid or root mesh mismatch"))
    saved_fp = String(HDF5.read_attribute(pg, "solver_fingerprint"))
    ws_fp = hashes.solver_fingerprint
    saved_fp == ws_fp || throw(ArgumentError(
        "checkpoint model/discretization mismatch (solver_fingerprint differs: file $(first(saved_fp, 12))… vs target $(ws_fp[1:12])…); " *
        "ensure precision, materials, sources, terms, boundaries and monitors match the checkpointed run"))
    return nothing
end

# ---------------------------------------------------------------------------------------
# Term, monitor, and sub-workspace restoration.

function read_components(group, states, names, kind, check_model)
    n = Int(HDF5.read_attribute(group, "count"))
    n == length(states) == length(group) || throw(ArgumentError(
        "checkpoint $kind count mismatch: file declares $n, target expects $(length(states))"))
    data = Dict{String,Any}[]
    for (i, state) in enumerate(states)
        key = lpad(i, 3, '0')
        haskey(group, key) || throw(ArgumentError("missing checkpoint $kind $i"))
        sub = group[key]
        st = String(HDF5.read_attribute(sub, "state_type"))
        expected = string(nameof(typeof(state)))
        st == expected || throw(ArgumentError(
            "checkpoint $kind $i type mismatch: file has $st, target expects $expected"))
        if check_model
            nm = String(HDF5.read_attribute(sub, "name"))
            nm == names[i] || throw(ArgumentError(
                "checkpoint $kind $i name mismatch: file has $(repr(nm)), target expects $(repr(names[i]))"))
        end
        push!(data, read_dict(sub))
    end
    return data
end

function read_field(fg, key, dims)
    haskey(fg, key) || throw(ArgumentError("missing checkpoint field $key"))
    a = read_value(fg, key)
    a isa AbstractArray && size(a) == dims ||
        throw(ArgumentError("checkpoint field $key must have size $dims"))
    return checked_field(key, a)
end

function read_fields(fg, ws::MP.YeeWorkspace)
    E = read_field(fg, "E", size(ws.E))
    H = read_field(fg, "H", size(ws.H))
    return (; E, H)
end

function read_fields(fg, ws::MP.DGWorkspace)
    dims = (MP.nnodes(ws.mesh), MP.ncomponents(ws.mesh), MP.nelements(ws.mesh))
    q = read_field(fg, "q", dims)
    fresh, reached, sample = false, NaN, nothing
    if ws.steps !== nothing
        fresh = Bool(HDF5.read_attribute(fg, "local_steps_fresh"))
        reached = Float64(HDF5.read_attribute(fg, "local_steps_reached"))
        fresh && (sample = read_field(fg, "local_steps_sample", dims))
    end
    return (; q, fresh, reached, sample)
end

function read_sub(ws, fg, tg, mg, check_model)
    terms = read_components(tg, ws.states, ws.term_names, "term", check_model)
    monitors = read_components(mg, Tuple(ws.monitors), MP.monitor_keys(ws.monitors), "monitor", check_model)
    fields = read_fields(fg, ws)
    return (; fields, terms, monitors)
end

function restore_fields!(ws::MP.YeeWorkspace, data)
    MP.copy_to_device!(ws.E, data.E)
    MP.copy_to_device!(ws.H, data.H)
    return nothing
end

function restore_fields!(ws::MP.DGWorkspace, data)
    MP.restore_dg_fields!(ws.q, data.q, ws.mesh)
    MP.zero_array!(ws.res)
    ws.q_next === nothing || MP.zero_array!(ws.q_next)
    MP.fill_halo!(ws)
    if ws.steps !== nothing
        s = ws.steps
        if data.fresh && !isempty(s.sample)
            MP.restore_dg_fields!(s.sample, data.sample, ws.mesh)
            MP.fill_halo!(ws, s.sample)
        else
            MP.zero_array!(s.sample)
        end
        s.fresh[] = data.fresh && !isempty(s.sample)
        s.reached[] = data.reached
    end
    return nothing
end

function restore_sub!(ws, data, step, t_internal)
    restore_fields!(ws, data.fields)
    for (s, d) in zip(ws.states, data.terms)
        MP.restore_checkpoint_state!(s, d, ws)
    end
    for s in ws.states
        MP.post_restore_term!(s, ws)
    end
    ws.n = step
    ws.t = t_internal
    for (m, d) in zip(Tuple(ws.monitors), data.monitors)
        MP.restore_checkpoint_state!(m, d, ws)
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# Top-level readers (`read_checkpoint!` and `read_standalone_checkpoint`).

function read_checkpoint!(ws::MP.YeeWorkspace, path::String; check_model::Bool = true)
    open_checked_hdf5(path) do file
        check_workspace_compatibility(file, ws, "yee", ws.grid.dt, check_model)
        cg = file["clock"]
        step = Int(HDF5.read_attribute(cg, "step"))
        t_internal = Float64(HDF5.read_attribute(cg, "t_internal"))
        data = read_sub(ws, file["fields"], file["terms"], file["monitors"], check_model)
        restore_sub!(ws, data, step, t_internal)
    end
    synchronize(ws.backend)
    return ws
end

function read_checkpoint!(ws::MP.DGWorkspace, path::String; check_model::Bool = true)
    open_checked_hdf5(path) do file
        check_workspace_compatibility(file, ws, "dg", ws.mesh.dt, check_model)
        has_ref = haskey(file, "refinement")
        if has_ref && ws.refinement === nothing
            throw(ArgumentError("checkpoint contains adaptive refinement state, but target DGWorkspace has no RefinementPolicy"))
        elseif !has_ref && ws.refinement !== nothing
            throw(ArgumentError("target DGWorkspace has a RefinementPolicy, but checkpoint was saved without one"))
        end
        cg = file["clock"]
        step = Int(HDF5.read_attribute(cg, "step"))
        t_internal = Float64(HDF5.read_attribute(cg, "t_internal"))
        function restore!(target)
            data = read_sub(target, file["fields"], file["terms"], file["monitors"], check_model)
            restore_sub!(target, data, step, t_internal)
        end
        if has_ref
            MP.restore_refinement!(restore!, ws, read_dict(file["refinement"]))
        else
            restore!(ws)
        end
    end
    synchronize(ws.backend)
    return ws
end

function read_checkpoint!(ws::MP.HybridWorkspace, path::String; check_model::Bool = true)
    open_checked_hdf5(path) do file
        check_workspace_compatibility(file, ws, "hybrid", ws.yee.grid.dt, check_model)
        cg = file["clock"]
        step = Int(HDF5.read_attribute(cg, "step"))
        t_internal = Float64(HDF5.read_attribute(cg, "t_internal"))
        dg_step = Int(HDF5.read_attribute(cg, "dg_step"))
        dg_t_internal = Float64(HDF5.read_attribute(cg, "dg_t_internal"))
        fg, tg, mg = file["fields"], file["terms"], file["monitors"]
        dg_dt = Float64(HDF5.read_attribute(cg, "dg_dt_internal"))
        dg_step == step * ws.m_sub && dg_t_internal == dg_step * dg_dt &&
            isapprox(dg_t_internal, t_internal; rtol = 1e-12) &&
            isapprox(dg_dt, ws.dg.mesh.dt; rtol = 1e-12) ||
            throw(ArgumentError("inconsistent hybrid Yee and DG checkpoint clocks"))
        yee = read_sub(ws.yee, fg["yee"], tg["yee"], mg["yee"], check_model)
        dg = read_sub(ws.dg, fg["dg"], tg["dg"], mg["dg"], check_model)
        restore_sub!(ws.yee, yee, step, t_internal)
        restore_sub!(ws.dg, dg, dg_step, dg_t_internal)
        MP.zero_array!(ws.coupler.e_col)
        MP.zero_array!(ws.coupler.h_col)
        ws.n = step
        ws.t = t_internal
    end
    synchronize(ws.yee.backend)
    return ws
end

function read_checkpoint!(s::MP.MagneticState, path::String; check_model::Bool = true)
    open_checked_hdf5(path) do file
        kind = String(HDF5.read_attribute(file, "kind"))
        kind == "magnetic_state" || throw(ArgumentError(
            "checkpoint kind mismatch: file holds $(repr(kind)), target is MagneticState"))
        grid, number, volume = read_magnetic_grid(file["geometry"])
        length(number) == length(s.cells) || throw(ArgumentError(
            "MagneticState cell count mismatch: file has $(length(number)), target has $(length(s.cells))"))
        if check_model
            mg = file["magnet"]
            magnet = MP.unpack_ferrimagnet(read_dict(mg["ferrimagnet"]))
            easy_axis = Int(HDF5.read_attribute(mg, "easy_axis"))
            seed = UInt64(HDF5.read_attribute(mg, "seed"))
            has_med = HDF5.read_attribute(mg, "has_medium") != 0
            med = has_med ? read_medium_group(mg["medium"]) : nothing
            (grid == s.grid && number == s.number && volume == s.volume &&
             magnet == s.magnet && easy_axis == s.easy_axis && seed == s.seed && med == s.medium) ||
                throw(ArgumentError("MagneticState metadata mismatch between checkpoint and target (pass check_model = false to override)"))
        end
        cells = MP.unpack_magnet_cells(read_dict(file["fields"]))
        length(cells) == length(number) || throw(ArgumentError("checkpoint field count differs from magnetic grid"))
        copyto!(s.cells, cells)
        cg = file["clock"]
        s.t = Float64(HDF5.read_attribute(cg, "t_si"))
        s.substeps = Int(HDF5.read_attribute(cg, "step"))
    end
    return s
end

function read_checkpoint!(s::MP.SpinState, path::String; check_model::Bool = true)
    open_checked_hdf5(path) do file
        kind = String(HDF5.read_attribute(file, "kind"))
        kind == "spin_state" || throw(ArgumentError(
            "checkpoint kind mismatch: file holds $(repr(kind)), target is SpinState"))
        grid, number, volume = read_magnetic_grid(file["geometry"])
        length(number) == length(s.m) || throw(ArgumentError(
            "SpinState cell count mismatch: file has $(length(number)), target has $(length(s.m))"))
        if check_model
            mg = file["magnet"]
            seed = UInt64(HDF5.read_attribute(mg, "seed"))
            has_med = HDF5.read_attribute(mg, "has_medium") != 0
            med = has_med ? read_medium_group(mg["medium"]) : nothing
            la = HDF5.attrs(mg["law"])
            same_law = (Float64(la["saturation"]) == s.law.saturation &&
                        Float64(la["damping"]) == s.law.damping &&
                        Float64(la["gyromagnetic_ratio"]) == s.law.gyromagnetic_ratio &&
                        Tuple(Float64.(la["demagnetization"])) == s.law.demagnetization &&
                        Float64(la["temperature"]) == s.law.temperature)
            eg = mg["law/energies"]
            energies = s.law.energies
            same_energies = length(eg) == Int(HDF5.read_attribute(eg, "count")) == length(energies) &&
                all(i -> read_dict(eg[lpad(i, 3, '0')]) == MP.pack_magnetic_energy(energies[i]), eachindex(energies))
            (grid == s.grid && number == s.number && volume == s.volume &&
             same_law && same_energies && seed == s.seed && med == s.medium &&
             String(HDF5.read_attribute(file["provenance"], "solver_fingerprint")) == MP.solver_fingerprint(s)) ||
                throw(ArgumentError("SpinState metadata mismatch between checkpoint and target (pass check_model = false to override)"))
        end
        m = MP.unpack_vec3(read_value(file["fields"], "m"))
        length(m) == length(number) || throw(ArgumentError("checkpoint field count differs from magnetic grid"))
        copyto!(s.m, m)
        cg = file["clock"]
        s.t = Float64(HDF5.read_attribute(cg, "t_si"))
        s.steps = Int(HDF5.read_attribute(cg, "step"))
    end
    return s
end

function read_standalone_checkpoint(path::String)
    return open_checked_hdf5(path) do file
        kind = String(HDF5.read_attribute(file, "kind"))
        if kind == "magnetic_state"
            grid, number, volume = read_magnetic_grid(file["geometry"])
            mg = file["magnet"]
            magnet = MP.unpack_ferrimagnet(read_dict(mg["ferrimagnet"]))
            easy_axis = Int(HDF5.read_attribute(mg, "easy_axis"))
            seed = UInt64(HDF5.read_attribute(mg, "seed"))
            has_med = HDF5.read_attribute(mg, "has_medium") != 0
            med = has_med ? read_medium_group(mg["medium"]) : nothing
            cells = MP.unpack_magnet_cells(read_dict(file["fields"]))
            cg = file["clock"]
            t = Float64(HDF5.read_attribute(cg, "t_si"))
            substeps = Int(HDF5.read_attribute(cg, "step"))
            length(cells) == length(number) || throw(ArgumentError("checkpoint field count differs from magnetic grid"))
            return MP.MagneticState(med, magnet, easy_axis, grid, number, volume, cells, seed, t, substeps)
        elseif kind == "spin_state"
            grid, number, volume = read_magnetic_grid(file["geometry"])
            mg = file["magnet"]
            seed = UInt64(HDF5.read_attribute(mg, "seed"))
            has_med = HDF5.read_attribute(mg, "has_medium") != 0
            med = has_med ? read_medium_group(mg["medium"]) : nothing
            lg = mg["law"]
            la = HDF5.attrs(lg)
            eg = lg["energies"]
            ne = Int(HDF5.read_attribute(eg, "count"))
            ne == length(eg) || throw(ArgumentError("inconsistent number of magnetic energies"))
            energies = Tuple(MP.unpack_magnetic_energy(read_dict(eg[lpad(i, 3, '0')])) for i in 1:ne)
            law = MP.SpinLaw(
                Float64(la["saturation"]),
                Float64(la["damping"]),
                Float64(la["gyromagnetic_ratio"]),
                Tuple(Float64.(la["demagnetization"])),
                Float64(la["temperature"]),
                energies,
            )
            m = MP.unpack_vec3(read_value(file["fields"], "m"))
            cg = file["clock"]
            t = Float64(HDF5.read_attribute(cg, "t_si"))
            steps = Int(HDF5.read_attribute(cg, "step"))
            length(m) == length(number) || throw(ArgumentError("checkpoint field count differs from magnetic grid"))
            return MP.SpinState(med, law, grid, number, volume, m, seed, t, steps)
        else
            throw(ArgumentError(
                "$(path) holds a $(repr(kind)) workspace checkpoint; pass `model` and `settings` via " *
                "`resume_from(path, model, settings)` or load into an existing workspace with `load_checkpoint!(ws, path)`"))
        end
    end
end

end
