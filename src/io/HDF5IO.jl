using Serialization

"""
    save_state(filename, state)

Persist `state` with Julia's native `Serialization` format. This format is
Julia-version- and type-definition-sensitive; prefer HDF5 for durable or
interoperable research artifacts.
"""
function save_state(filename::AbstractString, state)
    open(filename, "w") do io
        serialize(io, state)
    end
    return filename
end

"""
    load_state(filename)

Load a state written by [`save_state`](@ref).

!!! warning
    Load only files you trust. Julia's native deserializer is not a safe input
    boundary for files obtained from untrusted or unverified sources.
"""
function load_state(filename::AbstractString)
    open(filename, "r") do io
        return deserialize(io)
    end
end

save_hdf5_state(args...; kwargs...) = error("HDF5 support requires the optional HDF5 extension.")
load_hdf5_state(args...; kwargs...) = error("HDF5 support requires the optional HDF5 extension.")
save_magnetization(args...; kwargs...) = error("HDF5 support requires the optional HDF5 extension.")
load_magnetization(args...; kwargs...) = error("HDF5 support requires the optional HDF5 extension.")
load_production_magnetization(args...; kwargs...) = error("HDF5 support requires the optional HDF5 extension.")
write_production_h5(args...; kwargs...) = error("HDF5 support requires the optional HDF5 extension.")
write_goldstd_h5(args...; kwargs...) = error("HDF5 support requires the optional HDF5 extension.")
append_probe_shot_h5!(args...; kwargs...) = error("HDF5 support requires the optional HDF5 extension.")
production_frame_writer(args...; kwargs...) = error("HDF5 support requires the optional HDF5 extension.")
record_production_frame!(args...; kwargs...) = error("HDF5 support requires the optional HDF5 extension.")
probe_frame_writer(args...; kwargs...) = error("HDF5 support requires the optional HDF5 extension.")
record_probe_frame!(args...; kwargs...) = error("HDF5 support requires the optional HDF5 extension.")
close_frame_writer!(args...; kwargs...) = error("HDF5 support requires the optional HDF5 extension.")
h5_schema_signature(args...; kwargs...) = error("HDF5 support requires the optional HDF5 extension.")
assert_h5_schema_compatible(args...; kwargs...) = error("HDF5 support requires the optional HDF5 extension.")

# Public, namespaced run-IO entry points (avoid clobbering Base/FileIO `save`/`load`).
save_run(filename::AbstractString, result; kwargs...) = save_hdf5_state(filename, result; kwargs...)
load_run(filename::AbstractString; kwargs...) = load_hdf5_state(filename; kwargs...)

function load_magnetization!(state, filename::AbstractString; kwargs...)
    data = load_magnetization(filename; kwargs...)
    apply_magnetization!(state, data)
    return state
end
