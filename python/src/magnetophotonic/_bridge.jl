# The Julia side of the Python package: it turns plain Python values into Julia ones, calls MagnetoPhotonic, and turns results into NumPy arrays.
# `_julia.py` includes this file once per session and is its only user.
module MagnetoPhotonicBridge

using MagnetoPhotonic, PythonCall
import Logging
const MP = MagnetoPhotonic

# ---------------------------------------------------------------------------------------
# From Python to Julia. `_julia.encode` has reduced every value to one of the types below.

"The Julia value of an encoded Python value: str → Symbol, tuple → Tuple, list → Vector, dict → NamedTuple, array → Array."
function from_python(x)
    x isa Py || return x
    kind = pyconvert(String, pytype(x).__name__)
    kind == "NoneType" && return nothing
    kind == "str" && return Symbol(pyconvert(String, x))
    kind == "tuple" && return Tuple(from_python(v) for v in x)
    kind == "list" && return [from_python(v) for v in x]
    kind == "dict" && return NamedTuple(Symbol(pyconvert(String, k)) => from_python(x[k]) for k in x)
    kind == "ndarray" && return pyconvert(Array, x)
    kind == "Text" && return pyconvert(String, x.value)
    kind == "Rows" && return rows(pyconvert(Array, x.array))
    kind == "Table" && return Dict(from_python(k) => from_python(v) for (k, v) in x.items)
    kind == "Function" && return PythonFunction{Symbol(pyconvert(String, x.returns))}(x.call, pyconvert(String, x.name))
    return pyconvert(Any, x)                     # numbers, and Julia values that Python holds
end

"The rows of a matrix as a vector of tuples, for points and for the vertices of elements."
rows(a::AbstractMatrix) = rows(a, Val(size(a, 2)))
rows(a, ::Val{N}) where {N} = [ntuple(j -> a[i, j], Val(N)) for i in axes(a, 1)]

# ---------------------------------------------------------------------------------------
# Python functions that Julia calls.

"""
    PythonFunction{returns}(call, name)

A Python function of numbers or parameters. It returns a `:vector` of three numbers, one `:number`, the `:name` of a choice, or `:models`;
`_objective.jl` calls an `:objective`. Errors of the function return to Python with their own type and traceback.
"""
struct PythonFunction{returns} <: Function
    call::Py
    name::String
end

function (f::PythonFunction{R})(x...) where {R}
    PythonCall.C.PyGILState_Check() == 1 || error("Julia called the Python function $(f.name) from a thread of its own")
    return returned(Val(R), f, f.call(map(plain, x)...))
end

"Numbers and parameters as plain Python values."
plain(x::Real) = x
plain(x::AbstractArray) = to_python(x)
plain(x::Tuple) = pytuple(map(plain, x))
plain(x::NamedTuple) = pydict(String(k) => plain(v) for (k, v) in pairs(x))

function returned(::Val{:vector}, f, y)
    try
        pylen(y) == 3 && return (number(y[0]), number(y[1]), number(y[2]))
    catch e
        e isa PyException || rethrow()
    end
    wrong_value(f, "three numbers", y)
end
function returned(::Val{:number}, f, y)
    x = try
        number(y)
    catch e
        e isa PyException || rethrow()
        nothing
    end
    return x isa Real ? x : wrong_value(f, "a real number", y)
end
returned(::Val{:name}, f, y) = pyisinstance(y, pybuiltins.str) ? Symbol(pyconvert(String, y)) : wrong_value(f, "a string", y)
returned(::Val{:models}, f, y) = from_python(y)

wrong_value(f, expected, y) = throw(ArgumentError("the function $(f.name) has to return $expected, but returned $(pyconvert(String, pyrepr(y)))"))

"A Python or NumPy number."
function number(x::Py)
    pyisinstance(x, pybuiltins.float) && return pyconvert(Float64, x)
    pyisinstance(x, pybuiltins.int) && return pyconvert(Float64, pybuiltins.float(x))
    is_complex = pyisinstance(x, pybuiltins.complex) || pyconvert(Bool, pyimport("numpy").iscomplexobj(x))
    return is_complex ? pyconvert(ComplexF64, pybuiltins.complex(x)) : pyconvert(Float64, pybuiltins.float(x))
end

Base.show(io::IO, f::PythonFunction) = print(io, "the Python function ", f.name)

# A restart file compares models. Of a function it knows the name, since addresses differ between two sessions.
MP.write_config!(io::IO, f::PythonFunction, depth) = println(io, "Python function ", f.name)

# ---------------------------------------------------------------------------------------
# From Julia to Python.

const RECORD = Ref{Py}()          # the Python function that builds a `Record` from names and values
const UNAVAILABLE = Ref{Py}()     # the class of an object whose use raises an error with the given text

function use_classes(record, unavailable)
    RECORD[], UNAVAILABLE[] = record, unavailable
    return nothing
end

to_python(x) = Py(x)
to_python(x::Type{<:Number}) = Py(lowercase(string(x)))
to_python(x::Symbol) = Py(String(x))
to_python(x::Tuple) = pytuple(map(to_python, x))
to_python(x::AbstractDict) = pydict(String(k) => to_python(v) for (k, v) in x)
to_python(x::NamedTuple) = RECORD[](pylist([String(k) for k in keys(x)]), pylist([to_python(v) for v in values(x)]))

"An array of numbers becomes a NumPy array, points become its rows, and everything else a list."
function to_python(x::AbstractArray)
    T = eltype(x)
    T <: Number && return Py(Array(x)).to_numpy()
    T <: Tuple{Real,Vararg{Real}} && ndims(x) == 1 && !isempty(x) && return to_python(permutedims(stack(x)))
    return pylist([to_python(v) for v in x])
end

# ---------------------------------------------------------------------------------------
# Calls. Warnings of the package are collected, and Python issues them as its own.

struct WarningCollector{L<:Logging.AbstractLogger} <: Logging.AbstractLogger
    found::Vector{String}
    others::L
end
Logging.min_enabled_level(l::WarningCollector) = min(Logging.Warn, Logging.min_enabled_level(l.others))
Logging.shouldlog(l::WarningCollector, level, source, group, id) =
    is_ours(source) && level >= Logging.Warn || Logging.shouldlog(l.others, level, source, group, id)
Logging.catch_exceptions(l::WarningCollector) = Logging.catch_exceptions(l.others)
function Logging.handle_message(l::WarningCollector, level, message, source, group, id, file, line; kwargs...)
    is_ours(source) && level >= Logging.Warn && return (push!(l.found, string(message)); nothing)
    Logging.shouldlog(l.others, level, source, group, id) &&
        Logging.handle_message(l.others, level, message, source, group, id, file, line; kwargs...)
    return nothing
end
is_ours(source) = source isa Module && (Base.moduleroot(source) === MP || source === @__MODULE__)

"Run `f`. Return its value and the warnings of the package."
function collecting(f)
    found = String[]
    value = Logging.with_logger(f, WarningCollector(found, Logging.current_logger()))
    return value, found
end

"The value and the warnings of the function or constructor `request.name`, called with the arguments that Python prepared."
function invoke(request; more...)
    f = getproperty(MP, Symbol(pyconvert(String, request.name)))
    args, kwargs = from_python(request.args), from_python(request.kwargs)
    return collecting(() -> f(args...; kwargs..., more...))
end

"A result that stays in Julia, and the warnings."
function hold(request)
    value, found = invoke(request)
    return pytuple((pyjl(value), pylist(found)))
end

"A result as numbers, arrays and records, and the warnings."
function evaluate(request)
    value, found = invoke(request)
    return pytuple((to_python(value), pylist(found)))
end

"Like `evaluate`, for a function with the keyword `backend`."
function compute(request, name::String)
    value, found = invoke(request; backend = backend(name))
    return pytuple((to_python(value), pylist(found)))
end

"A workspace, the printed summary and the warnings. The summary is returned as text, so that it appears wherever Python prints."
function workspace(request, verbose::Bool, name::String)
    text, (ws, found) = with_printed_text(() -> invoke(request; verbose, backend = backend(name)), verbose)
    return pytuple((pyjl(ws), text, pylist(found)))
end

"What `f` prints if it is `verbose`, and its value."
function with_printed_text(f, verbose)
    verbose || return "", f()
    path, io = mktemp()
    try
        value = redirect_stdout(f, io)
        close(io)
        return read(path, String), value
    finally
        isopen(io) && close(io)
        rm(path; force = true)
    end
end

# ---------------------------------------------------------------------------------------
# Optional packages, which activate extensions of MagnetoPhotonic.

const LOADED = Dict{String,Module}()

is_loaded(name::String) = haskey(LOADED, name)

"The identity of a package in the active environment, or nothing. Other environments could hold versions that do not fit."
function identity_of(name::String)
    uuid = get(get(Base.parsed_toml(Base.active_project()), "deps", Dict()), name, nothing)
    return uuid === nothing ? nothing : Base.PkgId(Base.UUID(uuid), name)
end
is_available(name::String) = identity_of(name) !== nothing

"Load a package of the active environment, and return whether this was possible."
function load(name::String)
    is_loaded(name) && return true
    is_available(name) || return false
    LOADED[name] = Base.require(identity_of(name))
    return true
end

function backend(name::String)
    name == "cpu" && return MP.KernelAbstractions.CPU()
    CUDA = LOADED["CUDA"]
    CUDA.functional() || throw(ArgumentError("CUDA finds no NVIDIA card that it can use. In Julia, `using CUDA; CUDA.functional(true)` gives the reason."))
    return CUDA.CUDABackend()
end

# ---------------------------------------------------------------------------------------
# Objects that stay in Julia.

"The name of the type of an object, without parameters."
kind(x) = String(nameof(typeof(x)))
describe(x) = string(x)

"A stored array of an object, such as the fraction of a `DesignRegion` or the points of a mesh."
field(x, name) = to_python(getproperty(x, Symbol(name)))

"The name of the medium of each element of a mesh, where it is known."
element_media(mesh) = mesh.tags === nothing ? to_python(nothing) : pylist([mesh.tags.names[r] for r in mesh.tags.regions])

# ---------------------------------------------------------------------------------------
# Running a workspace.

units(ws) = ws.units
units(ws::MP.HybridWorkspace) = ws.yee.units

seconds(ws, t) = MP.si(units(ws), t, MP.Time())

"Steps taken, time and time step (s)."
clock(ws) = (ws.n, seconds(ws, ws.t), seconds(ws, MP.time_step(ws)))

"The number of steps that `solve!` takes to reach `tstop` (s)."
steps_until(ws, tstop) = max(0, ceil(Int, (MP.internal(units(ws), tstop, MP.Time()) - ws.t) / MP.time_step(ws) - 1e-9))

"""
Take up to `count` steps, of which the last one ends the run. Stop early once `limit` seconds have passed: Python then handles Ctrl-C and calls
again. `done` steps of the run are behind it, which determines when the fields are checked, as in `solve!`. Returns the number of steps taken.
"""
function advance!(ws, count, done, limit)
    stop = time_ns() + round(UInt64, 1e9 * limit)
    for s in 1:count
        MP.step!(ws)
        ((done + s) % 1024 == 0 || s == count) && MP.check_finite(ws)
        time_ns() > stop && return s
    end
    return count
end

function advance(ws, count::Int, done::Int, limit::Float64)
    taken, found = collecting(() -> advance!(ws, count, done, limit))
    return pytuple((taken, pylist(found)))
end

results(ws) = to_python(map(from_zero, MP.results(ws)))
fields(ws) = to_python(MP.fields(ws))
guided_modes(ws, port, wavelength, direction) =
    to_python(MP.guided_modes(ws, port; wavelength, direction = something(direction, port.direction)))

"The result of a `FieldTrace` with the index of its element counted from zero, as in Python."
from_zero(r::NamedTuple) = haskey(r, :element) ? merge(r, (; element = r.element - 1)) : r

"The changes of an adaptive mesh: step, time (s) and the numbers of elements before and after."
function refinement_history(ws)
    hasproperty(ws, :refinement) && ws.refinement !== nothing || throw(ArgumentError("the mesh of this workspace does not change"))
    h = ws.refinement.history
    names = fieldnames(eltype(h))
    return to_python(NamedTuple{names}(map(f -> [getfield(r, f) for r in h], names)))
end

"The values of a `RooflineReport` and its text."
function roofline_report(request)
    r, found = invoke(request)
    values = map(n -> (v = getfield(r, n); v isa Union{Number,String,Symbol,Nothing} ? v : string(v)), fieldnames(typeof(r)))
    return pytuple((to_python(NamedTuple{fieldnames(typeof(r))}(values)), string(r), pylist(found)))
end

stream_bandwidth(request, name::String) =
    to_python(MP.stream_bandwidth(backend(name), request_type(request); from_python(request.kwargs)...))
request_type(request) = pyconvert(String, request.args[0]) == "float32" ? Float32 : Float64

"The versions of Julia and of the package, and the number of threads."
versions() = (string(VERSION), string(pkgversion(MP)), Threads.nthreads())

# ---------------------------------------------------------------------------------------
# Errors.

"The kind of an error and its message without the Julia stack trace."
function explain(e)
    e isa Union{CapturedException,LoadError} && return explain(e isa LoadError ? e.error : e.ex)
    e isa TaskFailedException && return explain(e.task.exception)
    e isa CompositeException && return explain(first(e.exceptions))
    e isa InterruptException && return ("interrupt", "")
    e isa Union{ArgumentError,DimensionMismatch} && return ("value", e.msg)
    e isa OutOfMemoryError && return ("memory", "not enough memory")
    text = sprint(showerror, e)
    e isa Union{InexactError,Meta.ParseError} && return ("value", text)
    e isa Union{MethodError,TypeError} && return ("type", replace(first(split(text, '\n')), r"^(Method|Type)Error: " => ""))
    e isa ErrorException && return ("run", e.msg)
    return ("run", text)
end

include("_objective.jl")

end
