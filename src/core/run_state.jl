# Going back in a run: everything that changes in a workspace, copied to the host and back.

"""
    RunState(ws)

The arrays of a workspace, and the objects in it whose numbers change in a run. The monitors are not among them. [`checkpoint`](@ref) copies them to the host, and
[`restore!`](@ref) puts them back, after which the run goes on as it did, bit for bit.
"""
struct RunState
    arrays::Vector{Any}
    objects::Vector{Any}
end

"An array of an object that takes another one from time to time, as a mesh workspace on a graphics card does with its fields."
struct ArrayField{O}
    object::O
    name::Symbol
end
present(x::AbstractArray) = x
present(x::ArrayField) = getfield(x.object, x.name)

function RunState(ws)
    s = RunState([], Any[ws])
    for name in fieldnames(typeof(ws))
        x = getfield(ws, name)
        x isa AbstractArray && isbitstype(eltype(x)) || continue
        isconst(typeof(ws), name) || !ismutable(ws) ? collect_state!(s, x) : push!(s.arrays, ArrayField(ws, Symbol(name)))
    end
    collect_state!(s, ws.states)
    return s
end

"The bytes of all arrays of a [`RunState`](@ref)."
Base.sizeof(s::RunState) = sum(x -> length(present(x)) * sizeof(eltype(present(x))), s.arrays; init = 0)

"Add what x and its fields hold. Only the states of this package are searched, and none of the builders that they were made from."
function collect_state!(s::RunState, x)
    if x isa AbstractArray
        isbitstype(eltype(x)) && !any(y -> y === x, s.arrays) && push!(s.arrays, x)
    elseif x isa Union{Tuple,NamedTuple}
        foreach(y -> collect_state!(s, y), values(x))
    elseif x isa Base.RefValue
        push!(s.objects, x)
    elseif parentmodule(typeof(x)) === @__MODULE__() && !(x isa Union{AbstractTerm,Medium,Scene,Shape,MaxwellModel,KernelOps})
        any(y -> y === x, s.objects) && return nothing
        isempty(changing_numbers(x)) || push!(s.objects, x)
        foreach(name -> collect_state!(s, getfield(x, name)), fieldnames(typeof(x)))
    end
    return nothing
end

"The fields of an object that hold numbers which can be set."
function changing_numbers(x)
    T = typeof(x)
    ismutabletype(T) || return ()
    return Tuple(name for name in fieldnames(T) if !isconst(T, name) && isbitstype(fieldtype(T, name)))
end

"The values of a [`RunState`](@ref) at one time, on the host."
struct Checkpoint
    arrays::Vector{Any}
    numbers::Vector{Any}
end

"Copy a [`RunState`](@ref) to the host. Arrays that are the same as in the checkpoint `before` are not kept twice."
function checkpoint(s::RunState, before = nothing)
    arrays = Any[]
    for (i, x) in enumerate(s.arrays)
        now = Array(present(x))
        push!(arrays, before !== nothing && isequal(before.arrays[i], now) ? before.arrays[i] : now)
    end
    return Checkpoint(arrays, Any[map(name -> getfield(x, name), changing_numbers(x)) for x in s.objects])
end

"Put the values of a [`checkpoint`](@ref) back."
function restore!(s::RunState, c::Checkpoint)
    foreach((x, y) -> copyto!(present(x), y), s.arrays, c.arrays)
    for (x, numbers) in zip(s.objects, c.numbers)
        foreach((name, v) -> setfield!(x, name, v), changing_numbers(x), numbers)
    end
    return nothing
end
