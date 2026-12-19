"""
    MaxwellModel(scene; terms, sources = (), boundaries = (), monitors = (;))

The physics of a simulation, in SI units and without a grid. `terms` must contain one
[`LinearMaxwell`](@ref)`()`. Sources and boundaries are terms too; they are listed apart
only for reading. Name the monitors with a NamedTuple, for example
`monitors = (reflected = FluxSpectrum(...), ledger = EnergyLedger())`; `solve!` returns
their results under the same names.
"""
struct MaxwellModel{S,T<:Tuple,So<:Tuple,B<:Tuple,M}
    scene::S
    terms::T
    sources::So
    boundaries::B
    monitors::M
end

function MaxwellModel(scene; terms, sources = (), boundaries = (), monitors = (;))
    terms, sources, boundaries = Tuple(terms), Tuple(sources), Tuple(boundaries)
    count(t -> t isa LinearMaxwell, terms) == 1 ||
        throw(ArgumentError("terms must contain exactly one LinearMaxwell()"))
    for t in (terms..., sources..., boundaries...)
        t isa AbstractTerm || throw(ArgumentError("$t is not a term"))
    end
    monitors isa Union{Tuple,NamedTuple} ||
        throw(ArgumentError("monitors must be a NamedTuple, for example (ledger = EnergyLedger(),)"))
    for m in monitors
        m isa AbstractMonitor || throw(ArgumentError("$m is not a monitor"))
    end
    return MaxwellModel(scene, terms, sources, boundaries, monitors)
end

"All terms of a model, sources and boundaries included, in the user's order."
all_terms(model::MaxwellModel) = (model.terms..., model.sources..., model.boundaries...)

"""
    execution_order(terms) -> Vector{Int}

The order in which the terms run within each phase. `LinearMaxwell` runs first, and every
term that provides a quantity runs before the terms that need it in the same step; among
terms that are free to go, the user's order is kept. `Lagged` needs do not constrain the
order. Throws an `ArgumentError` for a quantity with no provider or with two, and for a
cycle without a `Lagged` link.
"""
function execution_order(terms)
    provider = Dict{Symbol,Int}()
    for (i, t) in enumerate(terms), q in provides(t)
        haskey(provider, q) && throw(ArgumentError(
            "$(term_name(t)) and $(term_name(terms[provider[q]])) both provide :$q"))
        provider[q] = i
    end
    before = [Int[] for _ in terms]          # before[i]: terms that must run before term i
    for (i, t) in enumerate(terms), need in needs(t)
        q = need_name(need)
        haskey(provider, q) || throw(ArgumentError("$(term_name(t)) needs :$q, but no term provides it"))
        is_lagged(need) || push!(before[i], provider[q])
    end
    order = Int[]
    first_term = findfirst(t -> t isa LinearMaxwell, terms)
    first_term === nothing || push!(order, first_term)
    while length(order) < length(terms)
        ready = findfirst(i -> i ∉ order && all(j -> j ∈ order, before[i]), eachindex(terms))
        if ready === nothing
            stuck = join((term_name(terms[i]) for i in eachindex(terms) if i ∉ order), ", ")
            throw(ArgumentError("the couplings of $stuck form a cycle; make one of its needs Lagged(...)"))
        end
        push!(order, ready)
    end
    return order
end
