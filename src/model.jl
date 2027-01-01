"""
    MaxwellModel(scene; terms, sources = (), boundaries = (), monitors = (;))

The physics of a simulation, in SI units and independent of the grid. `terms` has to contain
one [`LinearMaxwell`](@ref)`()`. The monitors are named through a NamedTuple, for example
`monitors = (reflected = FluxSpectrum(...), ledger = EnergyLedger())`, and `solve!` returns
their results under the same names.

Sources and boundaries are also terms. They are listed separately because they modify the
curl update itself: in each half step they run immediately after `LinearMaxwell` and before
the other terms, which solve local laws (such as pole currents) with the complete curl.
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

"All terms of a model: the terms, then the sources, then the boundaries."
all_terms(model::MaxwellModel) = (model.terms..., model.sources..., model.boundaries...)

"Which of `all_terms(model)` change the curl update (sources and boundaries)."
curl_terms(model::MaxwellModel) =
    [fill(false, length(model.terms)); fill(true, length(model.sources) + length(model.boundaries))]

execution_order(model::MaxwellModel) = execution_order(all_terms(model), curl_terms(model))

"""
    execution_order(terms, changes_curl = falses) -> Vector{Int}

The order in which the terms run within each phase: `LinearMaxwell` first, then the terms
that change the curl update, then the others. Within each group, every term that
provides a quantity runs before the terms that need it in the same step, and otherwise
the given order is kept. `Lagged` needs do not constrain the order. Throws an
`ArgumentError` for a quantity with no provider or with two, for a cycle without a
`Lagged` link, and for a curl term that needs a quantity from a later group in the same step.
"""
function execution_order(terms, changes_curl = fill(false, length(terms)))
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
    for (i, t) in enumerate(terms), q in uses(t)
        haskey(provider, q) && push!(before[i], provider[q])
    end
    group(i) = terms[i] isa LinearMaxwell ? 0 : changes_curl[i] ? 1 : 2
    for i in eachindex(terms), j in before[i]
        group(j) ≤ group(i) || throw(ArgumentError(
            "$(term_name(terms[i])) changes the curl update but needs :$(first(q for q in provides(terms[j]))) " *
            "from $(term_name(terms[j])), which runs later; make the need Lagged(...)"))
    end
    order = Int[]
    for g in 0:2
        members = [i for i in eachindex(terms) if group(i) == g]
        while any(i -> i ∉ order, members)
            ready = findfirst(i -> i ∉ order && all(j -> j ∈ order, before[i]), members)
            if ready === nothing
                stuck = join((term_name(terms[i]) for i in members if i ∉ order), ", ")
                throw(ArgumentError("the couplings of $stuck form a cycle; make one of its needs Lagged(...)"))
            end
            push!(order, members[ready])
        end
    end
    return order
end
