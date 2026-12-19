"""
    EnergyLedger(; every = 10)

Every `every` steps, the energy stored and the energy dissipated by each term, and their
sum, which stays constant in a closed domain. In 1D the energies are per unit area, J/m².

For now the domain must be closed: perfectly conducting ends and no sources. Sources and
absorbing boundaries will report their energy from stop 1.1.
"""
struct EnergyLedger <: AbstractMonitor
    every::Int
end
EnergyLedger(; every::Integer = 10) = EnergyLedger(Int(every))

function validate_monitor(::EnergyLedger, model, settings)
    isempty(model.sources) && isempty(model.boundaries) || throw(ArgumentError(
        "EnergyLedger needs a closed domain for now: remove the sources and boundaries, or the ledger"))
    return nothing
end

struct EnergyLedgerState
    every::Int
    t::Vector{Float64}
    stored::Vector{Vector{Float64}}       # per sample, per term
    dissipated::Vector{Vector{Float64}}
end

instantiate_monitor(m::EnergyLedger, grid, ctx) = EnergyLedgerState(m.every, Float64[], Vector{Float64}[], Vector{Float64}[])

function sample!(s::EnergyLedgerState, ws)
    ws.n % s.every == 0 || return nothing
    KernelAbstractions.synchronize(ws.backend)
    energies = map(st -> term_energetics(st, ws), ws.states)
    push!(s.t, ws.t)
    push!(s.stored, [Float64(e.stored) for e in energies])
    push!(s.dissipated, [Float64(e.dissipated) for e in energies])
    return nothing
end

function result(s::EnergyLedgerState, ws)
    u = ws.units
    W = unit_scale(u, EnergyPerArea())
    stored = isempty(s.stored) ? zeros(0, length(ws.states)) : permutedims(reduce(hcat, s.stored)) .* W
    dissipated = isempty(s.dissipated) ? zeros(0, length(ws.states)) : permutedims(reduce(hcat, s.dissipated)) .* W
    total = vec(sum(stored; dims = 2) .+ sum(dissipated; dims = 2))
    return (; t = s.t .* unit_scale(u, Time()), total, terms = copy(ws.term_names), stored, dissipated)
end
