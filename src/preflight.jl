# The summary that `discretize` prints before anything runs.

function format_length(x)
    ax = abs(x)
    ax ≥ 1e-3 ? @sprintf("%.4g mm", x * 1e3) :
    ax ≥ 1e-6 ? @sprintf("%.4g µm", x * 1e6) : @sprintf("%.4g nm", x * 1e9)
end

function format_time(t)
    at = abs(t)
    at ≥ 1e-12 ? @sprintf("%.4g ps", t * 1e12) :
    at ≥ 1e-15 ? @sprintf("%.4g fs", t * 1e15) : @sprintf("%.4g as", t * 1e18)
end

function format_bytes(b)
    b ≥ 2^30 ? @sprintf("%.2f GiB", b / 2^30) :
    b ≥ 2^20 ? @sprintf("%.2f MiB", b / 2^20) :
    b ≥ 2^10 ? @sprintf("%.1f KiB", b / 2^10) : "$b B"
end

"Bytes in the arrays held directly by a state."
array_bytes(state) = sum((sizeof(getfield(state, f)) for f in fieldnames(typeof(state))
                          if getfield(state, f) isa AbstractArray); init = 0)

describe(s) = ""
describe(s::DispersivePolesState) = " ($(length(s.site_node)) sites, $(length(s.entry_medium)) entries)"

function describe_monitor(name, m::FluxSpectrum)
    return "$name: FluxSpectrum of the $(m.field_domain) field at x = $(format_length(m.position)), " *
           "$(length(m.wavelengths)) wavelengths"
end
describe_monitor(name, m::EnergyLedger) = "$name: EnergyLedger every $(m.every) steps"
describe_monitor(name, m) = "$name: $(nameof(typeof(m)))"

function preflight(io::IO, ws::YeeWorkspace1D, settings::YeeFDTD)
    u, g, r = ws.units, ws.grid, ws.raster
    backend = nameof(typeof(ws.backend))
    println(io, "MagnetoPhotonic ", pkgversion(@__MODULE__), " · YeeFDTD 1D · ", backend, " · ", ws.precision)
    println(io, "  grid      ", g.nx + 1, " E nodes, Δx = ", format_length(si(u, g.dx, Length())),
            ", 0 ≤ x ≤ ", format_length(si(u, g.nx * g.dx, Length())))
    ε_min = minimum(r.eps_inf)
    println(io, "  time step Δt = ", format_time(si(u, g.dt, Time())), " (courant ", settings.courant,
            "); stable while courant ≤ √(min ε∞) = ", @sprintf("%.4f", sqrt(ε_min)))
    media = join(("$(m.name): ε∞ $(m.eps_inf), $(length(m.poles)) pole$(length(m.poles) == 1 ? "" : "s")" for m in r.media), "; ")
    println(io, "  media     ", media)
    for (label, entries) in (("H step", ws.schedule.H), ("E step", ws.schedule.E), ("end step", ws.schedule.End))
        names = [ws.term_names[findfirst(s -> s === state, ws.states)] * describe(state) for (state, _) in entries]
        println(io, "  ", rpad(label, 9), " ", isempty(names) ? "—" : join(names, ", "))
    end
    if !isempty(ws.coupling)
        links = String[]
        for (name, array) in pairs(ws.coupling)
            j = findfirst(s -> any(a -> a === array, values(provided(s))), ws.states)
            push!(links, ":$name from $(ws.term_names[j])")
        end
        println(io, "  coupling  ", join(links, ", "))
    end
    monitors = ws.model.monitors
    labels = monitors isa NamedTuple ? keys(monitors) : 1:length(monitors)
    println(io, "  monitors  ", isempty(monitors) ? "—" :
            join((describe_monitor(k, monitors[k]) for k in labels), "\n            "))
    field_bytes = sizeof(ws.E) + sizeof(ws.H)
    term_bytes = sum(array_bytes, ws.states; init = 0)
    monitor_bytes = sum(array_bytes, Tuple(ws.monitors); init = 0)
    println(io, "  memory    fields ", format_bytes(field_bytes), ", terms ", format_bytes(term_bytes),
            ", monitors ", format_bytes(monitor_bytes))
    return nothing
end
