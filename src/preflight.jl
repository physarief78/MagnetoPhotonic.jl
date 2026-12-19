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

"Bytes in the arrays held by a state, directly or in tuples of arrays."
function array_bytes(state)
    total = 0
    for f in fieldnames(typeof(state))
        x = getfield(state, f)
        if x isa AbstractArray
            total += sizeof(x)
        elseif x isa Tuple
            total += sum(array_bytes, x; init = 0)
        end
    end
    return total
end

describe(s) = ""
describe(s::DispersivePolesState) = " ($(length(s.site_index)) sites, $(length(s.entry_medium)) entries)"
function describe(s::LinearMaxwellState)
    layers = ["$(AXIS_NAMES[a]) $(size(st.coeff, 2))" for (a, st) in enumerate(s.stretch_E) if size(st.coeff, 2) > 0]
    parts = String[]
    isempty(layers) || push!(parts, "CPML node slices: " * join(layers, ", "))
    isempty(s.D) || push!(parts, "E = ε̃∞⁻¹ D at $(length(s.D)) sites")
    return isempty(parts) ? "" : " (" * join(parts, "; ") * ")"
end

function describe_monitor(name, m::FluxSpectrum)
    return "$name: FluxSpectrum of the $(m.field_domain) field through $(AXIS_NAMES[m.axis]) = " *
           "$(format_length(m.position)), $(length(m.wavelengths)) wavelengths"
end
function describe_monitor(name, m::EnergyLedger)
    m.box === nothing && return "$name: EnergyLedger of the whole scene every $(m.every) steps"
    corners = join(("$(AXIS_NAMES[a]) $(format_length(m.box[1][a]))–$(format_length(m.box[2][a]))" for a in eachindex(m.box[1])), ", ")
    return "$name: EnergyLedger of the box $corners every $(m.every) steps"
end
describe_monitor(name, m::FieldTrace) = "$name: FieldTrace of $(m.field)$(AXIS_NAMES[m.component])"
describe_monitor(name, m) = "$name: $(nameof(typeof(m)))"

function describe_axis(u, ax::YeeAxis, name)
    w = [si(u, d, Length()) for d in ax.widths]
    spacing = maximum(w) ≤ minimum(w) * (1 + 1e-9) ? format_length(w[1]) :
              "$(format_length(minimum(w)))–$(format_length(maximum(w))) graded"
    return "$name: $(ncells(ax)) cells of $spacing, $(ax.periodic ? "periodic" : "walls")"
end

function preflight(io::IO, ws::YeeWorkspace{N}, settings::YeeFDTD) where {N}
    u, g, r = ws.units, ws.grid, ws.raster
    backend = nameof(typeof(ws.backend))
    println(io, "MagnetoPhotonic ", pkgversion(@__MODULE__), " · YeeFDTD $(N)D · ", backend, " · ", ws.precision)
    println(io, "  grid      ", join((describe_axis(u, g.axes[a], AXIS_NAMES[a]) for a in 1:N), "; "))
    limit, reason = stability_limit(r, ws.material)
    println(io, "  time step Δt = ", format_time(si(u, g.dt, Time())), " (courant ", settings.courant,
            "); stable while courant ≤ ", @sprintf("%.4f", limit), " (", reason, ")")
    media = join(("$(m.name): ε∞ $(m.eps_inf), $(length(m.poles)) pole$(length(m.poles) == 1 ? "" : "s")" for m in r.media), "; ")
    println(io, "  media     ", media, "; ", length(r.mixed_site), " mixed E sites")
    t = ws.material.tensor
    settings.subpixel isa AnisotropicSubpixel && println(io, "  subpixel  anisotropic: ",
        t === nothing ? "no site with off-diagonal ε̃∞⁻¹" :
        "$(ntensor(t)) sites with off-diagonal ε̃∞⁻¹, $(t.diagonal_sites) interface sites with a diagonal one")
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
    material_bytes = sizeof(ws.material.class) + sizeof(ws.material.inv_eps) +
                     (ws.material.tensor === nothing ? 0 : array_bytes(ws.material.tensor))
    term_bytes = sum(array_bytes, ws.states; init = 0)
    monitor_bytes = sum(array_bytes, Tuple(ws.monitors); init = 0)
    println(io, "  memory    fields ", format_bytes(field_bytes), ", ε∞ classes ", format_bytes(material_bytes),
            ", terms ", format_bytes(term_bytes), ", monitors ", format_bytes(monitor_bytes))
    return nothing
end
