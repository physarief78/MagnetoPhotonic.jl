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

"Bytes in the arrays held by a state, directly or in tuples of arrays or of states."
array_bytes(x::AbstractArray) = sizeof(x)
array_bytes(x::Tuple) = sum(array_bytes, x; init = 0)
function array_bytes(state)
    total = 0
    for f in fieldnames(typeof(state))
        x = getfield(state, f)
        x isa Union{AbstractArray,Tuple} && (total += array_bytes(x))
    end
    return total
end

"Bytes in the arrays of a workspace: fields, ε∞ classes, terms and monitors."
function workspace_bytes(ws)
    m = ws.material
    return (fields = sizeof(ws.E) + sizeof(ws.H),
            classes = sizeof(m.class) + sizeof(m.inv_eps) + (m.tensor === nothing ? 0 : array_bytes(m.tensor)),
            terms = sum(array_bytes, ws.states; init = 0),
            monitors = sum(array_bytes, Tuple(ws.monitors); init = 0))
end

"""
    warn_memory(ws, free)

Warn when the arrays of `ws` take more than 95 % of the `free` bytes the device had before
the setup, since the backend needs memory of its own: on v0.2.0's production mesh in
Float64, CUDA used 0.13 GiB beyond the 4.86 GiB of arrays. On Windows the driver puts
memory that does not fit in system memory instead of failing, and the steps run much
slower without an error.
"""
function warn_memory(ws, free)
    needed = sum(workspace_bytes(ws))
    if free !== nothing && needed > 0.95 * free
        @warn "The workspace takes $(format_bytes(needed)) of the $(format_bytes(free)) the device had free, " *
              "and the backend needs memory too. On Windows, memory that does not fit goes to system memory, " *
              "and every step runs much slower."
    end
    return nothing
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

function preflight(io::IO, ws::YeeWorkspace{N}, settings::YeeFDTD, free = nothing) where {N}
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
    bytes = workspace_bytes(ws)
    println(io, "  memory    fields ", format_bytes(bytes.fields), ", ε∞ classes ", format_bytes(bytes.classes),
            ", terms ", format_bytes(bytes.terms), ", monitors ", format_bytes(bytes.monitors),
            free === nothing ? "" : "; $(format_bytes(free)) was free on the device")
    return nothing
end
