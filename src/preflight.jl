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
# PermutedDimsArray stores a reference to the layer memory in its parent.
array_bytes(x::PermutedDimsArray) = array_bytes(parent(x))
array_bytes(x::Tuple) = sum(array_bytes, x; init = 0)
function array_bytes(state)
    total = 0
    for f in fieldnames(typeof(state))
        x = getfield(state, f)
        x isa Union{AbstractArray,Tuple,NamedTuple,FaceSet,FluxSurface,FluxSpectrumState,FluxSpectrumDGState,PortJumps,PortModes,ElementMass,PowerIntegral,
                    FaceSites,IncidentLine,SurfaceSites,WaveLocal,SparseRows,ElementGyration,TurnedCurrents,GyrationMatrices,
                    TurningMatrices,VolumeEnergyMap,SiteSpectra,TransposedFilmLayer,YeeSyncMap,HybridBoundaryState} &&
            (total += array_bytes(x))
    end
    return total
end
array_bytes(::Nothing) = 0
array_bytes(::KernelOps) = 0 # borrowed views, counted with their owners
array_bytes(p::LightSpin) = array_bytes((p.rows, p.product, p.meter))
# The optical field belongs to InverseFaradayState, the reaction matrix to the coupling.
array_bytes(s::DynamicLLGState) = array_bytes((s.spins, s.spins.links, s.coupling, s.carried, s.last,
                                             s.stray.field, s.stray.own, s.volume))
# Include the ADER sample and neighbour buffers. Series operators share data with
# the Maxwell and material states, so avoid recursively counting their views.
array_bytes(s::LocalSteps) = array_bytes((s.sample, s.exterior, s.now, s.half, s.whole)) +
                              sum(array_bytes, s.halves) + sum(array_bytes, s.source_elements)
array_bytes(s::SheetFilmState) = array_bytes(s.fields) + array_bytes(s.film) + array_bytes(s.sources) +
    (s.gyration isa TurnedCurrents ? array_bytes(s.gyration.gyration) + array_bytes(s.gyration.at_points) : 0)       # its value is in the film
# The m of the elements belongs to their poles, and the energies to the poles or to the meter.
array_bytes(p::ElementMagnetization) = sizeof(p.c) + sizeof(p.quadratic) + array_bytes(p.shares)
array_bytes(p::EnergyShares) = array_bytes(p.rows) + array_bytes(p.meter)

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
describe(s::VoigtGyrotropyYeeState) = " ($(length(s.entry)) entries, $(length(s.partner)) couplings, $(s.nterms) terms of the series)"
describe(s::FourTemperatureLLBState) = " ($(length(s.cells)) cells of $(join(format_length.(s.grid.width), " × ")), every $(s.term.every) steps$(s.term.noise ? ", with noise" : ""))"
describe(s::DynamicLLGState) = " ($(length(s.spins.m)) cells of $(join(format_length.(s.grid.width), " × "))$(s.term.law.temperature > 0 ? @sprintf(", with noise at %.4g K", s.term.law.temperature) : ""))"
describe(s::InverseFaradayState) = " ($(length(s.number)) cells)"
function describe(s::LinearMaxwellState)
    layers = ["$(AXIS_NAMES[a]) $(size(st.coeff, 2))" for (a, st) in enumerate(s.stretch_E) if size(st.coeff, 2) > 0]
    parts = String[]
    isempty(layers) || push!(parts, "CPML node slices: " * join(layers, ", "))
    isempty(s.D) || push!(parts, "E = ε̃∞⁻¹ D at $(length(s.D)) sites")
    return isempty(parts) ? "" : " (" * join(parts, "; ") * ")"
end

function describe_monitor(name, m::FluxSpectrum)
    return "$name: FluxSpectrum of the $(m.field_domain) field $(m.position === nothing ? "out of" : "through") $(flux_surface(m)), " *
           "$(length(m.wavelengths)) wavelengths"
end
function describe_monitor(name, m::NearToFarMonitor)
    what = m.directions !== nothing ? "in $(length(m.directions)) directions" :
           m.orders === nothing ? "in all diffraction orders" : "in $(length(m.orders)) diffraction orders"
    return "$name: NearToFarMonitor of the $(m.near.field_domain) field $(m.near.position === nothing ? "out of" : "through") " *
           "$(flux_surface(m.near)), $what, $(length(m.near.wavelengths)) wavelengths"
end
describe_monitor(name, m::EnergyLedger) = "$name: EnergyLedger of $(describe_region(m)) every $(m.every) steps"
describe_monitor(name, m::SParameterMonitor) =
    "$name: SParameterMonitor of the ports $(join(keys(m.ports), ", ", " and ")), $(length(m.wavelengths)) wavelengths"
describe_monitor(name, m::FieldTrace) = "$name: FieldTrace of $(m.field)$(AXIS_NAMES[m.component])"
describe_monitor(name, m::FieldSpectrum) = "$name: FieldSpectrum, $(length(m.wavelengths)) wavelengths"
describe_monitor(name, m) = "$name: $(nameof(typeof(m)))"

function describe_axis(u, ax::YeeAxis, name)
    w = [si(u, d, Length()) for d in ax.widths]
    spacing = maximum(w) ≤ minimum(w) * (1 + 1e-9) ? format_length(w[1]) :
              "$(format_length(minimum(w)))–$(format_length(maximum(w))) graded"
    ends = !ax.periodic ? "walls" : ax.wrap == 1 ? "periodic" : @sprintf("periodic with the phase %.4g°", rad2deg(angle(ax.wrap)))
    return "$name: $(ncells(ax)) cells of $spacing, $ends"
end

function preflight(io::IO, ws::YeeWorkspace{N}, settings::YeeFDTD, free = nothing) where {N}
    u, g, r = ws.units, ws.grid, ws.raster
    backend = nameof(typeof(ws.backend))
    println(io, "MagnetoPhotonic ", pkgversion(@__MODULE__), " · YeeFDTD $(N)D · ", backend, " · ", ws.precision)
    println(io, "  grid      ", join((describe_axis(u, (g.part === nothing ? g.axes : g.part.axes)[a], AXIS_NAMES[a]) for a in 1:N), "; "),
            eltype(ws.E) <: Complex ? "; complex fields" : "")
    if g.part !== nothing
        p = g.part
        println(io, "  ranks     ", prod(p.dims), ": the grid in ", join(p.dims[1:N], " × "), " parts, here the first one with ",
                join(map(length, p.cells)[1:N], " × "), " cells; the numbers of sites and the memory below are its own")
    end
    limit, reason = stability_limit(r, ws.material)
    println(io, "  time step Δt = ", format_time(si(u, g.dt, Time())), " (courant ", settings.courant,
            "); stable while courant ≤ ", @sprintf("%.4f", limit), " (", reason, ")")
    media = join(("$(m.name): ε∞ $(m.eps_inf), $(length(m.poles)) pole$(length(m.poles) == 1 ? "" : "s")" for m in r.media), "; ")
    println(io, "  media     ", media, "; ", length(r.mixed_site), " mixed E sites")
    whole = count(s -> s isa WholeCells, ws.model.scene.shapes)
    whole > 0 && println(io, "  metals    $whole curved shape$(whole == 1 ? "" : "s") built from whole cells")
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
    w = step_work(ws)
    @printf(io, "  work      %s/step, %.3g GFLOP/step (AI %.2f FLOP/B)\n",
            format_bytes(round(Int, w.bytes)), w.flops / 1e9, w.arithmetic_intensity)
    return nothing
end

workspace_bytes(ws::DGWorkspace) = (fields = sizeof(ws.q) + (ws.q_next === nothing ? 0 : sizeof(ws.q_next)) + sizeof(ws.res),
                                    classes = 0,
                                    terms = sum(array_bytes, ws.states; init = 0) +
                                            sizeof(ws.local_elements) + array_bytes(ws.steps),
                                    monitors = sum(array_bytes, Tuple(ws.monitors); init = 0))

function describe(s::LinearMaxwellDGState)
    return " ($(length(s.straight)) straight and $(length(s.curved)) curved triangles)"
end

function describe(s::LinearMaxwellDG3DState)
    return " ($(length(s.straight)) straight and $(length(s.curved)) curved tetrahedra)"
end

describe(s::Union{ModeSourceDGState,ModeSourceYeeState}) = @sprintf(" (mode %d at the %s, effective index %.6g%+.2gi)", s.mode, s.section.port,
                                          s.section.port.direction * real(s.index), s.section.port.direction * imag(s.index))

describe(s::HuygensYeeState) = " ($(length(s.H.site) + length(s.E.site)) sites, $(size(s.E.b, 2)) terms of the pulse)"
describe(s::HuygensDGState) = " ($(size(s.view.delay, 2)) faces, $(size(s.view.b, 2)) terms of the pulse)"

"Where the magnetization of a model comes from."
function describe_magnetization(model)
    m = gyrotropy(all_terms(model)).magnetization
    m isa Tuple && return "magnetization (mˣ, mʸ, mᶻ) = $m"
    m === nothing || return "magnetization from a $(m isa Function ? "function of the position" : nameof(typeof(m))), constant in time"
    return "magnetization from $(term_name(only(t for t in all_terms(model) if :magnetization in provides(t))))"
end

"The film elements of a mesh: how many of each medium and thickness."
function describe_films(f::FilmMesh, u)
    kinds = unique(zip(f.medium, f.thickness))
    count_of(kind) = count(==(kind), zip(f.medium, f.thickness))
    return join(("$(f.media[md].name): $(format_length(si(u, d, Length()))) thick, $(count_of((md, d))) sheet elements"
                 for (md, d) in kinds), "; ") * ", normal along $(AXIS_NAMES[f.axis])"
end

function describe_time_step(ws, settings)
    u, m, method = ws.units, whole(ws.mesh), rk_method(ws)
    limits = dg_step_limits(ws.model, m, u, m.dt_limit, settings.courant, method)
    return "Δt = $(format_time(si(u, m.dt, Time()))) (courant $(settings.courant), limited by $(limits.reason), Maxwell estimate " *
           "$(format_time(si(u, m.dt_limit, Time())))), $(length(method.A))-stage low-storage Runge–Kutta"
end

"The levels of [`ADER_LTS`](@ref): how many elements take which steps, and what they save."
function describe_levels(ws, settings, noun)
    (; level, dt) = p = ws.steps.levels
    counts = [count(==(l), level) ÷ ncopies(ws.mesh) for l in 0:maximum(level)]
    parts = join((l == 0 ? "$n $noun of Δt" : "$n of Δt/$(2^l)" for (l, n) in zip(0:length(counts)-1, counts)), ", ")
    updates, same = element_updates(p)
    return "Δt = $(format_time(si(ws.units, dt, Time()))) (courant $(settings.courant)), ADER of order $(ws.mesh.ref.N + 1) with local steps: $parts" *
           (length(counts) == 1 ? "" : @sprintf("; %.2g times fewer updates than with one step for all", same / updates))
end

function describe_refinement(r::Refinement, u, noun)
    (; tolerance, halvings, every) = r.policy
    amplitude = r.amplitude > 0 ? @sprintf("%.4g V/m", si(u, r.amplitude, ElectricField())) : "the initial field"
    return @sprintf("tolerance %.2g of %s, up to %d halvings, every %d steps%s%s", tolerance, amplitude, halvings, every,
                    r.policy.max_elements === nothing ? "" : ", at most $(r.policy.max_elements) $noun",
                    r.memory == Inf ? "" : ", two meshes within $(format_bytes(r.memory))")
end

function preflight(io::IO, ws::DGWorkspace, settings::NodalDGTD, free = nothing)
    u, m = ws.units, whole(ws.mesh)
    backend = nameof(typeof(ws.backend))
    is3d = m isa DGMesh3D
    label = is3d ? "NodalDGTD 3D (Eˣ, Eʸ, Eᶻ, Hˣ, Hʸ, Hᶻ)" : "NodalDGTD 2D (Eˣ, Eʸ, Hᶻ)"
    noun = is3d ? "tetrahedra" : "triangles"
    println(io, "MagnetoPhotonic ", pkgversion(@__MODULE__), " · ", label, " · ", backend, " · ", ws.precision)
    copies = ncopies(m)
    K, Np = nelements(m) ÷ copies, nnodes(m)
    sizes = [si(u, r, Length()) for r in m.size]
    println(io, "  mesh      ", K, " ", noun, " of degree ", m.ref.N, " (", Np, " nodes each, ", K * Np, " in all), ",
            length(m.curved) ÷ copies, " curved; inscribed radius ", format_length(minimum(sizes)), "–", format_length(maximum(sizes)),
            copies == 1 ? "" : "; twice, for complex fields")
    part = ws.mesh.part
    if part !== nothing
        shares = [count(==(r), part.owners) ÷ copies for r in 1:rank_count(part.ranks)]
        println(io, "  ranks     ", length(shares), ": parts of ", minimum(shares), " to ", maximum(shares), " elements along a curve through the mesh, here the first one with ",
                part.owned ÷ copies, " elements and ", (length(part.elements) - part.owned) ÷ copies, " of its neighbours; the memory and the work below are its own")
    end
    println(io, "  time step ", ws.steps === nothing ? describe_time_step(ws, settings) : describe_levels(ws, settings, noun))
    ws.refinement === nothing || println(io, "  refining  ", describe_refinement(ws.refinement, u, noun))
    nabs, npec = count(<(0), m.exterior), count(==(0), m.exterior)
    bloch = bloch_vector(ws.model, u)
    phase(a) = bloch[a] == 0 ? "" : @sprintf(" with the phase %.4g°", rem(rad2deg(bloch[a] * internal(u, ws.model.scene.size[a], Length())), 360, RoundNearest))
    joined = join(("$(AXIS_NAMES[a])$(phase(a))" for a in eachindex(m.periodic) if m.periodic[a]), ", ")
    println(io, "  boundary  ", isempty(joined) ? "" : "periodic along $joined; ", "outer faces ",
            nabs == npec == 0 ? "none" : nabs == 0 ? "perfect electric conductor" :
            npec == 0 ? "absorbing (zero field outside)" : "absorbing behind the layers, conductor elsewhere")
    counts = [count(==(i), m.medium) ÷ copies for i in eachindex(m.media)]
    media = join(("$(md.name): ε∞ $(md.eps_inf), $(length(md.poles)) pole$(length(md.poles) == 1 ? "" : "s"), $(n) $(noun)"
                  for (md, n) in zip(m.media, counts)), "; ")
    println(io, "  media     ", media)
    m.film === nothing || println(io, "  films     ", describe_films(m.film, u))
    gyrotropy(all_terms(ws.model)) === nothing || println(io, "  gyrotropy ", describe_magnetization(ws.model))
    name(state) = ws.term_names[findfirst(s -> s === state, ws.states)]
    in_steps(s) = !any(((state, _),) -> state === s, ws.ends)
    names = [name(state) * describe(state) for state in (ws.steps === nothing ? ws.schedule : filter(in_steps, ws.states))]
    fused = [name(s) for s in ws.states if ws.steps === nothing && !any(x -> x === s, ws.schedule) && dg_local(s) !== nothing]
    println(io, ws.steps === nothing ? "  stage     " : "  each step ", join(names, ", "), isempty(fused) ? "" :
            "; " * join(fused, ", ") * " inside its element kernels")
    isempty(ws.ends) || println(io, "  end step  ", join((name(state) * describe(state) for (state, _) in ws.ends), ", "))
    monitors = ws.model.monitors
    labels = monitors isa NamedTuple ? keys(monitors) : 1:length(monitors)
    println(io, "  monitors  ", isempty(monitors) ? "—" :
            join((describe_monitor(k, monitors[k]) for k in labels), "\n            "))
    bytes = workspace_bytes(ws)
    println(io, "  memory    fields and register ", format_bytes(bytes.fields), ", terms ", format_bytes(bytes.terms),
            ", monitors ", format_bytes(bytes.monitors), free === nothing ? "" : "; $(format_bytes(free)) was free on the device")
    w = step_work(ws)
    @printf(io, "  work      %s/step, %.3g GFLOP/step (AI %.2f FLOP/B)\n",
            format_bytes(round(Int, w.bytes)), w.flops / 1e9, w.arithmetic_intensity)
    return nothing
end
