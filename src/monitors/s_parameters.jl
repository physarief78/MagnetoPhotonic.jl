@doc raw"""
    SParameterMonitor(ports; wavelengths)

The scattering parameters between the [`ModePort`](@ref)s of a device, at the given
`wavelengths` (m), when a [`ModeSource`](@ref) drives one of them:

```math
S_i(ω) = \frac{b_i(ω)}{a(ω)} ,
```

where a is the amplitude of the mode that the source launches and bᵢ that of the mode that
leaves the device at port i, both at the planes of the ports, for fields varying as e^(−iωt).
The modes carry the power 1, so |Sᵢ|² is the fraction of the power that leaves through port
i. The amplitude of a mode is measured with the counter-propagating mode of the reversed
magnetization (Lorentz reciprocity), which is also valid for lossy and magnetized guides.

`ports` is a NamedTuple, such as `(in = ModePort(...), out = ModePort(...))`. The result
contains the `wavelength`, `S` with one entry for each port, and the effective indices
`index_in` and `index_out` of the modes that enter and leave the device there. These are vectors
over the wavelengths, or matrices (wavelengths × modes) for a port with several `modes`. In S₂₁
the first index denotes the port of the entry and the second that of the source, so S₁₂ requires
a second run with the other port driven.
"""
struct SParameterMonitor{P<:NamedTuple} <: AbstractMonitor
    ports::P
    wavelengths::Vector{Float64}
end

function SParameterMonitor(ports::NamedTuple; wavelengths)
    all(p -> p isa ModePort, ports) && !isempty(ports) ||
        throw(ArgumentError("the ports of an SParameterMonitor are ModePorts with names, for example (in = ModePort(...), out = ModePort(...))"))
    isempty(wavelengths) && throw(ArgumentError("an SParameterMonitor needs at least one wavelength"))
    return SParameterMonitor(ports, [to_si(λ, Length()) for λ in wavelengths])
end

"The source that drives one of the ports of the monitor."
function driving_source(m::SParameterMonitor, model)
    sources = [s for s in model.sources if s isa ModeSource && any(==(s.port), m.ports)]
    length(sources) == 1 || throw(ArgumentError(
        "an SParameterMonitor needs one ModeSource at one of its ports; the model has $(length(sources)). Drive the ports one after the other"))
    return only(sources)
end

function validate_monitor(m::SParameterMonitor, model, grid)
    lo, hi = source_band(driving_source(m, model))
    all(λ -> lo ≤ λ ≤ hi, m.wavelengths) || @warn "The SParameterMonitor has wavelengths outside $(format_length(lo)) to $(format_length(hi)), " *
        "where the pulse of the ModeSource is almost zero. The S-parameters there are not reliable: use a shorter pulse or fewer wavelengths."
    return nothing
end

"How many frequencies an SParameterMonitor computes the modes at: those between follow by interpolation."
const MONITOR_FREQUENCIES = 9

"The state of the source that drives the ports, and the number of its port among them."
function driving_state(m::SParameterMonitor, ctx)
    source = driving_source(m, ctx.model)
    state = only(s for s in ctx.states if s isa Union{ModeSourceDGState,ModeSourceYeeState} && s.section.port == source.port && s.mode == source.mode)
    return state, something(findfirst(==(source.port), Tuple(m.ports)))
end

"The modes into and out of the device at a port, over the frequencies ω."
function port_bands(s::PortSection, ω)
    into = ModeBand(s, band_frequencies(ω, MONITOR_FREQUENCIES), s.port.direction)
    return into, reversed(s, into, s.port.direction)
end

"""
    scattering_table(fields, ports, ω, a, units)

The result of an [`SParameterMonitor`](@ref). Each of the `ports` has a `section` and the modes `into` and `out`
of the device, `fields(p)` gives the spectra of E and H outside port p (points × 3 × items × frequencies),
and `a` is the amplitude of the mode that enters at each frequency ω.
"""
function scattering_table(fields, ports, ω, a, units)
    each = map(ports) do p
        (; port) = p.section
        E, H = fields(p)
        S, index_in, index_out = (zeros(ComplexF64, length(ω), port.modes) for _ in 1:3)
        for w in eachindex(ω), mode in 1:port.modes
            enter, leave = p.into(mode, ω[w]), p.out(mode, ω[w])
            S[w, mode] = amplitude(p.section, leave, view(E, :, :, :, w), view(H, :, :, :, w)) / a[w]
            index_in[w, mode], index_out[w, mode] = port.direction * enter.β / ω[w], -port.direction * leave.β / ω[w]
        end
        map(x -> port.modes == 1 ? vec(x) : x, (; S, index_in, index_out))
    end
    return (; wavelength = [si(units, 2π / x, Length()) for x in ω], S = map(x -> x.S, each),
            index_in = map(x -> x.index_in, each), index_out = map(x -> x.index_out, each))
end

# ---------------------------------------------------------------------------------------
# Yee grid: running DFTs of the fields in the half cell outside each port, where a mode has the amplitude that
# `amplitude(s, m, E, H)` finds with E at the nodes behind the plane of the port and H at the half nodes between.

"One port of an `SParameterMonitor` on a Yee grid: its modes, and the DFTs of the components across the guide."
struct PortPlane{C}
    section::YeePortSection
    into::ModeBand
    out::ModeBand
    E::C                         # frequencies × nodes of the port × the two axes across
    H::C
    held::NTuple{2,UnitRange{Int}}     # which nodes of the port this rank samples: all of them without ranks
end

"The nodes of a port, counted along the two axes across, that a rank samples."
function port_nodes(s::YeePortSection, grid::YeeGrid)
    grid.part === nothing && return map(r -> 1:length(r), s.range)
    own, a = owned_nodes_whole(grid), s.port.axis
    s.node - s.port.direction in own[a] || return (1:0, 1:0)
    return map((r, t) -> max(first(r), first(own[t])) - first(r) + 1:min(last(r), last(own[t])) - first(r) + 1, s.range, s.across)
end

struct SParameterYeeState{V,P<:NamedTuple,K}
    ω::V
    ω_host::Vector{Float64}
    a::Vector{ComplexF64}        # the amplitude of the mode that enters
    ports::P
    accumulate!::K
end

function instantiate_monitor(m::SParameterMonitor, grid::YeeGrid, ctx)
    Tacc, backend = accum_type(ctx.precision), ctx.backend
    ω = [2π / internal(ctx.units, λ, Length()) for λ in m.wavelengths]
    source, driven = driving_state(m, ctx)
    dft(s) = device_zeros(backend, Complex{Tacc}, length(ω), length.(port_nodes(s, grid))..., 2)
    known = Tuple{YeePortSection,NTuple{2,ModeBand}}[]                         # ports of the same guide share its modes
    ports = map(m.ports) do port
        s = port == source.section.port ? source.section : YeePortSection(port, grid, ctx)
        k = findfirst(((other, _),) -> same_guide(s, other, first(ω)), known)
        k === nothing && push!(known, (s, port_bands(s, ω)))
        (other, bands) = known[something(k, length(known))]
        PortPlane(s, (port.direction == other.port.direction ? bands : reverse(bands))..., dft(s), dft(s), port_nodes(s, grid))
    end
    # The pulse A/√2π ∫ dx e^{−x²/2} c(x) cos(ω(t − t₀)) with x = (ω − ω₀) σ has the DFT below times c.
    (; A, ω₀, σ, t₀) = source.pulse
    a = map(ω) do w
        A / 2 * sqrt(2π) * σ * exp(-((w - ω₀) * σ)^2 / 2) * cis(w * t₀) * overlap(source.section, ports[driven].into(source.mode, w), source.band(source.mode, w))
    end
    return SParameterYeeState(to_device(backend, Tacc.(ω)), ω, a, ports, port_dft!(backend))
end

@kernel function port_dft!(Ẽ, H̃, @Const(ω), @Const(E), @Const(H), a, across, i, i½, offset, t, dt)
    f, u, v, c = @index(Global, NTuple)
    J = (u + offset[1], v + offset[2])
    @inbounds begin
        Ẽ[f, u, v, c] += E[place(a, i, J...)..., across[c]] * cis(ω[f] * t) * dt
        H̃[f, u, v, c] += H[place(a, i½, J...)..., across[c]] * cis(ω[f] * (t - dt / 2)) * dt
    end
end

function sample!(s::SParameterYeeState, ws)
    foreach(s.ports) do p
        (; port, node, across, range) = p.section
        isempty(p.E) && return
        o = offset_of(ws.grid)
        node -= o[port.axis]
        behind = node - port.direction
        offset = first.(range) .+ first.(p.held) .- 2 .- map(t -> o[t], across)
        s.accumulate!(p.E, p.H, s.ω, ws.E, ws.H, port.axis, across, behind, min(node, behind), offset, ws.t, ws.grid.dt; ndrange = size(p.E))
    end
    return nothing
end

function result(s::SParameterYeeState, ws::YeeWorkspace)
    return scattering_table(s.ports, s.ω_host, s.a, ws.units) do p
        N, nω = length.(p.section.range), length(s.ω_host)
        map((p.E, p.H)) do dft
            F, values = zeros(ComplexF64, N..., 3, 1, nω), Array(dft)
            for (c, t) in enumerate(p.section.across), w in 1:nω
                F[p.held..., t, 1, w] = view(values, w, :, :, c)
            end
            all_sum(ranks_of(ws), reshape(F, prod(N), 3, 1, nω))
        end
    end
end

# ---------------------------------------------------------------------------------------
# Nodal DGTD: running DFTs of the flux values of E and H on the faces of the ports.

"""
    PortModes

One port of an `SParameterMonitor` on a DG mesh: its modes into and out of the device, the `surfaces` with
the running DFTs of the fields on its faces and film edges, and for each item of the port the
`frame` (normal and tangents, along the axes of the scene) and the `impedance` of the upwind flux. `items` lists the items to which the
faces and edges of the surfaces belong: all of them without ranks.
"""
struct PortModes{S<:Tuple}
    section::DGPortSection
    into::ModeBand
    out::ModeBand
    surfaces::S
    items::Vector{Int}
    frame::Array{Float64,3}
    impedance::Matrix{Float64}
end

struct SParameterState{F<:FluxSpectrumDGState,P<:NamedTuple,S<:ModeSourceDGState}
    fields::F                        # the running DFTs on all ports
    ports::P
    source::S
    driven::Int                      # the port of the source
    mode::Int                        # and its mode
    ω::Vector{Float64}
    spectrum::Matrix{ComplexF64}     # running DFTs of the functions of time of the source, functions × frequencies
end

function instantiate_monitor(m::SParameterMonitor, mesh::AbstractDGMesh, ctx)
    Tacc, backend = accum_type(ctx.precision), ctx.backend
    source, driven = driving_state(m, ctx)
    ω = [2π / internal(ctx.units, λ, Length()) for λ in m.wavelengths]
    ports = map(m.ports) do port
        section = port == source.section.port ? source.section : DGPortSection(port, whole(mesh), ctx)
        PortModes(section, port_bands(section, ω)..., port_surfaces(section, mesh, length(ω), ctx)...)
    end
    fields = FluxSpectrumDGState(to_device(backend, Tacc.(ω)), 2π / maximum(ω), device_zeros(backend, Complex{Tacc}, length(ω)),
                                 reduce((a, b) -> (a..., b...), map(p -> p.surfaces, Tuple(ports))),
                                 dg_face_fields!(backend), dft_phases!(backend), add_to_dft!(backend))
    return SParameterState(fields, ports, source, driven, source.mode, ω, zeros(ComplexF64, length(source.jumps.signals.terms), length(ω)))
end

"The surfaces of a port for the kernels, the items there, and the frames and impedances of all items."
function port_surfaces(s::DGPortSection, mesh::AbstractDGMesh{D}, frequencies, ctx) where {D}
    T, Tacc, backend = field_type(ctx.precision), accum_type(ctx.precision), ctx.backend
    surface(q, faces, nodes, dim) = FluxSurface(q, faces, zeros(nodes, 0), Float64[], dim, frequencies, T, Tacc, backend)
    faces = FaceSet(mesh, own_faces(mesh, s.faces), T, backend; geometry = flat_face)
    all_faces = mesh.part === nothing ? faces : FaceSet(whole(mesh), s.faces, T, KernelAbstractions.CPU(); geometry = flat_face)
    surfaces, items = (surface(nothing, faces, nface_nodes(mesh.ref), D),), own_places(mesh, s.faces)
    frame, impedance = Float64.(Array(all_faces.frame)), Float64.(Array(all_faces.impedance))
    s.film === nothing && return surfaces, items, frame, impedance
    f = mesh.film
    edges = FaceSet(f, s.film.edges, T, backend)
    q = only(x for x in ctx.states if x isa SheetFilmState).fields.u
    to_scene = [mod1(a - f.axis + 1, 3) for a in 1:3]               # which component in the frame of the film lies along the axis a
    return (surfaces..., surface(q, edges, nedge_nodes(f), 3)), [items; length(items)+1:length(items)+length(edges)], cat(frame, Float64.(Array(edges.frame))[to_scene, :, :]; dims = 3),
           hcat(impedance, Float64.(Array(edges.impedance)))
end

function sample!(s::SParameterState, ws)
    sample!(s.fields, ws)
    every = sample_interval(s.fields, ws)
    ws.n % every == 0 && add_source_spectrum!(s.spectrum, s.source.jumps.signals, s.ω, ws.t, every * ws.mesh.dt)
    return nothing
end

"The DFT of the functions of time of a source, at the times at which the monitor samples the fields."
function add_source_spectrum!(spectrum, source, ω, t, dt)
    g = signals(source, t, Float64)
    for w in eachindex(ω)
        phase = cis(ω[w] * t) * dt
        for j in eachindex(g)
            @inbounds spectrum[j, w] += phase * g[j]
        end
    end
    return nothing
end

"The DFTs of E and H on the items of a port, nodes × 3 × items × frequencies, from all ranks."
function port_fields(p::PortModes, ranks)
    nodes, items, nω = size(p.section.mass[1], 1), length(p.section.mass), size(first(p.surfaces).dft, 1)
    E, H, before = zeros(ComplexF64, nodes, 3, items, nω), zeros(ComplexF64, nodes, 3, items, nω), 0
    for surface in p.surfaces
        u = reshape(Array(surface.dft), nω, size(surface.u)...)
        for w in 1:nω, j in axes(u, 3), l in axes(u, 2)
            i = p.items[before + j]
            t₁, t₂ = view(p.frame, :, 2, i), view(p.frame, :, 3, i)
            E[l, :, i, w] .= u[w, l, j, 1] .* t₁
            H[l, :, i, w] .= u[w, l, j, 2] .* t₂
            size(u, 4) == 4 || continue
            E[l, :, i, w] .+= u[w, l, j, 3] .* t₂
            H[l, :, i, w] .+= u[w, l, j, 4] .* t₁
        end
        before += size(u, 3)
    end
    return all_sum(ranks, E), all_sum(ranks, H)
end

# Behind the driven port there is no incident field, but the upwind flux in the running DFT took
# the exterior values from the side of the device, where there is.
function without_incident!(E, H, U, p::PortModes)
    for j in axes(E, 3), l in axes(E, 1)
        n = frame_vector(p.frame, 1, j)
        δE, δH = flux_fields(n, ntuple(_ -> 0.0im, 6), upwind_3d(n..., frame_vector(p.impedance, j)..., (-U[l, c, j] for c in 1:6)...))
        E[l, :, j] .+= δE
        H[l, :, j] .+= δH
    end
    return nothing
end

"The incident field on the driven port at each frequency, from the samples of the monitor, and the amplitude of the mode that enters."
function entering_mode(s::SParameterState)
    ω, driven = s.ω, s.ports[s.driven]
    U = [sum(view(s.source.profile, :, :, j, :) .* s.spectrum[j, w] for j in axes(s.spectrum, 1)) for w in eachindex(ω)]
    return U, [amplitude(driven.section, driven.into(s.mode, ω[w]), U[w][:, 1:3, :], U[w][:, 4:6, :]) for w in eachindex(ω)]
end

function result(s::SParameterState, ws::DGWorkspace)
    ω, driven, (U, a) = s.ω, s.ports[s.driven], entering_mode(s)
    return scattering_table(s.ports, ω, a, ws.units) do p
        E, H = port_fields(p, ranks_of(ws))
        p === driven && foreach(w -> without_incident!(view(E, :, :, :, w), view(H, :, :, :, w), U[w], p), eachindex(ω))
        E, H
    end
end
