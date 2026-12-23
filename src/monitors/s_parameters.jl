@doc raw"""
    SParameterMonitor(ports; wavelengths)

The scattering parameters between the [`ModePort`](@ref)s of a device, at the given
`wavelengths` (m), when a [`ModeSource`](@ref) drives one of them:

```math
S_i(ω) = \frac{b_i(ω)}{a(ω)} ,
```

with a the amplitude of the mode the source launches and bᵢ that of the mode which leaves the
device at port i, both at the planes of the ports, for fields varying as e^(−iωt). The modes
carry the power 1, so |Sᵢ|² is the fraction of the power that leaves through port i. The
amplitude of one mode is measured with the mode of the reversed magnetization that runs the
other way (Lorentz reciprocity), which holds for lossy and magnetized guides too.

`ports` is a NamedTuple, such as `(in = ModePort(...), out = ModePort(...))`. The result has the
`wavelength`, `S` with one entry for each port, and the effective indices `index_in` and
`index_out` of the modes that enter and leave the device there: vectors over the wavelengths,
or matrices (wavelengths × modes) for a port with several `modes`. In S₂₁ the first index is
the port of the entry and the second that of the source; drive the other port in a second run
to get S₁₂.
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

validate_monitor(::SParameterMonitor, model, ::YeeGrid) = throw(ArgumentError("YeeFDTD does not take an SParameterMonitor yet; use NodalDGTD"))

"The source that drives one of the ports of the monitor."
function driving_source(m::SParameterMonitor, model)
    sources = [s for s in model.sources if s isa ModeSource && any(==(s.port), m.ports)]
    length(sources) == 1 || throw(ArgumentError(
        "an SParameterMonitor needs one ModeSource at one of its ports; the model has $(length(sources)). Drive the ports one after the other"))
    return only(sources)
end

function validate_monitor(m::SParameterMonitor, model, ::AbstractDGMesh)
    lo, hi = source_band(driving_source(m, model))
    all(λ -> lo ≤ λ ≤ hi, m.wavelengths) || @warn "The SParameterMonitor has wavelengths outside $(format_length(lo)) to $(format_length(hi)), " *
        "where the pulse of the ModeSource is almost zero. The S-parameters there are not reliable: use a shorter pulse or fewer wavelengths."
    return nothing
end

"How many frequencies an SParameterMonitor computes the modes at: those between follow by interpolation."
const MONITOR_FREQUENCIES = 9

"""
    PortModes

One port of an `SParameterMonitor`: its modes into and out of the device, the `surfaces` with
the running DFTs of the fields on its faces and film edges, and for each item of the port the
`frame` (normal and tangents, along the axes of the scene) and the `impedance` of the upwind flux.
"""
struct PortModes{S<:Tuple}
    section::PortSection
    into::ModeBand
    out::ModeBand
    surfaces::S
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
    source = driving_source(m, ctx.model)
    state = only(s for s in ctx.states if s isa ModeSourceDGState && s.section.port == source.port && s.mode == source.mode)
    ω = [2π / internal(ctx.units, λ, Length()) for λ in m.wavelengths]
    nodes = band_frequencies(ω, MONITOR_FREQUENCIES)
    ports = map(m.ports) do port
        section = port == source.port ? state.section : PortSection(port, mesh, ctx)
        into = ModeBand(section, nodes, port.direction)
        PortModes(section, into, reversed(section, into, port.direction), port_surfaces(section, mesh, length(ω), ctx)...)
    end
    fields = FluxSpectrumDGState(to_device(backend, Tacc.(ω)), 2π / maximum(ω), device_zeros(backend, Complex{Tacc}, length(ω)),
                                 reduce((a, b) -> (a..., b...), map(p -> p.surfaces, Tuple(ports))),
                                 dg_face_fields!(backend), dft_phases!(backend), add_to_dft!(backend))
    return SParameterState(fields, ports, state, something(findfirst(==(source.port), Tuple(m.ports))), source.mode, ω,
                           zeros(ComplexF64, length(state.jumps.signals.terms), length(ω)))
end

"The surfaces of a port for the kernels, and the frames and impedances of its items."
function port_surfaces(s::PortSection, mesh::AbstractDGMesh{D}, frequencies, ctx) where {D}
    T, Tacc, backend = field_type(ctx.precision), accum_type(ctx.precision), ctx.backend
    surface(q, faces, nodes, dim) = FluxSurface(q, faces, zeros(nodes, 0), Float64[], dim, frequencies, T, Tacc, backend)
    faces = FaceSet(mesh, s.faces, T, backend; geometry = flat_face)
    surfaces, frame, impedance = (surface(nothing, faces, nface_nodes(mesh.ref), D),), Float64.(Array(faces.frame)), Float64.(Array(faces.impedance))
    s.film === nothing && return surfaces, frame, impedance
    f = mesh.film
    edges = FaceSet(f, s.film.edges, T, backend)
    q = only(x for x in ctx.states if x isa SheetFilmState).fields.u
    to_scene = [mod1(a - f.axis + 1, 3) for a in 1:3]               # which component in the frame of the film lies along the axis a
    return (surfaces..., surface(q, edges, nedge_nodes(f), 3)), cat(frame, Float64.(Array(edges.frame))[to_scene, :, :]; dims = 3),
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

"The DFTs of E and H on the items of a port, nodes × 3 × items × frequencies."
function port_fields(p::PortModes)
    nodes, items, nω = size(p.section.mass[1], 1), length(p.section.mass), size(first(p.surfaces).dft, 1)
    E, H, before = zeros(ComplexF64, nodes, 3, items, nω), zeros(ComplexF64, nodes, 3, items, nω), 0
    for surface in p.surfaces
        u = reshape(Array(surface.dft), nω, size(surface.u)...)
        for w in 1:nω, j in axes(u, 3), l in axes(u, 2)
            t₁, t₂ = view(p.frame, :, 2, before + j), view(p.frame, :, 3, before + j)
            E[l, :, before + j, w] .= u[w, l, j, 1] .* t₁
            H[l, :, before + j, w] .= u[w, l, j, 2] .* t₂
            size(u, 4) == 4 || continue
            E[l, :, before + j, w] .+= u[w, l, j, 3] .* t₂
            H[l, :, before + j, w] .+= u[w, l, j, 4] .* t₁
        end
        before += size(u, 3)
    end
    return E, H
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

function result(s::SParameterState, ws::DGWorkspace)
    ω, driven = s.ω, s.ports[s.driven]
    # The amplitude of the mode that enters, from the incident field at the samples of the monitor.
    U = [sum(view(s.source.profile, :, :, j, :) .* s.spectrum[j, w] for j in axes(s.spectrum, 1)) for w in eachindex(ω)]
    a = [amplitude(driven.section, driven.into(s.mode, ω[w]), U[w][:, 1:3, :], U[w][:, 4:6, :]) for w in eachindex(ω)]
    each = map(s.ports) do p
        (; port) = p.section
        E, H = port_fields(p)
        S, index_in, index_out = (zeros(ComplexF64, length(ω), port.modes) for _ in 1:3)
        for w in eachindex(ω)
            Eω, Hω = E[:, :, :, w], H[:, :, :, w]
            p === driven && without_incident!(Eω, Hω, U[w], p)
            for mode in 1:port.modes
                enter, leave = p.into(mode, ω[w]), p.out(mode, ω[w])
                S[w, mode] = amplitude(p.section, leave, Eω, Hω) / a[w]
                index_in[w, mode], index_out[w, mode] = port.direction * enter.β / ω[w], -port.direction * leave.β / ω[w]
            end
        end
        map(x -> port.modes == 1 ? vec(x) : x, (; S, index_in, index_out))
    end
    return (; wavelength = [si(ws.units, 2π / x, Length()) for x in ω], S = map(x -> x.S, each),
            index_in = map(x -> x.index_in, each), index_out = map(x -> x.index_out, each))
end
