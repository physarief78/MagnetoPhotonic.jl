@doc raw"""
    FieldSpectrum(; position, wavelengths)

The spectrum of E at the point `position` (m), at the given `wavelengths` (m):

```math
\tilde{\mathbf E}(ω) = \sum_n \mathbf E(t_n)\, e^{+iω t_n}\, Δt .
```

The result contains the `wavelength` and `E`, the three complex components × wavelengths in V s/m. The components are interpolated to the
point: linearly between the nearest sites of a Yee grid, and with the polynomials of the element on a DG mesh. With a
[`BlochPeriodic`](@ref), the result is the spectrum of the physical field, as for a [`FluxSpectrum`](@ref). Division of
``n|\tilde{\mathbf E}|^2/Z_0`` by [`incident_spectrum`](@ref) yields the enhancement of the intensity. The point should not lie on an
interface, where the component across it is discontinuous.
"""
struct FieldSpectrum <: AbstractMonitor
    position::Vector{Float64}
    wavelengths::Vector{Float64}
end

function FieldSpectrum(; position, wavelengths)
    isempty(wavelengths) && throw(ArgumentError("a FieldSpectrum needs at least one wavelength"))
    return FieldSpectrum(point_si(position), [to_si(λ, Length()) for λ in wavelengths])
end

"Running DFTs of the values at some places of a field array, sampled every few steps."
struct SiteSpectra{I,V,C,A,K1,K2}
    site::I                  # their linear indices
    ω::V                     # internal angular frequencies
    phase::C                 # e^{+iωt} times the time between two samples, at the present one
    dft::A                   # frequencies × places
    period::Float64          # of the highest frequency
    samples::Int             # at least that many in this period; 0 for one after every step
    phases!::K1
    add!::K2
end

function SiteSpectra(sites, ω, samples, ctx)
    T, backend = accum_type(ctx.precision), ctx.backend
    return SiteSpectra(to_device(backend, Int32.(sites)), to_device(backend, T.(ω)), device_zeros(backend, Complex{T}, length(ω)),
                       device_zeros(backend, Complex{T}, length(ω), length(sites)), 2π / maximum(ω), samples, dft_phases!(backend), add_sites_to_dft!(backend))
end

"Steps between two samples. A 3D mesh learns its time step only after its monitors are made."
sample_interval(s::SiteSpectra, ws) = s.samples == 0 ? 1 : max(1, floor(Int, s.period / (s.samples * time_step(ws))))

@kernel function add_sites_to_dft!(dft, @Const(phase), @Const(F), @Const(site))
    w, i = @index(Global, NTuple)
    @inbounds dft[w, i] += phase[w] * F[site[i]]
end

function sample!(s::SiteSpectra, F, ws)
    every = sample_interval(s, ws)
    ws.n % every == 0 || return nothing
    s.phases!(s.phase, s.ω, ws.t, every * time_step(ws); ndrange = length(s.phase))
    s.add!(s.dft, s.phase, F, s.site; ndrange = size(s.dft))
    return nothing
end

"""
The state of a [`FieldSpectrum`](@ref). The component `component[i]` of E at the point is the sum over the places i of `weight[i]` times
the field there.
"""
struct FieldSpectrumState{S<:SiteSpectra}
    spectra::S
    component::Vector{Int}
    weight::Vector{ComplexF64}
end

"The spectrum of E at the point, 3 × frequencies (internal units)."
function point_spectrum(s::FieldSpectrumState)
    dft = ComplexF64.(Array(s.spectra.dft))
    E = zeros(ComplexF64, 3, size(dft, 1))
    for i in axes(dft, 2), w in axes(dft, 1)
        E[s.component[i], w] += s.weight[i] * dft[w, i]
    end
    return E
end

"The factor from internal units to V s/m, for the physical field."
field_scale(ws) = unit_scale(ws.units, ElectricField()) * unit_scale(ws.units, Time()) * sqrt(spectral_weight(ws.model))

result(s::FieldSpectrumState, ws) =
    (; wavelength = [si(ws.units, 2π / ω, Length()) for ω in Array(s.spectra.ω)], E = all_sum(ranks_of(ws), point_spectrum(s)) .* field_scale(ws))

# Yee grid: every component from the sites around the point.

function validate_monitor(m::FieldSpectrum, model, grid::YeeGrid{N}) where {N}
    check_position(m, model, N)
    any(a -> inside_cpml(model, grid, a, m.position[a]), 1:N) && throw(ArgumentError(
        "the FieldSpectrum at $(m.position) m lies inside a CPML layer; move it out"))
    return nothing
end

"""
    sites_around(ax, x, at_half) -> ((i, weight), (j, weight))

The two sites on both sides of the coordinate x (internal units), at the half nodes of an axis or at its nodes, and their
weights in a linear interpolation. Across the end of a periodic axis the weight holds the Bloch phase.
"""
function sites_around(ax::YeeAxis, x, at_half)
    n = ncells(ax)
    place(i) = (at_half ? half_node(ax, mod1(i, n)) : ax.nodes[mod1(i, n)]) + fld(i - 1, n) * ax.nodes[end]
    sites = (ax.periodic ? 0 : 1):(at_half ? n : n + 1)
    i = something(findlast(i -> place(i) ≤ x, sites), 0) + first(sites) - 1
    i < first(sites) && return (1, complex(1.0)), (1, complex(0.0))                  # before the first half node of a bounded axis
    i == last(sites) && !ax.periodic && return (i, complex(1.0)), (i, complex(0.0))
    part = (x - place(i)) / (place(i + 1) - place(i))
    wrapped(i, w) = i < 1 ? (i + n, w * conj(ax.wrap)) : i > n && ax.periodic ? (i - n, w * ax.wrap) : (i, complex(w))
    return wrapped(i, 1 - part), wrapped(i + 1, part)
end

function instantiate_monitor(m::FieldSpectrum, part::YeeGrid{N}, ctx) where {N}
    grid = whole(part)
    linear, n, periodic = LinearIndices((array_size(grid)..., 3)), ncells(grid), periodic_axes(grid)
    list = Tuple{Int,Int,ComplexF64}[]                               # (place, component, weight)
    for c in 1:3
        around = ntuple(a -> a > N ? ((1, complex(1.0)),) : sites_around(grid.axes[a], internal(ctx.units, m.position[a], Length()), a == c), 3)
        for corner in Iterators.product(around...)
            I, w = map(first, corner), prod(map(last, corner))
            iszero(w) || !is_active_E(c, I, n, periodic) || push!(list, (linear[I..., c], c, w))
        end
    end
    if part.part !== nothing                                         # the sites that this rank owns
        kept, sites, _ = relocated(map(x -> x[1], list), grid, part)
        own = owned_sites(part, :E, sites)
        list = Tuple{Int,Int,ComplexF64}[(s, list[k][2:3]...) for (k, s) in zip(kept[own], sites[own])]
    end
    ω = [2π / internal(ctx.units, λ, Length()) for λ in m.wavelengths]
    return FieldSpectrumState(SiteSpectra(map(x -> x[1], list), ω, 0, ctx), map(x -> x[2], list), map(x -> x[3], list))
end

sample!(s::FieldSpectrumState, ws::YeeWorkspace) = sample!(s.spectra, ws.E, ws)

# Nodal DGTD: the values of the basis of one element at the point.

function validate_monitor(m::FieldSpectrum, model, mesh::AbstractDGMesh{D}) where {D}
    check_position(m, model, D)
    inside_layer(model, mesh, m.position) && throw(ArgumentError("the FieldSpectrum at $(m.position) m lies inside an absorbing layer; move it out"))
    return nothing
end

function instantiate_monitor(m::FieldSpectrum, mesh::AbstractDGMesh{D}, ctx) where {D}
    check_film_gap(mesh, ctx.units, m.position, "the FieldSpectrum")
    found = locate(whole(mesh), [internal(ctx.units, x, Length()) for x in m.position])
    found === nothing && throw(ArgumentError("the FieldSpectrum at $(m.position) m is outside the DG mesh"))
    k, φ = own_element(mesh, found[1]), found[2]                      # 0 on a rank that does not own the element
    ω = [2π / internal(ctx.units, λ, Length()) for λ in m.wavelengths]
    linear = LinearIndices((mesh.npad, D == 2 ? 3 : 6, nelements(mesh)))
    copies = k == 0 ? () : ncopies(mesh) == 1 ? ((k, complex(1.0)),) : ((k, complex(1.0)), (k + nelements(mesh) ÷ 2, 1.0im))
    list = Tuple{Int,Int,ComplexF64}[(linear[i, c, e], c, w * φ[i]) for (e, w) in copies for c in 1:D for i in eachindex(φ)]
    return FieldSpectrumState(SiteSpectra(map(x -> x[1], list), ω, FLUX_SAMPLES, ctx), map(x -> x[2], list), map(x -> x[3], list))
end

sample!(s::FieldSpectrumState, ws::DGWorkspace) = sample!(s.spectra, ws.q, ws)
