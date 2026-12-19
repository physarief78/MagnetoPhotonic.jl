@doc raw"""
    FluxSpectrum(; position, wavelengths, field_domain = :total)

Spectrum of the energy flow through the point `position` (m), at the given `wavelengths` (m):

```math
F(ω) = \mathrm{Re}\left[\tilde E^y(ω)\, \tilde H^z(ω)^*\right], \qquad
\tilde E(ω) = \sum_n E(t_n)\, e^{+iω t_n}\, Δt ,
```

for fields varying as e^(−iωt). Hᶻ is averaged from the two half nodes around the point
and transformed at its own times t + Δt/2. F > 0 flows towards +x; its unit is V A s² m⁻².

`field_domain` states what the point sees: `:total`, or `:scattered` on the
scattered-field side of a [`PlaneWavePulse`](@ref). A mismatch is an error.
"""
struct FluxSpectrum <: AbstractMonitor
    position::Float64
    wavelengths::Vector{Float64}
    field_domain::Symbol
end

function FluxSpectrum(; position, wavelengths, field_domain::Symbol = :total)
    field_domain in (:total, :scattered) ||
        throw(ArgumentError("field_domain must be :total or :scattered, got :$field_domain"))
    return FluxSpectrum(to_si(position, Length()), [to_si(λ, Length()) for λ in wavelengths], field_domain)
end

function validate_monitor(m::FluxSpectrum, model, settings::YeeFDTD)
    dx, scene = settings.dx, model.scene
    i = round(Int, m.position / dx) + 1
    nx = round(Int, scene.length / dx)
    2 ≤ i ≤ nx || throw(ArgumentError("FluxSpectrum at x = $(m.position) m is outside the grid's interior"))
    pulses = [p for p in model.sources if p isa PlaneWavePulse]
    domain = :total
    for p in pulses
        i0 = boundary_node(p, dx)
        i == i0 && throw(ArgumentError(
            "FluxSpectrum at x = $(m.position) m sits on the total-field/scattered-field boundary; move it by a cell"))
        i < i0 && (domain = :scattered)
    end
    domain == m.field_domain || throw(ArgumentError(
        "FluxSpectrum at x = $(m.position) m sees the $domain field; declare field_domain = :$domain"))
    return nothing
end

struct FluxSpectrumState{V,C,K}
    node::Int
    ω::V             # internal angular frequencies
    E::C             # running DFT of Eʸ
    H::C             # running DFT of Hᶻ
    accumulate!::K
end

function instantiate_monitor(m::FluxSpectrum, grid::YeeGrid1D, ctx)
    Tacc = accum_type(ctx.precision)
    ω = [2π / internal(ctx.units, λ, Length()) for λ in m.wavelengths]
    nω = length(ω)
    return FluxSpectrumState(nearest_node(grid, internal(ctx.units, m.position, Length())),
                             to_device(ctx.backend, Tacc.(ω)),
                             device_zeros(ctx.backend, Complex{Tacc}, nω),
                             device_zeros(ctx.backend, Complex{Tacc}, nω), dft_accumulate!(ctx.backend))
end

@kernel function dft_accumulate!(Ẽ, H̃, @Const(ω), @Const(E), @Const(H), i, t, dt)
    q = @index(Global)
    @inbounds begin
        e = E[i]
        h = (H[i - 1] + H[i]) / 2
        Ẽ[q] += e * cis(ω[q] * t) * dt
        H̃[q] += h * cis(ω[q] * (t - dt / 2)) * dt
    end
end

function sample!(s::FluxSpectrumState, ws)
    s.accumulate!(s.E, s.H, s.ω, ws.E, ws.H, s.node, ws.t, ws.grid.dt; ndrange = length(s.ω))
    return nothing
end

function result(s::FluxSpectrumState, ws)
    u = ws.units
    T₀ = unit_scale(u, Time())
    Ẽ = Array(s.E) .* (unit_scale(u, ElectricField()) * T₀)
    H̃ = Array(s.H) .* (unit_scale(u, MagneticField()) * T₀)
    λ = [si(u, 2π / ω, Length()) for ω in Array(s.ω)]
    return (; wavelength = λ, flux = real.(Ẽ .* conj.(H̃)), E = Ẽ, H = H̃)
end
