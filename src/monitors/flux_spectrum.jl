@doc raw"""
    FluxSpectrum(; position, wavelengths, axis = :x, field_domain = :total)

Spectrum of the energy flow through the plane at `position` (m) on `axis`, across the
whole scene, at the given `wavelengths` (m). With b and c the next two axes in cyclic
order,

```math
F(ω) = \sum_\text{plane} \mathrm{Re}\left[\tilde E_b(ω)\, \tilde H_c(ω)^*
       - \tilde E_c(ω)\, \tilde H_b(ω)^*\right] ΔA , \qquad
\tilde E(ω) = \sum_n E(t_n)\, e^{+iω t_n}\, Δt ,
```

for fields varying as e^(−iωt). H is averaged from the two half nodes around the plane and
transformed at its own times t − Δt/2. F > 0 flows towards +`axis`. Its unit is V A s²
in 3D, per unit length (m⁻¹) in 2D and per unit area (m⁻²) in 1D.

`field_domain` states what the plane sees: `:total`, or `:scattered` on the
scattered-field side of a [`PlaneWavePulse`](@ref). A mismatch is an error.
"""
struct FluxSpectrum <: AbstractMonitor
    position::Float64
    wavelengths::Vector{Float64}
    axis::Int
    field_domain::Symbol
end

function FluxSpectrum(; position, wavelengths, axis::Symbol = :x, field_domain::Symbol = :total)
    field_domain in (:total, :scattered) ||
        throw(ArgumentError("field_domain must be :total or :scattered, got :$field_domain"))
    return FluxSpectrum(to_si(position, Length()), [to_si(λ, Length()) for λ in wavelengths],
                        axis_index(axis), field_domain)
end

flux_node(m::FluxSpectrum, grid::YeeGrid) = nearest_node(grid.axes[m.axis], m.position)

function validate_monitor(m::FluxSpectrum, model, grid::YeeGrid{N}) where {N}
    a = m.axis
    a ≤ N || throw(ArgumentError("a FluxSpectrum along :$(AXIS_NAMES[a]) needs a scene with that axis"))
    ax = grid.axes[a]
    i = flux_node(m, grid)
    (ax.periodic || 2 ≤ i ≤ ncells(ax)) || throw(ArgumentError(
        "FluxSpectrum at $(AXIS_NAMES[a]) = $(m.position) m is outside the grid's interior"))
    inside_cpml(model, grid, a, m.position) && throw(ArgumentError(
        "FluxSpectrum at $(AXIS_NAMES[a]) = $(m.position) m lies inside a CPML layer; move it out"))
    domain = :total
    for p in model.sources
        p isa PlaneWavePulse || continue
        p.axis == a || throw(ArgumentError("a FluxSpectrum must be parallel to the PlaneWavePulse plane"))
        i0 = boundary_node(p, grid)
        i == i0 && throw(ArgumentError(
            "FluxSpectrum at $(AXIS_NAMES[a]) = $(m.position) m sits on the total-field/scattered-field plane; move it by a cell"))
        i < i0 && (domain = :scattered)
    end
    domain == m.field_domain || throw(ArgumentError(
        "FluxSpectrum at $(AXIS_NAMES[a]) = $(m.position) m sees the $domain field; declare field_domain = :$domain"))
    return nothing
end

struct FluxSpectrumState{V,C,K}
    axis::Int
    node::Int
    ω::V             # internal angular frequencies
    Eb::C            # running DFTs on the plane, frequencies × the two other axes
    Ec::C
    Hb::C
    Hc::C
    weight_bc::Matrix{Float64}   # area of each (E_b, H_c) site on the plane (host)
    weight_cb::Matrix{Float64}
    accumulate!::K
end

function instantiate_monitor(m::FluxSpectrum, grid::YeeGrid, ctx)
    Tacc, backend = accum_type(ctx.precision), ctx.backend
    a = m.axis
    b, c = mod1(a + 1, 3), mod1(a + 2, 3)
    ω = [2π / internal(ctx.units, λ, Length()) for λ in m.wavelengths]
    across = Tuple(t for t in 1:3 if t != a)               # the plane's axes, in index order
    sizes = Tuple(nsites(grid.axes[t]) for t in across)
    # E_b sits at half nodes along b and at nodes along c; E_c the other way round.
    width(t, k, half) = half ? (k ≤ ncells(grid.axes[t]) ? grid.axes[t].widths[k] : 0.0) : dual_width(grid.axes[t], k)
    area(halfaxis) = [width(across[1], u, across[1] == halfaxis) * width(across[2], v, across[2] == halfaxis)
                      for u in 1:sizes[1], v in 1:sizes[2]]
    dft() = device_zeros(backend, Complex{Tacc}, length(ω), sizes...)
    return FluxSpectrumState(a, flux_node(m, grid), to_device(backend, Tacc.(ω)), dft(), dft(), dft(), dft(),
                             area(b), area(c), plane_dft!(backend))
end

@kernel function plane_dft!(Ẽb, Ẽc, H̃b, H̃c, @Const(ω), @Const(E), @Const(H), a, i, t, dt)
    f, u, v = @index(Global, NTuple)
    b, c = mod1(a + 1, 3), mod1(a + 2, 3)
    I = place(a, i, u, v)
    I⁻ = place(a, i - 1, u, v)
    @inbounds begin
        e_phase = cis(ω[f] * t) * dt
        h_phase = cis(ω[f] * (t - dt / 2)) * dt
        Ẽb[f, u, v] += E[I..., b] * e_phase
        Ẽc[f, u, v] += E[I..., c] * e_phase
        H̃b[f, u, v] += (H[I⁻..., b] + H[I..., b]) / 2 * h_phase
        H̃c[f, u, v] += (H[I⁻..., c] + H[I..., c]) / 2 * h_phase
    end
end

function sample!(s::FluxSpectrumState, ws)
    s.accumulate!(s.Eb, s.Ec, s.Hb, s.Hc, s.ω, ws.E, ws.H, s.axis, s.node, ws.t, ws.grid.dt;
                  ndrange = size(s.Eb))
    return nothing
end

function result(s::FluxSpectrumState, ws::YeeWorkspace{N}) where {N}
    u = ws.units
    T₀ = unit_scale(u, Time())
    scale = unit_scale(u, ElectricField()) * T₀ * unit_scale(u, MagneticField()) * T₀ * unit_scale(u, Length())^(N - 1)
    Eb, Ec, Hb, Hc = Array(s.Eb), Array(s.Ec), Array(s.Hb), Array(s.Hc)
    flux = map(axes(Eb, 1)) do f
        F = 0.0
        for v in axes(Eb, 3), w in axes(Eb, 2)
            F += real(Eb[f, w, v] * conj(Hc[f, w, v])) * s.weight_bc[w, v] -
                 real(Ec[f, w, v] * conj(Hb[f, w, v])) * s.weight_cb[w, v]
        end
        F * scale
    end
    λ = [si(u, 2π / ω, Length()) for ω in Array(s.ω)]
    return (; wavelength = λ, flux)
end
