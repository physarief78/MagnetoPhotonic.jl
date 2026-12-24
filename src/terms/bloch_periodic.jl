@doc raw"""
    BlochPeriodic(; x, y, z)
    BlochPeriodic(wave::PlaneWave, axes...; index = 1)

Periodic boundaries for fields that change their phase from one cell to the next: along each axis a
given by its keyword, with the size L_a of the scene,

```math
\mathbf E(\mathbf r + L_a \hat{\mathbf a}) = e^{i k_a L_a}\, \mathbf E(\mathbf r), \qquad
\mathbf H(\mathbf r + L_a \hat{\mathbf a}) = e^{i k_a L_a}\, \mathbf H(\mathbf r) .
```

The keywords are the components k_a (rad/m) of the Bloch wavevector. The second form takes them from
a [`PlaneWave`](@ref) in a medium of the refractive `index`, k = 2π `index`/λ **d̂**, for the axes that the
wave crosses at an angle:

```julia
wave = PlaneWave(wavelength = 600e-9, duration = 40e-15, direction = (sind(30), 0, cosd(30)), polarization = :y)
MaxwellModel(scene; terms, sources = (HuygensSurfaceSource(wave; position = 0.4e-6, axis = :z),),
             boundaries = (BlochPeriodic(wave, :x), Periodic(:y), CPML(thickness = 300e-9)))
```

Shapes repeat as with [`Periodic`](@ref), which is the same with k = 0 and real fields. An oblique lattice
fits in as its rectangular supercell.

The fields are complex, and the real part is the physical field. Sources drive them with e^(−iω₀t) in
place of cos ω₀t. [`FieldTrace`](@ref) and `fields` return the complex values. A [`FluxSpectrum`](@ref) gives
the spectrum of the physical field, and an [`EnergyLedger`](@ref) its energies averaged over the phase of
the source. A run takes twice the memory and about twice the time of one with real fields.

Sources are [`HuygensSurfaceSource`](@ref) and [`PointDipole`](@ref); a dipole stands for a whole lattice of
them with the phases of k. Guided modes, their ports and [`SheetFilmGSTC`](@ref) do not take
Bloch-periodic boundaries; use a [`VolumetricFilm`](@ref) for thin films.
"""
struct BlochPeriodic <: AbstractTerm
    axes::Vector{Int}
    wavevector::Vector{Float64}         # rad/m, one component per axis in `axes`
end

function BlochPeriodic(; axes...)
    isempty(axes) && throw(ArgumentError("give BlochPeriodic the wavevector along at least one axis, for example x = 2e6"))
    chosen = sort!([axis_index(a) => to_si(k, Wavenumber()) for (a, k) in axes]; by = first)
    all(p -> isfinite(last(p)), chosen) || throw(ArgumentError("the wavevector of BlochPeriodic must be finite"))
    return BlochPeriodic(first.(chosen), last.(chosen))
end

function BlochPeriodic(wave::PlaneWave, axes::Symbol...; index = 1)
    isempty(axes) && throw(ArgumentError("name the periodic axes of BlochPeriodic, for example BlochPeriodic(wave, :x)"))
    return BlochPeriodic(; (a => 2π * index / wave.wavelength * wave.direction[axis_index(a)] for a in axes)...)
end

acts_on(::BlochPeriodic) = (HStep(), EStep())

"The `BlochPeriodic` of a model, or nothing."
function bloch_term(model)
    i = findfirst(t -> t isa BlochPeriodic, all_terms(model))
    return i === nothing ? nothing : all_terms(model)[i]
end

"The Bloch wavevector of a model in internal units; zero along the other axes."
function bloch_vector(model, units)
    b = bloch_term(model)
    b === nothing && return (0.0, 0.0, 0.0)
    return ntuple(a -> (i = findfirst(==(a), b.axes); i === nothing ? 0.0 : internal(units, b.wavevector[i], Wavenumber())), 3)
end

function check_bloch(p::BlochPeriodic, model, D)
    all(≤(D), p.axes) || throw(ArgumentError("BlochPeriodic along an axis that a $(D)D scene does not have"))
    count(t -> t isa BlochPeriodic, all_terms(model)) == 1 || throw(ArgumentError(
        "a model takes one BlochPeriodic: give it all axes, as in BlochPeriodic(x = kx, y = ky)"))
    for t in all_terms(model)
        t isa Periodic && any(in(p.axes), t.axes) && throw(ArgumentError(
            "the axis :$(AXIS_NAMES[first(intersect(p.axes, t.axes))]) has both Periodic and BlochPeriodic boundaries"))
        t isa PlaneWavePulse && throw(ArgumentError(
            "a PlaneWavePulse drives real fields only: with BlochPeriodic use HuygensSurfaceSource(PlaneWave(…); …)"))
    end
    any(t -> t isa ModeSource, all_terms(model)) || any(m -> m isa SParameterMonitor, model.monitors) || return nothing
    throw(ArgumentError("guided modes are real fields: a ModeSource and an SParameterMonitor do not take BlochPeriodic boundaries"))
end
validate_term(p::BlochPeriodic, model, ::YeeGrid{N}) where {N} = check_bloch(p, model, N)

# ---------------------------------------------------------------------------------------
# Complex fields.

"The numbers that hold the fields of a model on a Yee grid: complex with a [`BlochPeriodic`](@ref)."
field_number(model, precision) = bloch_term(model) === nothing ? field_type(precision) : Complex{field_type(precision)}
field_number(ctx) = field_number(ctx.model, ctx.precision)

"""
    mean_product(a, b)

a b for real fields. For complex ones Re(a* b)/2, the mean of the product of their real parts over the
phase of the source: every energy and power is a sum of such products.
"""
@inline mean_product(a::Real, b::Real) = a * b
@inline mean_product(a::Complex, b::Complex) = real(conj(a) * b) / 2

"The fields one period further along an axis: complex fields times w = e^{ikL}; real ones repeat."
@inline shifted(x::Real, w) = x
@inline shifted(x::Complex, w) = oftype(x, w * x)

"An array of fields on the host in double precision."
host64(A::AbstractArray{<:Real}) = Float64.(Array(A))
host64(A::AbstractArray{<:Complex}) = ComplexF64.(Array(A))

# =======================================================================================
# Yee grid. The curl kernels of LinearMaxwell wrap around a periodic axis with N cells: they take
# E at node 1 for E at node N + 1, and H in cell N for H in cell 0. This term adds what the phase
# w = e^{ikL} changes there,
#
#     E_{N+1} − E_1 = (w − 1) E_1,        H_0 − H_N = (w* − 1) H_N .

struct BlochEnd{T}
    axis::Int
    cells::Int
    c_H::Complex{T}          # (w − 1) Δt/Δ of the last cell
    c_E::Complex{T}          # (w* − 1) Δt/Δ* at node 1
end

struct BlochPeriodicState{E<:Tuple,K1,K2}
    ends::E
    wrap_H!::K1
    wrap_E!::K2
end

function instantiate_term(p::BlochPeriodic, grid::YeeGrid, ctx)
    T, dt = field_type(ctx.precision), grid.dt
    ends = Tuple(map(p.axes) do a
        ax = grid.axes[a]
        BlochEnd{T}(a, ncells(ax), (ax.wrap - 1) * dt / ax.widths[end], (conj(ax.wrap) - 1) * dt / dual_width(ax, 1))
    end)
    return BlochPeriodicState(ends, bloch_wrap_H!(ctx.backend), bloch_wrap_E!(ctx.backend))
end

# ∂ₜH_b = … + ∂_a E_c and ∂ₜH_c = … − ∂_a E_b for the cyclic axes (a, b, c). E is zero on walls and in
# the padding of the arrays.
@kernel function bloch_wrap_H!(H, @Const(E), a, N, c_H)
    u, v = @index(Global, NTuple)
    b, c = mod1(a + 1, 3), mod1(a + 2, 3)
    I, I₁ = place(a, N, u, v), place(a, 1, u, v)
    @inbounds begin
        H[I..., b] += c_H * E[I₁..., c]
        H[I..., c] -= c_H * E[I₁..., b]
    end
end

# ε∞ ∂ₜE_b = … − ∂_a H_c and ε∞ ∂ₜE_c = … + ∂_a H_b.
@kernel function bloch_wrap_E!(E, @Const(H), @Const(class), @Const(inv_eps), a, N, c_E, n, periodic)
    u, v = @index(Global, NTuple)
    b, c = mod1(a + 1, 3), mod1(a + 2, 3)
    I, I₀ = place(a, 1, u, v), place(a, N, u, v)
    @inbounds begin
        is_active_E(b, I, n, periodic) && (E[I..., b] += inv_eps[class[I..., b]] * c_E * H[I₀..., c])
        is_active_E(c, I, n, periodic) && (E[I..., c] -= inv_eps[class[I..., c]] * c_E * H[I₀..., b])
    end
end

function apply_term!(s::BlochPeriodicState, ws, ::HStep, info)
    foreach(e -> s.wrap_H!(ws.H, ws.E, e.axis, e.cells, e.c_H; ndrange = plane_size(ws.H, e.axis)), s.ends)
    return nothing
end

function apply_term!(s::BlochPeriodicState, ws, ::EStep, info)
    m, n, periodic = ws.material, ncells(ws.grid), periodic_axes(ws.grid)
    foreach(s.ends) do e
        s.wrap_E!(ws.E, ws.H, m.class, m.inv_eps, e.axis, e.cells, e.c_E, n, periodic; ndrange = plane_size(ws.E, e.axis))
    end
    return nothing
end

# A part of the curl, whose energy LinearMaxwell reports.
changes_inside(::BlochPeriodicState, box) = false
