# The waves that a HuygensSurfaceSource brings in, and their values at its surface.
#
# A wave is a pulse of monochromatic solutions u(r; ω) e^{−iωt}, of Maxwell's equations in a
# uniform medium or of the equations of a Yee grid. With x = (ω − ω₀)σ,
#
#     U(r, t) = A Re ∫ dx/√(2π) e^{−x²/2} u(r; ω) e^{−iω(t − t₀)} .
#
# Without the group delay s(r) of the pulse, c(x) = u(r; ω) e^{−i(ω − ω₀)s} varies slowly over
# its band. An expansion of c in Hermite polynomials turns the integral into a sum of Hermite
# functions ψ_m:
#
#     U(r, t) = Re[e^{−iω₀(t − t₀)} Σ_m b_m(r) ψ_m(T)],      T = (t − t₀ − s(r))/σ .
#
# The b_m are computed once, at each point of the surface. One term is exact for a plane wave
# in the continuum. On a Yee grid, where the velocity depends on the frequency, for an oblique
# wave in a periodic cell, where its direction does, and for a beam, whose divergence does, about
# ten terms reach rounding errors.

"A wave that a [`HuygensSurfaceSource`](@ref) brings in: a [`PlaneWave`](@ref) or a [`GaussianBeam`](@ref)."
abstract type IncidentWave end

@doc raw"""
    PlaneWave(; wavelength, duration, direction, polarization, amplitude = 1.0, delay = nothing, origin = nothing)

A plane-wave pulse in any direction, for a [`HuygensSurfaceSource`](@ref). In a medium of
index n it is

```math
\mathbf E_\mathrm{inc} = A\, e^{-τ^2/2σ^2}\, \mathrm{Re}\left[\hat{\mathbf p}\, e^{-iω_0 τ}\right], \qquad
τ = t - t_0 - n\, \hat{\mathbf d}·(\mathbf r - \mathbf r_0)/c_0, \qquad
\mathbf H_\mathrm{inc} = n\, \hat{\mathbf d} × \mathbf E_\mathrm{inc}/Z_0 ,
```

with ω₀ = 2πc₀/`wavelength`, σ = `duration`/(2√ln 2) (`duration` is the full width at half
maximum of the intensity) and A = `amplitude` (V/m).

- `direction` (**d̂**) is an axis, `:x`, or a vector of any length, `(cosd(30), sind(30))`.
- `polarization` (**p̂**) is an axis or a vector, and E lies along its component perpendicular to the
  direction. A complex vector produces elliptically polarized light: for propagation along x,
  `(0, 1, im)` is circular and rotates from y to z.
- The peak passes the point `origin` (**r**₀, m) at the time `delay` (t₀, s). By default, the origin
  is the point of the region that the wave reaches first, and the peak arrives there 6 durations after
  the start.
"""
struct PlaneWave <: IncidentWave
    wavelength::Float64
    duration::Float64
    direction::NTuple{3,Float64}
    polarization::NTuple{3,ComplexF64}
    amplitude::Float64
    delay::Union{Nothing,Float64}
    origin::Union{Nothing,Vector{Float64}}
end

function PlaneWave(; wavelength, duration, direction, polarization, amplitude = 1.0, delay = nothing, origin = nothing)
    d = unit_direction(direction)
    return PlaneWave(pulse_si(wavelength, duration)..., d, across(polarization, d), to_si(amplitude, ElectricField()),
                     delay === nothing ? nothing : to_si(delay, Time()), origin === nothing ? nothing : point_si(origin))
end

@doc raw"""
    GaussianBeam(; wavelength, duration, direction, polarization, waist, focus, amplitude = 1.0, delay = nothing)

A pulse focused to the radius `waist` (w₀, m) at the point `focus` (m), for a
[`HuygensSurfaceSource`](@ref). It is an exact solution of Maxwell's equations for any degree of
focusing, constructed as a sum of plane waves along the directions **k̂**,

```math
\mathbf E(\mathbf r; ω) ∝ \int dΩ\, (1 + \hat{\mathbf k}·\hat{\mathbf d})\, e^{\,k z_R (\hat{\mathbf k}·\hat{\mathbf d} - 1)}\,
\mathbf p(\hat{\mathbf k})\, e^{ik \hat{\mathbf k}·(\mathbf r - \mathbf r_f)}, \qquad z_R = k w_0^2/2 ,
```

where **p**(**k̂**) is the polarization rotated together with the wavevector from **d̂** to **k̂**. For a waist of
several wavelengths, this is the familiar Gaussian beam, whose E decreases as e^(−ρ²/w₀²) across the focus. The waist
is the same at all wavelengths of the pulse. In 2D, the beam is focused only in the plane of the scene.

`amplitude` (V/m) is that of E at the focus, which the peak passes at the time `delay` (s). By
default, the beam enters the region 6 durations after the start. The other parameters are
those of a [`PlaneWave`](@ref).
"""
struct GaussianBeam <: IncidentWave
    wavelength::Float64
    duration::Float64
    direction::NTuple{3,Float64}
    polarization::NTuple{3,ComplexF64}
    amplitude::Float64
    delay::Union{Nothing,Float64}
    waist::Float64
    focus::Vector{Float64}
end

function GaussianBeam(; wavelength, duration, direction, polarization, waist, focus, amplitude = 1.0, delay = nothing)
    d, w₀ = unit_direction(direction), to_si(waist, Length())
    isfinite(w₀) && w₀ > 0 || throw(ArgumentError("the waist of a GaussianBeam must be positive; got $waist"))
    return GaussianBeam(pulse_si(wavelength, duration)..., d, across(polarization, d), to_si(amplitude, ElectricField()),
                        delay === nothing ? nothing : to_si(delay, Time()), w₀, point_si(focus))
end

function pulse_si(wavelength, duration)
    λ, τ = to_si(wavelength, Length()), to_si(duration, Time())
    λ > 0 && τ > 0 && isfinite(λ) && isfinite(τ) || throw(ArgumentError("a pulse needs a positive wavelength and duration"))
    return λ, τ
end

"A vector given as an axis or by its first components, with three components."
vector3(::Type{T}, a::Symbol) where {T} = ntuple(b -> T(b == axis_index(a)), 3)
function vector3(::Type{T}, v) where {T}
    1 ≤ length(v) ≤ 3 && all(isfinite, v) || throw(ArgumentError("a direction or a polarization has 1 to 3 finite components; got $v"))
    return ntuple(a -> a ≤ length(v) ? T(v[a]) : zero(T), 3)
end

length3(v) = sqrt(sum(abs2, v))

function unit_direction(direction)
    d = vector3(Float64, direction)
    length3(d) > 0 || throw(ArgumentError("the direction of a wave cannot be zero"))
    return d ./ length3(d)
end

"The part of a polarization across the direction d, with the length 1."
function across(polarization, d)
    p = vector3(ComplexF64, polarization)
    e = p .- dot3(d, p) .* d
    length3(e) > 1e-6 * length3(p) || throw(ArgumentError("a wave cannot be polarized along its own direction"))
    return e ./ length3(e)
end

@doc raw"""
    incident_spectrum(wave, wavelengths; index = 1) -> Vector

The energy that a [`PlaneWave`](@ref) or a [`PlaneWavePulse`](@ref) in a medium of the given refractive `index` carries through
a unit area perpendicular to its direction, ``n|\tilde{\mathbf E}_\mathrm{inc}|^2/Z_0``, at the `wavelengths` (m) and in the
units of [`FluxSpectrum`](@ref) (V A s² per m²). A flux divided by this quantity is a cross section. For a
[`GaussianBeam`](@ref), it is the value at the focus.

Through a plane inclined at the angle θ to the wavefront, the energy is smaller by the factor cos θ.
In a [`BlochPeriodic`](@ref) cell, this angle depends on the wavelength λ: sin θ = k λ/(2πn) with the
wavevector k along the plane.
"""
function incident_spectrum(w::Union{IncidentWave,PlaneWavePulse}, wavelengths; index = 1)
    σ, ω₀ = w.duration / (2 * sqrt(log(2))), 2π * c₀ / w.wavelength
    linear = w isa PlaneWavePulse ? 1.0 : real(sum(w.polarization .^ 2))         # 0 for circular light
    return map(wavelengths) do λ
        ω = 2π * c₀ / to_si(λ, Length())
        a, b = exp(-(σ * (ω - ω₀))^2 / 2), exp(-(σ * (ω + ω₀))^2 / 2)
        index * (w.amplitude * σ)^2 * 2π / 4 * (a^2 + b^2 + 2linear * a * b) / Z₀
    end
end

# ---------------------------------------------------------------------------------------
# A wave in the medium around a region, in internal units.

"The region of the total field of a source (internal units): a box, or a plane if two of its faces coincide. It may span periodic axes."
struct BoxRegion
    lo::NTuple{3,Float64}
    hi::NTuple{3,Float64}
    spans::NTuple{3,Bool}
end

struct BallRegion
    centre::NTuple{3,Float64}
    radius::Float64
end

spanned_axes(r::BoxRegion) = r.spans
spanned_axes(::BallRegion) = (false, false, false)

"The point of a region that a wave along d reaches first."
entry_point(r::BoxRegion, d) = ntuple(a -> d[a] ≥ 0 ? r.lo[a] : r.hi[a], 3)
entry_point(r::BallRegion, d) = r.centre .- r.radius .* d

"The largest distance of a point of the region from x."
farthest(r::BoxRegion, x) = length3(max.(abs.(r.lo .- x), abs.(r.hi .- x)))
farthest(r::BallRegion, x) = length3(r.centre .- x) + r.radius

"""
    WaveInMedium

An [`IncidentWave`](@ref) in a uniform medium of index `n`, in internal units. Periodic axes that
the region spans fix the part `fixed` of its wavevector; the rest lies along the unit vector
`free`, so K(ω) = fixed + free √(n²ω² − |fixed|²).
"""
struct WaveInMedium{W<:IncidentWave}
    wave::W
    dimension::Int
    n::Float64
    fixed::NTuple{3,Float64}
    free::NTuple{3,Float64}
    A::Float64
    ω₀::Float64
    σ::Float64
    t₀::Float64
    r₀::NTuple{3,Float64}           # where the peak is at t₀
    entry::NTuple{3,Float64}        # where it enters the region
    waist::Float64                  # of a beam
    reach::Float64                  # the largest distance of the region from r₀
end

"The widest part of a pulse that may lie below the light line: how many σ⁻¹ its centre keeps from it."
const LIGHT_LINE_MARGIN = 5.0

"""
    WaveInMedium(wave, medium, region, bloch, size, units)

The wave in a `medium` around a `region` of a scene of the given `size`, whose periodic axes have
the Bloch wavevector `bloch` (both in internal units). Throws an `ArgumentError` where they do not agree.
"""
function WaveInMedium(wave::IncidentWave, medium::Medium, region, bloch, size::NTuple{D}, u) where {D}
    name, d, n = nameof(typeof(wave)), wave.direction, sqrt(medium.eps_inf)
    D == 1 && wave isa GaussianBeam && throw(ArgumentError("a GaussianBeam needs a scene with 2 or 3 dimensions"))
    any(a -> abs(d[a]) > 1e-12, D+1:3) && throw(ArgumentError(
        "the direction of the $name points out of the $(D)D scene"))
    ω₀, σ = 2π / internal(u, wave.wavelength, Length()), internal(u, wave.duration, Time()) / (2 * sqrt(log(2)))
    spans = spanned_axes(region)
    fixed = ntuple(3) do a
        a ≤ D && spans[a] || return 0.0
        k = n * ω₀ * d[a]
        k_cell = bloch[a] + 2π / size[a] * round((k - bloch[a]) * size[a] / 2π)       # the same phase from cell to cell
        abs(k - k_cell) ≤ 1e-6 * n * ω₀ || throw(ArgumentError(
            "the $name travels at an angle to the periodic axis :$(AXIS_NAMES[a]), whose fields do not repeat with the phase of the wave: " *
            "use BlochPeriodic($(AXIS_NAMES[a]) = $(k / unit_scale(u, Length()))) for this axis" *
            (wave isa PlaneWave ? ", or BlochPeriodic(wave, :$(AXIS_NAMES[a]))" : "")))
        k_cell
    end
    any(spans[1:D]) && wave isa GaussianBeam && throw(ArgumentError(
        "a GaussianBeam does not repeat along a periodic axis: give the source a box that ends inside the scene"))
    inward = ntuple(a -> spans[a] ? 0.0 : d[a], 3)
    length3(inward) > 1e-6 || throw(ArgumentError("the $name travels along the surface of its source and never enters"))
    free = inward ./ length3(inward)
    ω_line = length3(fixed) / n
    (ω₀ - ω_line) * σ ≥ LIGHT_LINE_MARGIN || throw(ArgumentError(
        "a pulse of $(format_time(wave.duration)) holds wavelengths that would travel along the surface: in a periodic cell the angle " *
        "changes with the wavelength. Make it at least $(format_time(LIGHT_LINE_MARGIN * 2 * sqrt(log(2)) / (ω₀ - ω_line) * unit_scale(u, Time()))) long"))
    entry = entry_point(region, free)
    place(r) = (length(r) == D || throw(ArgumentError("the origin or focus of a $name in a $(D)D scene needs $D coordinates"));
                ntuple(a -> a ≤ D ? internal(u, r[a], Length()) : 0.0, 3))
    r₀ = wave isa GaussianBeam ? place(wave.focus) : wave.origin === nothing ? entry : place(wave.origin)
    waist = wave isa GaussianBeam ? internal(u, wave.waist, Length()) : 0.0
    w(t₀) = WaveInMedium(wave, D, n, fixed, free, internal(u, wave.amplitude, ElectricField()), ω₀, σ, t₀, r₀, entry, waist, farthest(region, r₀))
    arrival = group_delay(w(0.0), entry)                          # of the peak in the region, for t₀ = 0
    t₀ = wave.delay === nothing ? 6 * internal(u, wave.duration, Time()) - arrival : internal(u, wave.delay, Time())
    warn_early_pulse((t₀ + arrival) / σ, "HuygensSurfaceSource")
    return w(t₀)
end

"The time that the pulse takes from its reference point to the point r."
function group_delay(w::WaveInMedium, r)
    k₀ = w.n * w.ω₀
    return w.n * k₀ / sqrt(k₀^2 - sum(abs2, w.fixed)) * dot3(w.free, r .- w.r₀)
end

"""
    turned_polarization(p, d, k̂)

The polarization p of a wave along d, turned along with its wavevector to the direction k̂:
p − (k̂ · p)(k̂ + d)/(1 + k̂ · d), across k̂ and as long as p.
"""
turned_polarization(p, d, k̂) = p .- dot3(k̂, p) / (1 + dot3(k̂, d)) .* (k̂ .+ d)

"""
    plane_waves(w, ω) -> (k̂, E)

The wave of amplitude 1 at the frequency ω as a sum of plane waves E e^{inω k̂·(r − r₀)}, for which
H = n k̂ × E. There is none below the light line of a periodic cell.
"""
function plane_waves(w::WaveInMedium{PlaneWave}, ω)
    (; direction, polarization) = w.wave
    all(iszero, w.fixed) && return [direction], [polarization]
    k, κ² = w.n * ω, (w.n * ω)^2 - sum(abs2, w.fixed)
    k > 0 && κ² > 0 || return NTuple{3,Float64}[], NTuple{3,ComplexF64}[]
    k̂ = (w.fixed .+ sqrt(κ²) .* w.free) ./ k
    return [k̂], [turned_polarization(polarization, direction, k̂)]
end

# A beam: the directions with a weight above e⁻³⁷ = 10⁻¹⁶, in rules that integrate the phases over
# the region to rounding errors.
function plane_waves(w::WaveInMedium{GaussianBeam}, ω)
    d, κ, kR = w.wave.direction, (w.n * ω * w.waist)^2 / 2, abs(w.n * ω) * w.reach          # κ = k z_R
    t₁, t₂ = beam_frame(d, w.dimension)
    trapezoid(N) = [(2π * (i - 1) / N, 2π / N) for i in 1:N]
    if w.dimension == 2
        N = ceil(Int, kR + 8cbrt(kR) + 9sqrt(κ) + 20)
        k̂ = [cos(φ) .* d .+ sin(φ) .* t₁ for (φ, _) in trapezoid(N)]
        weight = [exp(κ * (dot3(k, d) - 1)) for k in k̂]
    else
        x₀ = max(-1.0, 1 - 37 / κ)                                # cos θ of the widest angle
        sinθ = x₀ < 0 ? 1.0 : sqrt(1 - x₀^2)
        x, wx = gauss_jacobi(ceil(Int, kR * (sinθ + 1 - x₀) / 2 + 30), 0, 0)
        cosθ = @. (1 + x₀) / 2 + (1 - x₀) / 2 * x
        φs = trapezoid(ceil(Int, kR * sinθ + 8cbrt(kR * sinθ) + 20))
        k̂ = [c .* d .+ sqrt(1 - c^2) .* (cos(φ) .* t₁ .+ sin(φ) .* t₂) for c in cosθ, (φ, _) in φs]
        weight = [wx[i] * exp(κ * (cosθ[i] - 1)) for i in eachindex(cosθ), _ in φs]
    end
    E = [zero(ComplexF64) .* d for _ in k̂]
    for v in (t₁, t₂)                                             # E = v at the focus, for each of the two polarizations
        part = [f .* ((1 + dot3(k, d)) .* v .- dot3(k, v) .* (k .+ d)) for (k, f) in zip(k̂, weight)]
        E .= map((e, q) -> e .+ dot3(w.wave.polarization, v) / dot3(reduce((a, b) -> a .+ b, part), v) .* q, E, part)
    end
    return vec(k̂), vec(E)
end

"Two unit vectors across d; in 2D the first lies in the plane."
function beam_frame(d, dimension)
    F = dimension == 2 ? face_frame((d[1], d[2])) : face_frame(d)
    return Tuple(F[:, 2]), Tuple(F[:, 3])
end

"""
    wave_values(w, ω, r) -> Vector{NTuple{6,ComplexF64}}

(E, H) of the wave of amplitude 1 in the continuum, at the frequency ω and the points r.
"""
function wave_values(w::WaveInMedium, ω, r)
    k̂, E = plane_waves(w, ω)
    fields = map((k, e) -> (e..., (w.n .* cross3(k, e))...), k̂, E)
    return map(r) do x
        total = ntuple(_ -> 0.0im, 6)
        for (k, f) in zip(k̂, fields)
            total = total .+ cis(w.n * ω * dot3(k, x .- w.r₀)) .* f
        end
        total
    end
end

# In 3D the sum over the directions of a beam has the closed form of a source at a complex point,
# X = k(r − r_f) − iκ d̂ with κ = k z_R. For a polarization v,
#
#     E ∝ [f₀ − f₁ + i f₁ X·d̂] v − i f₁ (v·X) d̂ + f₂ (v·X) X,      f_n = j_n(z)/zⁿ, z² = X·X,
#
# and H = n times the same for d̂ × v.
function wave_values(w::WaveInMedium{GaussianBeam}, ω, r)
    w.dimension == 2 && return invoke(wave_values, Tuple{WaveInMedium,Any,Any}, w, ω, r)
    d, p, k = w.wave.direction, w.wave.polarization, w.n * ω
    κ = (k * w.waist)^2 / 2
    function field(v, x)
        X = k .* x .- (im * κ) .* d
        f₀, f₁, f₂ = scaled_bessel(sum(X .* X), κ)
        vX = dot3(v, X)
        return (f₀ - f₁ + im * f₁ * dot3(X, d)) .* v .- (im * f₁ * vX) .* d .+ (f₂ * vX) .* X
    end
    t₁, _ = beam_frame(d, 3)
    scale = 1 / dot3(field(t₁, (0.0, 0.0, 0.0)), t₁)
    return map(r) do x
        E, H = field(p, x .- w.r₀), field(cross3(d, p), x .- w.r₀)
        (scale .* E..., (scale * w.n) .* H...)
    end
end

"j_n(z)/zⁿ e^{−κ} for n = 0, 1, 2 and the spherical Bessel functions j_n, with z² = q."
function scaled_bessel(q, κ)
    if abs(q) < 1                                                 # Σ_k (−q/2)^k / (k! (2n + 2k + 1)!!)
        return ntuple(3) do i
            term = complex(exp(-κ) / (1, 3, 15)[i])
            total = term
            for k in 1:12
                term *= -q / (2k * (2i + 2k - 1))
                total += term
            end
            total
        end
    end
    z = sqrt(complex(q))
    a, b = exp(im * z - κ), exp(-im * z - κ)
    f₀ = (a - b) / (2im * z)
    f₁ = (f₀ - (a + b) / 2) / q
    return f₀, f₁, (3f₁ - f₀) / q
end

# ---------------------------------------------------------------------------------------
# The expansion in time.

"""
    hermite_rule(J) -> (x, Q)

The nodes x of the Gauss–Hermite rule with J points, and the matrix Q that takes the values of a
function there to its coefficients in Hermite polynomials: c(x) = Σ_m a_m ψ_m(x) e^{x²/2}, a = Q c.
"""
function hermite_rule(J)
    x = eigvals(SymTridiagonal(zeros(J), sqrt.((1:J-1) ./ 2)))
    ψ = zeros(J, J)
    for j in 1:J
        before, now = 0.0, π^(-1 / 4) * exp(-x[j]^2 / 2)
        for m in 1:J
            ψ[m, j] = now
            before, now = now, sqrt(2 / m) * x[j] * now - sqrt((m - 1) / m) * before
        end
    end
    return x, ψ .* exp.(-x' .^ 2 ./ 2) ./ sum(abs2, ψ; dims = 1)
end

"""
    pulse_terms(values, w, tolerance; rules = (8, 16, 32), warn = true) -> b

The coefficients b (terms × points) of a wave whose complex amplitudes u e^{−i(ω − ω₀)s} at the
frequency ω are the vector `values(ω)`. `w` has the amplitude A, the frequency ω₀ and the width σ of the
pulse. Terms below the `tolerance`, relative to the largest, are left out. The `rules` are tried in order
until one has enough points; a warning says when 32 are not enough.
"""
function pulse_terms(values, w, tolerance; rules = (8, 16, 32), warn = true)
    for J in rules
        x, Q = hermite_rule(J)
        c = stack(values(w.ω₀ + xⱼ / w.σ) for xⱼ in x)
        b = Matrix{ComplexF64}(w.A .* (-1.0im) .^ (0:J-1) .* Q) * transpose(c)
        largest = [maximum(abs, row; init = 0.0) for row in eachrow(b)]
        M = something(findlast(>(tolerance * maximum(largest)), largest), 1)
        rest = largest[M] / maximum(largest)
        warn && J == 32 && M > J - 2 && rest > 1e-6 && @warn "The HuygensSurfaceSource cuts its pulse off at $(@sprintf("%.0e", rest)) of its " *
            "field: so short a pulse spreads too much on its way through the region. Use a finer grid, a longer pulse or a smaller region."
        (M ≤ J - 2 || J == last(rules)) && return b[1:M, :]
    end
end

"What rounding leaves of the coefficients of a wave, computed in Float64, in fields of type T."
pulse_tolerance(::Type{T}) where {T} = max(eps(T) / 10, 1e-13)

"The pulse of a wave in time: its carrier frequency, its width and the time of its peak."
struct WavePulse
    ω₀::Float64
    σ::Float64
    t₀::Float64
end
WavePulse(w::WaveInMedium) = WavePulse(w.ω₀, w.σ, w.t₀)

"(t − t₀)/σ and the carrier e^{−iω₀(t − t₀)}, in numbers of type T."
@inline wave_phase(p::WavePulse, t, ::Type{T}) where {T} = T((t - p.t₀) / p.σ), Complex{T}(cis(-p.ω₀ * (t - p.t₀)))

"Beyond this distance from the peak, in units of σ, a wave counts as zero: e^{−13²/2} is still a normal Float32."
const WAVE_SPAN = 13

"""
    wave_sum(b, p, T, carrier, Val(C)) -> NTuple{C}

carrier × Σ_m b[c, m, p] ψ_m(T) for the C components c of a wave at the point p.
"""
@inline function wave_sum(b, p, T, carrier, ::Val{C}) where {C}
    S = ntuple(_ -> zero(carrier), Val(C))
    abs(T) < WAVE_SPAN || return S
    before, now = zero(T), oftype(T, π^(-1 / 4)) * exp(-T^2 / 2)
    @inbounds for m in 1:size(b, 2)
        S = S .+ now .* ntuple(c -> b[c, m, p], Val(C))
        before, now = now, sqrt(oftype(T, 2) / m) * T * now - sqrt(oftype(T, m - 1) / m) * before
    end
    return carrier .* S
end
