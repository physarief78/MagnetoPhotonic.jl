@doc raw"""
    ModeSource(port; wavelength, duration, mode = 1, power = 1.0, delay = 6duration)

Launches a pulse of one guided mode at a [`ModePort`](@ref), towards the device. With β(ω) and
the fields **e**(ω), **h**(ω) of the mode across the guide, normalized to a power of 1, the
incident field in the plane of the port is

```math
\mathbf E_\mathrm{inc}(t) = \mathrm{Re} \int \frac{dω}{2π}\, \tilde A(ω)\, \mathbf e(ω)\, e^{-iω(t - t_0)}, \qquad
\tilde A(ω) = \sqrt{P}\, σ \sqrt{2π}\; e^{-(ω - ω_0)^2 σ^2 / 2} ,
```

with the same expression in **h** for H, where ω₀ = 2πc₀/`wavelength`, σ = `duration`/(2√ln 2)
(`duration` is the full width at half maximum of the power), P = `power` is the mean power at the peak
of the pulse (W, or W/m in 2D) and t₀ = `delay` (s). The profile varies with the frequency, so the
entire band of the pulse enters the guide and little of it is radiated or reflected.

The total field lies on the side of the device, whereas only returning light is present behind the port. The
source is the equivalent of a [`HuygensSurfaceSource`](@ref) for guided modes. It likewise reports its work,
which an [`EnergyLedger`](@ref) includes in its balance, and on a Yee grid it launches a wave of the grid
itself, that is, a mode with the profile and the velocity that the grid assigns to it.
"""
struct ModeSource <: AbstractTerm
    port::ModePort
    mode::Int
    wavelength::Float64
    duration::Float64
    power::Float64
    delay::Float64
end

function ModeSource(port::ModePort; wavelength, duration, mode = 1, power = 1.0, delay = nothing)
    1 ≤ mode ≤ port.modes || throw(ArgumentError("mode $mode is not among the $(port.modes) of the $port; raise its `modes`"))
    power > 0 || throw(ArgumentError("the power of a ModeSource must be positive; got $power"))
    τ = to_si(duration, Time())
    return ModeSource(port, Int(mode), to_si(wavelength, Length()), τ, Float64(power), delay === nothing ? 6τ : to_si(delay, Time()))
end

acts_on(::ModeSource) = (HStep(), EStep(), EndStep())
reports_energy(::ModeSource) = true

"The frequencies at which a ModeSource computes its mode, over a band of ± MODE_BAND/σ around ω₀."
const MODE_FREQUENCIES = 7
const MODE_BAND = 3.2

"The shortest and the longest wavelength (m) in the band for which a ModeSource computes its mode."
function source_band(p::ModeSource)
    ω₀, half = 2π * c₀ / p.wavelength, MODE_BAND * 2 * sqrt(log(2)) / p.duration
    return 2π * c₀ / (ω₀ + half), 2π * c₀ / (ω₀ - half)
end

function validate_term(p::ModeSource, model, grid)
    σ, ω₀ = p.duration / (2 * sqrt(log(2))), 2π * c₀ / p.wavelength
    MODE_BAND / σ ≤ 0.5ω₀ || throw(ArgumentError(
        "a pulse of $(format_time(p.duration)) has too wide a band for a ModeSource at $(format_length(p.wavelength)): " *
        "make it at least $(format_time(2 * sqrt(log(2)) * MODE_BAND / 0.5ω₀)) long"))
    return nothing
end

"The pulse (A, ω₀, σ, t₀) of a source at a port of a D-dimensional scene, in internal units, and its modes over the band."
function launched_modes(p::ModeSource, s::PortSection, u, D)
    σ, ω₀, t₀ = internal(u, p.duration, Time()) / (2 * sqrt(log(2))), 2π / internal(u, p.wavelength, Length()), internal(u, p.delay, Time())
    warn_early_pulse(t₀ / σ, "ModeSource")
    band = ModeBand(s, band_frequencies(range(ω₀ - MODE_BAND / σ, ω₀ + MODE_BAND / σ, 2MODE_FREQUENCIES), MODE_FREQUENCIES), p.port.direction)
    warn_unconfined(s, band(p.mode, ω₀))
    A = sqrt(p.power / (unit_scale(u, ElectricField()) * unit_scale(u, MagneticField()) * unit_scale(u, Length())^(D - 1)))
    return (; A, ω₀, σ, t₀), band
end

# ---------------------------------------------------------------------------------------
# Yee grid: the plane of the port is the surface of a HuygensSurfaceSource, with the fields of the mode at
# the places where the updates of the grid take them.

struct ModeSourceYeeState{H<:HuygensYeeState}
    surface::H
    section::YeePortSection
    pulse::NamedTuple{(:A, :ω₀, :σ, :t₀),NTuple{4,Float64}}
    band::ModeBand
    mode::Int
    index::ComplexF64                # effective index at the wavelength of the source
end

function instantiate_term(p::ModeSource, grid::YeeGrid{D}, ctx) where {D}
    near = port_context(p.port, grid, ctx)
    s = YeePortSection(p.port, near)
    pulse, band = launched_modes(p, s, ctx.units, D)
    sites(field) = SurfaceSites(s, ω -> band(p.mode, ω), pulse, near, field, ctx)
    present = pulse.t₀ .+ (-1, 1) .* WAVE_SPAN .* pulse.σ
    surface = HuygensYeeState(sites(:H), sites(:E), WavePulse(pulse.ω₀, pulse.σ, pulse.t₀), (present[1] - grid.dt, present[2]),
                              add_wave!(ctx.backend), surface_work!(ctx.backend))
    return ModeSourceYeeState(surface, s, pulse, band, p.mode, band(p.mode, pulse.ω₀).β / pulse.ω₀)
end

"The sites of `field` that a source at a port corrects, for the pulse of a guided mode with the fields `mode(ω)`."
function SurfaceSites(s::YeePortSection, mode, pulse, near, field, ctx)
    (; port, node, range) = s
    grid = whole(near.grid::YeeGrid)
    a, forward = port.axis, port.direction > 0
    # The device side of the port: only the plane of the port counts as a face.
    lo(t) = t == a ? (forward ? node : 1) : first(range[place_across(s, t)])
    hi(t) = t == a ? (forward ? nsites(grid.axes[t]) : node) : last(range[place_across(s, t)])
    around(t) = t != a && !s.closed[place_across(s, t)]
    box = BalanceBox(ntuple(lo, 3), ntuple(hi, 3), ntuple(around, 3), ntuple(t -> t == a ? (!forward, forward) : (true, true), 3))
    sites, patches = surface_patches(grid, box, field, 1.0)
    ε = field === :E ? near.material.eps_inf[Int.(Array(near.material.class)[relocated(sites, grid, near.grid)[2]])] : ones(length(sites))
    function values(ω)
        m, C = mode(ω), zeros(ComplexF64, length(sites))
        other = field === :E ? m.H .* outside(s, m.β) : m.E          # what the updates take from across the surface
        for q in patches
            C[q.index] .+= q.coef .* view(reshape(view(other, :, q.m, 1), length.(range)), axes(q.site)...)
        end
        return C ./ ε
    end
    place = CartesianIndices((array_size(grid)..., 3))
    volume = [(I = place[k]; site_volume(grid, field, I[4], Tuple(I)[1:3])) for k in sites]
    # The fields of a band are polynomials of ω, which the first rule takes exactly.
    b = pulse_terms(values, pulse, pulse_tolerance(field_type(ctx.precision)); rules = (8,))
    return SurfaceSites(sites, zeros(length(sites)), b, volume .* ε, ctx)
end

apply_term!(s::ModeSourceYeeState, ws, phase, info) = apply_term!(s.surface, ws, phase, info)
refresh_term!(s::ModeSourceYeeState, ws) = refresh_term!(s.surface, ws)
term_energetics(s::ModeSourceYeeState, ws, box) = term_energetics(s.surface, ws, box)

# ---------------------------------------------------------------------------------------
# On a DG mesh the integral over ω is done in closed form. It is exact for a mode whose profile is a polynomial Σ_m c_m u^m of
# u = (ω − ω₀) σ. With T = (t − t₀)/σ and the Hermite polynomials He_m,
#
#     E_inc = √P e^{−T²/2} Σ_m He_m(T) Re[(−i)^m c_m e^{−iω₀(t − t₀)}],
#
# a sum of real profiles, Re c_m and Im c_m, times real functions of time.

"A pulse in time: which of its real functions the source uses, given as (m, part)."
struct ModeSignals{J}
    terms::NTuple{J,Tuple{Int,Int}}
    A::Float64
    ω₀::Float64
    σ::Float64
    t₀::Float64
end

"The value at the time t of the function that multiplies Re c_m (part 0) and Im c_m (part 1), for each term."
@inline function signals(s::ModeSignals{J}, t, ::Type{T}) where {J,T}
    x = (t - s.t₀) / s.σ
    g = s.A * exp(-x^2 / 2)
    sinφ, cosφ = sincos(s.ω₀ * (t - s.t₀))
    return ntuple(Val(J)) do j
        m, part = @inbounds s.terms[j]
        # cos and sin of φ + mπ/2
        k = (m + 3part) & 3
        wave = k == 0 ? cosφ : k == 1 ? -sinφ : k == 2 ? -cosφ : sinφ
        T(g * hermite(m, x) * wave)
    end
end

"He_m(x) = x He_{m−1}(x) − (m − 1) He_{m−2}(x)."
@inline function hermite(m, x)
    a, b = one(x), zero(x)
    for k in 1:m
        a, b = x * a - (k - 1) * b, a
    end
    return a
end

# ---------------------------------------------------------------------------------------
# Nodal DGTD: as for a PlaneWavePulse, the elements on the two sides of the port see the
# incident field as a jump, +U_inc on the side of the device and −U_inc behind it, and so do
# the film elements that the port cuts. What the jumps add to the rates of the nodes is
# computed once, for each function of time.

"""
    jump_rates(m, k, f, Δ) -> rates

What a jump Δ of the six components (face nodes × 6) at face f of element k adds to ∂ₜE and ∂ₜH
at its nodes (nodes × components): the upwind flux, lifted into the element as `LinearMaxwell`
does.
"""
function jump_rates(m::AbstractDGMesh{D}, k, f, Δ) where {D}
    (; ref) = m
    c, Nfp, Nfq = m.curved_id[k], nface_nodes(ref), length(face_weights(ref))
    if c == 0
        n = D == 2 ? (m.nx[f, k], m.ny[f, k], 0.0) : ntuple(a -> m.face_n[a, f, k], 3)
        rates = ref.lift[:, (f - 1) * Nfp + 1:f * Nfp] * upwind_rows(fill(n, Nfp), fill(m.fscale[f, k], Nfp), face_impedance(m, k, f), Δ)
    else
        points = (f - 1) * Nfq + 1:f * Nfq
        n = [ntuple(a -> a ≤ D ? m.nq[a, p, c] : 0.0, 3) for p in points]
        rates = adjusted_mass_inverse(m, c, ref.liftq[:, points] * upwind_rows(n, m.sJq[points, c], face_impedance(m, k, f), ref.Vf * Δ))
    end
    rates[:, 1:3] ./= m.media[m.medium[k]].eps_inf
    return D == 2 ? rates[:, [1, 2, 6]] : rates
end
adjusted_mass_inverse(m::DGMesh, c, r) = m.Wk[:, :, c] * r
adjusted_mass_inverse(m::DGMesh3D, c, r) = m.ref.Pq * (m.invJq[:, c] .* (m.ref.Vq * r))

"The same for edge s of film element e, in the frame of the film. The rates of E carry the factor ε∞, as in `film_stage!`."
function jump_rates(f::FilmMesh, e, s, Δ)
    Ne = nedge_nodes(f)
    n = (0.0, f.edge_normal[1, s, e], f.edge_normal[2, s, e])
    return f.ref.lift[:, (s - 1) * Ne + 1:s * Ne] * upwind_rows(fill(n, Ne), fill(f.edge_scale[s, e], Ne), edge_impedance(f, e, s), Δ)
end

"The upwind corrections times the size sJ at points with the normals n, from the jumps Δ (points × 6)."
upwind_rows(n, sJ, impedance, Δ) =
    reduce(vcat, (collect(sJ[i] .* upwind_3d(n[i]..., impedance..., Δ[i, :]...))' for i in axes(Δ, 1)))

"""
    PortJumps(faces, jump, rates, (K, corners), signals, T, backend)

What a `ModeSource` adds to the elements of a list of `faces`, given as (element, face), of K
elements with `corners` faces each. The jumps U_inc at face i are `jump[:, :, :, i]` (nodes × 6 ×
functions of time) and `rates(k, f, Δ)` is what a jump adds to the nodes of an element.

- `slot`: the position of each element among those in the list, or 0;
- `rates`: what the source adds to their nodes, nodes × components × functions × slots;
- `face`: the position of each face in `jump`, corners × slots, or 0;
- `jump`, `signals`: the incident field on the faces, and its functions of time.
"""
struct PortJumps{I,F,A,G<:ModeSignals}
    slot::I
    rates::A
    face::F
    jump::A
    signals::G
end
Adapt.@adapt_structure PortJumps

function PortJumps(faces, jump, rates, (K, corners), signals, T, backend)
    elements = sort!(unique(k for (k, _) in faces))
    slot, face = zeros(Int32, K), zeros(Int32, corners, length(elements))
    slot[elements] = eachindex(elements)
    parts = [[rates(k, f, view(jump, :, :, j, i)) for j in axes(jump, 3)] for (i, (k, f)) in enumerate(faces)]
    total = zeros((isempty(parts) ? (1, 6) : size(parts[1][1]))..., size(jump, 3), length(elements))
    for (i, (k, f)) in enumerate(faces)
        face[f, slot[k]] = i
        for j in axes(jump, 3)
            total[:, :, j, slot[k]] .+= parts[i][j]
        end
    end
    dev(x) = to_device(backend, T.(x))
    return PortJumps(to_device(backend, slot), dev(total), to_device(backend, face), dev(jump), signals)
end

struct ModeSourceDGState{L,I,V<:PortJumps,W<:Union{Nothing,PortJumps},K}
    layout::L
    elements::I                      # those with a face on the port
    elements_host::Vector{Int32}
    jumps::V                         # what the source adds to them
    film::W                          # and to the film elements: slot e for the mean across film element e, e + F for the slope
    mode::Int
    index::ComplexF64                # effective index at the wavelength of the source
    profile::Array{Float64,4}        # the incident field on the items of the port, nodes × 6 × functions × items (host)
    section::DGPortSection
    starts_stage::Base.RefValue{Bool}
    add!::K
end

function instantiate_term(p::ModeSource, m::AbstractDGMesh{D}, ctx) where {D}
    T, backend, u = field_type(ctx.precision), ctx.backend, ctx.units
    section = DGPortSection(p.port, whole(m), ctx)
    (; A, ω₀, σ, t₀), band = launched_modes(p, section, u, D)
    terms, profile = mode_profile(band, p.mode, ω₀, σ, p.port.axis)
    signals = ModeSignals(terms, A, ω₀, σ, t₀)

    # First the faces of the port seen from the device, then those seen from behind it.
    (; faces, inner, order, film) = section
    n = length(faces)
    jump = zeros(nface_nodes(m.ref), 6, length(terms), 2n)
    for j in 1:n
        jump[:, :, :, j] = profile[order[:, j], :, :, j]
        jump[:, :, :, n + j] = -profile[:, :, :, j]
    end
    rates(k, f, Δ) = padded(jump_rates(m, k, f, Δ), m.npad)
    all_faces = [inner; faces]
    jumps = PortJumps(own_faces(m, all_faces), jump[:, :, :, own_places(m, all_faces)], rates, (nelements(m), D + 1), signals, T, backend)
    elements = Int32.(findall(>(0), Array(jumps.slot)))
    return ModeSourceDGState(dg_layout(backend), to_device(backend, elements), elements, jumps,
                             film === nothing ? nothing : film_jumps(film, something(m.film), view(profile, :, :, :, n+1:size(profile, 4)), signals, T, backend),
                             p.mode, band(p.mode, ω₀).β / ω₀, profile, section, Ref(false), dg_mode_rates!(backend))
end

"The [`PortJumps`](@ref) of the film elements that a port cuts, from the incident field on its film items."
function film_jumps(p::PortFilm, f::FilmMesh, profile, signals, T, backend)
    n, F, Ne = length(p.edges), length(f), nedge_nodes(f)
    columns = [mod1(f.axis + c - 1, 3) + shift for shift in (0, 3) for c in 1:3]     # of (E₁, E₂, E₃, H₁, H₂, H₃) in the frame of the film
    faces, jump = NTuple{2,Int}[], zeros(Ne, 6, size(profile, 3), 4n)
    for (list, sign, order) in ((p.inner, 1, p.order), (p.edges, -1, repeat(1:Ne, 1, n))), part in 0:1, (j, (e, s)) in enumerate(list)
        push!(faces, (e + part * F, s))
        jump[:, :, :, length(faces)] = sign .* profile[order[:, j], columns, :, part * n + j]
    end
    return PortJumps(faces, jump, (k, s, Δ) -> jump_rates(f, mod1(k, F), s, Δ), (2F, size(f.edge_scale, 1)), signals, T, backend)
end

"""
    mode_profile(band, mode, ω₀, σ, axis) -> (terms, profile)

The coefficients Re c_m and Im c_m of a mode that are not negligible: their (m, part), and E and
H across the guide on the items of the port. The components along it do not enter the flux.
"""
function mode_profile(band::ModeBand, mode, ω₀, σ, axis)
    fields = [cat(b[mode].E, b[mode].H; dims = 2) for b in band.modes]
    foreach(x -> x[:, [axis, axis + 3], :] .= 0, fields)
    powers = inv([((ω - ω₀) * σ)^m for ω in band.ω, m in 0:length(band.ω)-1])
    c = [sum(powers[m, k] .* fields[k] for k in eachindex(fields)) for m in eachindex(fields)]
    parts = [((m - 1, part), part == 0 ? real(c[m]) : imag(c[m])) for m in eachindex(c) for part in 0:1]
    largest = maximum(norm(x) for (_, x) in parts)
    kept = [p for p in parts if norm(last(p)) > 1e-12 * largest]
    return Tuple(first.(kept)), permutedims(stack(last.(kept)), (1, 2, 4, 3))
end

dg_active_elements(s::ModeSourceDGState, K::Int) = s.elements_host
supports_starts_stage(::ModeSourceDGState) = true
set_starts_stage!(s::ModeSourceDGState, flag::Bool) = (s.starts_stage[] = flag; nothing)

# CPU: the element kernels of LinearMaxwell add the rates of their element.
dg_local(s::ModeSourceDGState{ElementKernels}) = s.jumps
incident_view(s::ModeSourceDGState) = s.jumps

@inline function local_rates!(v::PortJumps, fx, fy, fH, q, k, ie, a, b, dt, t, vp::Val)
    e = Int(@inbounds v.slot[k])
    e == 0 || add_mode_rates!((fx, fy, fH), v.rates, signals(v.signals, t, typeof(a)), 1, e, vp)
    return nothing
end

@inline function local_rates_3d!(v::PortJumps, f1, f2, f3, f4, f5, f6, q, k, ie, a, b, dt, t, vp::Val)
    e = Int(@inbounds v.slot[k])
    e == 0 || add_mode_rates!((f1, f2, f3, f4, f5, f6), v.rates, signals(v.signals, t, typeof(a)), 1, e, vp)
    return nothing
end

"Add the rates of element e of the source to the work arrays f of the components c, c + 1, …"
@inline add_mode_rates!(::Tuple{}, rates, g::NTuple{J}, c, e, ::Val{NP}) where {J,NP} = nothing
@inline function add_mode_rates!(f::Tuple, rates, g::NTuple{J}, c, e, vp::Val{NP}) where {J,NP}
    fc = first(f)
    @inbounds for j in 1:J
        gⱼ = g[j]
        @simd ivdep for i in 1:NP
            fc[i] = muladd(rates[i, c, j, e], gⱼ, fc[i])
        end
    end
    return add_mode_rates!(Base.tail(f), rates, g, c + 1, e, vp)
end

# GPU: one work-item per node.
@kernel function dg_mode_rates!(res, @Const(elements), @Const(rates), g::NTuple{J}, a, dt) where {J}
    i, c, e = @index(Global, NTuple)
    @inbounds begin
        r = zero(dt)
        for j in 1:J
            r = muladd(rates[i, c, j, e], g[j], r)
        end
        k = Int(elements[e])
        res[i, c, k] = iszero(a) ? dt * r : muladd(a, res[i, c, k], dt * r)
    end
end

function apply_term!(s::ModeSourceDGState{NodeKernels}, ws, ::RKStage, info)
    T = eltype(ws.q)
    s.add!(ws.res, s.elements, s.jumps.rates, signals(s.jumps.signals, info.t, T), s.starts_stage[] ? T(info.a) : one(T), T(info.dt);
           ndrange = (size(ws.q, 1), size(ws.q, 2), length(s.elements)))
    return nothing
end

# Films: the kernel of `SheetFilmGSTC` adds the rates, since each film element solves for its
# surface fields with all of them.

"What the `ModeSource`s add to the film elements, for each source whose port cuts a film."
film_sources(ctx) = Tuple(s.film for s in ctx.states if s isa ModeSourceDGState && s.film !== nothing)

"The slots, the rates and the present functions of time of the sources in the films."
film_drives(sources::Tuple, t, T) = map(v -> (; v.slot, v.rates, g = signals(v.signals, t, T)), sources)

@inline add_film_rates!(f, ::Tuple{}, e, F, ::Val{NF}) where {NF} = nothing
@inline function add_film_rates!(f, drives::Tuple, e, F, vf::Val{NF}) where {NF}
    (; slot, rates, g) = first(drives)
    @inbounds for part in 0:1
        l = Int(slot[e + part * F])
        l == 0 && continue
        for j in eachindex(g), c in 1:6
            @simd ivdep for i in 1:NF
                f[i, 6part + c] = muladd(rates[i, c, j, l], g[j], f[i, 6part + c])
            end
        end
    end
    return add_film_rates!(f, Base.tail(drives), e, F, vf)
end

@inline film_drive_at(::Tuple{}, i, e, F, part, c, ::Type{T}) where {T} = zero(T)
@inline function film_drive_at(drives::Tuple, i, e, F, part, c, ::Type{T}) where {T}
    (; slot, rates, g) = first(drives)
    acc = zero(T)
    @inbounds begin
        l = Int(slot[e + part * F])
        if l != 0
            for j in eachindex(g)
                acc = muladd(rates[i, c, j, l], g[j], acc)
            end
        end
    end
    return acc + film_drive_at(Base.tail(drives), i, e, F, part, c, T)
end

"The jump U_inc at node l of face f of element k (or at an edge of a film element), as six components."
@inline function incident_jump(v::PortJumps, k, f, l, t)
    T = eltype(v.jump)
    e = Int(@inbounds v.slot[k])
    zeros = ntuple(_ -> zero(T), Val(6))
    e == 0 && return zeros
    i = Int(@inbounds v.face[f, e])
    i == 0 && return zeros
    g = signals(v.signals, t, T)
    return ntuple(c -> sum(ntuple(j -> @inbounds(v.jump[l, c, j, i]) * g[j], Val(length(g)))), Val(6))
end
