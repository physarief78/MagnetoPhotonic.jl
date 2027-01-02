@doc raw"""
    HuygensSurfaceSource(wave; box)
    HuygensSurfaceSource(wave; sphere)
    HuygensSurfaceSource(wave; position, axis = :x)

Introduces a [`PlaneWave`](@ref) or a [`GaussianBeam`](@ref) into a region of the scene through
the equivalent currents on its surface,

```math
\mathbf J_s = \hat{\mathbf n} × \mathbf H_\mathrm{inc}, \qquad \mathbf M_s = -\hat{\mathbf n} × \mathbf E_\mathrm{inc}
\qquad (\hat{\mathbf n}\ \text{into the region}).
```

These currents radiate the wave inside the region and nothing outside. The region contains the
total field, which is the sum of the incident and the scattered field, and the rest of the
scene contains only the scattered field. The region is

- a `box = (from, to)`: two opposite corners (m) with one coordinate per axis of the scene. Along a
  periodic axis the box may span the scene;
- a `sphere = (center, radius)` (m), in 2D a circle, with [`NodalDGTD`](@ref);
- or the part of the scene that the wave enters through the plane at `position` (m) on `axis`,
  towards either end of the axis. The other axes have to be periodic.

The surface has to lie in one medium without poles, of any refractive index, and outside absorbing
layers. On a DG mesh, the region consists of the elements whose centres lie in it, and its faces have to
be straight. On a Yee grid, the surface is moved to the nearest nodes. The incident wave is then a wave
of the grid itself, with the velocity that the grid assigns to it in each direction and at each
frequency, so an empty region leaks nothing beyond rounding errors.

A wave at an angle to a periodic axis requires [`BlochPeriodic`](@ref) along that axis. The cell
fixes the wavevector k along the axis, so each wavelength λ of the pulse travels at its own angle,
sin θ = k λ/(2πn), which equals that of the `direction` at the central wavelength. Long pulses are
advisable at large angles.

The source reports the work that it performs on the field, which an [`EnergyLedger`](@ref)
includes in its balance. [`incident_spectrum`](@ref) returns the energy carried by the wave.
"""
struct HuygensSurfaceSource{W<:IncidentWave} <: AbstractTerm
    wave::W
    position::Union{Nothing,Float64}
    axis::Int
    box::Union{Nothing,NTuple{2,Vector{Float64}}}
    sphere::Union{Nothing,Tuple{Vector{Float64},Float64}}
end

function HuygensSurfaceSource(wave::IncidentWave; position = nothing, axis::Symbol = :x, box = nothing, sphere = nothing)
    count(!isnothing, (position, box, sphere)) == 1 ||
        throw(ArgumentError("give a HuygensSurfaceSource one region: a box, a sphere or the position of a plane"))
    return HuygensSurfaceSource(wave, position === nothing ? nothing : to_si(position, Length()), axis_index(axis),
                                box_si(box), sphere_si(sphere))
end

acts_on(::HuygensSurfaceSource) = (HStep(), EStep(), EndStep())
reports_energy(::HuygensSurfaceSource) = true

"Whether the wave enters the region of a plane towards the high end of the axis."
enters_forward(p::HuygensSurfaceSource) = p.wave.direction[p.axis] > 0

"Check the region of a source in a D-dimensional scene with the given periodic axes."
function check_source_region(p::HuygensSurfaceSource, periodic::NTuple{D,Bool}) where {D}
    check_region(p, D)
    p.position === nothing && return nothing
    a = p.axis
    a ≤ D || throw(ArgumentError("a HuygensSurfaceSource on a plane along :$(AXIS_NAMES[a]) needs a scene with that axis"))
    periodic[a] && throw(ArgumentError(
        "the wave of the HuygensSurfaceSource enters along the periodic axis :$(AXIS_NAMES[a]); end that axis with a CPML or give box = (from, to)"))
    for b in 1:D
        b == a || periodic[b] || throw(ArgumentError(
            "a HuygensSurfaceSource on a plane fills the scene across :$(AXIS_NAMES[a]) and needs periodic boundaries along :$(AXIS_NAMES[b]); " *
            "add Periodic(:$(AXIS_NAMES[b])) or give box = (from, to)"))
    end
    abs(p.wave.direction[a]) > 1e-6 || throw(ArgumentError(
        "the wave of the HuygensSurfaceSource travels along its plane and never crosses it"))
    return nothing
end

check_boundary_medium(::HuygensSurfaceSource, m::Medium, place = "") = is_dispersive(m) && throw(ArgumentError(
    "the surface of the HuygensSurfaceSource crosses $(m.name)$place, which has poles; it must lie in a medium without"))

"The one medium around the surface of a source."
function surface_medium(media)
    length(media) == 1 || throw(ArgumentError(
        "the surface of the HuygensSurfaceSource crosses $(join((m.name for m in media), ", ", " and ")); it must lie in one uniform medium"))
    return only(media)
end

# =======================================================================================
# Yee grid. A wave e^{−iωt} of the grid is a product of one factor f per axis for each site,
#
#     (f_{i+1} − f_i)/Δ_i = iK f_{i+½},      (f_{i+½} − f_{i−½})/Δ*_i = iK f_i,
#
# which is e^{ikx} with K = 2 sin(kΔ/2)/Δ on uniform cells. With such factors the finite
# differences turn into iK, and with Ω = 2 sin(ωΔt/2)/Δt the grid's equations into Maxwell's:
# K = nΩ k̂ and H = n k̂ × E. So a sum of plane waves of the continuum becomes one of the grid.
# The incident field that this gives at the faces is the one that crosses the box.

"The box of whole cells that holds the total field of a source, on a grid: for a plane, the scene from there on."
function total_field_box(p::HuygensSurfaceSource, grid::YeeGrid)
    p.box === nothing || return balance_box(grid, p.box...)
    a, whole, forward = p.axis, whole_grid(grid), enters_forward(p)
    i = nearest_node(grid.axes[a], something(p.position))
    return BalanceBox(forward ? Base.setindex(whole.lo, i, a) : whole.lo, forward ? whole.hi : Base.setindex(whole.hi, i, a),
                      whole.spans, Base.setindex(whole.walls, (!forward, forward), a))
end

function validate_term(p::HuygensSurfaceSource, model, grid::YeeGrid{N}) where {N}
    p.sphere === nothing || throw(ArgumentError("YeeFDTD does not take the sphere of a HuygensSurfaceSource; use box = (from, to)"))
    check_source_region(p, ntuple(a -> grid.axes[a].periodic, N))
    grid_medium(p, model, grid)
    return nothing
end

"The medium around the faces of a source on the grid, checked."
function grid_medium(p::HuygensSurfaceSource, model, grid::YeeGrid{N}) where {N}
    b, scene = total_field_box(p, grid), model.scene
    faces, nodes = flux_faces(b), map(ax -> ax.nodes_si, grid.axes)
    isempty(faces) && throw(ArgumentError("the box of the HuygensSurfaceSource covers the whole scene, so no wave can enter it"))
    media = Medium[]
    for (t, g, side) in faces
        name, x = AXIS_NAMES[t], nodes[t]
        3 ≤ g ≤ length(x) - 2 || throw(ArgumentError("the surface of the HuygensSurfaceSource is too close to the end of the scene along :$name"))
        inside_cpml(model, grid, t, x[g + Int(side)]) && throw(ArgumentError(
            "the surface of the HuygensSurfaceSource reaches into the CPML along :$name; move it out"))
        lo = ntuple(s -> s == t ? x[g - 1] : b.spans[s] ? 0.0 : nodes[s][b.lo[s] - 1], N)
        hi = ntuple(s -> s == t ? x[g + 1] : b.spans[s] ? scene.size[s] : nodes[s][b.hi[s] + 1], N)
        around = media_in(scene, lo, hi)
        foreach(m -> check_boundary_medium(p, m, " at $name = $(format_length(x[g]))"), around)
        union!(media, around)
    end
    return surface_medium(media)
end

"""
    SurfaceSites

The sites of one field next to the surface of a source. The curl there takes the other field from
across the boundary between total and scattered field, so in every step the site gains a multiple of the
incident wave: its value has the coefficients `b` (see [`pulse_terms`](@ref)) and the group `delay`
(in units of σ).
"""
struct SurfaceSites{I,V,B,A,Acc}
    site::I
    delay::V
    b::B                     # 1 × terms × sites
    before::A                # the field at the site at the start of the step
    added::A                 # what the wave added in it
    work::Acc                # the work of that on the field so far, per unit volume
    host_site::Vector{Int}
    weight::Vector{Float64}  # volume of the site, for E times ε∞
end

struct HuygensYeeState{S<:SurfaceSites,K1,K2}
    H::S                         # just outside the box: scattered field, updated with the total E on it
    E::S                         # on its faces: total field, updated with the scattered H outside
    pulse::WavePulse
    present::NTuple{2,Float64}   # the times between which the wave crosses the surface
    add!::K1
    account!::K2
end

function instantiate_term(p::HuygensSurfaceSource, grid::YeeGrid{N}, ctx) where {N}
    (; units, model, backend) = ctx
    ranks, grid = ranks_of(grid), whole(grid)                     # `SurfaceSites` keeps what a rank holds
    box, medium = total_field_box(p, grid), grid_medium(p, model, grid)
    # Along the axis of a plane the surface is one node.
    range = ntuple(a -> box.walls[a][2] ? (box.lo[a], box.lo[a]) : box.walls[a][1] ? (box.hi[a], box.hi[a]) : (box.lo[a], box.hi[a]), 3)
    ends(i) = ntuple(a -> box.spans[a] ? grid.axes[a].nodes[i == 1 ? 1 : end] : grid.axes[a].nodes[range[a][i]], 3)
    size = ntuple(a -> grid.axes[a].nodes[end], N)
    w = on_grid(WaveInMedium(p.wave, medium, BoxRegion(ends(1), ends(2), box.spans), bloch_vector(model, units), size, units), grid)
    sites(field) = SurfaceSites(w, grid, box, range, field, medium.eps_inf, ctx)
    H, E = sites(:H), sites(:E)
    delays = [Array(H.delay); Array(E.delay)]
    first, last = least(ranks, minimum(delays; init = Inf)), -least(ranks, -maximum(delays; init = -Inf))
    present = (w.t₀ + (first - WAVE_SPAN) * w.σ - grid.dt, w.t₀ + (last + WAVE_SPAN) * w.σ)
    return HuygensYeeState(H, E, WavePulse(w), present, add_wave!(backend), surface_work!(backend))
end

"The wave with the fixed part of its wavevector as the finite differences of the grid see it."
function on_grid(w::WaveInMedium, grid::YeeGrid)
    fixed = ntuple(3) do a
        k, Δ = w.fixed[a], grid.axes[a].widths
        iszero(k) && return 0.0
        maximum(Δ) ≤ minimum(Δ) * (1 + 1e-9) || throw(ArgumentError(
            "a wave at an angle to the periodic axis :$(AXIS_NAMES[a]) needs equal cells along it"))
        2 * sin(k * Δ[1] / 2) / Δ[1]
    end
    return WaveInMedium((name === :fixed ? fixed : getfield(w, name) for name in fieldnames(WaveInMedium))...)
end

"""
    surface_patches(grid, box, field, ε) -> (sites, patches)

The sites of `field` that the faces of a box correct, and for each face and each component m of the
other field along it a patch: component c = 6 − n − m of the field takes ∂ₙ of component m across the
face, so one of the two values, at the index `from` along n, is off by the incident field. `coef` is
its factor in the update and `index` gives the place of each site of the patch among the `sites`.
"""
function surface_patches(grid::YeeGrid, box::BalanceBox, field::Symbol, ε)
    linear = LinearIndices((array_size(grid)..., 3))
    patches = map([(face, m) for face in flux_faces(box) for m in 1:3 if m != face[1]]) do ((n, g, side), m)
        c, ax, outside = 6 - n - m, grid.axes[n], side < 0 ? g - 1 : g
        # The corrected E sits on the face and takes H at the half node outside it, and the other way round.
        at, from, width = field === :E ? (g, outside, dual_width(ax, g) * ε) : (outside, g, ax.widths[outside])
        coef = (field === :E ? side : -side) * levi_civita(c, n, m) * grid.dt / width
        across = Tuple(t for t in 1:3 if t != n)
        ranges = map(across) do t
            half = (field === :E) == (t == c)
            box.spans[t] ? (1:ncells(grid.axes[t])) : half ? (box.lo[t]:box.hi[t] - 1) : (box.lo[t]:box.hi[t])
        end
        (; m, n, from, coef, across, ranges, site = [linear[place(n, at, i, j)..., c] for i in ranges[1], j in ranges[2]])
    end
    sites = sort!(unique(reduce(vcat, (vec(q.site) for q in patches))))
    return sites, [(; q..., index = searchsortedfirst.(Ref(sites), q.site)) for q in patches]
end

"The node next to x₀ among the nodes lo, …, hi of an axis."
start_node(ax::YeeAxis, x₀, (lo, hi)) = lo - 1 + argmin(abs.(view(ax.nodes, lo:hi) .- x₀))

"""
    axis_waves(ax, K, x₀, (lo, hi)) -> (nodes, half nodes)

The factors f along one axis of the waves of a grid with the wavenumbers K (columns), at the nodes
lo, …, hi and the half nodes around them. They start as a wave with the phase 0 at x₀.
"""
function axis_waves(ax::YeeAxis, K, x₀, (lo, hi))
    n, i₀, Δ = ncells(ax), start_node(ax, x₀, (lo, hi)), ax.widths
    nodes, halves = zeros(ComplexF64, n + 1, length(K)), zeros(ComplexF64, n, length(K))
    for (q, κ) in enumerate(K)
        s = κ * dual_width(ax, i₀) / 2                            # sin(kΔ/2)
        f, c = cis(2 * asin(s) / dual_width(ax, i₀) * (ax.nodes[i₀] - x₀)), sqrt(1 - s^2)
        nodes[i₀, q] = f
        i₀ ≤ n && (halves[i₀, q] = complex(c, s) * f)
        i₀ > 1 && (halves[i₀ - 1, q] = complex(c, -s) * f)
        for i in i₀+1:hi
            nodes[i, q] = nodes[i - 1, q] + im * κ * Δ[i - 1] * halves[i - 1, q]
            i ≤ n && (halves[i, q] = halves[i - 1, q] + im * κ * dual_width(ax, i) * nodes[i, q])
        end
        for i in i₀-1:-1:lo
            nodes[i, q] = nodes[i + 1, q] - im * κ * Δ[i] * halves[i, q]
            i > 1 && (halves[i - 1, q] = halves[i, q] - im * κ * dual_width(ax, i) * nodes[i, q])
        end
    end
    return nodes, halves
end

"The group delay along one axis at the same places, for the wavenumber K and its derivative by the frequency."
function axis_delays(ax::YeeAxis, K, dK, x₀, (lo, hi))
    n, i₀ = ncells(ax), start_node(ax, x₀, (lo, hi))
    rate(Δ) = dK / sqrt(1 - (K * Δ / 2)^2)
    nodes, halves = zeros(n + 1), zeros(n)
    nodes[i₀] = rate(dual_width(ax, i₀)) * (ax.nodes[i₀] - x₀)
    for i in i₀+1:hi
        nodes[i] = nodes[i - 1] + ax.widths[i - 1] * rate(ax.widths[i - 1])
    end
    for i in i₀-1:-1:lo
        nodes[i] = nodes[i + 1] - ax.widths[i] * rate(ax.widths[i])
    end
    for i in max(lo - 1, 1):min(hi, n)
        halves[i] = i < lo ? nodes[lo] - ax.widths[i] * rate(ax.widths[i]) / 2 : nodes[i] + ax.widths[i] * rate(ax.widths[i]) / 2
    end
    return nodes, halves
end

"The sites with the given coefficients b (terms × sites), without those that the wave leaves alone."
function SurfaceSites(sites, delay, b, weight, ctx)
    (; backend, precision) = ctx
    T, F, Tacc = field_type(precision), field_number(ctx), accum_type(precision)
    keep = [k for k in eachindex(sites) if any(!iszero, view(b, :, k))]
    kept, here, phase = relocated(sites[keep], whole(ctx.grid::YeeGrid), ctx.grid)
    keep, b = keep[kept], ctx.grid.part === nothing ? b[:, keep] : b[:, keep[kept]] .* transpose(phase)
    n = length(keep)
    return SurfaceSites(to_device(backend, Int32.(here)), to_device(backend, T.(delay[keep])),
                        to_device(backend, Complex{T}.(reshape(b, 1, :, n))), device_zeros(backend, F, n), device_zeros(backend, F, n),
                        device_zeros(backend, Tacc, n), here, weight[keep])
end

function SurfaceSites(w::WaveInMedium, grid::YeeGrid, box, range, field, ε, ctx)
    sites, patches = surface_patches(grid, box, field, ε)
    place = CartesianIndices((array_size(grid)..., 3))
    Ω(ω) = 2 * sin(ω * grid.dt / 2) / grid.dt
    # The wavenumbers that the cells of the surface carry: KΔ/2 = sin(kΔ/2) < 1.
    Δ = ntuple(a -> maximum(view(grid.axes[a].widths, max(range[a][1] - 1, 1):min(range[a][2], ncells(grid.axes[a])))), 3)
    too_coarse() = throw(ArgumentError("the grid is too coarse for the pulse of the HuygensSurfaceSource, whose spectrum reaches wavelengths " *
                                       "shorter than about three cells: refine the grid or make the pulse longer"))

    # The delay of the centre of the pulse.
    k₀, dΩ = w.n * Ω(w.ω₀), cos(w.ω₀ * grid.dt / 2)
    κ = sqrt(k₀^2 - sum(abs2, w.fixed))
    K₀ = w.fixed .+ κ .* w.free
    all(abs.(K₀) .* Δ .< 2) || too_coarse()
    delays = ntuple(a -> axis_delays(grid.axes[a], K₀[a], w.free[a] * w.n * k₀ / κ * dΩ, w.r₀[a], range[a]), 3)
    delay = map(sites) do s
        I = place[s]
        sum(delays[a][(field === :E) == (a == I[4]) ? 2 : 1][I[a]] for a in 1:3)
    end

    function values(ω)
        C = zeros(ComplexF64, length(sites))
        k̂, E = plane_waves(w, Ω(ω))
        K = ntuple(a -> [w.n * Ω(ω) * k[a] for k in k̂], 3)
        if any(a -> maximum(abs, K[a]; init = 0.0) * Δ[a] ≥ 2, 1:3)
            abs(ω - w.ω₀) * w.σ < LIGHT_LINE_MARGIN && too_coarse()
            return C                                              # where nothing is left of the pulse
        end
        isempty(k̂) && return C
        amplitude = field === :E ? map((k, e) -> w.n .* cross3(k, e), k̂, E) : E
        f = ntuple(a -> axis_waves(grid.axes[a], K[a], w.r₀[a], range[a]), 3)
        for q in patches
            at(a) = f[a][(field === :H) == (a == q.m) ? 2 : 1]    # where component m of the other field sits
            F₁, F₂ = (at(a)[r, :] for (a, r) in zip(q.across, q.ranges))
            C[q.index] .+= q.coef .* ((F₁ .* transpose([e[q.m] for e in amplitude] .* at(q.n)[q.from, :])) * transpose(F₂))
        end
        return C .*= cis.(-(ω - w.ω₀) .* delay)
    end
    b = pulse_terms(values, w, pulse_tolerance(field_type(ctx.precision)); warn = field === :E)
    volume(s) = (I = place[s]; site_volume(grid, field, I[4], Tuple(I)[1:3]) * (field === :E ? ε : 1.0))
    return SurfaceSites(sites, delay ./ w.σ, b, volume.(sites), ctx)
end

"The value of a complex amplitude in a field: its real part, or the amplitude itself in a complex field."
@inline field_value(::Type{T}, z) where {T<:Real} = T(real(z))
@inline field_value(::Type{T}, z) where {T<:Complex} = T(z)

@kernel function add_wave!(F, added, @Const(site), @Const(delay), @Const(b), x, carrier)
    k = @index(Global)
    @inbounds begin
        δ = field_value(eltype(F), wave_sum(b, k, x - delay[k], carrier, Val(1))[1])
        added[k] = δ
        F[site[k]] += δ
    end
end

function add_wave_to!(F, sites::SurfaceSites, s::HuygensYeeState, t)
    s.add!(F, sites.added, sites.site, sites.delay, sites.b, wave_phase(s.pulse, t, real(eltype(F)))...; ndrange = length(sites.site))
    return nothing
end

is_present(s::HuygensYeeState, t) = s.present[1] ≤ t ≤ s.present[2]

# H outside the box gets E_inc at t, and E on the box H_inc at t + Δt/2.
apply_term!(s::HuygensYeeState, ws, ::HStep, info) = is_present(s, info.t) ? add_wave_to!(ws.H, s.H, s, info.t) : nothing
apply_term!(s::HuygensYeeState, ws, ::EStep, info) = is_present(s, info.t) ? add_wave_to!(ws.E, s.E, s, info.t + info.dt / 2) : nothing

# The work of what was added over the step, per unit volume and exact for the Yee energy:
# δF (F⁻ + F⁺)/2 at each site, for E times ε∞. F⁺ is the F⁻ of the next step.
@kernel function surface_work!(work, before, @Const(F), @Const(site), @Const(added), on)
    k = @index(Global)
    @inbounds begin
        F⁺ = F[site[k]]
        on && (work[k] += mean_product(added[k], before[k] + F⁺) / 2)
        before[k] = F⁺
    end
end

function account_surface!(s::HuygensYeeState, ws, on::Bool)
    for (sites, F) in ((s.H, ws.H), (s.E, ws.E))
        s.account!(sites.work, sites.before, F, sites.site, sites.added, on; ndrange = length(sites.site))
    end
    return nothing
end

apply_term!(s::HuygensYeeState, ws, ::EndStep, info) = is_present(s, info.t) ? account_surface!(s, ws, true) : nothing
refresh_term!(s::HuygensYeeState, ws) = account_surface!(s, ws, false)

# The work done on the field counts as negative dissipation.
function term_energetics(s::HuygensYeeState, ws, box)
    place, injected = CartesianIndices(size(ws.E)), 0.0
    for (field, sites) in ((:H, s.H), (:E, s.E))
        for (site, weight, work) in zip(sites.host_site, sites.weight, Array(sites.work))
            I = place[site]
            injected += box_weight(box, field, I[4], Tuple(I)[1:3]) * weight * work
        end
    end
    return (; stored = 0.0, dissipated = -injected)
end

# =======================================================================================
# Nodal DGTD: as for a PlaneWavePulse, the elements on the two sides of the surface see the
# incident field as a jump, +U_inc on the side of the total field and −U_inc on the other.

function validate_term(p::HuygensSurfaceSource, model, m::AbstractDGMesh{D}) where {D}
    check_source_region(p, m.periodic)
    D == 3 || p.wave.polarization[3] == 0 || throw(ArgumentError(
        "NodalDGTD in 2D holds Eˣ, Eʸ and Hᶻ: polarize the $(nameof(typeof(p.wave))) in the plane"))
    return nothing
end

function total_field_elements(p::HuygensSurfaceSource, m::AbstractDGMesh, units)
    p.box === nothing || return inside_box(m, units, p.box)
    p.sphere === nothing || return inside_sphere(m, units, p.sphere)
    x₀ = internal(units, something(p.position), Length())
    return [(element_centre(m, k)[p.axis] > x₀) == enters_forward(p) for k in 1:held_elements(m)]
end

"The region of a source on a DG mesh, in internal units."
function source_region(p::HuygensSurfaceSource, size::NTuple{D}, periodic, u) where {D}
    x(v, a) = a ≤ D ? internal(u, v[a], Length()) : 0.0
    p.sphere === nothing || return BallRegion(ntuple(a -> x(p.sphere[1], a), 3), internal(u, p.sphere[2], Length()))
    if p.box !== nothing
        lo, hi = p.box
        return BoxRegion(ntuple(a -> x(lo, a), 3), ntuple(a -> x(hi, a), 3),
                         ntuple(a -> a > D || (periodic[a] && lo[a] ≤ 0 && hi[a] ≥ size[a]), 3))
    end
    at(v) = ntuple(a -> a == p.axis ? internal(u, something(p.position), Length()) : a ≤ D ? internal(u, v[a], Length()) : 0.0, 3)
    return BoxRegion(at(zero.(size)), at(size), ntuple(a -> a != p.axis, 3))
end

"""
    WaveLocal

The incident wave at the faces of a DG mesh that end the total field, for the kernels:

- `slot`: the position of each element among those with such a face, or 0;
- `face`: the position of each of its faces in the arrays below, corners × slots, or 0;
- `side`: +1 for a face seen from the total field, −1 from the scattered field;
- `normal`: the outward normal and side × sJ/J/(Z⁻ + Z⁺), 4 × faces;
- `delay` (in units of σ) and `b`: the wave at the nodes, Nfp × faces and components × terms × nodes
  of all faces (see [`pulse_terms`](@ref)).
"""
struct WaveLocal{D,I,IM,S,A,B,T}
    dimension::Val{D}
    slot::I
    face::IM
    side::S
    normal::A
    delay::A
    b::B
    lift::A
    Z::T
    inv_eps::T
    pulse::WavePulse
end
Adapt.@adapt_structure WaveLocal

struct HuygensDGState{L,I,V<:WaveLocal,F,K1,K2}
    layout::L
    elements::I                      # those with a face on the surface
    elements_host::Vector{Int32}
    view::V
    inner::Vector{NTuple{2,Int}}     # the faces (element, face) seen from the total field
    flux::F                          # GPU: the correction at each face node, components × Nfp × faces
    starts_stage::Base.RefValue{Bool}
    evaluate!::K1
    lift!::K2
end

function instantiate_term(p::HuygensSurfaceSource, part::AbstractDGMesh{D}, ctx) where {D}
    m = whole(part)
    (; units, model, backend) = ctx
    T, L, Nfp, layout = field_type(ctx.precision), model.scene.size, nface_nodes(m.ref), dg_layout(backend)
    inside = total_field_elements(p, m, units)
    check_films(p, m, inside)
    faces = [(k, f, Int(side)) for k in 1:nelements(m) for (f, side) in enumerate(total_field_sides(p, m, k, inside, ctx)) if side != 0]
    isempty(faces) && throw(ArgumentError("the total-field region of the HuygensSurfaceSource holds no element, or all of them"))
    medium = surface_medium(unique(m.media[m.medium[k]] for (k, _, _) in faces))
    w = WaveInMedium(p.wave, medium, source_region(p, L, m.periodic, units), bloch_vector(model, units), map(l -> internal(units, l, Length()), L), units)

    x = coordinates(m)
    points = [ntuple(a -> a ≤ D ? x[a][n, k] : 0.0, 3) for (k, f, _) in faces for n in view(m.ref.face_nodes, :, f)]
    delay = [group_delay(w, r) for r in points]
    components = D == 2 ? (1, 2, 6) : Tuple(1:6)
    values(ω) = [u[c] * cis(-(ω - w.ω₀) * s) for (u, s) in zip(wave_values(w, ω, points), delay) for c in components]
    b = pulse_terms(values, w, pulse_tolerance(T))
    b = permutedims(reshape(b, size(b, 1), length(components), :), (2, 1, 3))
    # The second copy of a mesh with Bloch-periodic axes takes the imaginary part, Im z = Re(−iz).
    first_copy = nelements(m) ÷ ncopies(m)
    b[:, :, [k > first_copy for (k, _, _) in faces for _ in 1:Nfp]] .*= -im
    # The faces of this rank, with its numbers of the elements.
    own = own_places(part, faces)
    b, delay = reshape(b, size(b, 1), size(b, 2), Nfp, :)[:, :, :, own], reshape(delay, Nfp, :)[:, own]
    faces = [(own_element(part, k), f, side) for (k, f, side) in faces[own]]

    elements = sort!(unique(Int32[k for (k, _, _) in faces]))
    slot, face, normal = zeros(Int32, nelements(part)), zeros(Int32, D + 1, length(elements)), zeros(4, length(faces))
    slot[elements] = eachindex(elements)
    for (j, (k, f, side)) in enumerate(faces)
        face[f, slot[k]] = j
        n = D == 2 ? (part.nx[f, k], part.ny[f, k], 0.0) : ntuple(a -> part.face_n[a, f, k], 3)
        normal[:, j] .= (n..., side * part.fscale[f, k] * w.n / 2)
    end
    dev(a) = to_device(backend, T.(a))
    view_ = WaveLocal(Val(D), to_device(backend, slot), to_device(backend, face), to_device(backend, Int8[side for (_, _, side) in faces]),
                      dev(normal), dev(delay ./ w.σ), to_device(backend, Complex{T}.(reshape(b, size(b, 1), size(b, 2), :))), dev(padded(m.ref.lift, m.npad)),
                      T(1 / w.n), T(1 / medium.eps_inf), WavePulse(w))
    flux = layout isa NodeKernels ? device_zeros(backend, T, length(components), Nfp, length(faces)) : nothing
    return HuygensDGState(layout, to_device(backend, elements), elements, view_, [(k, f) for (k, f, side) in faces if side > 0], flux, Ref(false),
                          dg_wave_flux!(backend), dg_lift_flux!(backend))
end

dg_active_elements(s::HuygensDGState, K::Int) = s.elements_host
supports_starts_stage(::HuygensDGState) = true
set_starts_stage!(s::HuygensDGState, flag::Bool) = (s.starts_stage[] = flag; nothing)

"The six components (E, H) from those that a mesh of D dimensions holds, and the other way round."
@inline six_components(u, ::Val{2}) = (z = zero(u[1]); (u[1], u[2], z, z, z, u[3]))
@inline six_components(u, ::Val{3}) = u
@inline held_components(u, ::Val{2}) = (u[1], u[2], u[6])
@inline held_components(u, ::Val{3}) = u

"The six components of the wave at node l of face j, at (t − t₀)/σ = x and with its `carrier`."
@inline function face_wave(v::WaveLocal{D}, l, j, x, carrier) where {D}
    u = wave_sum(v.b, (j - 1) * size(v.delay, 1) + l, x - @inbounds(v.delay[l, j]), carrier, Val(D == 2 ? 3 : 6))
    return six_components(real.(u), v.dimension)
end

"What the jump ±U_inc there adds to ∂ₜE and ∂ₜH through the upwind flux, before the lift."
@inline function face_correction(v::WaveLocal, l, j, x, carrier)
    nx, ny, nz, α = @inbounds v.normal[1, j], v.normal[2, j], v.normal[3, j], v.normal[4, j]
    f, ie = upwind_3d(nx, ny, nz, α, v.Z, v.Z, face_wave(v, l, j, x, carrier)...), v.inv_eps
    return held_components((ie * f[1], ie * f[2], ie * f[3], f[4], f[5], f[6]), v.dimension)
end

# CPU: the element kernels of LinearMaxwell add the corrections of their element.
dg_local(s::HuygensDGState{ElementKernels}) = s.view
incident_view(s::HuygensDGState) = s.view

@inline local_rates!(v::WaveLocal, fx, fy, fH, q, k, ie, a, b, dt, t, vp::Val) = add_wave_rates!((fx, fy, fH), v, k, t, vp)
@inline local_rates_3d!(v::WaveLocal, f1, f2, f3, f4, f5, f6, q, k, ie, a, b, dt, t, vp::Val) =
    add_wave_rates!((f1, f2, f3, f4, f5, f6), v, k, t, vp)

@inline function add_wave_rates!(f::NTuple{C}, v::WaveLocal, k, t, ::Val{NP}) where {C,NP}
    @inbounds begin
        e = Int(v.slot[k])
        e == 0 && return nothing
        x, carrier = wave_phase(v.pulse, t, typeof(v.Z))
        Nfp = size(v.delay, 1)
        for i in axes(v.face, 1)
            j = Int(v.face[i, e])
            j == 0 && continue
            for l in 1:Nfp
                r = face_correction(v, l, j, x, carrier)
                p = (i - 1) * Nfp + l
                Base.Cartesian.@nexprs 6 c -> (c ≤ C && add_column!(f[min(c, C)], r[min(c, C)], v.lift, p, Val(NP)))
            end
        end
    end
    return nothing
end

"f += r × column p of a matrix."
@inline function add_column!(f, r, matrix, p, ::Val{NP}) where {NP}
    @inbounds @simd ivdep for i in 1:NP
        f[i] = muladd(matrix[i, p], r, f[i])
    end
    return nothing
end

# GPU: first the corrections at the face nodes, then one work-item per node and component.
@kernel function dg_wave_flux!(flux, v, x, carrier)
    l, j = @index(Global, NTuple)
    r = face_correction(v, l, j, x, carrier)
    @inbounds for c in eachindex(r)
        flux[c, l, j] = r[c]
    end
end

@kernel function dg_lift_flux!(res, @Const(elements), @Const(face), @Const(lift), @Const(flux), a, dt)
    i, c, e = @index(Global, NTuple)
    @inbounds begin
        r, Nfp = zero(dt), size(flux, 2)
        for f in axes(face, 1)
            j = Int(face[f, e])
            j == 0 && continue
            for l in 1:Nfp
                r = muladd(lift[i, (f - 1) * Nfp + l], flux[c, l, j], r)
            end
        end
        k = Int(elements[e])
        res[i, c, k] = iszero(a) ? dt * r : muladd(a, res[i, c, k], dt * r)
    end
end

function apply_term!(s::HuygensDGState{NodeKernels}, ws, ::RKStage, info)
    T, v = eltype(ws.q), s.view
    s.evaluate!(s.flux, v, wave_phase(v.pulse, info.t, T)...; ndrange = (size(s.flux, 2), size(s.flux, 3)))
    s.lift!(ws.res, s.elements, v.face, v.lift, s.flux, s.starts_stage[] ? T(info.a) : one(T), T(info.dt);
            ndrange = (size(ws.q, 1), size(ws.q, 2), length(s.elements)))
    return nothing
end

"The jump ±U_inc at node l of face f of element k, as six components."
@inline function incident_jump(v::WaveLocal, k, f, l, t)
    z = zero(v.Z)
    @inbounds begin
        e = Int(v.slot[k])
        j = e == 0 ? 0 : Int(v.face[f, e])
        j == 0 && return (z, z, z, z, z, z)
        return v.side[j] .* face_wave(v, l, j, wave_phase(v.pulse, t, typeof(z))...)
    end
end
