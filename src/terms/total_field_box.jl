# A PlaneWavePulse with a total-field box on the Yee grid.
#
# The incident field at the faces of the box must be a plane wave of the grid itself. The
# analytic pulse drifts out of step, by the numerical dispersion, with the one that crosses
# the box, and the difference would leak out of it. A plane wave along an axis obeys the 1D
# Yee equations with the grid's own cells and Δt. So the term steps such a line along with
# the grid, launches the analytic pulse at its start, and reads E_inc and H_inc from it: an
# empty box leaks nothing but rounding errors.

"Cells of the incident line between the launch and the box, and behind the box."
const LINE_MARGIN = 3
"Absorbing cells at each end of the incident line."
const LINE_LAYER = 60

"""
    IncidentLine

The plane wave of a Yee grid along one axis: u is E_inc on the nodes and v is H_inc on the
cells of a line that has the grid's cells around the total-field box and a graded absorbing
layer at each end. u and v carry the sign of a wave towards +axis, for which u = v.
`before` holds u at the start of the step.
"""
struct IncidentLine{A,C,K1,K2}
    u::A
    before::A
    v::A
    ψu::A                 # memories of the absorbing layers
    ψv::A
    cu::C                 # Δt/Δ* and the layer's b and a at each interior node, 3 × (cells − 1)
    cv::C                 # Δt/Δ, b and a at each cell, 3 × cells
    launch::Int           # node where the pulse starts: total field from there on
    x_launch::Float64     # its position and that of the half node before it
    x_half::Float64
    shift::Int            # line index = grid index + shift
    update_v!::K1
    update_u!::K2
end

function incident_line(ax::YeeAxis, lo, hi, dt, T, backend)
    n = ncells(ax)
    first, last = lo - LINE_MARGIN, hi - 1 + LINE_MARGIN          # grid cells the line repeats
    width(i) = ax.widths[clamp(i, max(first, 1), min(last, n))]
    shift = LINE_LAYER + 1 - first
    M = last + shift + LINE_LAYER
    Δ = [width(j - shift) for j in 1:M]
    x = zeros(M + 1)                                              # node positions
    x[lo + shift] = ax.nodes[lo]
    for j in lo + shift + 1:M + 1
        x[j] = x[j - 1] + Δ[j - 1]
    end
    for j in lo + shift - 1:-1:1
        x[j] = x[j + 1] - Δ[j]
    end
    # Layers as in CPML with κ = 1 and α = 0, for a reflection of 10⁻¹².
    x₀, x₁ = x[LINE_LAYER + 1], x[M + 1 - LINE_LAYER]
    function layer(s)
        d, L = s < x₀ ? (x₀ - s, x₀ - x[1]) : s > x₁ ? (s - x₁, x[M + 1] - x₁) : (0.0, 1.0)
        b = exp(4 * log(1e-12) / (2L) * (d / L)^3 * dt)
        return b, b - 1
    end
    cu = reduce(hcat, [[dt * 2 / (Δ[j - 1] + Δ[j]), layer(x[j])...] for j in 2:M])
    cv = reduce(hcat, [[dt / Δ[j], layer((x[j] + x[j + 1]) / 2)...] for j in 1:M])
    launch = LINE_LAYER + 2
    dev(a) = to_device(backend, T.(a))
    zero_line(k) = device_zeros(backend, T, k)
    return IncidentLine(zero_line(M + 1), zero_line(M + 1), zero_line(M), zero_line(M - 1), zero_line(M), dev(cu), dev(cv),
                        launch, x[launch], (x[launch - 1] + x[launch]) / 2, shift, line_v!(backend), line_u!(backend))
end

# ∂ₜv = −∂ₓu, where the cell before the launch sees the incident E of the pulse removed.
@kernel function line_v!(v, ψ, @Const(u), @Const(c), launch, E)
    j = @index(Global)
    @inbounds begin
        ∂ = c[1, j] * (u[j + 1] - u[j])
        j == launch - 1 && (∂ -= c[1, j] * oftype(∂, E))
        ψ[j] = c[2, j] * ψ[j] + c[3, j] * ∂
        v[j] -= ∂ + ψ[j]
    end
end

# ∂ₜu = −∂ₓv on the interior nodes, with the incident H of the pulse added at the launch.
@kernel function line_u!(u, before, ψ, @Const(v), @Const(c), launch, H)
    k = @index(Global)
    @inbounds begin
        j = k + 1
        ∂ = c[1, k] * (v[j] - v[j - 1])
        j == launch && (∂ -= c[1, k] * oftype(∂, H))
        ψ[k] = c[2, k] * ψ[k] + c[3, k] * ∂
        before[j] = u[j]
        u[j] -= ∂ + ψ[k]
    end
end

"""
    FaceSites

The sites of one field that the faces of a total-field box correct: F[site] gains
coef × (incident field at the line index `source`) in every step. `work` accumulates the
work of the corrections on the field, per unit volume.
"""
struct FaceSites{I,A,Acc}
    site::I
    source::I
    coef::A
    before::A             # F at each site at the start of the step
    work::Acc
    host_site::Vector{Int}
    volume::Vector{Float64}
end

struct TotalFieldBoxState{L<:IncidentLine,F<:FaceSites,K1,K2}
    line::L
    H::F                  # just outside the box: scattered field, updated with the total E on it
    E::F                  # on its faces: total field, updated with the scattered H outside
    A::Float64            # the pulse, as in PlaneWavePulseState
    x0::Float64
    ω₀::Float64
    σ::Float64
    t₀::Float64
    add!::K1
    account!::K2
end

"The box of a pulse on the grid, moved to the nearest nodes."
total_field_box(p::PlaneWavePulse, grid::YeeGrid) = balance_box(grid, p.box...)

function validate_total_field_box(p::PlaneWavePulse, model, grid::YeeGrid{N}) where {N}
    scene, a = model.scene, p.axis
    a ≤ N || throw(ArgumentError("a PlaneWavePulse along :$(AXIS_NAMES[a]) needs a scene with that axis"))
    all(length(c) == N for c in p.box) || throw(ArgumentError(
        "the corners of the total-field box of a PlaneWavePulse in a $(N)D scene need $N coordinates each"))
    b = total_field_box(p, grid)
    b.spans[a] && throw(ArgumentError("the total-field box must end before the scene does along the pulse's axis :$(AXIS_NAMES[a])"))
    nodes = map(ax -> ax.nodes_si, grid.axes)
    for t in 1:N
        b.spans[t] && continue
        name, x = AXIS_NAMES[t], nodes[t]
        3 ≤ b.lo[t] && b.hi[t] ≤ length(x) - 2 || throw(ArgumentError(
            "the total-field box of the PlaneWavePulse is too close to the end of the scene along :$name"))
        for (g, side) in ((b.lo[t], -1), (b.hi[t], 1))
            inside_cpml(model, grid, t, x[g + side]) && throw(ArgumentError(
                "the total-field box of the PlaneWavePulse reaches into the CPML along :$name; make it smaller"))
            lo = ntuple(s -> s == t ? x[g - 1] : b.spans[s] ? 0.0 : nodes[s][b.lo[s] - 1], N)
            hi = ntuple(s -> s == t ? x[g + 1] : b.spans[s] ? scene.size[s] : nodes[s][b.hi[s] + 1], N)
            for m in media_in(scene, lo, hi)
                is_vacuum(m) || throw(ArgumentError(
                    "the face of the total-field box of the PlaneWavePulse at $name = $(format_length(x[g])) crosses $(m.name); it must lie in vacuum"))
            end
        end
    end
    return nothing
end

"""
    face_sites(grid, box, field, a, m, line) -> (sites, sources, coefficients)

The corrections of `field` (`:E` or `:H`) at the faces of a total-field box, for a wave
along the axis `a` whose other field has the component `m`. At a face with the normal n ≠ m
the curl takes ∂ₙ of that field across the boundary between total and scattered field, for
the component c = 6 − n − m, so one of its two values misses, or has in excess, the
incident field.
"""
function face_sites(grid::YeeGrid, box::BalanceBox, field::Symbol, a, m, sign_m, line::IncidentLine)
    linear = LinearIndices((array_size(grid)..., 3))
    sites, sources, coefs = Int[], Int[], Float64[]
    for (n, g, side) in flux_faces(box)
        n == m && continue
        c = 6 - n - m
        ax = grid.axes[n]
        # The corrected site along n: the E node g on the face, or the H half node outside it.
        # The incident value of the other field that crosses: at that half node, or at node g.
        outside = side < 0 ? g - 1 : g
        at = field === :E ? g : outside
        width = field === :E ? dual_width(ax, g) : ax.widths[outside]
        s = field === :E ? side : -side                       # signs of ∂ₙ and of Ampère and Faraday
        coef = s * levi_civita(c, n, m) * sign_m * grid.dt / width
        ranges = ntuple(3) do t
            t == n && return at:at
            half = (field === :E) == (t == c)
            box.spans[t] ? (1:ncells(grid.axes[t])) : half ? (box.lo[t]:box.hi[t] - 1) : (box.lo[t]:box.hi[t])
        end
        for I in CartesianIndices(ranges)
            push!(sites, linear[I, c])
            push!(sources, (n == a ? (field === :E ? outside : g) : I[a]) + line.shift)
            push!(coefs, coef)
        end
    end
    order = sortperm(sites)
    return sites[order], sources[order], coefs[order]
end

# The sites are those of the whole grid; a rank keeps the ones that it holds, ghost cells included.
function FaceSites(grid::YeeGrid, field::Symbol, (sites, sources, coefs), T, Tacc, backend)
    place = CartesianIndices((array_size(whole(grid))..., 3))
    volume = [(I = place[s]; site_volume(whole(grid), field, I[4], Tuple(I)[1:3])) for s in sites]
    kept, sites, phase = relocated(sites, whole(grid), grid)
    all(==(1), phase) || throw(ArgumentError("a total-field box cannot meet the end of a Bloch-periodic axis"))
    sources, coefs, volume = sources[kept], coefs[kept], volume[kept]
    n = length(sites)
    return FaceSites(to_device(backend, Int32.(sites)), to_device(backend, Int32.(sources)), to_device(backend, T.(coefs)),
                     device_zeros(backend, T, n), device_zeros(backend, Tacc, n), sites, volume)
end

function instantiate_total_field_box(p::PlaneWavePulse, grid::YeeGrid, ctx)
    u, a, e = ctx.units, p.axis, p.polarization
    h = 6 - a - e
    T, Tacc, backend = field_type(ctx.precision), accum_type(ctx.precision), ctx.backend
    box = total_field_box(p, whole(grid))
    line = incident_line(whole(grid).axes[a], box.lo[a], box.hi[a], grid.dt, Tacc, backend)
    σ = internal(u, p.duration, Time()) / (2 * sqrt(log(2)))
    x0, t₀ = internal(u, p.position, Length()), internal(u, p.delay, Time())
    warn_early_pulse((t₀ + line.x_launch - x0) / σ)
    sites(field, m, sign_m) = FaceSites(grid, field, face_sites(whole(grid), box, field, a, m, sign_m, line), T, Tacc, backend)
    return TotalFieldBoxState(line, sites(:H, e, 1), sites(:E, h, levi_civita(h, a, e)),
                              internal(u, p.amplitude, ElectricField()), x0, 2π / internal(u, p.wavelength, Length()),
                              σ, t₀, add_incident!(backend), face_work!(backend))
end

"Warn when the pulse of a source, `τ` standard deviations away from where it enters, is already there at t = 0."
function warn_early_pulse(τ, name = "PlaneWavePulse")
    τ < 5 && @warn "The $name has already reached its total-field region at t = 0 and starts cut off. " *
                   "Increase its delay."
    return nothing
end

"Incident E (internal units) of the pulse at the coordinate x along the axis and the time t."
@inline function incident(s::TotalFieldBoxState, x, t)
    τ = t - s.t₀ - (x - s.x0)
    return s.A * exp(-τ^2 / (2 * s.σ^2)) * cos(s.ω₀ * τ)
end

@kernel function add_incident!(F, @Const(site), @Const(source), @Const(coef), @Const(incident))
    k = @index(Global)
    @inbounds F[site[k]] += coef[k] * eltype(F)(incident[source[k]])
end

# H outside the box first gets the incident E at t; then the line's H advances to t + Δt/2.
function apply_term!(s::TotalFieldBoxState, ws, phase::HStep, info)
    s.add!(ws.H, s.H.site, s.H.source, s.H.coef, s.line.u; ndrange = length(s.H.site))
    advance_line!(s, phase, info)
    return nothing
end

# E on the box gets the incident H at t + Δt/2; then the line's E advances to t + Δt.
function apply_term!(s::TotalFieldBoxState, ws, phase::EStep, info)
    s.add!(ws.E, s.E.site, s.E.source, s.E.coef, s.line.v; ndrange = length(s.E.site))
    advance_line!(s, phase, info)
    return nothing
end

function advance_line!(s::TotalFieldBoxState, ::HStep, info)
    l = s.line
    l.update_v!(l.v, l.ψv, l.u, l.cv, l.launch, incident(s, l.x_launch, info.t); ndrange = length(l.v))
    return nothing
end
function advance_line!(s::TotalFieldBoxState, ::EStep, info)
    l = s.line
    l.update_u!(l.u, l.before, l.ψu, l.v, l.cu, l.launch, incident(s, l.x_half, info.t + info.dt / 2); ndrange = length(l.ψu))
    return nothing
end

# The work of the corrections over the step, per unit volume and exact for the Yee energy:
# δF (F⁻ + F⁺)/2 at each site (ε∞ = 1 there). F⁺ is the F⁻ of the next step.
@kernel function face_work!(work, before, @Const(F), @Const(site), @Const(source), @Const(coef), @Const(incident), on)
    k = @index(Global)
    @inbounds begin
        F⁺ = F[site[k]]
        on && (work[k] += coef[k] * incident[source[k]] * (before[k] + F⁺) / 2)
        before[k] = F⁺
    end
end

function account_faces!(s::TotalFieldBoxState, ws, on::Bool)
    for (f, F, incident) in ((s.H, ws.H, s.line.before), (s.E, ws.E, s.line.v))
        s.account!(f.work, f.before, F, f.site, f.source, f.coef, incident, on; ndrange = length(f.site))
    end
    return nothing
end

apply_term!(s::TotalFieldBoxState, ws, ::EndStep, info) = account_faces!(s, ws, true)
refresh_term!(s::TotalFieldBoxState, ws) = account_faces!(s, ws, false)

# The work done on the field counts as negative dissipation.
function term_energetics(s::TotalFieldBoxState, ws, box)
    place = CartesianIndices(size(ws.E))
    injected = 0.0
    for (field, f) in ((:H, s.H), (:E, s.E))
        work = Array(f.work)
        for (k, site) in enumerate(f.host_site)
            I = place[site]
            injected += box_weight(box, field, I[4], Tuple(I)[1:3]) * f.volume[k] * work[k]
        end
    end
    return (; stored = 0.0, dissipated = -injected)
end
