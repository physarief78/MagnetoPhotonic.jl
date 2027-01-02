# Ports: the planes where a ModeSource launches a guided mode and an SParameterMonitor
# measures the modes that arrive. This file holds what both solvers share. A `PortSection` is a
# port on a grid or a mesh (fdtd/ports.jl, dgtd/ports.jl); it finds the modes of the discretized
# equations in its plane.

"""
    ModePort(; position, axis = :x, direction = 1, modes = 1, window = nothing, index = nothing)

The cross-section of a waveguide in the plane `axis` = `position` (m), for a
[`ModeSource`](@ref) and an [`SParameterMonitor`](@ref). Both use the guided modes of the
materials that the plane intersects, with the full permittivity tensor of a magnetized
medium, so modes that propagate in opposite directions may differ.

- `direction`: +1 if the device lies on the side of larger coordinates, −1 if it lies on the
  other side. A mode enters the device along `direction` and leaves it in the opposite
  direction.
- `modes`: the number of modes to use, selected by the distance of their effective index from
  `index`. The default `index` is the largest refractive index of a transparent medium in the
  port, which places the fundamental mode first.
- `window = (from, to)`: the part of the plane that belongs to the port, given by two
  opposite corners with one coordinate (m) for each axis across the guide, which are numbers
  in 2D. By default the port extends across the scene, up to the absorbing layers.

The guide has to continue unchanged on both sides of the port. The port ends at a conductor, at
a periodic axis or otherwise at a boundary where the field is assumed to be zero, which requires
sufficient space for the mode to decay. [`guided_modes`](@ref) returns the modes.

With [`NodalDGTD`](@ref), element faces have to lie in the plane. [`GmshMesher`](@ref) places
them there, and a user-supplied mesh has to contain them. A thin film along the guide may cross
the port, also as a [`SheetFilmGSTC`](@ref). With [`YeeFDTD`](@ref), the port is moved to the
nearest nodes, and the modes are those of the grid, including its numerical dispersion, so a
uniform guide reflects nothing beyond rounding errors. In 2D, such a grid contains the modes of
both polarizations, and `modes = 2` is required to obtain the fundamental mode of each.
"""
struct ModePort
    position::Float64
    axis::Int
    direction::Int
    modes::Int
    window::Union{Nothing,NTuple{2,Vector{Float64}}}
    index::Union{Nothing,Float64}
end

function ModePort(; position, axis::Symbol = :x, direction = 1, modes = 1, window = nothing, index = nothing)
    direction in (1, -1) || throw(ArgumentError("the direction of a ModePort is +1 or -1; got $direction"))
    modes ≥ 1 || throw(ArgumentError("a ModePort needs at least one mode; got $modes"))
    index === nothing || index > 0 || throw(ArgumentError("the index of a ModePort must be positive; got $index"))
    corner(v) = v isa Tuple || v isa AbstractVector ? Float64[to_si(x, Length()) for x in v] : [to_si(v, Length())]
    w = window === nothing ? nothing : (corner(window[1]), corner(window[2]))
    w === nothing || length(w[1]) == length(w[2]) && all(w[1] .< w[2]) ||
        throw(ArgumentError("the window of a ModePort is (from, to) with from < to along each axis across the guide"))
    return ModePort(to_si(position, Length()), axis_index(axis), Int(direction), Int(modes), w, index)
end

Base.:(==)(a::ModePort, b::ModePort) = all(f -> getfield(a, f) == getfield(b, f), fieldnames(ModePort))
Base.hash(p::ModePort, h::UInt) = foldr(hash, ntuple(f -> getfield(p, f), Val(fieldcount(ModePort))); init = hash(ModePort, h))
Base.show(io::IO, p::ModePort) = print(io, "ModePort at $(AXIS_NAMES[p.axis]) = $(format_length(p.position))")

"All ports of the sources and monitors of a model."
mode_ports(model) = [(p.port for p in model.sources if p isa ModeSource)...;
                     (port for m in model.monitors if m isa SParameterMonitor for port in m.ports)...]

"Check a port against the scene, with the `periodic` axes of a `grid` or a mesh."
function check_port(port::ModePort, model, grid, periodic::NTuple{D,Bool}) where {D}
    a, x₀ = port.axis, port.position
    bloch_term(model) === nothing || throw(ArgumentError("guided modes are real fields: a ModePort does not go with BlochPeriodic boundaries"))
    a ≤ D || throw(ArgumentError("a ModePort along :$(AXIS_NAMES[a]) needs a scene with that axis"))
    periodic[a] && throw(ArgumentError("the $port lies on a periodic axis; end the guide with a CPML"))
    0 < x₀ < model.scene.size[a] || throw(ArgumentError("the $port must lie inside the scene"))
    inside_cpml(model, grid, a, x₀) && throw(ArgumentError("the $port lies inside a CPML layer; move it out"))
    port.window === nothing || length(port.window[1]) == D - 1 || throw(ArgumentError(
        "the window of a ModePort in a $(D)D scene needs $(D - 1) coordinate$(D == 2 ? "" : "s") at each corner"))
    return nothing
end

"""
    PortSection

A [`ModePort`](@ref) on a grid or a mesh, with the fields `port`, `media` and `magnetization`. For its modes
it has the methods

- `used_media(s)`: the media (by number) that the port cuts;
- `mode_solutions(s, ω, direction, near)`: the solver, see [`guided_modes`](@ref);
- `reaction(s, mode, dual; pairs)`: ∫ (E × H′ − E′ × H) · â dA over the port;
- `amplitude(s, m, E, H)`: the amplitude of a mode in the fields that the port measures;
- `overlap(s, m, x)`: the same in the fields of another mode;
- `mode_power(s, m, ω)`: the mean power ½ Re ∫ (E × H*) · â dA; `port_area(s)`: ∫ dA;
- `peak_value(s, m)`: the largest component of E across the guide, at the point where E is largest;
- `edge_part(s, m)`: the largest field where the port ends away from a conductor, over the largest of all.
"""
abstract type PortSection end

"""
    GuidedMode

A mode of a port at one frequency: β (internal units), its fields E and H and those of its
dual, E′ and H′, at the points of the port (nodes × 3 × items), all taken to the plane of the
port. ½ Re ∫ (E × H*) · â dA = ±1, and ∫ (E × H′ − E′ × H) · â dA is 1 for the mode itself and
0 for the others.
"""
struct GuidedMode
    β::ComplexF64
    E::Array{ComplexF64,3}
    H::Array{ComplexF64,3}
    E′::Array{ComplexF64,3}
    H′::Array{ComplexF64,3}
end

"The mode times c: its dual, which measures it, gets the factor 1/c."
scaled(m::GuidedMode, c) = GuidedMode(m.β, c .* m.E, c .* m.H, m.E′ ./ c, m.H′ ./ c)

"Whether the modes of a port that run in opposite directions are mirror images, as they are without magnetization."
is_reciprocal(s::PortSection) = all(iszero, s.magnetization) || !any(i -> is_gyrotropic(s.media[i]), used_media(s))

"The mirror image of E times c across a plane normal to `axis`. That of H, an axial vector, is `mirrored(H, axis, -1)`."
mirrored(E, axis, c = 1) = (F = c .* E; F[:, axis, :] .*= -1; F)
mirrored(m::GuidedMode, axis) = GuidedMode(-m.β, mirrored(m.E, axis), mirrored(m.H, axis, -1), mirrored(m.E′, axis, -1), mirrored(m.H′, axis))

"The largest refractive index of the transparent media (Re ε > 0, loss tangent below 0.1) among the permittivities ε."
function core_index(port::ModePort, ε)
    transparent = [real(e) for e in ε if real(e) > 0 && abs(imag(e)) < 0.1 * real(e)]
    isempty(transparent) && throw(ArgumentError("no medium in the $port is transparent: give it an `index` close to that of the mode"))
    return sqrt(maximum(transparent))
end

"""
    guided_modes(s::PortSection, ω, direction; count, near = nothing, least = count) -> Vector{GuidedMode}

The `count` modes of a port that run along ±`axis` for `direction` = ±1, at the frequency ω
(internal units), in the order of the distance of β from the target: the core index of the
port, or `near`. Modes beyond their cutoff carry no power and are left out. It is an error if
fewer than `least` remain.

`mode_solutions(s, ω, direction, near)` returns a function and the largest number it takes. The
function gives that many of the nearest solutions and of their duals, each as (β, E, H, error),
where the fields of a dual vary as e^{−iβx} and `error` is a measure of the error of the mesh.
"""
function guided_modes(s::PortSection, ω, direction; count, near = nothing, least = count)
    solutions, limit = mode_solutions(s, ω, direction, near)
    wanted = min(count + 1, limit)                                # the next one may belong to a pair with the last
    while true
        modes, duals = solutions(wanted)
        found = min(length(modes), length(duals)) > (wanted < limit ? count : 0) ? paired(s, modes, duals, count) : GuidedMode[]
        if wanted == limit || length(found) ≥ count
            guided = filter(m -> carries_power(s, m, ω), first(found, count))
            length(guided) ≥ least || throw(ArgumentError(
                "the $(s.port) guides only $(length(guided)) of the $count modes nearest to its `index`: the others carry no power"))
            return [normalized(s, m, ω) for m in guided]
        end
        wanted = min(2wanted, limit)
    end
end

"""
    paired(s, modes, duals, count) -> Vector{GuidedMode}

Give each of the first `count` modes the dual that sees only it, among them and the partners of the
last one. Degenerate modes are first combined so that each has its electric field along one axis as
far as possible, the first across axis first.

Modes count as degenerate if the mesh cannot tell them apart. The energy of ∇ · H, over that of
ω²|H|², is zero in an exact mode and falls with the error of the mesh: in round and square
guides it was 4 to 40 times the fraction by which the mesh split β of the two polarizations.
"""
function paired(s::PortSection, modes, duals, count)
    found = 1:min(length(modes), length(duals))
    table(; pairs...) = [reaction(s, modes[j], duals[i]; pairs...) for i in found, j in found]
    N = table()
    # The last solutions may be half of a degenerate pair, whose dual is missing.
    regular(n) = n == 1 || cond(N[1:n, 1:n] ./ maximum(abs, N[1:n, 1:n]; dims = 2)) < 1e8
    degenerate(a, b) = abs(b[1] - a[1]) < max(a[4], b[4], 1e-7) * abs(a[1])
    n = something(findlast(regular, found))
    V = Matrix{ComplexF64}(I, n, n)
    i = 1
    while i ≤ min(n, count)
        j = i
        while j < n && degenerate(modes[i], modes[j+1])
            j += 1
        end
        if j > i
            # The part of the reaction from E along the first axis across: 1 or 0 for a polarized mode.
            T = table(pairs = (s.port.axis == 2 ? (2, 1, -1) : (1, 2, 1),))
            F = eigen(N[i:j, i:j] \ T[i:j, i:j])
            V[i:j, i:j] = F.vectors[:, sortperm(F.values; by = real, rev = true)]
        end
        i = j + 1
    end
    # The next solutions are of no use here. On a mesh the duals would see a little of them, and which of two equally distant ones comes first is chance.
    used = 1:min(n, i - 1)
    V = V[used, used]
    W, V⁻¹ = inv(N[used, used] * V), inv(V)
    β(j) = sum(V⁻¹[j, k] * modes[k][1] * V[k, j] for k in used)
    combine(list, part, c) = sum(c[k] .* list[k][part] for k in used)
    return [GuidedMode(β(j), combine(modes, 2, V[:, j]), combine(modes, 3, V[:, j]), combine(duals, 2, W[j, :]), combine(duals, 3, W[j, :]))
            for j in used]
end

"Whether a mode carries power, against the most that fields of its size could carry."
carries_power(s::PortSection, m::GuidedMode, ω) = abs(mode_power(s, m, ω)) > 1e-9 * port_area(s) * norm(m.E) * norm(m.H) / length(m.E)

"The mode with a mean power of 1 and a fixed phase: its `peak_value` is real and positive."
function normalized(s::PortSection, m::GuidedMode, ω)
    m = scaled(m, 1 / sqrt(abs(mode_power(s, m, ω))))
    v = peak_value(s, m)
    return scaled(m, abs(v) / v)
end

"Warn if a mode has not decayed where its port ends away from a conductor."
function warn_unconfined(s::PortSection, m::GuidedMode)
    part = edge_part(s, m)
    part > 0.01 && @warn "The mode at the $(s.port) still has $(round(100part; sigdigits = 2)) % of its largest field where the port ends. " *
                         "Give it more room: a wider scene or window."
    return nothing
end

"""
    ModeBand

Modes of a port along one direction at a few frequencies, as polynomials of ω between them.
`modes[k][m]` is mode m at the frequency `ω[k]`; its phase follows that at the middle one.
"""
struct ModeBand
    ω::Vector{Float64}
    modes::Vector{Vector{GuidedMode}}
end

"The frequencies of a band: those of the list if there are at most `n`, or n Chebyshev points over it."
function band_frequencies(ω, n)
    list = sort!(unique(collect(Float64, ω)))
    length(list) ≤ n && return list
    lo, hi = extrema(list)
    return [(lo + hi) / 2 - (hi - lo) / 2 * cos((2k - 1) * π / (2n)) for k in 1:n]
end

function ModeBand(s::PortSection, ω, direction)
    middle, count = cld(length(ω), 2), s.port.modes
    modes = Vector{Vector{GuidedMode}}(undef, length(ω))
    modes[middle] = guided_modes(s, ω[middle], direction; count)
    for (range, step) in ((middle+1:length(ω), -1), (middle-1:-1:1, 1)), k in range
        last = modes[k + step]
        modes[k] = [followed(s, m, ω[k], ω[k] / ω[k + step], direction) for m in last]
    end
    return ModeBand(ω, modes)
end

"The band of the modes that run the other way, against those of `band` along `direction`."
reversed(s::PortSection, band::ModeBand, direction) =
    is_reciprocal(s) ? ModeBand(band.ω, [map(m -> mirrored(m, s.port.axis), modes) for modes in band.modes]) : ModeBand(s, band.ω, -direction)

"The mode at the frequency ω that continues the mode `m` of a frequency nearby, with the same phase."
function followed(s::PortSection, m::GuidedMode, ω, ratio, direction)
    # Two modes of power 1 have an overlap near 1 if they are the same, and near 0 otherwise.
    for count in (1, s.port.modes + 1)
        found = guided_modes(s, ω, direction; count, near = m.β * ratio, least = 1)
        c = [overlap(s, m, x) for x in found]
        best = argmax(abs.(c))
        (count > 1 || abs(c[best]) > 0.9) && return scaled(found[best], abs(c[best]) / c[best])
    end
end

"Mode m of a band at the frequency ω."
function (b::ModeBand)(m, ω)
    w = [prod((ω - b.ω[j]) / (b.ω[k] - b.ω[j]) for j in eachindex(b.ω) if j != k; init = 1.0) for k in eachindex(b.ω)]
    mix(f) = sum(w[k] .* getfield(b.modes[k][m], f) for k in eachindex(w))
    return GuidedMode(mix(:β), mix(:E), mix(:H), mix(:E′), mix(:H′))
end

"The factors from the fields of a mode of power 1 in internal units to those of 1 W (1 W/m in 2D) in V/m and A/m."
function mode_units(units, D)
    E, H = unit_scale(units, ElectricField()), unit_scale(units, MagneticField())
    power = E * H * unit_scale(units, Length())^(D - 1)
    return E / sqrt(power), H / sqrt(power)
end

"""
    guided_modes(ws, port; wavelength, direction = port.direction) -> Vector

Return the modes of a [`ModePort`](@ref) at one `wavelength` (m), `port.modes` in number, which
propagate along +`axis` or −`axis` for `direction` = ±1. Each mode is a NamedTuple with

- `index`: the effective index, n = `direction` β c₀/ω for fields ∝ e^{i(βx − ωt)}. Im n > 0 if the
  mode decays along its direction of propagation;
- `E` (V/m) and `H` (A/m): its complex fields in the plane of the port, points × 3 × faces, for a
  power of 1 W (in 2D 1 W/m). Where E across the guide is largest, its largest component is real
  and positive;
- `position` (m): of these points, points × axes of the scene × faces.

On a DG mesh, the points are the nodes of the element faces. On a Yee grid, they are the nodes of
the grid in the port, all in one face and ordered along the first axis across the guide first.
Each component is interpolated to these points from its own positions.
"""
guided_modes(ws, port::ModePort; wavelength, direction = port.direction) = port_modes(ws, port, to_si(wavelength, Length()), checked_direction(direction))

checked_direction(d) = d in (1, -1) ? Int(d) : throw(ArgumentError("the direction of a mode is +1 or -1; got $d"))

# ---------------------------------------------------------------------------------------

"""
    nearest_modes(solve, Q₁, Q₂, count) -> (δ, U)
    nearest_modes(solve, Q₁, count)

The `count` smallest δ with (Q₀ + δ Q₁ + δ² Q₂) u = 0, or without the last term, and their vectors.
`solve(x)` returns Q₀⁻¹ x.
"""
function nearest_modes(solve, Q₁, Q₂, count)
    n = size(Q₁, 1)
    next(x) = (u = view(x, 1:n); v = view(x, n+1:2n); [v; -solve(Q₁ * v + Q₂ * u)])       # (u, u/δ) → (u/δ, u/δ²)
    μ, X = largest_eigenvalues(next, ComplexF64, 2n, count)
    return 1 ./ μ, X[1:n, :]
end

function nearest_modes(solve, Q₁, count)
    μ, X = largest_eigenvalues(x -> -solve(Q₁ * x), eltype(Q₁), size(Q₁, 1), count)
    return 1 ./ μ, X
end

"""
    largest_eigenvalues(next, T, n, count) -> (μ, X)

The `count` largest eigenvalues of the linear map `next` on vectors of n numbers T, and their
vectors: an Arnoldi iteration. It runs from two vectors at a time, and so finds both modes of a
degenerate pair.
"""
function largest_eigenvalues(next, ::Type{T}, n, count; tol = 1e-13, steps = 200) where {T}
    b = 2
    steps = min(steps, n)
    X, h = zeros(T, n, steps + b), zeros(T, steps + b, steps)
    start(k) = T[T <: Real ? cos(0.9i^1.1 - 2k) : complex(sin(1.7i^1.3 + 3k), cos(0.9i^1.1 - 2k)) for i in 1:n]      # holds a part of every mode
    # Vector k + 1 of the basis from y = X c + r X[:, k + 1]. Where the iteration has nothing new to add, r = 0 and
    # it goes on with another vector.
    function extend!(y, k)
        before = norm(y)
        c, r = project_out!(y, view(X, :, 1:k))
        new = r > 1e-13 * before
        if k < n
            new || (y = start(k); project_out!(y, view(X, :, 1:k)))
            X[:, k+1] = y ./ norm(y)
        end
        return c, new ? r : 0.0
    end
    foreach(k -> extend!(start(k), k), 0:b-1)
    for m in 1:steps
        known = m + b - 1
        h[1:known, m], h[known+1, m] = extend!(next(view(X, :, m)), known)
        m ≥ count + 8 && m % 4 == 0 || m == steps || continue
        F = eigen(h[1:m, 1:m])
        best = sortperm(F.values; by = abs, rev = true)[1:min(count, m)]
        error = maximum(norm(view(h, m+1:m+b, 1:m) * F.vectors[:, j]) / abs(F.values[j]) for j in best)
        if error < tol || m == steps
            error < 1e-6 || throw(ErrorException("the search for guided modes did not converge; give the ModePort an `index` close to that of the mode"))
            return F.values[best], view(X, :, 1:m) * F.vectors[:, best]
        end
    end
end

"Take the part along the orthonormal columns of X out of y. Returns its coefficients and the norm of what is left."
function project_out!(y, X)
    c, r = zeros(eltype(X), size(X, 2)), norm(y)
    while true
        d = X' * y
        mul!(y, X, d, -1, 1)
        c .+= d
        r, last = norm(y), r
        r ≥ 0.5 * last && return c, r                    # else rounding errors along X count: once more
    end
end
