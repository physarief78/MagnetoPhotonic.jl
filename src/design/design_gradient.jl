# Derivatives of a result by the density of a design region, for the price of one more run.
#
# At a frequency ω the grid's equations for its spectra x = (E, H) are linear, A x = b, with the currents of the sources in b.
# With the volumes of the sites as weights the matrix A of a reciprocal medium is symmetric. A magnetization m makes it
# A(m)ᵀ = A(−m), since ε(m)ᵀ = ε(−m). An objective f whose derivatives by the spectra are a, df = Re aᵀ dx, changes with a density ρ by
#
#     df/dρ = Re aᵀ dx/dρ = −Re aᵀ A(m)⁻¹ (dA/dρ) x = −Re λᵀ (dA/dρ) x,        A(−m) λ = a .
#
# λ is again a field on the grid: that of a second run with the magnetization −m, and the wavevector −k of a Bloch-periodic
# cell, driven by currents with the spectra a in the places of the monitors. dA/dρ is not zero in the design region only, where it multiplies
# E by a number. So both runs together give the derivatives by all densities, at all frequencies.
#
# All of this holds for the discrete equations, with the frequencies Ω and W of the grid in the place of ω, so the gradient is that of
# the numbers which the simulation returns. In the layers of a CPML the matrix is symmetric for fields that are stretched
# like the coordinates. This changes nothing outside the layers, where all monitors, sources and regions lie.

"The derivatives a of an objective by the spectra at the sites of E and H of a Yee grid: for each site a value for each frequency."
struct SpectrumSlopes
    ω::Vector{Float64}
    E::Dict{Int,Vector{ComplexF64}}
    H::Dict{Int,Vector{ComplexF64}}
end
field_slopes(::YeeGrid, ω) = SpectrumSlopes(ω, Dict{Int,Vector{ComplexF64}}(), Dict{Int,Vector{ComplexF64}}())
has_slopes(d::SpectrumSlopes, w) = any(a -> !iszero(a[w]), values(d.E)) || any(a -> !iszero(a[w]), values(d.H))

function add_slope!(d::SpectrumSlopes, field, site, ω, a)
    iszero(a) && return nothing
    w = searchsortedfirst(d.ω, ω)
    get!(() -> zeros(ComplexF64, length(d.ω)), field === :E ? d.E : d.H, site)[w] += a
    return nothing
end

# ---------------------------------------------------------------------------------------
# What each monitor can be differentiated by. `spectra(state, r)` are the entries of its result r that the derivatives are taken by, `nothing`
# if there are none, and `with_spectra(state, r, new, run)` is the result with `new` ones and all that follows from them.
# `monitor_frequencies(state)` are the frequencies, and `add_slopes!(d, state, run, s)` adds the derivatives by the fields to `d`, given those by the
# spectra: s = ∂f/∂x + i ∂f/∂y for each number x + iy, so df = Re(s* dz).

spectra(state, r) = nothing
spectra(::FluxSpectrumState, r) = (; r.flux)
spectra(::FieldSpectrumState, r) = (; r.E)
spectra(::SParameterYeeState, r) = (; r.S)
spectra(s::NearToFarState, r) = s.monitor.directions === nothing ? (; r.flux, forward = r.forward.E, backward = r.backward.E) : (; r.flux, far = r.E)

with_spectra(state, r, new, run) = merge(r, new)
function with_spectra(s::NearToFarState, r, new, run)
    s.monitor.directions === nothing || return merge(r, (; new.flux, E = new.far, intensity = far_intensity(s, run.model, run.units, new.far)))
    side(old, E) = merge(old, (; E, flux = order_flux(s, run.model, run.units, old.directions, E)))
    return merge(r, (; new.flux, forward = side(r.forward, new.forward), backward = side(r.backward, new.backward)))
end

monitor_frequencies(s::FluxSpectrumState) = Vector{Float64}(Array(s.ω))
monitor_frequencies(s::FieldSpectrumState) = Vector{Float64}(Array(s.spectra.ω))
monitor_frequencies(s::SParameterYeeState) = s.ω_host

function add_slopes!(d::SpectrumSlopes, m::FieldSpectrumState, run, s)
    scale, sites = field_scale(run), Array(m.spectra.site)
    for (w, ω) in enumerate(monitor_frequencies(m)), i in eachindex(sites)
        add_slope!(d, :E, sites[i], ω, conj(s.E[m.component[i], w]) * m.weight[i] * scale)
    end
    return nothing
end

"Adds the derivatives by E_e and H_h at the point (u, v) of a plane. H on the plane is the mean of its values on both sides."
function add_plane_slopes!(d::SpectrumSlopes, p::FluxPlane, grid, (u, v, e, h), ω, by_E, by_H)
    linear, node⁻ = LinearIndices((array_size(grid)..., 3)), prev_index(p.node, nsites(grid.axes[p.axis]))
    site(node, component) = linear[place(p.axis, node, u + p.offset[1], v + p.offset[2])..., component]
    add_slope!(d, :E, site(p.node, e), ω, by_E)
    add_slope!(d, :H, site(p.node, h), ω, by_H / 2)
    add_slope!(d, :H, site(node⁻, h), ω, by_H / 2 * phase_before(grid, p.axis, p.node))
    return nothing
end

"The spectra of the components of E and H across a plane, on the host: E_e = E[e], H_h = H[h]."
function plane_spectra(p::FluxPlane)
    b, c = mod1(p.axis + 1, 3), mod1(p.axis + 2, 3)
    Eb, Ec, Hb, Hc = map(x -> ComplexF64.(Array(x)), (p.Eb, p.Ec, p.Hb, p.Hc))
    return Dict(b => Eb, c => Ec), Dict(b => Hb, c => Hc)
end

# The flux Σ area Re(E_e H_h*).
function add_slopes!(d::SpectrumSlopes, m::FluxSpectrumState, run, s)
    all(iszero, s.flux) && return nothing
    scale = spectral_weight(run.model) * flux_scale(run.units, dimension(run.grid))
    for p in m.planes
        E, H = plane_spectra(p)
        plane_points(p) do u, v, e, h, area
            for (w, ω) in enumerate(monitor_frequencies(m))
                factor = s.flux[w] * scale * area
                add_plane_slopes!(d, p, run.grid, (u, v, e, h), ω, factor * conj(H[h][w, u, v]), factor * conj(E[e][w, u, v]))
            end
        end
    end
    return nothing
end

"""
    radiation_slopes(m, run, s) -> [[(K, by_N, by_L), …], …]

For each frequency the far waves on which an objective depends: their wavevectors K, and its derivatives by the radiation integrals N(K) and L(K). With a those by E
of a wave along n̂, they are Z(a − n̂ n̂·a) and n̂ × a.
"""
function radiation_slopes(m::NearToFarState, run, s)
    waves = far_waves(m, run.model, run.units)
    by_far = map((s, side) -> reshape(s, 3, size(side)...), s[keys(waves)], waves)
    return map(enumerate(monitor_frequencies(m.near))) do (w, ω)
        by_wave = NTuple{3,NTuple{3,ComplexF64}}[]
        for (side, a) in zip(waves, by_far), i in axes(side, 1)
            n̂, factor = side[i, w].d, side[i, w].factor
            (iszero(factor) || all(iszero, view(a, :, i, w))) && continue
            a′ = factor .* conj.((a[1, i, w], a[2, i, w], a[3, i, w]))
            push!(by_wave, (m.index * ω .* n̂, (a′ .- dot3(n̂, a′) .* n̂) ./ m.index, cross3(n̂, a′)))
        end
        by_wave
    end
end

function add_slopes!(d::SpectrumSlopes, m::NearToFarState, run, s)
    add_slopes!(d, m.near, run, s)
    for (ω, by_wave) in zip(monitor_frequencies(m.near), radiation_slopes(m, run, s))
        isempty(by_wave) && continue
        for p in m.near.planes
            plane_points(p) do u, v, e, h, area
                r = site_position(run.grid, :E, e, place(p.axis, p.node, u + p.offset[1], v + p.offset[2]))
                by_E = by_H = 0.0im                                  # M_h = −area E_e and J_e = −area H_h
                for (K, by_N, by_L) in by_wave
                    phase = cis(-dot3(K, r))
                    by_E -= area * phase * by_L[h]
                    by_H -= area * phase * by_N[e]
                end
                add_plane_slopes!(d, p, run.grid, (u, v, e, h), ω, by_E, by_H)
            end
        end
    end
    return nothing
end

function add_slopes!(d::SpectrumSlopes, m::SParameterYeeState, run, s)
    linear = LinearIndices((array_size(run.grid)..., 3))
    for (port, S) in zip(m.ports, s.S)
        (; section, out) = port
        (; range, node, across) = section
        a, behind = section.port.axis, node - section.port.direction
        for mode in axes(S, 2), (w, ω) in enumerate(m.ω_host)
            weights = amplitude_weights(section, out(mode, ω))
            for (l, J) in enumerate(CartesianIndices(length.(range))), t in across
                at(i) = linear[place(a, i, range[1][J[1]], range[2][J[2]])..., t]
                factor = conj(S[w, mode]) / m.a[w]
                add_slope!(d, :E, at(behind), ω, factor * weights.E[l, t])
                add_slope!(d, :H, at(min(node, behind)), ω, factor * weights.H[l, t])
            end
        end
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# The objective. It sees the results of the monitors with dual numbers in the entries above.

const LIGHT_MONITORS = "a FluxSpectrum, a FieldSpectrum, an SParameterMonitor or a NearToFarMonitor"

"In the place of the result of a monitor that `design_gradient` cannot differentiate by; `others` are those that it can."
struct NoGradient
    name::Symbol
    monitor::Symbol
    others::String
end
Base.getproperty(x::NoGradient, ::Symbol) = no_gradient(x)
Base.getindex(x::NoGradient, i...) = no_gradient(x)
no_gradient(x::NoGradient) = throw(ArgumentError(
    "the objective uses the $(getfield(x, :monitor)) :$(getfield(x, :name)), which design_gradient cannot differentiate by. It can use $(getfield(x, :others))"))

"How many real numbers the arrays and scalars in x hold."
count_numbers(::Real) = 1
count_numbers(x::AbstractArray{<:Real}) = length(x)
count_numbers(x::AbstractArray{<:Complex}) = 2length(x)
count_numbers(x::NamedTuple) = sum(count_numbers, x; init = 0)

"These numbers one after the other: of a complex array first the real and then the imaginary parts."
numbers(x::Real) = [Float64(x)]
numbers(x::AbstractArray{<:Real}) = vec(x)
numbers(x::AbstractArray{<:Complex}) = [real.(vec(x)); imag.(vec(x))]
numbers(x::NamedTuple) = reduce(vcat, map(numbers, values(x)); init = Float64[])

"The structure x with other numbers."
with_numbers(::Real, v) = only(v)
with_numbers(x::AbstractArray{<:Real}, v) = reshape(v[eachindex(v)], size(x))
with_numbers(x::AbstractArray{<:Complex}, v) = (n = length(x); reshape(complex.(v[1:n], v[n+1:2n]), size(x)))
function with_numbers(x::NamedTuple{names}, v) where {names}
    ends = cumsum([0; map(count_numbers, collect(values(x)))])
    return NamedTuple{names}(ntuple(i -> with_numbers(x[i], view(v, ends[i]+1:ends[i+1])), length(names)))
end

"The spectra among the results of a run, under the names of their monitors."
function run_spectra(run)
    found = [monitor_name(k) => spectra(run.monitors[k], run.results[k]) for k in keys(run.monitors)]
    return NamedTuple(filter(p -> last(p) !== nothing, found))
end
monitor_name(k) = k isa Symbol ? k : Symbol(k)

"The results of a run with other numbers in their spectra."
function results_with(run, new)
    replaced = map(keys(run.monitors)) do k
        name = monitor_name(k)
        haskey(new, name) ? with_spectra(run.monitors[k], run.results[k], new[name], run) : NoGradient(name, nameof(typeof(run.model.monitors[k])), get(run, :others, LIGHT_MONITORS))
    end
    return run.results isa NamedTuple ? NamedTuple{keys(run.results)}(replaced) : replaced
end

# ---------------------------------------------------------------------------------------
# The two runs.

@doc raw"""
    design_gradient(f, model, settings; tstop, backend = CPU(), precision = Float64Precision(), tolerance = 1e-6, verbose = false)
    design_gradient(f, (model₁, model₂, …), settings; …)  ->  (; value, gradient, unsettled, results)

Return the value of an objective and its derivatives with respect to all values of the `density` of the [`DesignRegion`](@ref) in the
scene, at the cost of about two runs:

```julia
guide(density) = MaxwellModel(scene_with(DesignRegion(silicon; from, to, density)); terms, sources, boundaries, monitors = (; S))
(; value, gradient) = design_gradient(r -> abs2(r.S.S.out[1]), guide(density), YeeFDTD(dx = 25e-9); tstop = 400e-15)
```

The function `f` receives the results of the monitors, as returned by [`solve!`](@ref), and returns a real number. It may use the values
of every [`FluxSpectrum`](@ref), [`FieldSpectrum`](@ref), [`SParameterMonitor`](@ref) and [`NearToFarMonitor`](@ref), together with
ordinary functions such as `abs2`, `angle`, `sum` or `log`. `gradient` has the size of `density`; with several regions it is a vector with
one array for each.

With several models, `f(r₁, r₂, …)` receives the results of each. The models contain the same regions and differ, for example, in
the port that is driven: an isolator transmits light from the left, S₂₁, and blocks it from the right, S₁₂. Each model requires two
runs.

The second run sends light back from the monitors through the same scene with the magnetization reversed. With **E** the light of
the first run and **λ** that of the second, the derivative is

```math
\frac{\partial f}{\partial ρ(\mathbf r)} = \mathrm{Re} \sum_ω -iω\, \mathbf λ · [\mathbf ε_\mathrm{medium}(ω) - \mathbf ε_\mathrm{below}(ω)]\, \mathbf E ,
```

by Lorentz reciprocity, ``\mathbf ε(\mathbf m)^\mathsf{T} = \mathbf ε(-\mathbf m)``. Without the reversal, the gradient of a one-way device would be
incorrect. Since the formula is applied to the discrete equations, the gradient is that of the values which the run returns. Its accuracy is limited
by three factors: the light that remains at `tstop`, the `tolerance` for the spectra of the light sent back, and rounding, which amounts to about 10⁻⁴
with [`MixedPrecision`](@ref). `unsettled` states how much the gradient still changed during the last tenth of the runs, relative to its size. It is
`Inf` if a nonzero gradient falls to zero, and above 1 % a warning recommends a longer `tstop`. Light that travels along a periodic cell leaves the
scene extremely slowly, and a single point emits such light in the second run. In a periodic cell, the objective should therefore be based on
diffraction orders; otherwise the scene needs absorbing layers on all sides.

The magnetization has to remain constant during the run, and the media in the region may not be magneto-optic themselves, although
magnets may be placed anywhere outside it. The region should be kept out of the ports and of the absorbing layers.
"""
function design_gradient(f, models::Tuple{Vararg{MaxwellModel}}, settings::YeeFDTD; tstop, backend = CPU(),
                         precision::PrecisionPolicy = Float64Precision(), units::OpticalUnits = OpticalUnits(), tolerance = 1e-6, verbose::Bool = false, ranks = nothing)
    ranks === nothing || throw(ArgumentError("design_gradient does not run on several ranks yet"))
    return gradient_by_two_runs(f, models, settings; tstop, tolerance, options = (; backend, precision, units, verbose))
end

function design_gradient(f, model::MaxwellModel, settings; kwargs...)
    (; value, gradient, unsettled, results) = design_gradient(f, (model,), settings; kwargs...)
    return (; value, gradient, unsettled, results = only(results))
end

design_gradient(f, models::Tuple{Vararg{MaxwellModel}}, ::NodalDGTD; kwargs...) =
    throw(ArgumentError("a DesignRegion is a pattern on a Yee grid: use design_gradient with YeeFDTD"))

function check_design_time(tstop)
    t = to_si(tstop, Time())
    0 < t < Inf || throw(ArgumentError("design_gradient needs a tstop later than 0 and finite"))
end

function check_spectral_options(tstop, tolerance)
    check_design_time(tstop)
    0 ≤ tolerance < Inf || throw(ArgumentError("the tolerance of design_gradient must be finite and nonnegative"))
end

"The work of [`design_gradient`](@ref) for a pattern. Without `reverse` the second runs keep m and k as they are, which is wrong for one-way devices."
function gradient_by_two_runs(f, models, settings; tstop, tolerance, options, reverse = true)
    isempty(models) && throw(ArgumentError("design_gradient needs a model"))
    check_spectral_options(tstop, tolerance)
    regions = map(m -> design_regions(m.scene), models)
    all(r -> length(r) == length(regions[1]) && all(((a, b),) -> a.fraction == b.fraction && a.density == b.density, zip(r, regions[1])), regions) ||
        throw(ArgumentError("the models of design_gradient hold different designs: give them the same DesignRegions"))
    runs = map(m -> first_run(m, settings, tstop, options), models)
    value, slopes = objective_slopes(f, runs)
    parts = map((run, s) -> fraction_slopes(run, second_run(run, s, tolerance, options; reverse)), runs, slopes)
    gradient, before = ([density_slopes(r, sum(p[k][i] for p in parts)) for (i, r) in enumerate(regions[1])] for k in (:at_end, :before))
    return (; value, gradient = length(gradient) == 1 ? only(gradient) : gradient, unsettled = unsettled_part(gradient, before), results = map(r -> r.results, runs))
end

"The value of the objective f for the results of some runs, and its derivatives by the spectra of each run, under the names of their monitors."
function objective_slopes(f, runs)
    parts = NamedTuple{ntuple(i -> Symbol(i), length(runs))}(map(run_spectra, runs))
    objective(parts) = f(map(results_with, runs, values(parts))...)
    value = objective(parts)
    value isa Real || throw(ArgumentError("the objective of design_gradient must return a real number; got $(typeof(value))"))
    isfinite(value) || throw(ArgumentError("the objective of design_gradient must be finite, got $value"))
    used = count_numbers(parts) > 300 ? used_arrays(objective, parts) : parts
    slopes = ForwardDiff.gradient(v -> objective(with_arrays(parts, with_numbers(used, v))), numbers(used))
    all(isfinite, slopes) || throw(ArgumentError("the objective has no finite derivatives by the results of the monitors at this design"))
    return value, values(with_arrays(with_numbers(parts, zeros(count_numbers(parts))), with_numbers(used, slopes)))
end

"""
Find which arrays the objective uses before differentiating every entry of a large result.
One ordinary directional derivative per array can vanish by cancellation even when the
individual derivatives are nonzero. Mark only that array's tangent with NaN so a sum or
difference cannot cancel the marker. The primal values are unchanged. This pass may keep
extra arrays, and the actual gradient is always computed afresh with ordinary seeds.
"""
function used_arrays(objective, parts)
    v, lengths = numbers(parts), array_lengths(parts)
    array = [a for a in eachindex(lengths) for _ in 1:lengths[a]]
    marked(s) = with_numbers(parts, [mark_tangent(v[i], s[array[i]]) for i in eachindex(v)])
    hits = ForwardDiff.gradient(s -> objective(marked(s)), zeros(length(lengths)))
    return something(picked(parts, with_numbers(parts, hits[array])), (;))
end

function mark_tangent(x, seed::ForwardDiff.Dual{Tag,V,N}) where {Tag,V,N}
    markers = ntuple(i -> iszero(ForwardDiff.partials(seed)[i]) ? 0.0 : NaN, Val(N))
    return ForwardDiff.Dual{Tag}(x, markers)
end

array_lengths(::Real) = [1]
array_lengths(x::AbstractArray) = [count_numbers(x)]
array_lengths(x::NamedTuple) = reduce(vcat, map(array_lengths, values(x)); init = Int[])

"The arrays and scalars in x for which those in the same places of `hits` hold more than zeros, or nothing."
picked(x::Real, hits) = iszero(hits) ? nothing : x
picked(x::AbstractArray, hits) = all(iszero, hits) ? nothing : x
function picked(x::NamedTuple, hits)
    found = filter(p -> last(p) !== nothing, [name => picked(x[name], hits[name]) for name in keys(x)])
    return isempty(found) ? nothing : NamedTuple(found)
end

"The structure x with the arrays and scalars that `new` holds in the same places."
with_arrays(::Real, new) = new
with_arrays(x::AbstractArray, new) = new
with_arrays(x::NamedTuple, new) = merge(x, NamedTuple{keys(new)}(map(name -> with_arrays(x[name], new[name]), keys(new))))

"How much a gradient changed during the last tenth of the runs, relative to its size, with a warning if that is more than 1 %."
function unsettled_part(gradient, before)
    size_ = norm(map(norm, gradient))
    change = norm([norm(g .- b) for (g, b) in zip(gradient, before)])
    isfinite(size_) && isfinite(change) || throw(ArgumentError("design_gradient produced a nonfinite gradient"))
    if iszero(size_)
        iszero(change) && return 0.0
        @warn "The design gradient fell to zero during the last tenth of the runs. Make tstop longer to check convergence."
        return Inf
    end
    part = change / size_
    part > 0.01 && @warn "There is light left at tstop: the design gradient still changed by $(round(100part; sigdigits = 2)) % during the last tenth " *
        "of the runs. Make tstop longer."
    return part
end

"The wavelengths (m) of the spectra that `design_gradient` can use."
design_wavelengths(m) = Float64[]
design_wavelengths(m::Union{FluxSpectrum,FieldSpectrum,SParameterMonitor}) = m.wavelengths
design_wavelengths(m::NearToFarMonitor) = m.near.wavelengths

"""
The workspace of a model with one more monitor, `watch(ω)`, for the light that the gradient needs at the frequencies ω of the others. Checks whether
the second run can take all terms.
"""
function watched_workspace(model, settings, options, watch)
    foreach(reversed_term, (model.terms..., model.boundaries...))
    ω = sort!(unique(2π / internal(options.units, λ, Length()) for m in model.monitors for λ in design_wavelengths(m)))
    isempty(ω) && throw(ArgumentError("design_gradient needs a FluxSpectrum, a FieldSpectrum, an SParameterMonitor or a NearToFarMonitor in the model"))
    for m in model.monitors
        m isa FluxSpectrum && m.include_layers && throw(ArgumentError("design_gradient does not take a FluxSpectrum with include_layers = true"))
    end
    # Keep the user's monitor names, including a possible monitor named design_light.
    if model.monitors isa NamedTuple
        name = :design_light
        while haskey(model.monitors, name)
            name = Symbol(name, "_")
        end
        watched = merge(model.monitors, NamedTuple{(name,)}((watch(ω),)))
    else
        watched = (model.monitors..., watch(ω))
    end
    return discretize(MaxwellModel(model.scene, model.terms, model.sources, model.boundaries, watched), settings; options...), ω
end

"""
Run a [`watched_workspace`](@ref). What it returns leaves out the fields, so that a graphics card can hold those of the second run. The `light` is what
the last monitor saw, at the end and before the last tenth of the time.
"""
function watched_run!(ws, model, settings, tstop, ω, watch)
    light = watched_light!(ws, tstop)
    own = model.monitors isa NamedTuple ? NamedTuple{keys(model.monitors)} : x -> x[1:end-1]
    monitors = own(ws.monitors)
    return (; model, settings, tstop, ω, watch, grid = grid_of(ws), ws.units, monitors, results = map(m -> result(m, ws), monitors), light)
end
grid_of(ws::YeeWorkspace) = ws.grid
grid_of(ws::DGWorkspace) = ws.mesh

function watched_light!(ws, tstop)
    spectra() = result(last(values(ws.monitors)), ws)
    run_to!(ws, 0.9 * to_si(tstop, Time()))
    before = spectra()
    run_to!(ws, tstop)
    return (; at_end = spectra(), before)
end

"The run of a model with a pattern."
function first_run(model, settings, tstop, options)
    isempty(design_regions(model.scene)) && throw(ArgumentError("design_gradient needs a DesignRegion in the scene"))
    ws, ω = watched_workspace(model, settings, options, RegionSpectra)
    mixture = DesignMixture(ws.model.scene, ws.grid, ws.raster; plane = settings.subpixel isa AnisotropicSubpixel)
    check_design(ws, mixture)
    return (; watched_run!(ws, model, settings, tstop, ω, RegionSpectra)..., scene = ws.model.scene, mixture, ws.raster)
end

"A term or boundary of the first run as the second one needs it: with the magnetization −m and the wavevector −k."
reversed_term(t) = throw(ArgumentError("design_gradient does not take a $(nameof(typeof(t))): it needs a scene that stays the same during the run"))
reversed_term(t::Union{LinearMaxwell,CPML,SphericalPML,Periodic,MurBoundary}) = t
reversed_term(b::BlochPeriodic) = BlochPeriodic(b.axes, -b.wavevector)
reversed_term(t::DispersivePoles) = t.damping_scale === nothing ? t :
    throw(ArgumentError("design_gradient does not take a damping_scale: it needs a scene that stays the same during the run"))
reversed_term(t::VoigtGyrotropy) = VoigtGyrotropy(magnetization = reversed_magnetization(t.magnetization))

reversed_magnetization(::Nothing) = throw(ArgumentError("design_gradient needs a magnetization that stays the same during the run"))
reversed_magnetization(m::Tuple) = .-m
reversed_magnetization(m) = (r...) -> .-checked_magnetization(m(r...))
reversed_magnetization(s::SpinState) = SpinState(s.medium, s.law, s.grid, s.number, s.volume, map(m -> .-m, s.m), s.seed, s.t, s.steps)
function reversed_magnetization(s::MagneticState)
    cells = [MagnetCell(c.Te, c.Tl, c.Ts, map(m -> .-m, c.m), c.sense, c.absorbed, c.lost) for c in s.cells]
    return MagneticState(s.medium, s.magnet, s.easy_axis, s.grid, s.number, s.volume, cells, s.seed, s.t, s.substeps)
end

"Check where the design regions of a run lie and what they hold."
function check_design(ws::YeeWorkspace{N}, mixture) where {N}
    (; grid, raster, model) = ws
    index, sites = CartesianIndices(raster.pure), region_sites(raster, grid)
    isempty(sites) && throw(ArgumentError("the DesignRegion lies outside the scene or below another shape"))
    for a in 1:N
        x = [(ax = grid.axes[a]; i = index[s][a]; index[s][4] == a ? (ax.nodes_si[i] + ax.nodes_si[i + 1]) / 2 : ax.nodes_si[i]) for s in sites]
        any(x -> inside_cpml(model, grid, a, x), extrema(x)) && throw(ArgumentError(
            "the DesignRegion reaches into the CPML along :$(AXIS_NAMES[a]); end it before the layer"))
    end
    for m in raster.media[unique(mixture.medium)]
        is_gyrotropic(m) && throw(ArgumentError(
            "the density of the DesignRegion changes how much there is of the magneto-optic medium $(m.name): design_gradient takes such media beside the region only"))
    end
    for port in model_ports(model)
        a = port.axis
        node = nearest_node(grid.axes[a], port.position)
        near = ntuple(t -> t == a ? (node-2:node+1) : first(port_range(port, model, grid, t)), 3)
        any(s -> all(t -> index[s][t] in near[t], 1:3), sites) && throw(ArgumentError("the DesignRegion reaches the $port; keep it two cells away"))
    end
    return nothing
end

"The ports of the sources and of the monitors of a model."
model_ports(model) = unique!(ModePort[[s.port for s in model.sources if s isa ModeSource];
                                      [p for m in model.monitors if m isa SParameterMonitor for p in values(m.ports)]])

"The end of the pulse of a source and its σ, in internal units."
function pulse_end(p, units)
    wave = p isa HuygensSurfaceSource ? p.wave : p
    σ = internal(units, wave.duration, Time()) / (2 * sqrt(log(2)))
    return internal(units, something(wave.delay, 6 * wave.duration), Time()) + 5σ, σ
end

"""
    second_run(run, slopes, tolerance, options; reverse) -> (; used, light)

The light that goes back from the monitors into the scene of a run, for the derivatives `slopes` of an objective by the spectra that the run gave. `light` is
what the run watched, with the numbers `used` of the frequencies that take part. The result is `nothing` if all slopes are zero.
"""
function second_run(run, slopes, tolerance, options; reverse)
    back = return_workspace(run, slopes, tolerance, options; reverse)
    back === nothing && return nothing
    return (; back.used, light = map(λ -> back.scale .* λ, watched_light!(back.ws, back.tstop)))
end

"The derivatives of an objective by the `fraction` of each design region: with all the light of both runs, and with that `before` their last tenth."
function fraction_slopes(run, back)
    if back === nothing
        none = [zero(r.fraction) for r in design_regions(run.scene)]
        return (; at_end = none, before = none)
    end
    return map((E, λ) -> region_slopes(run, run.ω[back.used], E[back.used, :], λ), run.light, back.light)
end

"""
    return_workspace(run, slopes, tolerance, options; reverse) -> (; ws, used, scale, tstop)

The workspace of the second run, with the `used` ones of the frequencies of the first. The spectra that it finds times `scale` are
those of the light that belongs to the `slopes`. The result is `nothing` if they are all zero.
"""
function return_workspace(run, slopes, tolerance, options; reverse)
    (; grid, units, model) = run
    d = field_slopes(grid, run.ω)
    for k in keys(run.monitors)
        haskey(slopes, monitor_name(k)) && add_slopes!(d, run.monitors[k], run, slopes[monitor_name(k)])
    end
    used = filter(w -> has_slopes(d, w), eachindex(d.ω))
    isempty(used) && return nothing
    ω = d.ω[used]

    # The pulses are as long as those of the first run and long enough to leave no static field behind.
    t_end = internal(units, to_si(run.tstop, Time()), Time())
    ends = [pulse_end(p, units) for p in model.sources]
    σ = max(maximum(last, ends; init = 0.0), 6 / first(ω))
    F = field_number(model, options.precision)
    currents, scale = SpectralCurrents(current_spectra(grid, d, used)..., ω, σ, tolerance, F)
    after = max(0.0, t_end - maximum(first, ends; init = 0.0))
    t_back = currents.t₀ + max(CURRENT_SPAN * currents.σ, 5 * currents.σ + after)
    t_back > 5t_end && @warn "The second run of design_gradient takes $(round(Int, t_back / t_end)) times as many steps as the first: " *
        "the wavelengths lie close together, and the objective asks for different light at each. Use fewer wavelengths or a larger tolerance."

    turn = reverse ? reversed_term : identity
    back = MaxwellModel(model.scene; terms = map(turn, model.terms), sources = (currents,), boundaries = map(turn, model.boundaries),
                        monitors = (; design_light = run.watch(ω)))
    return (; ws = return_discretize(back, run, options; reverse), used, scale, tstop = si(units, t_back, Time()))
end
return_discretize(model, run, options; reverse) = return_discretize(run.grid, model, run, options; reverse)
return_discretize(::YeeGrid, model, run, options; reverse) = discretize(model, run.settings; options...)

"""
    current_spectra(grid, d, used) -> (J, K)

The electric and magnetic currents that send back the light for the derivatives `d` of an objective by the spectra on a grid: the sites, and the spectra
there at the `used` frequencies. On a Yee grid they are a/V for E and −a/V for H, at the sites that the grid updates.
"""
current_spectra(grid::YeeGrid, d::SpectrumSlopes, used) = current_spectra(grid, d.E, :E, used), current_spectra(grid, d.H, :H, used)
function current_spectra(grid::YeeGrid, slopes, field, used)
    place, n, periodic = CartesianIndices((array_size(grid)..., 3)), ncells(grid), periodic_axes(grid)
    active(I) = field === :E ? is_active_E(I[4], I[1:3], n, periodic) : is_active_H(I[4], I[1:3], n)
    site = sort!([s for s in keys(slopes) if active(Tuple(place[s]))])
    spectrum = zeros(ComplexF64, length(used), length(site))
    for (j, s) in enumerate(site)
        I = Tuple(place[s])
        spectrum[:, j] .= (field === :E ? 1 : -1) / site_volume(grid, field, I[4], I[1:3]) .* view(slopes[s], used)
    end
    return (; site, spectrum)
end
