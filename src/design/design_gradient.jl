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

"The derivatives a of an objective by the spectra at the sites of E and H: for each site a value for each frequency."
struct SpectrumSlopes
    ω::Vector{Float64}
    E::Dict{Int,Vector{ComplexF64}}
    H::Dict{Int,Vector{ComplexF64}}
end
SpectrumSlopes(ω) = SpectrumSlopes(ω, Dict{Int,Vector{ComplexF64}}(), Dict{Int,Vector{ComplexF64}}())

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

# The radiation integrals: with a the derivatives by E of a wave along n̂, those by N are Z(a − n̂ n̂·a) and those by L are n̂ × a.
function add_slopes!(d::SpectrumSlopes, m::NearToFarState, run, s)
    add_slopes!(d, m.near, run, s)
    waves = far_waves(m, run.model, run.units)
    by_far = map((s, side) -> reshape(s, 3, size(side)...), s[keys(waves)], waves)
    for (w, ω) in enumerate(monitor_frequencies(m.near))
        by_wave = NTuple{3,NTuple{3,ComplexF64}}[]
        for (side, a) in zip(waves, by_far), i in axes(side, 1)
            n̂, factor = side[i, w].d, side[i, w].factor
            (iszero(factor) || all(iszero, view(a, :, i, w))) && continue
            a′ = factor .* conj.((a[1, i, w], a[2, i, w], a[3, i, w]))
            push!(by_wave, (m.index * ω .* n̂, (a′ .- dot3(n̂, a′) .* n̂) ./ m.index, cross3(n̂, a′)))
        end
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

"In the place of the result of a monitor that `design_gradient` cannot differentiate by."
struct NoGradient
    name::Symbol
    monitor::Symbol
end
Base.getproperty(x::NoGradient, ::Symbol) = no_gradient(x)
Base.getindex(x::NoGradient, i...) = no_gradient(x)
no_gradient(x::NoGradient) = throw(ArgumentError(
    "the objective uses the $(getfield(x, :monitor)) :$(getfield(x, :name)), which design_gradient cannot differentiate by. " *
    "It can use a FluxSpectrum, a FieldSpectrum, an SParameterMonitor or a NearToFarMonitor"))

"How many real numbers the arrays in x hold."
count_numbers(x::AbstractArray{<:Real}) = length(x)
count_numbers(x::AbstractArray{<:Complex}) = 2length(x)
count_numbers(x::NamedTuple) = sum(count_numbers, x; init = 0)

"These numbers one after the other: of a complex array first the real and then the imaginary parts."
numbers(x::AbstractArray{<:Real}) = vec(x)
numbers(x::AbstractArray{<:Complex}) = [real.(vec(x)); imag.(vec(x))]
numbers(x::NamedTuple) = reduce(vcat, map(numbers, values(x)); init = Float64[])

"The structure x with other numbers."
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
        haskey(new, name) ? with_spectra(run.monitors[k], run.results[k], new[name], run) : NoGradient(name, nameof(typeof(run.model.monitors[k])))
    end
    return run.results isa NamedTuple ? NamedTuple{keys(run.results)}(replaced) : replaced
end

# ---------------------------------------------------------------------------------------
# The two runs.

@doc raw"""
    design_gradient(f, model, settings; tstop, backend = CPU(), precision = Float64Precision(), tolerance = 1e-6, verbose = false)
    design_gradient(f, (model₁, model₂, …), settings; …)  ->  (; value, gradient, unsettled, results)

The value of an objective and its derivatives by all values of the `density` of the [`DesignRegion`](@ref) in the scene, for the price of
about two runs:

```julia
guide(density) = MaxwellModel(scene_with(DesignRegion(silicon; from, to, density)); terms, sources, boundaries, monitors = (; S))
(; value, gradient) = design_gradient(r -> abs2(r.S.S.out[1]), guide(density), YeeFDTD(dx = 25e-9); tstop = 400e-15)
```

`f` takes the results of the monitors, as [`solve!`](@ref) returns them, and gives a real number. It can use the numbers of every
[`FluxSpectrum`](@ref), [`FieldSpectrum`](@ref), [`SParameterMonitor`](@ref) and [`NearToFarMonitor`](@ref), with ordinary functions
such as `abs2`, `angle`, `sum` or `log`. `gradient` has the size of `density`; with several regions it is a vector with an array for each.

With several models `f(r₁, r₂, …)` takes the results of each. They hold the same regions, and differ for example in the port that is
driven: an isolator lets light through from the left, S₂₁, and none from the right, S₁₂. Each model takes two runs.

The second run sends light back from the monitors through the same scene with the magnetization reversed. With **E** the light of
the first run and **λ** that of the second,

```math
\frac{\partial f}{\partial ρ(\mathbf r)} = \mathrm{Re} \sum_ω -iω\, \mathbf λ · [\mathbf ε_\mathrm{medium}(ω) - \mathbf ε_\mathrm{below}(ω)]\, \mathbf E ,
```

by Lorentz reciprocity, ``\mathbf ε(\mathbf m)^\mathsf{T} = \mathbf ε(-\mathbf m)``. Without the reversal the gradient of a one-way device is wrong. The formula is
applied to the equations of the grid, so the gradient is that of the numbers which the run returns. Three things limit its accuracy: the light that is
left at `tstop`; the `tolerance` for the spectra of the light sent back; and rounding, with [`MixedPrecision`](@ref) about 10⁻⁴. `unsettled` tells how much
the gradient still changed during the last tenth of the runs, relative to its size. Above 1 % a warning asks for a longer `tstop`. Light that travels
along a periodic cell hardly leaves at all, and a single point sends it back that way. So take diffraction orders as the aim in such a cell, or give the scene layers on all sides.

The magnetization must not change during the run, and the media in the region must not be magneto-optic themselves: magnets may lie
anywhere beside it. Keep the region out of the ports and of the absorbing layers.
"""
function design_gradient(f, models::Tuple{Vararg{MaxwellModel}}, settings::YeeFDTD; tstop, backend = CPU(),
                         precision::PrecisionPolicy = Float64Precision(), units::OpticalUnits = OpticalUnits(), tolerance = 1e-6, verbose::Bool = false)
    return gradient_by_two_runs(f, models, settings; tstop, tolerance, options = (; backend, precision, units, verbose))
end

function design_gradient(f, model::MaxwellModel, settings; kwargs...)
    (; value, gradient, unsettled, results) = design_gradient(f, (model,), settings; kwargs...)
    return (; value, gradient, unsettled, results = only(results))
end

design_gradient(f, models::Tuple{Vararg{MaxwellModel}}, ::NodalDGTD; kwargs...) =
    throw(ArgumentError("a DesignRegion is a pattern on a Yee grid: use design_gradient with YeeFDTD"))

"The work of [`design_gradient`](@ref). Without `reverse` the second runs keep m and k as they are, which is wrong for one-way devices."
function gradient_by_two_runs(f, models, settings; tstop, tolerance, options, reverse = true)
    isempty(models) && throw(ArgumentError("design_gradient needs a model"))
    regions = map(m -> design_regions(m.scene), models)
    all(r -> length(r) == length(regions[1]) && all(((a, b),) -> a.fraction == b.fraction && a.density == b.density, zip(r, regions[1])), regions) ||
        throw(ArgumentError("the models of design_gradient hold different designs: give them the same DesignRegions"))
    runs = map(m -> first_run(m, settings, tstop, options), models)

    parts = NamedTuple{ntuple(i -> Symbol(i), length(runs))}(map(run_spectra, runs))
    objective(v) = f(map(results_with, runs, values(with_numbers(parts, v)))...)
    v = numbers(parts)
    value = objective(v)
    value isa Real || throw(ArgumentError("the objective of design_gradient must return a real number; got $(typeof(value))"))
    slopes = ForwardDiff.gradient(objective, v)
    all(isfinite, slopes) || throw(ArgumentError("the objective has no finite derivatives by the results of the monitors at this design"))

    back = map((run, s) -> second_run(run, s, settings, tolerance, options; reverse), runs, values(with_numbers(parts, slopes)))
    gradient, before = ([density_slopes(r, sum(b[k][i] for b in back)) for (i, r) in enumerate(regions[1])] for k in (:at_end, :before))
    size_ = sqrt(sum(g -> sum(abs2, g), gradient))
    unsettled = iszero(size_) ? 0.0 : sqrt(sum(((g, b),) -> sum(abs2, g .- b), zip(gradient, before))) / size_
    unsettled > 0.01 && @warn "There is light left at tstop: the design gradient still changed by $(round(100unsettled; sigdigits = 2)) % during the last tenth " *
        "of the runs. Make tstop longer."
    return (; value, gradient = length(gradient) == 1 ? only(gradient) : gradient, unsettled, results = map(r -> r.results, runs))
end

"The wavelengths (m) of the spectra that `design_gradient` can use."
design_wavelengths(m) = Float64[]
design_wavelengths(m::Union{FluxSpectrum,FieldSpectrum,SParameterMonitor}) = m.wavelengths
design_wavelengths(m::NearToFarMonitor) = m.near.wavelengths

"The workspace of a model that also watches the light in the design regions, at the frequencies ω of the monitors."
function watched_workspace(model, settings, options)
    foreach(reversed_term, (model.terms..., model.boundaries...))
    ω = sort!(unique(2π / internal(options.units, λ, Length()) for m in model.monitors for λ in design_wavelengths(m)))
    isempty(design_regions(model.scene)) && throw(ArgumentError("design_gradient needs a DesignRegion in the scene"))
    isempty(ω) && throw(ArgumentError("design_gradient needs a FluxSpectrum, a FieldSpectrum, an SParameterMonitor or a NearToFarMonitor in the model"))
    watched = model.monitors isa NamedTuple ? merge(model.monitors, (; design_region = RegionSpectra(ω))) : (model.monitors..., RegionSpectra(ω))
    return discretize(MaxwellModel(model.scene, model.terms, model.sources, model.boundaries, watched), settings; options...), ω
end

"The run of the model itself. What it returns leaves out the fields, so that a graphics card can hold those of the second run."
function first_run(model, settings, tstop, options)
    ws, ω = watched_workspace(model, settings, options)
    mixture = DesignMixture(ws.model.scene, ws.grid, ws.raster; plane = settings.subpixel isa AnisotropicSubpixel)
    check_design(ws, mixture)
    E = region_light!(ws, tstop)
    own = model.monitors isa NamedTuple ? NamedTuple{keys(model.monitors)} : x -> x[1:end-1]
    monitors = own(ws.monitors)
    return (; model, scene = ws.model.scene, mixture, tstop, ω, ws.grid, ws.raster, ws.units, monitors, results = map(m -> result(m, ws), monitors), E)
end

"The spectra of E in the design regions at the end of a run, and those before its last tenth. The last monitor takes them."
function region_light!(ws, tstop)
    spectra() = result(last(values(ws.monitors)), ws).E
    run_to!(ws, 0.9 * to_si(tstop, Time()))
    before = spectra()
    run_to!(ws, tstop)
    return (; at_end = spectra(), before)
end

"A term or boundary of the first run as the second one needs it: with the magnetization −m and the wavevector −k."
reversed_term(t) = throw(ArgumentError("design_gradient does not take a $(nameof(typeof(t))): it needs a scene that stays the same during the run"))
reversed_term(t::Union{LinearMaxwell,CPML,Periodic,MurBoundary}) = t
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
    for m in model.monitors
        m isa FluxSpectrum && m.include_layers && throw(ArgumentError("design_gradient does not take a FluxSpectrum with include_layers = true"))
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
    second_run(run, slopes, settings, tolerance, options; reverse) -> (; at_end, before)

The derivatives of an objective by the `fraction` of each design region, from its derivatives `slopes` by the spectra that a run gave: with all the light of
both runs, and with that `before` their last tenth.
"""
function second_run(run, slopes, settings, tolerance, options; reverse)
    back = return_workspace(run, slopes, settings, tolerance, options; reverse)
    if back === nothing
        none = [zero(r.fraction) for r in design_regions(run.scene)]
        return (; at_end = none, before = none)
    end
    λ = region_light!(back.ws, back.tstop)
    return map((E, λ) -> region_slopes(run, run.ω[back.used], E[back.used, :], back.scale .* λ), run.E, λ)
end

"""
    return_workspace(run, slopes, settings, tolerance, options; reverse) -> (; ws, used, scale, tstop)

The workspace of the second run, which sends light back into the scene of a run, with the `used` ones of its frequencies. The spectra that it finds times `scale` are
those of the light that belongs to the `slopes`. The result is `nothing` if they are all zero.
"""
function return_workspace(run, slopes, settings, tolerance, options; reverse)
    (; grid, units, model) = run
    d = SpectrumSlopes(run.ω)
    for k in keys(run.monitors)
        haskey(slopes, monitor_name(k)) && add_slopes!(d, run.monitors[k], run, slopes[monitor_name(k)])
    end
    used = [w for w in eachindex(d.ω) if any(a -> !iszero(a[w]), values(d.E)) || any(a -> !iszero(a[w]), values(d.H))]
    isempty(used) && return nothing
    ω = d.ω[used]

    # The pulses are as long as those of the first run and long enough to leave no static field behind.
    t_end = internal(units, to_si(run.tstop, Time()), Time())
    ends = [pulse_end(p, units) for p in model.sources]
    σ = max(maximum(last, ends; init = 0.0), 6 / first(ω))
    F = field_number(model, options.precision)
    currents, scale = SpectralCurrents(current_spectra(grid, d.E, :E, used), current_spectra(grid, d.H, :H, used), ω, σ, tolerance, F)
    after = max(0.0, t_end - maximum(first, ends; init = 0.0))
    t_back = currents.t₀ + max(CURRENT_SPAN * currents.σ, 5 * currents.σ + after)
    t_back > 5t_end && @warn "The second run of design_gradient takes $(round(Int, t_back / t_end)) times as many steps as the first: " *
        "the wavelengths lie close together, and the objective asks for different light at each. Use fewer wavelengths or a larger tolerance."

    turn = reverse ? reversed_term : identity
    ws = discretize(MaxwellModel(model.scene; terms = map(turn, model.terms), sources = (currents,), boundaries = map(turn, model.boundaries),
                                 monitors = (; region = RegionSpectra(ω))), settings; options...)
    return (; ws, used, scale, tstop = si(units, t_back, Time()))
end

"The sites of E or H that the grid updates among those of `slopes`, and the spectra of the currents there: a/V for E and −a/V for H."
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
