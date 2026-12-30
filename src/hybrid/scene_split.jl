# Splitting one MaxwellModel into an outer Yee model and a cropped inner DG model,
# and mapping monitors and coordinate-dependent terms cleanly across the interface.

"Snapped geometry of the hybrid box on the outer Yee grid, in SI (m) and internal units."
struct HybridBox{N}
    lo_idx::NTuple{N,Int}        # Yee node index of Γ_out low face (1 if spanning)
    hi_idx::NTuple{N,Int}        # Yee node index of Γ_out high face (nsites if spanning)
    spans::NTuple{N,Bool}        # whether the box spans a periodic axis
    lo_si::NTuple{N,Float64}     # Γ_out low corner (m)
    hi_si::NTuple{N,Float64}     # Γ_out high corner (m)
    lo_int::NTuple{N,Float64}    # Γ_out low corner (internal units)
    hi_int::NTuple{N,Float64}    # Γ_out high corner (internal units)
    core_lo_si::NTuple{N,Float64}# inner core Γ_in low corner (m; -Inf if spanning)
    core_hi_si::NTuple{N,Float64}# inner core Γ_in high corner (m; +Inf if spanning)
    halo_lo_si::NTuple{N,Float64}# outer collar halo low corner (m; -Inf if spanning)
    halo_hi_si::NTuple{N,Float64}# outer collar halo high corner (m; +Inf if spanning)
    padding::Int
end

box_size_si(b::HybridBox) = b.hi_si .- b.lo_si

"Snap the user's hybrid box to exact Yee grid nodes and check clearances."
function snap_hybrid_box(model::MaxwellModel{<:Scene{N}}, grid::YeeGrid{N},
                         settings::HybridFDTD_DGTD{<:YeeFDTD,<:NodalDGTD,N}) where {N}
    scene, periodic, pad = model.scene, ntuple(a -> grid.axes[a].periodic, N), settings.padding
    lo_idx = Vector{Int}(undef, N)
    hi_idx = Vector{Int}(undef, N)
    spans = Vector{Bool}(undef, N)
    lo_si = Vector{Float64}(undef, N)
    hi_si = Vector{Float64}(undef, N)
    lo_int = Vector{Float64}(undef, N)
    hi_int = Vector{Float64}(undef, N)
    core_lo = Vector{Float64}(undef, N)
    core_hi = Vector{Float64}(undef, N)
    halo_lo = Vector{Float64}(undef, N)
    halo_hi = Vector{Float64}(undef, N)

    for a in 1:N
        ax = grid.axes[a]
        L = scene.size[a]
        x0, x1 = settings.box[1][a], settings.box[2][a]
        if periodic[a] && x0 ≤ 0.0 && x1 ≥ L
            spans[a] = true
            lo_idx[a], hi_idx[a] = 1, nsites(ax)
            lo_si[a], hi_si[a] = 0.0, L
            lo_int[a], hi_int[a] = 0.0, ax.nodes[end]
            core_lo[a], core_hi[a] = -Inf, Inf
            halo_lo[a], halo_hi[a] = -Inf, Inf
            continue
        end
        0.0 < x0 < x1 < L || throw(ArgumentError(
            "HybridFDTD_DGTD box along :$(AXIS_NAMES[a]) must lie strictly inside the scene (0, $(format_length(L))), " *
            "or cover the full periodic axis; got ($(format_length(x0)), $(format_length(x1)))"))
        spans[a] = false
        i0, i1 = nearest_node(ax, x0), nearest_node(ax, x1)
        # Need 2 cells outside Γ_out for the 4-point Lagrange stencil and 1-step lookahead.
        i0 ≥ 3 && i1 ≤ nsites(ax) - 2 || throw(ArgumentError(
            "HybridFDTD_DGTD box along :$(AXIS_NAMES[a]) needs at least 2 Yee cells between its faces and the scene walls"))
        i1 - i0 ≥ 2 * pad + 1 || throw(ArgumentError(
            "HybridFDTD_DGTD box along :$(AXIS_NAMES[a]) is $(i1 - i0) Yee cells wide, too narrow for padding = $pad " *
            "(needs at least $(2 * pad + 1) cells)"))
        lo_idx[a], hi_idx[a] = i0, i1
        lo_si[a], hi_si[a] = ax.nodes_si[i0], ax.nodes_si[i1]
        lo_int[a], hi_int[a] = ax.nodes[i0], ax.nodes[i1]
        core_lo[a], core_hi[a] = ax.nodes_si[i0 + pad], ax.nodes_si[i1 - pad]
        halo_lo[a], halo_hi[a] = ax.nodes_si[i0 - 2], ax.nodes_si[i1 + 2]
        if inside_cpml(model, grid, a, halo_lo[a]) || inside_cpml(model, grid, a, halo_hi[a])
            throw(ArgumentError(
                "HybridFDTD_DGTD box along :$(AXIS_NAMES[a]) comes within 2 Yee cells of a CPML layer; " *
                "keep the box clear of absorbing layers"))
        end
    end
    all(spans) && throw(ArgumentError(
        "HybridFDTD_DGTD box spans every axis of the scene: there is no outer Yee region left to couple; use NodalDGTD instead"))
    return HybridBox{N}(Tuple(lo_idx), Tuple(hi_idx), Tuple(spans), Tuple(lo_si), Tuple(hi_si),
                        Tuple(lo_int), Tuple(hi_int), Tuple(core_lo), Tuple(core_hi),
                        Tuple(halo_lo), Tuple(halo_hi), pad)
end

"Check that no dispersive medium or thin-film layer touches the hybrid coupling collar."
function check_hybrid_collar(scene::Scene{N}, hbox::HybridBox{N}, dg::NodalDGTD, magnet_media) where {N}
    for a in 1:N
        hbox.spans[a] && continue
        for (side_name, x_lo, x_hi) in (("low", hbox.halo_lo_si[a], hbox.core_lo_si[a]),
                                        ("high", hbox.core_hi_si[a], hbox.halo_hi_si[a]))
            lo = ntuple(b -> b == a ? x_lo : hbox.spans[b] ? 0.0 : hbox.halo_lo_si[b], N)
            hi = ntuple(b -> b == a ? x_hi : hbox.spans[b] ? scene.size[b] : hbox.halo_hi_si[b], N)
            for m in media_in(scene, lo, hi)
                is_dispersive(m) && throw(ArgumentError(
                    "the dispersive medium $(m.name) touches the $side_name hybrid coupling collar along :$(AXIS_NAMES[a]); " *
                    "enlarge the hybrid box or move the structure inside the interior core"))
                m in magnet_media && throw(ArgumentError(
                    "the magnetic medium $(m.name) touches the $side_name hybrid coupling collar along :$(AXIS_NAMES[a]); " *
                    "keep magnets strictly inside the interior core of the hybrid box"))
            end
        end
    end
    if dg.film !== nothing
        # Thin films must stay strictly inside the interior core along all non-spanning axes.
        for s in scene.shapes
            s isa Union{Slab,Box,Polygon} || continue
            slo, shi = bounds(s, Val(N))
            overlaps_hybrid_box(slo, shi, scene, hbox) || continue
            slo_c, shi_c = max.(slo, 0.0), min.(shi, scene.size)
            thin = [a for a in 1:N if shi_c[a] - slo_c[a] ≤ dg.film.max_thickness * (1 + 1e-9) &&
                    !(slo_c[a] == 0.0 && shi_c[a] == scene.size[a])]
            isempty(thin) && continue
            for a in 1:N
                hbox.spans[a] && continue
                (slo_c[a] ≥ hbox.core_lo_si[a] && shi_c[a] ≤ hbox.core_hi_si[a]) || throw(ArgumentError(
                    "thin film of $(s.medium.name) reaches into the hybrid coupling collar along :$(AXIS_NAMES[a]); " *
                    "keep thin films inside the interior core of the hybrid box"))
            end
        end
    end
    return nothing
end

"Shift a shape by the vector `d` (m, one entry per dimension)."
function shift_shape(s::Shape, d::NTuple{N,Float64}) where {N}
    out = s
    for a in 1:N
        iszero(d[a]) || (out = shifted(out, a, d[a]))
    end
    return out
end

"Whether the bounding box [slo, shi] lies strictly inside the interior core [core_lo, core_hi]."
function strictly_inside_core(slo::NTuple{N}, shi::NTuple{N}, hbox::HybridBox{N}) where {N}
    return all(a -> hbox.spans[a] || (slo[a] ≥ hbox.core_lo_si[a] && shi[a] ≤ hbox.core_hi_si[a]), 1:N)
end

"Whether the bounding box [slo, shi] overlaps the hybrid box [lo_si, hi_si] (with periodic images on spanned axes)."
function overlaps_hybrid_box(slo::NTuple{N}, shi::NTuple{N}, scene::Scene{N}, hbox::HybridBox{N}) where {N}
    return all(1:N) do a
        hbox.spans[a] && return true
        overlap(slo[a], shi[a], hbox.lo_si[a], hbox.hi_si[a]) > 0
    end
end

"Split `scene` into `(yee_scene, dg_scene)` for the hybrid box `hbox`."
function split_scenes(scene::Scene{N}, hbox::HybridBox{N}) where {N}
    yee_scene = Scene(; size = scene.size, background = scene.background)
    dg_scene = Scene(; size = box_size_si(hbox), background = scene.background)
    neg = .-hbox.lo_si
    for s in scene.shapes
        slo, shi = bounds(s, Val(N))
        if !strictly_inside_core(slo, shi, hbox)
            add!(yee_scene, s)
        end
        if overlaps_hybrid_box(slo, shi, scene, hbox)
            add!(dg_scene, shift_shape(s, neg))
        end
    end
    return yee_scene, dg_scene
end

"Shift a MagneticCells grid by `d` (m) along the first N axes."
function shift_cells(c::MagneticCells, d::NTuple{N,Float64}) where {N}
    lo = ntuple(a -> a ≤ N ? c.lo[a] + d[a] : c.lo[a], 3)
    return MagneticCells(lo, c.width, c.count, c.period)
end

"Shift a MagneticState or SpinState's cell grid by `d` (m)."
function shift_magnet_state(s::MagneticState, d::NTuple{N,Float64}) where {N}
    return MagneticState(s.medium, s.magnet, s.easy_axis, shift_cells(s.grid, d),
                         copy(s.number), copy(s.volume), copy(s.cells), s.seed, s.t, s.substeps)
end
function shift_magnet_state(s::SpinState, d::NTuple{N,Float64}) where {N}
    return SpinState(s.medium, s.law, shift_cells(s.grid, d), copy(s.number), copy(s.volume),
                     copy(s.m), s.seed, s.t, s.steps)
end

"Wrap a function of global coordinates so it takes coordinates local to `hbox`."
function local_function(f, lo::NTuple{N,Float64}) where {N}
    return (r...) -> f(ntuple(a -> r[a] + lo[a], N)...)
end

"Translate a term that belongs to the inner DG model into local `[0, box_size]` coordinates."
function localize_term(t::VoigtGyrotropy, hbox::HybridBox)
    m = t.magnetization
    m isa Function && return VoigtGyrotropy(magnetization = local_function(m, hbox.lo_si))
    m isa Union{MagneticState,SpinState} && return VoigtGyrotropy(magnetization = shift_magnet_state(m, .-hbox.lo_si))
    return t
end

function localize_term(t::FourTemperatureLLB, hbox::HybridBox)
    init = t.initial
    init isa Function && return FourTemperatureLLB(t.medium, t.magnet, t.easy_axis, t.cell, t.every, t.step,
                                                   local_function(init, hbox.lo_si), t.noise, t.seed, t.smooth)
    init isa MagneticState && return FourTemperatureLLB(t.medium, t.magnet, t.easy_axis, t.cell, t.every, t.step,
                                                        shift_magnet_state(init, .-hbox.lo_si), t.noise, t.seed, t.smooth)
    return t
end

function localize_term(t::DynamicLLG, hbox::HybridBox)
    init = t.initial
    init isa Function && return DynamicLLG(t.medium, t.law, t.cell, local_function(init, hbox.lo_si), t.seed)
    init isa SpinState && return DynamicLLG(t.medium, t.law, t.cell, shift_magnet_state(init, .-hbox.lo_si), t.seed)
    return t
end

localize_term(t::AbstractTerm, ::HybridBox) = t

"Check where a point lies relative to the hybrid box: `:outside`, `:core`, or `:collar`."
function point_location(p, hbox::HybridBox{N}) where {N}
    check_hybrid_point(p, N)
    all(a -> hbox.spans[a] || (hbox.core_lo_si[a] ≤ p[a] ≤ hbox.core_hi_si[a]), 1:N) && return :core
    any(a -> !hbox.spans[a] && (p[a] < hbox.halo_lo_si[a] || p[a] > hbox.halo_hi_si[a]), 1:N) && return :outside
    return :collar
end

"Whether a box [lo, hi] strictly encloses the hybrid box + 2-cell halo."
function encloses_hybrid_box(lo, hi, hbox::HybridBox{N}) where {N}
    return all(a -> hbox.spans[a] ? lo[a] ≤ 0 && hi[a] ≥ hbox.hi_si[a] :
               lo[a] ≤ hbox.halo_lo_si[a] && hi[a] ≥ hbox.halo_hi_si[a], 1:N)
end

"Whether a box [lo, hi] lies strictly inside the hybrid box (strictly inside core if `strict_core`)."
function inside_hybrid_box(lo, hi, hbox::HybridBox{N}; strict_core::Bool = false) where {N}
    r0 = strict_core ? hbox.core_lo_si : hbox.lo_si
    r1 = strict_core ? hbox.core_hi_si : hbox.hi_si
    return all(a -> hbox.spans[a] ? 0 ≤ lo[a] && hi[a] ≤ hbox.hi_si[a] :
               lo[a] ≥ r0[a] && hi[a] ≤ r1[a], 1:N)
end

"Whether a box [lo, hi] lies strictly outside the hybrid box + 2-cell halo."
function outside_hybrid_box(lo, hi, hbox::HybridBox{N}) where {N}
    return any(a -> !hbox.spans[a] && (hi[a] ≤ hbox.halo_lo_si[a] || lo[a] ≥ hbox.halo_hi_si[a]), 1:N)
end

check_hybrid_point(p, N) = length(p) == N || throw(ArgumentError("a point in a $(N)D scene needs $N coordinates"))
check_hybrid_axis(a, N) = 1 ≤ a ≤ N || throw(ArgumentError("axis $a is outside the $(N)D scene"))

"Classify and route a source to `:yee` or `:dg` (shifted to local coordinates), or throw if it touches the coupling collar."
function route_source(s::PointDipole, hbox::HybridBox{N}) where {N}
    loc = point_location(s.position, hbox)
    loc === :outside && return :yee, s
    loc === :core && return :dg, PointDipole(Float64[s.position[a] - hbox.lo_si[a] for a in 1:N],
                                             s.polarization, s.wavelength, s.duration, s.moment, s.delay)
    throw(ArgumentError("PointDipole at $(s.position) m lies in the hybrid coupling collar; place it either strictly inside the DG core or outside the box"))
end

function route_source(s::PlaneWavePulse, hbox::HybridBox{N}) where {N}
    check_hybrid_axis(s.axis, N)
    check_region(s, N)
    if s.sphere !== nothing
        c, R = s.sphere
        lo, hi = ntuple(a -> c[a] - R, N), ntuple(a -> c[a] + R, N)
        inside_hybrid_box(lo, hi, hbox; strict_core = true) || throw(ArgumentError(
            "PlaneWavePulse sphere must lie strictly inside the DG interior core in HybridFDTD_DGTD"))
        c_loc = ntuple(a -> a ≤ N ? c[a] - hbox.lo_si[a] : c[a], 3)
        return :dg, PlaneWavePulse(s.wavelength, s.duration, s.position - hbox.lo_si[s.axis], s.axis,
                                   s.polarization, s.amplitude, s.delay, nothing, (c_loc, R))
    elseif s.box !== nothing
        lo, hi = s.box
        if encloses_hybrid_box(lo, hi, hbox) || outside_hybrid_box(lo, hi, hbox)
            return :yee, s
        elseif inside_hybrid_box(lo, hi, hbox; strict_core = true)
            lo_l = Float64[lo[a] - hbox.lo_si[a] for a in 1:N]
            hi_l = Float64[hi[a] - hbox.lo_si[a] for a in 1:N]
            return :dg, PlaneWavePulse(s.wavelength, s.duration, s.position - hbox.lo_si[s.axis], s.axis,
                                       s.polarization, s.amplitude, s.delay, (lo_l, hi_l), nothing)
        end
        throw(ArgumentError("PlaneWavePulse box straddles the hybrid coupling collar; place it enclosing the hybrid box, strictly outside, or strictly inside the DG core"))
    else
        a = s.axis
        (!hbox.spans[a] && (s.position ≤ hbox.halo_lo_si[a] || s.position ≥ hbox.halo_hi_si[a])) && return :yee, s
        throw(ArgumentError("PlaneWavePulse plane at :$(AXIS_NAMES[a]) = $(format_length(s.position)) cuts through the hybrid box; move it outside the box + 2-cell halo"))
    end
end

function local_wave(w::PlaneWave, lo)
    w.origin === nothing && return w
    check_hybrid_point(w.origin, length(lo))
    return remade(w; origin = w.origin .- lo)
end

function local_wave(w::GaussianBeam, lo)
    check_hybrid_point(w.focus, length(lo))
    return remade(w; focus = w.focus .- lo)
end

function route_source(s::HuygensSurfaceSource, hbox::HybridBox{N}) where {N}
    check_region(s, N)
    if s.sphere !== nothing
        c, R = s.sphere
        lo, hi = ntuple(a -> c[a] - R, N), ntuple(a -> c[a] + R, N)
        inside_hybrid_box(lo, hi, hbox; strict_core = true) || throw(ArgumentError(
            "HuygensSurfaceSource sphere must lie strictly inside the DG interior core in HybridFDTD_DGTD"))
        c_loc = Float64[c[a] - hbox.lo_si[a] for a in 1:N]
        return :dg, HuygensSurfaceSource(local_wave(s.wave, hbox.lo_si), nothing, s.axis, nothing, (c_loc, R))
    elseif s.box !== nothing
        lo, hi = s.box
        if encloses_hybrid_box(lo, hi, hbox) || outside_hybrid_box(lo, hi, hbox)
            return :yee, s
        elseif inside_hybrid_box(lo, hi, hbox; strict_core = true)
            lo_l = Float64[lo[a] - hbox.lo_si[a] for a in 1:N]
            hi_l = Float64[hi[a] - hbox.lo_si[a] for a in 1:N]
            return :dg, HuygensSurfaceSource(local_wave(s.wave, hbox.lo_si), nothing, s.axis, (lo_l, hi_l), nothing)
        end
        throw(ArgumentError("HuygensSurfaceSource box straddles the hybrid coupling collar; place it enclosing the hybrid box, strictly outside, or strictly inside the DG core"))
    else
        a = s.axis
        pos = something(s.position)
        check_hybrid_axis(a, N)
        (!hbox.spans[a] && (pos ≤ hbox.halo_lo_si[a] || pos ≥ hbox.halo_hi_si[a])) && return :yee, s
        throw(ArgumentError("HuygensSurfaceSource plane at :$(AXIS_NAMES[a]) = $(format_length(pos)) cuts through the hybrid box; move it outside the box + 2-cell halo"))
    end
end

function route_source(s::ModeSource, hbox::HybridBox{N}) where {N}
    a, pos = s.port.axis, s.port.position
    check_hybrid_axis(a, N)
    (!hbox.spans[a] && (pos ≤ hbox.halo_lo_si[a] || pos ≥ hbox.halo_hi_si[a])) && return :yee, s
    throw(ArgumentError("ModeSource port at :$(AXIS_NAMES[a]) = $(format_length(pos)) must lie outside the hybrid box + 2-cell halo"))
end

route_source(s::AbstractTerm, ::HybridBox) =
    throw(ArgumentError("HybridFDTD_DGTD does not support the source $(nameof(typeof(s))) yet"))

"Check 2D TE-polarization compatibility (2D NodalDGTD holds Eˣ, Eʸ and Hᶻ only)."
function check_hybrid_2d_polarization(model::MaxwellModel{<:Scene{2}})
    for s in model.sources
        if s isa PlaneWavePulse && s.polarization == 3
            throw(ArgumentError("HybridFDTD_DGTD in 2D holds Eˣ, Eʸ and Hᶻ: polarize the PlaneWavePulse in the plane"))
        elseif s isa HuygensSurfaceSource && s.wave.polarization[3] != 0
            throw(ArgumentError("HybridFDTD_DGTD in 2D holds Eˣ, Eʸ and Hᶻ: polarize the $(nameof(typeof(s.wave))) in the plane"))
        elseif s isa PointDipole && s.polarization == 3
            throw(ArgumentError("HybridFDTD_DGTD in 2D holds Eˣ, Eʸ and Hᶻ: polarize the PointDipole in the plane"))
        end
    end
    for m in model.monitors
        if m isa FieldTrace && !((m.field, m.component) in ((:E, 1), (:E, 2), (:H, 3)))
            throw(ArgumentError("HybridFDTD_DGTD in 2D holds Eˣ, Eʸ and Hᶻ; a FieldTrace of $(m.field)$(AXIS_NAMES[m.component]) has nothing to record"))
        end
    end
    return nothing
end
check_hybrid_2d_polarization(::MaxwellModel) = nothing

"Route a monitor to `:yee` or `:dg` (shifted to local coordinates and scaled for `m_sub` if needed)."
function route_monitor(m::FieldTrace, hbox::HybridBox{N}, magnet_owner::Symbol, m_sub::Int) where {N}
    check_hybrid_point(m.position, N)
    if all(a -> hbox.spans[a] || (hbox.lo_si[a] ≤ m.position[a] ≤ hbox.hi_si[a]), 1:N)
        pos = Float64[m.position[a] - hbox.lo_si[a] for a in 1:N]
        return :dg, FieldTrace(pos, m.field, m.component, m.every * m_sub, m.capacity)
    end
    return :yee, m
end

function route_monitor(m::FieldSpectrum, hbox::HybridBox{N}, magnet_owner::Symbol, m_sub::Int) where {N}
    check_hybrid_point(m.position, N)
    if all(a -> hbox.spans[a] || (hbox.lo_si[a] ≤ m.position[a] ≤ hbox.hi_si[a]), 1:N)
        pos = Float64[m.position[a] - hbox.lo_si[a] for a in 1:N]
        return :dg, FieldSpectrum(pos, m.wavelengths)
    end
    return :yee, m
end

function route_monitor(m::FluxSpectrum, hbox::HybridBox{N}, magnet_owner::Symbol, m_sub::Int) where {N}
    check_region(m, N)
    if m.sphere !== nothing
        c, R = m.sphere
        lo, hi = ntuple(a -> c[a] - R, N), ntuple(a -> c[a] + R, N)
        inside_hybrid_box(lo, hi, hbox) || throw(ArgumentError(
            "FluxSpectrum sphere must lie inside the DG box in HybridFDTD_DGTD"))
        return :dg, FluxSpectrum(nothing, m.wavelengths, m.axis, m.field_domain, nothing,
                                 (Float64[c[a] - hbox.lo_si[a] for a in 1:N], R), false)
    elseif m.box !== nothing
        lo, hi = m.box
        if encloses_hybrid_box(lo, hi, hbox) || outside_hybrid_box(lo, hi, hbox)
            return :yee, m
        elseif inside_hybrid_box(lo, hi, hbox)
            lo_l = Float64[lo[a] - hbox.lo_si[a] for a in 1:N]
            hi_l = Float64[hi[a] - hbox.lo_si[a] for a in 1:N]
            return :dg, FluxSpectrum(nothing, m.wavelengths, m.axis, m.field_domain, (lo_l, hi_l), nothing, false)
        end
        throw(ArgumentError("FluxSpectrum box straddles the hybrid box boundary; place it enclosing the box, strictly outside, or inside the DG box"))
    else
        a, pos = m.axis, something(m.position)
        check_hybrid_axis(a, N)
        (!hbox.spans[a] && (pos ≤ hbox.lo_si[a] || pos ≥ hbox.hi_si[a])) && return :yee, m
        if !hbox.spans[a] && all(b -> b == a || hbox.spans[b], 1:N) && hbox.lo_si[a] < pos < hbox.hi_si[a]
            return :dg, FluxSpectrum(pos - hbox.lo_si[a], m.wavelengths, a, m.field_domain, nothing, nothing, m.include_layers)
        end
        throw(ArgumentError("FluxSpectrum plane at :$(AXIS_NAMES[a]) = $(format_length(pos)) straddles the hybrid box boundary"))
    end
end

function route_monitor(m::NearToFarMonitor, hbox::HybridBox{N}, magnet_owner::Symbol, m_sub::Int) where {N}
    where_, shifted_near = route_monitor(m.near, hbox, magnet_owner, m_sub)
    return where_, NearToFarMonitor(shifted_near, m.directions, m.orders)
end

function route_monitor(m::SParameterMonitor, hbox::HybridBox{N}, magnet_owner::Symbol, m_sub::Int) where {N}
    for p in m.ports
        a, pos = p.axis, p.position
        check_hybrid_axis(a, N)
        (!hbox.spans[a] && (pos ≤ hbox.halo_lo_si[a] || pos ≥ hbox.halo_hi_si[a])) ||
            throw(ArgumentError("SParameterMonitor port at :$(AXIS_NAMES[a]) = $(format_length(pos)) must lie outside the hybrid box + 2-cell halo"))
    end
    return :yee, m
end

function route_monitor(m::MagnetTrace, hbox::HybridBox{N}, magnet_owner::Symbol, m_sub::Int) where {N}
    magnet_owner === :none && throw(ArgumentError("MagnetTrace requires a magnetic dynamics term"))
    m.position === nothing || check_hybrid_point(m.position, N)
    magnet_owner === :dg || return :yee, m
    pos = m.position === nothing ? nothing : Float64[m.position[a] - hbox.lo_si[a] for a in 1:N]
    return :dg, MagnetTrace(; position = pos, every = m.every * m_sub)
end

function route_monitor(m::MagnetSnapshot, hbox::HybridBox{N}, magnet_owner::Symbol, m_sub::Int) where {N}
    magnet_owner === :none && throw(ArgumentError("MagnetSnapshot requires a magnetic dynamics term"))
    return magnet_owner, m
end

function route_monitor(m::EnergyLedger, hbox::HybridBox{N}, magnet_owner::Symbol, m_sub::Int) where {N}
    check_region(m, N)
    if m.sphere !== nothing
        c, R = m.sphere
        lo, hi = ntuple(a -> c[a] - R, N), ntuple(a -> c[a] + R, N)
        inside_hybrid_box(lo, hi, hbox) || throw(ArgumentError(
            "EnergyLedger sphere must lie strictly inside the DG box in HybridFDTD_DGTD"))
        return :dg, EnergyLedger(m.every * m_sub, nothing, (Float64[c[a] - hbox.lo_si[a] for a in 1:N], R))
    elseif m.box !== nothing
        lo, hi = m.box
        if outside_hybrid_box(lo, hi, hbox)
            return :yee, m
        elseif inside_hybrid_box(lo, hi, hbox)
            lo_l = Float64[lo[a] - hbox.lo_si[a] for a in 1:N]
            hi_l = Float64[hi[a] - hbox.lo_si[a] for a in 1:N]
            return :dg, EnergyLedger(m.every * m_sub, (lo_l, hi_l), nothing)
        end
        throw(ArgumentError("EnergyLedger box straddles or encloses the hybrid interface; place the ledger box strictly inside the DG box or strictly in the outer Yee region"))
    end
    throw(ArgumentError("EnergyLedger in HybridFDTD_DGTD needs a `box` or `sphere` strictly inside the DG box or strictly in the outer Yee region"))
end

route_monitor(m::AbstractMonitor, ::HybridBox, ::Symbol, ::Int) =
    throw(ArgumentError("HybridFDTD_DGTD does not support the monitor $(nameof(typeof(m))) yet"))

"Align a user-supplied TriangleMesh or TetrahedronMesh to local `[0, box_size]` coordinates."
function localize_dg_mesh(mesh::DGGeometryMesh, hbox::HybridBox{N}) where {N}
    p = mesh.points
    length(p[1]) == N || throw(ArgumentError(
        "HybridFDTD_DGTD expected a $(N)D mesh for a $(N)D scene; got $(nameof(typeof(mesh)))"))
    lo_m = ntuple(a -> minimum(q -> q[a], p), N)
    hi_m = ntuple(a -> maximum(q -> q[a], p), N)
    L = box_size_si(hbox)
    tol = 1e-6 * maximum(L)
    if all(a -> abs(lo_m[a]) ≤ tol && abs(hi_m[a] - L[a]) ≤ tol, 1:N)
        return mesh
    elseif all(a -> abs(lo_m[a] - hbox.lo_si[a]) ≤ tol && abs(hi_m[a] - hbox.hi_si[a]) ≤ tol, 1:N)
        shifted_pts = [ntuple(a -> q[a] - hbox.lo_si[a], N) for q in p]
        return mesh isa TriangleMesh ? TriangleMesh(shifted_pts, mesh.triangles; tags = mesh.tags) :
                                       TetrahedronMesh(shifted_pts, mesh.tetrahedra; tags = mesh.tags)
    end
    throw(ArgumentError(
        "the supplied $(nameof(typeof(mesh))) spans $lo_m to $hi_m m, which matches neither the snapped hybrid box " *
        "$(hbox.lo_si) to $(hbox.hi_si) m nor local coordinates (0, …) to $L m"))
end
