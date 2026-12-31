# The way back of the light on a DG mesh, through a magnet that changed during the run (design/light_back.jl does it for a Yee grid).
#
# Between two changes of the magnet the discrete rates of y = (E, H, J, P) are L(m) y, and a Runge–Kutta step takes y to R(Δt L) y with a polynomial R. With the
# mass matrices M of the elements and the weights
#
#     W = ε∞M for E,     −M for H,     −M/S for J,     +ω₀²M/S for P,          λ = W μ ,
#
# W L(m) = [W L(−m)]ᵀ. So the transposed step is the program's own step through the magnet with −m, and with −k in a Bloch-periodic cell. An absorbing layer
# needs its transpose (design/transposed_layers.jl). After each step n of the run the magnet has taken something from its light, and there it drives μ:
#
#     by the heat of an element, P = Σ γ/S Jᵀ M J, which its cells i share in proportion to sᵢ = Σ_r w_r γ/S |J(x_r)|² over their points x_r, with the slopes κᵢ,
#         μ_J −= 2γ [Λ J + P/Σs M⁻¹ Σ_r w_r (κᵢ − Λ) J(x_r) φ(x_r)],        Λ = Σ κᵢ sᵢ / Σ sᵢ ;
#     by the field of the inverse Faraday effect, B = Σ_n Σ_r w_r E_{n−1}(x_r) × E_n(x_r), with β = w_r ∂f/∂B at the point x_r,
#         μ_E += (ε∞M)⁻¹ Σ_r φ(x_r) β × [E_{n−1} − E_{n+1}](x_r) .
#
# The turn ∂ₜJ = ω_c m × J at the points x_q of a rule with the volumes w_q gives the derivatives by m, −ω_c/S w_q ∫ J(x_q) × μ_J(x_q) dt.
# The turn and source products use the transposed Runge–Kutta stages for DynamicLLG and the trapezoidal rule for FourTemperatureLLB.

const MeshPoles = Union{DispersivePolesDGState,DispersivePolesDG3DState}
function maybe_pole_state(ws::DGWorkspace)
    i = findfirst(s -> s isa MeshPoles, ws.states)
    return i === nothing ? nothing : ws.states[i]
end
pole_state(ws::DGWorkspace) = only(s for s in ws.states if s isa MeshPoles)

"The elements of a medium among those of the poles."
function magnet_elements(ws::DGWorkspace, medium)
    poles = maybe_pole_state(ws)
    poles === nothing && return Int[]
    (; mesh) = ws
    return findall(k -> mesh.media[mesh.medium[k]] == medium, Int.(Array(poles.elements)))
end

# ---------------------------------------------------------------------------------------
# The light of the run. The record holds the currents of the magnet, nodes × components × poles × elements × levels, and with an inverse Faraday effect the field E,
# nodes × components × elements × levels. Complex fields are two copies of real ones, and their complex conjugate has the second one with the other sign.

@kernel function keep_element_currents!(record, @Const(J), @Const(items), first_copy, l, vd)
    n, c, p, e = @index(Global, NTuple)
    @inbounds x = pole_value(J, n, Int(items[e]), c, p, vd)
    @inbounds record[n, c, p, e, l] = e > first_copy ? -x : x
end

@kernel function keep_element_field!(record, @Const(q), @Const(elements), l)
    n, c, e = @index(Global, NTuple)
    @inbounds record[n, c, e, l] = q[n, c, Int(elements[e])]
end

# DynamicLLG needs J at the input of every stage, only in the elements of a turning magnet.
# FourTemperatureLLB needs J at the time levels, including the initial one.
current_samples(ws) = any(s -> s isa DynamicLLGState, ws.states) ? length(rk_method(ws).A) : 1

function level_size(ws::DGWorkspace, medium; need_currents::Bool = true)
    items, spin = magnet_elements(ws, medium), spin_light(ws.states)
    N, D = nnodes(ws.mesh), dimension(ws)
    cbytes = need_currents && !isempty(items) ? sizeof(eltype(ws.q)) * N * D * length(medium.poles) * length(items) * current_samples(ws) : 0
    fbytes = spin === nothing ? 0 : sizeof(eltype(ws.q)) * N * D * length(spin.meter.elements)
    return cbytes + fbytes
end

function LightRecord(ws::DGWorkspace, medium, levels; need_currents::Bool = true, stage_window::Int = levels - 1)
    (; mesh, backend) = ws
    items, spin, N, D = magnet_elements(ws, medium), spin_light(ws.states), nnodes(mesh), dimension(ws)
    zeros_(size...) = device_zeros(backend, eltype(ws.q), size...)
    currents = if need_currents && !isempty(items)
        stages = current_samples(ws)
        depth = stages == 1 ? levels : stages * max(1, min(levels - 1, stage_window))
        zeros_(N, D, length(medium.poles), length(items), depth)
    end
    field = spin === nothing ? nothing : zeros_(N, D, length(spin.meter.elements), levels)
    return LightRecord(currents, field,
                       to_device(backend, Int32.(currents === nothing ? Int[] : items)),
                       spin === nothing ? nothing : spin.meter.elements, keep_element_currents!(backend), keep_element_field!(backend))
end

function record!(r::LightRecord, ws::DGWorkspace, l)
    r.currents === nothing || record_current!(r, ws, l)
    record_spin_level!(r, ws, l)
    return nothing
end

function record_current!(r, ws, l)
    first_copy = length(r.entry) ÷ ncopies(ws.mesh)
    r.keep_currents!(r.currents, pole_currents(ws), r.entry, first_copy, l, Val(dimension(ws)); ndrange = size(r.currents)[1:4])
    return nothing
end

function record_spin_level!(r, ws::DGWorkspace, l)
    r.field === nothing || r.keep_field!(r.field, ws.q, r.site, l; ndrange = size(r.field)[1:3])
    return nothing
end

# ---------------------------------------------------------------------------------------
# From points in the elements to their nodes.

"The inverse mass matrices of a list of elements, as an [`ElementMass`](@ref)."
function inverse_mass(m::AbstractDGMesh, elements, T, backend)
    curved = findall(k -> m.curved_id[k] > 0, elements)
    matrices, id = zeros(nnodes(m), nnodes(m), length(curved)), zeros(Int32, length(elements))
    Threads.@threads for c in eachindex(curved)
        matrices[:, :, c] = inv(mass_matrix(m, elements[curved[c]]))
    end
    id[curved] = eachindex(curved)
    device(x) = to_device(backend, T.(x))
    return ElementMass(device([m.curved_id[k] > 0 ? 1.0 : 1 / m.J[k] for k in elements]), device(inv(m.ref.mass)), device(matrices), to_device(backend, id))
end

"Σ_j M⁻¹[n, j] b(j) in element e of the list."
@inline function inverse_product(inverse::ElementMass, e, n, b::F, ::Val{N}) where {F,N}
    @inbounds begin
        c, total = Int(inverse.curved_id[e]), zero(eltype(inverse.J))
        if c == 0
            for j in 1:N
                total = muladd(inverse.reference[n, j], b(j), total)
            end
        else
            for j in 1:N
                total = muladd(inverse.curved[n, j, c], b(j), total)
            end
        end
        return inverse.J[e] * total
    end
end

# ---------------------------------------------------------------------------------------
# The heat.

"""
The drive of the light that goes back by the heat that the magnet took from the light of the run. The points are those of the [`ElementHeat`](@ref) of the run.
"""
struct ElementHeatBack{H,R,K,I,A,V,B,M,C,KS<:NamedTuple}
    heat::H
    from_cells::R                    # SparseRows, pairs × cells
    by_pair::K                       # the slopes by the energy of each pair in the last four windows, pairs × 4
    element::I                       # of each point, in the list of the magnet
    pair::I                          # of each point
    at_points::A                     # J there, components × poles × points
    mean::V                          # Λ of each element
    share::V                         # P/Σs (κᵢ − Λ) of each pair
    moments::B                       # nodes × components × poles × elements
    inverse::M
    coeff::C                         # PoleRates of the poles of the magnet
    kernels::KS
end

function ElementHeatBack(run::DGWorkspace, magnet::FourTemperatureLLBState, coeff)
    (; backend, mesh) = run
    part = only(magnet.heat.parts)
    heat = part.meter
    first, first_point = Int.(Array(heat.first)), Int.(Array(heat.points.first))
    items, poles, points = length(heat.items), length(coeff), last(first_point) - 1
    pair = [i for i in 1:length(first_point)-1 for _ in first_point[i]:first_point[i + 1]-1]
    element = [e for e in 1:items for _ in first[e]:first[e + 1]-1]
    index(x) = to_device(backend, Int32.(x))
    zeros_(size...) = device_zeros(backend, Float64, size...)
    N, D = nnodes(mesh), dimension(run)
    elements = Int.(Array(pole_state(run).elements))[Int.(Array(heat.items))]
    kernels = (; from_cells! = collect_energy!(backend), at_points! = currents_at_points!(backend), share! = share_slopes!(backend), moments! = heat_moments!(backend),
               drive! = drive_element_currents!(backend))
    return ElementHeatBack(heat, on_device(transposed(host_rows(part.rows), length(first_point) - 1), backend, Float64), zeros_(length(first_point) - 1, 4),
                           index(element[pair]), index(pair), zeros_(D, poles, points), zeros_(items), zeros_(length(first_point) - 1), zeros_(N, D, poles, items),
                           inverse_mass(mesh, elements, Float64, backend), to_device(backend, coeff), kernels)
end

"""
    window_weights(n, every, nsteps, dt) -> NTuple{4}

How the power after step n enters the energies of the windows of `every` steps, as the [`power_rule`](@ref) integrates it over the steps n to n + 3: the weight of
each of the four windows that are kept.
"""
function window_weights(n, every, nsteps, dt)
    weights = (0.0, 0.0, 0.0, 0.0)
    for j in 0:min(3, nsteps - n)
        i = window_column(n + j, every)
        weights = Base.setindex(weights, weights[i] + power_rule(n + j, dt).weight[j + 1], i)
    end
    return weights
end
"The column that keeps the slopes of the window of a step."
window_column(n, every) = mod1(cld(n, every), 4)

@inline window_slope(by_pair, w, i) = @inbounds w[1] * by_pair[i, 1] + w[2] * by_pair[i, 2] + w[3] * by_pair[i, 3] + w[4] * by_pair[i, 4]

@kernel function currents_at_points!(at, @Const(record), l, @Const(element), @Const(node), @Const(basis), ::Val{D}, ::Val{N}) where {D,N}
    p, r = @index(Global, NTuple)
    @inbounds begin
        e, x = Int(element[r]), Int(node[r])
        for c in 1:D
            total = zero(eltype(at))
            for n in 1:N
                total = muladd(basis[n, x], record[n, c, p, e, l], total)
            end
            at[c, p, r] = total
        end
    end
end

@inline function pair_sample(at, loss, first_point, weight, i, ::Val{D}) where {D}
    s = zero(eltype(at))
    @inbounds for r in first_point[i]:first_point[i + 1]-1
        density = zero(s)
        for p in eachindex(loss), c in 1:D
            density += loss[p] * at[c, p, r]^2
        end
        s += weight[r] * density
    end
    return s
end

@inline function recorded_power(record, l, e, loss, mass, ::Val{D}, vn) where {D}
    power = zero(eltype(mass.J))
    for p in eachindex(loss), c in 1:D
        j = n -> @inbounds record[n, c, p, e, l]
        power += @inbounds(loss[p]) * mass_product(j, mass, e, j, vn)
    end
    return power
end

@kernel function share_slopes!(mean, share, @Const(by_pair), w, @Const(at), @Const(record), l, @Const(first), points, @Const(loss), mass, vd, vn)
    e = @index(Global)
    @inbounds begin
        total, product = zero(eltype(mean)), zero(eltype(mean))
        for i in first[e]:first[e + 1]-1
            s = pair_sample(at, loss, points.first, points.weight, i, vd)
            total += s
            product += s * window_slope(by_pair, w, i)
        end
        Λ = total > 0 ? product / total : zero(total)
        scale = total > 0 ? recorded_power(record, l, e, loss, mass, vd, vn) / total : zero(total)
        mean[e] = Λ
        for i in first[e]:first[e + 1]-1
            share[i] = scale * (window_slope(by_pair, w, i) - Λ)
        end
    end
end

@kernel function heat_moments!(b, @Const(share), @Const(at), @Const(first), points, @Const(pair), @Const(node), @Const(basis))
    n, c, p, e = @index(Global, NTuple)
    @inbounds begin
        total = zero(eltype(b))
        for r in points.first[first[e]]:points.first[first[e + 1]]-1
            total += basis[n, node[r]] * points.weight[r] * share[pair[r]] * at[c, p, r]
        end
        b[n, c, p, e] = total
    end
end

@kernel function drive_element_currents!(μ, @Const(record), l, @Const(mean), @Const(b), inverse, @Const(items), @Const(coeff), part, vd, vn)
    n, c, p, e = @index(Global, NTuple)
    @inbounds begin
        rest = inverse_product(inverse, e, n, j -> @inbounds(b[j, c, p, e]), vn)
        μ[pole_place(n, Int(items[e]), c, p, vd)...] -= 2 * part * coeff[p].γ * (mean[e] * record[n, c, p, e, l] + rest)
    end
end

"Find what the heat after step n of the run, level l of its record, does to the light that goes back."
function prepare_heat!(h::ElementHeatBack, record, l, n, every, nsteps, dt)
    (; heat, kernels) = h
    vd, vn = heat.sizes
    kernels.at_points!(h.at_points, record.currents, l, h.element, heat.node, heat.basis, vd, vn; ndrange = size(h.at_points)[2:3])
    kernels.share!(h.mean, h.share, h.by_pair, window_weights(n, every, nsteps, dt), h.at_points, record.currents, l, heat.first, heat.points, heat.loss, heat.mass, vd, vn;
                   ndrange = length(h.mean))
    kernels.moments!(h.moments, h.share, h.at_points, heat.first, heat.points, h.pair, heat.node, heat.basis; ndrange = size(h.moments))
    return nothing
end

drive_heat!(h::ElementHeatBack, J, record, l, part) =
    (h.kernels.drive!(J, record.currents, l, h.mean, h.moments, h.inverse, h.heat.items, h.coeff, part, h.heat.sizes...; ndrange = size(h.moments)); nothing)

# ---------------------------------------------------------------------------------------
# The inverse Faraday effect.

struct ElementSpinBack{L,R,B,I,A,M,KS<:NamedTuple}
    meter::L                         # the PointLight of the run
    from_cells::R                    # SparseRows, points × cells
    by_point::B                      # β, 3 × points
    first::I                         # the points of element e: first[e]:first[e + 1] - 1
    at_points::B                     # what drives the light there, 3 × points
    moments::A                       # nodes × components × elements
    inverse::M
    inv_eps::Float64
    kernels::KS
end

ElementSpinBack(::Nothing, run, medium) = nothing
function ElementSpinBack(spin::LightSpin, run::DGWorkspace, medium)
    (; backend, mesh) = run
    state, meter = only(s for s in run.states if s isa InverseFaradayState), spin.meter
    rows, place = host_rows(spin.rows), Array(meter.place)
    scale = state.scale / (sin(state.ω₀ * mesh.dt) * state.every)
    from_cells = transposed(SparseRows(rows.first, rows.col, scale .* rows.weight), length(place))
    elements = Int.(Array(meter.elements))
    first = [searchsortedfirst(place, e) for e in 1:length(elements)+1]
    zeros_(size...) = device_zeros(backend, Float64, size...)
    return ElementSpinBack(meter, on_device(from_cells, backend, Float64), zeros_(3, length(place)), to_device(backend, Int32.(first)), zeros_(3, length(place)),
                           zeros_(nnodes(mesh), dimension(run), length(elements)), inverse_mass(mesh, elements, Float64, backend), 1 / medium.eps_inf,
                           (; to_points! = sparse_product!(backend), at_points! = spin_at_points!(backend), moments! = spin_moments!(backend), drive! = drive_element_field!(backend)))
end

# β × [before E(l₁) − after E(l₂)]
@kernel function spin_at_points!(at, @Const(β), @Const(field), l₁, l₂, before, after, @Const(place), @Const(node), @Const(basis), ::Val{D}, ::Val{N}) where {D,N}
    r = @index(Global)
    @inbounds begin
        e, x = Int(place[r]), Int(node[r])
        E₁ = E₂ = E₃ = zero(eltype(at))
        for n in 1:N
            φ = basis[n, x]
            E₁ = muladd(φ, before * field[n, 1, e, l₁] - after * field[n, 1, e, l₂], E₁)
            E₂ = muladd(φ, before * field[n, 2, e, l₁] - after * field[n, 2, e, l₂], E₂)
            D == 3 && (E₃ = muladd(φ, before * field[n, 3, e, l₁] - after * field[n, 3, e, l₂], E₃))
        end
        at[1, r], at[2, r], at[3, r] = cross3((β[1, r], β[2, r], β[3, r]), (E₁, E₂, E₃))
    end
end

@kernel function spin_moments!(b, @Const(at), @Const(first), @Const(node), @Const(basis))
    n, c, e = @index(Global, NTuple)
    @inbounds begin
        total = zero(eltype(b))
        for r in first[e]:first[e + 1]-1
            total += basis[n, node[r]] * at[c, r]
        end
        b[n, c, e] = total
    end
end

@kernel function drive_element_field!(q, @Const(b), inverse, @Const(elements), scale, vn)
    n, c, e = @index(Global, NTuple)
    @inbounds q[n, c, Int(elements[e])] += scale * inverse_product(inverse, e, n, j -> @inbounds(b[j, c, e]), vn)
end

"""
Find what the inverse Faraday effect does to the light that goes back at level l of the record: `before` is 1 if the step to this level belongs to the window, and `after`
if the step after it does.
"""
prepare_spin!(::Nothing, record, l, before, after) = nothing
function prepare_spin!(s::ElementSpinBack, record, l, before, after)
    (; meter, kernels) = s
    kernels.at_points!(s.at_points, s.by_point, record.field, l - before, l + after, Float64(before), Float64(after), meter.place, meter.node, meter.basis, meter.sizes...;
                       ndrange = size(s.at_points, 2))
    kernels.moments!(s.moments, s.at_points, s.first, meter.node, meter.basis; ndrange = size(s.moments))
    return nothing
end

drive_spin!(::Nothing, q, part) = nothing
drive_spin!(s::ElementSpinBack, q, part) =
    (s.kernels.drive!(q, s.moments, s.inverse, s.meter.elements, part * s.inv_eps, last(s.meter.sizes); ndrange = size(s.moments)); nothing)

# ---------------------------------------------------------------------------------------
# The derivatives by the magnetization.

struct ElementTurnBack{G,I,R,A,V,B,C,S,Q,Z<:Tuple,KS<:NamedTuple}
    gyrotropy::G                     # the state that sets the magnetization of the light that goes back
    items::I
    ratio::R                         # ω_c/S of the poles of the magnet
    to_points::A                     # nodes × points of the rule
    volume::V                        # of the points, points × elements
    by_point::B                      # the derivatives by the magnetization at the points, 3 × points × elements,
    by_polynomial::C                 # by the coefficients of its polynomials, 3 × (polynomials × elements of the poles),
    by_m::C                          # and by the columns, 3 × cells
    to_m::S                          # SparseRows, cells × coefficients
    quadratic::Q                     # polynomials × points
    sizes::Z                         # (Val(dimension), Val(nnodes))
    kernels::KS
end

"What gives the derivatives by the magnetization from the workspace `ws` of the light that goes back, or nothing if the magnetization does not turn the light."
function ElementTurnBack(ws::DGWorkspace, medium, items, cells)
    isempty(items) && return nothing
    (; mesh, backend) = ws
    i = findfirst(s -> s isa VoigtGyrotropyDGState && s.provider !== nothing, ws.states)
    i === nothing && return nothing
    gyrotropy = ws.states[i]
    part, poles = only(gyrotropy.parts), pole_state(ws)
    elements, md = Int.(Array(poles.elements))[items], findfirst(==(medium), mesh.media)
    λ, w = product_rule(Val(dimension(ws)), mesh.ref.N)
    φ, ω, coeff = basis_at(mesh.ref, λ), gyration_rates(mesh.media, ws.units), Array(poles.coeff)
    volume = sum(volume_rule(mesh.ref)[2]) .* w .* jacobians(mesh, elements, φ)
    device(x) = to_device(backend, Float64.(x))
    zeros_(size...) = device_zeros(backend, Float64, size...)
    return ElementTurnBack(gyrotropy, to_device(backend, Int32.(items)), device([ω[p, md] / coeff[p, md].S for p in eachindex(medium.poles)]), device(permutedims(φ)),
                           device(volume), zeros_(3, length(w), length(items)), zeros_(size(part.c)...), zeros_(3, cells),
                           on_device(transposed(host_rows(part.shares), cells), backend, Float64), part.quadratic,
                           (Val(dimension(ws)), Val(nnodes(mesh))),
                           (; columns! = optical_columns!(backend), spin_columns! = spin_optical_columns!(backend),
                            products! = turn_products!(backend), to_polynomials! = points_to_polynomials!(backend),
                            to_cells! = sparse_product!(backend)))
end

@kernel function turn_products!(by_point, @Const(μ), @Const(record), l, @Const(items), @Const(ratio), @Const(to_points), @Const(volume), weight, vd::Val{D}, ::Val{N}) where {D,N}
    q, e = @index(Global, NTuple)
    @inbounds begin
        d, total = Int(items[e]), (0.0, 0.0, 0.0)
        for p in eachindex(ratio)
            iszero(ratio[p]) && continue
            J₁ = J₂ = J₃ = μ₁ = μ₂ = μ₃ = 0.0
            for n in 1:N
                φ = to_points[n, q]
                J₁, J₂ = muladd(φ, record[n, 1, p, e, l], J₁), muladd(φ, record[n, 2, p, e, l], J₂)
                μ₁, μ₂ = muladd(φ, pole_value(μ, n, d, 1, p, vd), μ₁), muladd(φ, pole_value(μ, n, d, 2, p, vd), μ₂)
                D == 3 && ((J₃, μ₃) = (muladd(φ, record[n, 3, p, e, l], J₃), muladd(φ, pole_value(μ, n, d, 3, p, vd), μ₃)))
            end
            total = total .+ ratio[p] .* cross3((J₁, J₂, J₃), (μ₁, μ₂, μ₃))
        end
        for a in 1:3
            by_point[a, q, e] -= weight * volume[q, e] * total[a]
        end
    end
end

@kernel function points_to_polynomials!(by_c, @Const(by_point), @Const(quadratic), @Const(items))
    a, l, e = @index(Global, NTuple)
    @inbounds begin
        total = zero(eltype(by_c))
        for q in axes(by_point, 2)
            total = muladd(quadratic[l, q], by_point[a, q, e], total)
        end
        by_c[a, l + size(quadratic, 1) * (Int(items[e]) - 1)] = total
    end
end

add_turn_products!(::Nothing, J, record, l, weight, sizes) = nothing
add_turn_products!(t::ElementTurnBack, J, record, l, weight, sizes) =
    (t.kernels.products!(t.by_point, J, record.currents, l, t.items, t.ratio, t.to_points, t.volume, weight, sizes...; ndrange = size(t.by_point)[2:3]); nothing)

# ---------------------------------------------------------------------------------------

"""
    MeshLightBack(model, run, nsteps, settings, options; reverse = true)

The light that goes back on a mesh through the magnet of the workspace `run` of a `model`, which took `nsteps` steps.
"""
struct MeshLightBack{W,P,H,T,S}
    ws::W                            # the light μ, with −m and −k and without sources
    poles::P
    every::Int
    nsteps::Int
    heat::H
    turn::T
    spin::S
end

function MeshLightBack(model, run::DGWorkspace, nsteps, settings, options; reverse = true)
    (; backend, precision, units) = run
    magnet = magnet_of(run.states)
    medium = magnet.term.medium
    every = magnet isa FourTemperatureLLBState ? magnet.term.every : 1
    mesh = reverse ? reversed_ghosts(run.mesh) : run.mesh
    ws = _build_dg_workspace(played_model(model, magnet; reverse), mesh, settings, backend, precision, units, false, nothing; report = false, transposed = true)
    poles = maybe_pole_state(ws)
    heat = if magnet isa FourTemperatureLLBState
        md = findfirst(==(medium), mesh.media)
        ElementHeatBack(run, magnet, Array(poles.coeff)[1:length(medium.poles), md])
    else
        nothing
    end
    turn = poles === nothing ? nothing : ElementTurnBack(ws, medium, magnet_elements(run, medium), magnet_count(magnet))
    return MeshLightBack(ws, poles, every, nsteps, heat, turn, ElementSpinBack(spin_light(run.states), run, medium))
end

light_back(model, run::DGWorkspace, nsteps, settings, options; reverse = true) = MeshLightBack(model, run, nsteps, settings, options; reverse)

function set_window!(b::MeshLightBack, magnet::FourTemperatureLLBState, cells, by_energy, by_field, last_step; reverse = true)
    (; heat, turn, spin) = b
    if turn !== nothing
        turn.kernels.columns!(turn.gyrotropy.provider.m, cells, magnet.weights, magnet.term.easy_axis, reverse ? -1.0 : 1.0; ndrange = length(cells))
        set_values!(turn.gyrotropy)
        fill!(turn.by_point, 0)
    end
    heat.kernels.from_cells!(view(heat.by_pair, :, window_column(last_step, b.every)), heat.from_cells, by_energy, false; ndrange = size(heat.by_pair, 1))
    spin === nothing || spin.kernels.to_points!(spin.by_point, spin.from_cells.first, spin.from_cells.col, spin.from_cells.weight, by_field, 0; ndrange = size(spin.by_point))
    return nothing
end

function magnetization_slopes(b::MeshLightBack)
    t = b.turn
    t === nothing && return nothing
    t.kernels.to_polynomials!(t.by_polynomial, t.by_point, t.quadratic, t.items; ndrange = (3, size(t.quadratic, 1), length(t.items)))
    t.kernels.to_cells!(t.by_m, t.to_m.first, t.to_m.col, t.to_m.weight, t.by_polynomial, 0; ndrange = size(t.by_m))
    return t.by_m
end

# A step of the run sees the light after the step before it, with all that the magnet has taken there. So the sums over the steps in a window need μ after the drive at its
# end, μ before the drive at its start, and their mean at the levels in between.
function take_light_back!(b::MeshLightBack, record::LightRecord, start, from, to, watch::F) where {F}
    (; ws, poles, every, nsteps, heat, turn, spin) = b
    dt, sizes = ws.mesh.dt, heat.heat.sizes
    level(n) = n - start + 1
    function products(n, part)
        add_turn_products!(turn, poles.J, record, level(n), part * dt, sizes)
        watch(ws, RKStage(), StageInfo(n, n * dt, part * dt, 1.0, 0.0))
        return nothing
    end
    function drive(n, part)
        drive_heat!(heat, poles.J, record, level(n), part)
        drive_spin!(spin, ws.q, part)
        return nothing
    end
    prepare_heat!(heat, record, level(to), to, every, nsteps, dt)
    prepare_spin!(spin, record, level(to), 1, 0)
    drive(to, 1.0)
    products(to, 0.5)
    for n in to-1:-1:from+1
        step_unwatched!(ws)
        prepare_heat!(heat, record, level(n), n, every, nsteps, dt)
        prepare_spin!(spin, record, level(n), 1, 1)
        drive(n, 0.5)
        products(n, 1.0)
        drive(n, 0.5)
    end
    step_unwatched!(ws)
    products(from, 0.5)
    prepare_spin!(spin, record, level(from), 0, 1)
    drive_spin!(spin, ws.q, 1.0)
    return nothing
end

"""
Transpose a two-register Runge–Kutta step without storing its stages. In reverse order the
adjoints of the residual and field obey

    pᵢ = Bᵢ λᵢ + Aᵢ₊₁ pᵢ₊₁,    λᵢ₋₁ = λᵢ + Δt Lᵀ pᵢ.

Let wᵢ be pᵢ for λ ≡ 1. Store zᵢ = pᵢ/wᵢ in the field and λᵢ₋₁ − zᵢ in the residual.
The usual stage kernels then advance zᵢ to zᵢ₋₁ with the coefficients below. The source
product uses Δt wᵢ zᵢ at the original stage time. This preserves a weak sensitivity even
when most contributions at different times cancel.
"""
function adjoint_stages(method)
    (; A, B, C) = method
    w = collect(B)
    for i in length(w)-1:-1:1
        w[i] += A[i + 1] * w[i + 1]
    end
    all(!iszero, w) || throw(ArgumentError("the adjoint Runge–Kutta step requires nonzero stage weights"))
    return ntuple(length(w)) do j
        i = length(w) + 1 - j
        a = 1 - B[i] / w[i]
        b = i == 1 ? 1.0 : B[i - 1] / w[i - 1]
        (; a, b, weight = w[i], time = C[i])
    end
end

const ADJOINT_LSRK5 = adjoint_stages(LSRK5)
const ADJOINT_LSRK14 = adjoint_stages(LSRK14)

function spin_rk_step!(b, record, l, n, watch::F) where {F}
    (; ws, poles, turn) = b
    dt = ws.mesh.dt
    stages = rk_method(ws) === LSRK14 ? ADJOINT_LSRK14 : ADJOINT_LSRK5
    for (i, stage) in enumerate(stages)
        info = StageInfo(n, n * dt + stage.time * dt, stage.weight * dt, stage.a, stage.b)
        if turn !== nothing
            j = l * length(stages) + 1 - i
            add_turn_products!(turn, poles.J, record, j, info.dt, turn.sizes)
        end
        watch(ws, RKStage(), info)
        run_stage!(ws.schedule, ws, info)
        finish_rk_stage!(ws, eltype(ws.q)(info.b))
    end
    finish_dg_step!(ws)
    return nothing
end

"Take μ back through one Runge–Kutta step `n → n + 1` of a `DynamicLLG` run on a 3D mesh."
function take_spin_light_back!(b::MeshLightBack, record::LightRecord, start, n, m_n, by_field_next, watch::F;
                               reverse::Bool = true, stage_start::Int = start) where {F}
    (; ws, turn, spin) = b
    level(k) = k - start + 1
    if turn !== nothing
        turn.kernels.spin_columns!(turn.gyrotropy.provider.m, m_n, reverse ? -1.0 : 1.0; ndrange = length(m_n))
        set_values!(turn.gyrotropy)
        fill!(turn.by_point, 0)
    end
    spin === nothing || spin.kernels.to_points!(spin.by_point, spin.from_cells.first, spin.from_cells.col, spin.from_cells.weight, by_field_next, 0; ndrange = size(spin.by_point))
    prepare_spin!(spin, record, level(n + 1), 1, 0)
    drive_spin!(spin, ws.q, 1.0)
    spin_rk_step!(b, record, n - stage_start + 1, n, watch)
    prepare_spin!(spin, record, level(n), 0, 1)
    drive_spin!(spin, ws.q, 1.0)
    return nothing
end

# ---------------------------------------------------------------------------------------
# The sources: df/dθ = Σ_n Δt Σ_elements μᵀ W ∂s/∂θ, with W = ε∞M for E and −M for H, and the rates s of the source.

"One source on a mesh beside the parameter number `p`: its states `sides` for θ + δ and θ − δ, 2δ apart."
struct ElementSourceChange{S,A,I,M,V,Z<:Tuple,KS<:NamedTuple}
    p::Int
    width::Float64
    sides::S
    rates::A                         # what the parameter changes in its elements in a step, nodes × components × elements
    elements::I
    mass::M
    by_E::V                          # W/M in each element
    by_H::V
    sum::V
    sizes::Z                         # Val of the dimensions, the nodes of an element and those with the padding
    kernels::KS
end

source_elements(s) = s.elements
source_elements(s::PointDipoleDGState) = s.elements_host

"The state of a source that adds its rates to an array of its elements alone."
source_alone(s) = remade(s; elements = to_device(KernelAbstractions.get_backend(s.elements), Int32.(1:length(s.elements))))
source_alone(s::PointDipoleDGState) = remade(s; elements_host = Int32.(1:length(s.elements_host)))

function source_changes(run::DGWorkspace, sides, steps)
    (; mesh, backend, units) = run
    found = ElementSourceChange[]
    for side in sides, i in eachindex(run.model.sources)
        two = map(m -> m.sources[i], side.models)
        same(two[1], two[2]) && continue
        states = map(zip(two, side.models)) do (source, model)
            ctx = (; mesh, units, precision = Float64Precision(), backend, model, terms = AbstractTerm[source], states = Any[], local_steps = false, place = nothing,
                   coupling = Dict{Symbol,Any}(), providers = Dict{Symbol,Any}())
            instantiate_term(source, mesh, ctx)
        end
        elements = map(s -> Int.(Array(source_elements(s))), states)
        elements[1] == elements[2] || throw(ArgumentError("the $(nameof(typeof(two[1]))) reaches other elements of the mesh with the parameter number $(side.p): keep its place"))
        k, first_copy = elements[1], nelements(mesh) ÷ ncopies(mesh)
        sign = [n > first_copy ? -1.0 : 1.0 for n in k]
        device(x) = to_device(backend, x)
        alone = dg_layout(backend) isa NodeKernels ? map(source_alone, states) : states
        push!(found, ElementSourceChange(side.p, side.width, Tuple(alone), device_zeros(backend, Float64, mesh.npad, ncomponents(mesh), length(k)), device(Int32.(k)),
                                         ElementMass(mesh, k, Float64, backend), device(sign .* [mesh.media[mesh.medium[n]].eps_inf for n in k]), device(-sign),
                                         device_zeros(backend, Float64, length(k)), (Val(dimension(run)), Val(nnodes(mesh)), Val(mesh.npad)),
                                         (; rates! = dimension(run) == 2 ? source_rates_2d!(backend) : source_rates_3d!(backend), products! = source_products!(backend))))
    end
    return found
end

"Add `scale` times the rates of a source at the time t to those of its elements."
add_rates!(c::ElementSourceChange, s, t, scale) = add_rates!(c, s, s.layout, t, scale)
add_rates!(c, s, ::NodeKernels, t, scale) = apply_term!(s, (; q = c.rates, res = c.rates), RKStage(), StageInfo(0, t, scale, 1.0, 0.0))
add_rates!(c, s, ::ElementKernels, t, scale) = (c.kernels.rates!(c.rates, dg_local(s), c.elements, c.by_E, t, scale, last(c.sizes); ndrange = length(c.elements)); nothing)

@kernel function source_rates_2d!(rates, v, @Const(elements), @Const(eps), t, scale, vn::Val{N}) where {N}
    e = @index(Global)
    @inbounds begin
        z = zero(eltype(rates))
        f₁, f₂, f₃ = zero(WorkVector{N,typeof(z)}), zero(WorkVector{N,typeof(z)}), zero(WorkVector{N,typeof(z)})
        local_rates!(v, f₁, f₂, f₃, rates, Int(elements[e]), 1 / abs(eps[e]), z, z, one(z), t, vn)
        for n in 1:N
            rates[n, 1, e] += scale * f₁[n]
            rates[n, 2, e] += scale * f₂[n]
            rates[n, 3, e] += scale * f₃[n]
        end
    end
end

@kernel function source_rates_3d!(rates, v, @Const(elements), @Const(eps), t, scale, vn::Val{N}) where {N}
    e = @index(Global)
    @inbounds begin
        z = zero(eltype(rates))
        f₁, f₂, f₃ = zero(WorkVector{N,typeof(z)}), zero(WorkVector{N,typeof(z)}), zero(WorkVector{N,typeof(z)})
        f₄, f₅, f₆ = zero(WorkVector{N,typeof(z)}), zero(WorkVector{N,typeof(z)}), zero(WorkVector{N,typeof(z)})
        local_rates_3d!(v, f₁, f₂, f₃, f₄, f₅, f₆, rates, Int(elements[e]), 1 / abs(eps[e]), z, z, one(z), t, vn)
        for n in 1:N
            rates[n, 1, e] += scale * f₁[n]
            rates[n, 2, e] += scale * f₂[n]
            rates[n, 3, e] += scale * f₃[n]
            rates[n, 4, e] += scale * f₄[n]
            rates[n, 5, e] += scale * f₅[n]
            rates[n, 6, e] += scale * f₆[n]
        end
    end
end

# The sum of the products, after which the rates are zero for the next step.
@kernel function source_products!(sum, rates, @Const(μ), @Const(elements), mass, @Const(by_E), @Const(by_H), ::Val{D}, vn) where {D}
    e = @index(Global)
    @inbounds begin
        k, total = Int(elements[e]), zero(eltype(sum))
        weights = by_E[e], by_H[e]
        for c in axes(rates, 2)
            total += (c ≤ D ? weights[1] : weights[2]) * mass_product(n -> @inbounds(μ[n, c, k]), mass, e, n -> @inbounds(rates[n, c, e]), vn)
            for n in axes(rates, 1)
                rates[n, c, e] = 0
            end
        end
        sum[e] += total
    end
end

function add_products!(c::ElementSourceChange, ws, ::RKStage, info)
    add_rates!(c, c.sides[1], info.t, info.dt)
    add_rates!(c, c.sides[2], info.t, -info.dt)
    c.kernels.products!(c.sum, c.rates, ws.q, c.elements, c.mass, c.by_E, c.by_H, c.sizes[1], c.sizes[2]; ndrange = length(c.elements))
    return nothing
end

total_change(c::ElementSourceChange) = sum(Array(c.sum)) / c.width
