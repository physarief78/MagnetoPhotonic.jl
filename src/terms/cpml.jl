@doc raw"""
    CPML(; thickness, axes = (), reflection = 1e-8, order = 3, kappa_max = 1.0, alpha_max = 0.0, alpha = 0.0)

Convolutional perfectly matched layers (the CFS-PML of Roden and Gedney, 2000) of the
given `thickness` (m) at both ends of each axis in `axes` (`:x`, `:y`, `:z`; by default
every axis that is not periodic). On a Yee grid, inside a layer the derivative along its axis a is
stretched,

```math
∂_a \;\to\; \frac{1}{κ}\, ∂_a + ψ, \qquad ψ \leftarrow b\, ψ + a\, ∂_a ,
```

with ``b = e^{-(σ/κ + α) Δt}`` and ``a = σ (b - 1) / (σκ + κ^2 α)``. At the depth ρ into a
layer (0 at its inner face, 1 at the wall), ``σ = σ_\max ρ^m``, ``κ = 1 + (κ_\max - 1) ρ^m``
and ``α = α_\max (1 - ρ)``, where m = `order` and ``σ_\max = -(m + 1) \ln R / 2nd`` in
internal units, for the theoretical normal-incidence reflection R = `reflection` of a
layer of thickness d. `alpha_max` is in rad/s. The layers end on perfect conductors.

The index n = √ε∞ is that of the medium in the layer, so `reflection` has the same meaning in
glass as in vacuum. A reflectionless interface requires the same σ over the whole
cross-section of a layer. If a layer contains several media, such as a guide and its cladding,
the smallest index applies throughout, and guided modes and denser media are absorbed more
strongly than R specifies. A layer with a dispersive medium uses n = 1. The two layers of an
axis may differ.

The stretching modifies the curl, and the curl kernels of [`LinearMaxwell`](@ref) apply it in
the same sweep. It therefore works inside any medium, including dispersive ones. Each axis may
have one CPML.

With `NodalDGTD`, a single CPML has to cover all absorbing axes, and the media in the layers
have to be nondispersive. The stretch is ``s_a(s) = 1 + σ_a/(s + α)`` with a common,
constant `alpha` (rad/s). A value of zero retains the original unshifted DG equations. A
positive shift can suppress growth at late times but reduces the attenuation at low
frequencies. The mesh has to resolve the grading, and convergence should be verified in the
band of interest. `alpha_max` and `kappa_max` are parameters of Yee grids.
"""
struct CPML <: AbstractTerm
    thickness::Float64
    axes::Vector{Int}
    reflection::Float64
    order::Float64
    kappa_max::Float64
    alpha_max::Float64
    alpha::Float64
end

# Preserve the original positional constructor.
CPML(d, axes, reflection, order, κ, αmax) = CPML(d, axes, reflection, order, κ, αmax, 0.0)

function pml_shift(alpha)
    α = to_si(alpha, Rate())
    isfinite(α) && α ≥ 0 || throw(ArgumentError("PML alpha must be a finite nonnegative rate in rad/s"))
    return α
end

function CPML(; thickness, axes = (), reflection = 1e-8, order = 3, kappa_max = 1.0, alpha_max = 0.0, alpha = 0.0)
    d = to_si(thickness, Length())
    d > 0 || throw(ArgumentError("a CPML needs a positive thickness"))
    isfinite(order) && order ≥ 0 || throw(ArgumentError("PML order must be finite and nonnegative"))
    0 < reflection < 1 || throw(ArgumentError("the CPML reflection must lie between 0 and 1"))
    kappa_max ≥ 1 || throw(ArgumentError("kappa_max must be at least 1"))
    return CPML(d, sort!(unique!([axis_index(a) for a in axes])), Float64(reflection), Float64(order),
                Float64(kappa_max), to_si(alpha_max, Rate()), pml_shift(alpha))
end

# The stretching is applied inside the curl kernels of LinearMaxwell, in both half steps.
acts_on(::CPML) = ()

"The axes that a CPML covers: its own list, or every axis of the scene that is not periodic."
covered_axes(p::CPML, periodic::NTuple{N,Bool}) where {N} =
    isempty(p.axes) ? [a for a in 1:N if !periodic[a]] : p.axes
covered_axes(p::CPML, grid::YeeGrid{N}) where {N} = covered_axes(p, periodic_axes(whole(grid))[1:N])

"Whether the coordinate x (m) along axis a lies inside a CPML layer of the model on a `grid` or a DG mesh."
function inside_cpml(model, grid, a, x)
    L = model.scene.size[a]
    for t in all_terms(model)
        t isa CPML && a in covered_axes(t, grid) && (x < t.thickness || x > L - t.thickness) && return true
    end
    return false
end

function validate_term(p::CPML, model, grid::YeeGrid{N}) where {N}
    iszero(p.alpha) || throw(ArgumentError("constant alpha is for NodalDGTD only; use alpha_max with YeeFDTD"))
    for a in covered_axes(p, grid)
        name = AXIS_NAMES[a]
        a ≤ N || throw(ArgumentError("a CPML along :$name needs a scene with that axis"))
        ax = grid.axes[a]
        ax.periodic && throw(ArgumentError("the axis :$name is periodic and cannot also have a CPML"))
        2p.thickness < model.scene.size[a] || throw(ArgumentError(
            "the CPML layers along :$name ($(p.thickness) m each) do not fit in the scene"))
        count(<(p.thickness), ax.nodes_si) ≥ 3 || throw(ArgumentError(
            "the CPML along :$name is thinner than two cells; make it thicker"))
        count(t -> t isa CPML && a in covered_axes(t, grid), all_terms(model)) == 1 || throw(ArgumentError(
            "two CPMLs cover the axis :$name; give each axis one"))
    end
    return nothing
end

"""
    layer_depth(p, x, L, units) -> (side, ρ)

The layer at the internal coordinate x on an axis of internal length L, 1 at the low end and 2
at the high end, and the depth ρ in it: 0 at its inner face and outside, 1 at the wall.
"""
function layer_depth(p::CPML, x, L, units)
    d = internal(units, p.thickness, Length())
    return x < d ? (1, (d - x) / d) : x > L - d ? (2, (x - (L - d)) / d) : (1, 0.0)
end

"σ (internal units) at the wall of a layer in vacuum."
wall_sigma(p::CPML, units) = -(p.order + 1) * log(p.reflection) / (2 * internal(units, p.thickness, Length()))

"The index that a layer with these media takes: see [`CPML`](@ref)."
function layer_index(media)
    n = minimum(m -> is_dispersive(m) ? 1.0 : sqrt(m.eps_inf), media; init = Inf)
    return isfinite(n) ? n : 1.0
end

"""
    layer_index(p::CPML, grid, raster, units) -> NTuple{3,NTuple{2,Float64}}
    layer_index(p::CPML, m::AbstractDGMesh, L, units)

For each axis, the index of the layers at its low and at its high end.
"""
function layer_index(p::CPML, grid::YeeGrid, raster::Raster, units)
    covered, place = covered_axes(p, grid), CartesianIndices(raster.pure)
    return ntuple(3) do a
        a in covered || return (1.0, 1.0)
        ax, found, L = grid.axes[a], falses(length(raster.media), 2), axis_length(grid, a)
        site(c, i) = c == a ? (i ≤ ncells(ax) ? half_node(ax, i) : L / 2) : ax.nodes[i]     # padding: not in a layer
        for c in 1:3, i in 1:nsites(ax)
            side, ρ = layer_depth(p, site(c, i), L, units)
            ρ > 0 || continue
            for id in selectdim(selectdim(raster.pure, 4, c), a, i)
                iszero(id) || (found[id, side] = true)
            end
        end
        for (m, s) in enumerate(raster.mixed_site)
            side, ρ = layer_depth(p, site(place[s][4], place[s][a]), L, units)
            ρ > 0 && (found[raster.mixed_id[raster.mixed_first[m]:raster.mixed_first[m + 1]-1], side] .= true)
        end
        found = any_rank(ranks_of(grid), found)
        return ntuple(side -> layer_index(raster.media[found[:, side]]), 2)
    end
end

function layer_index(p::CPML, m::AbstractDGMesh, L, units)
    covered = covered_axes(p, m)
    return ntuple(3) do a
        a in covered || return (1.0, 1.0)
        x, found = coordinates(m)[a], falses(length(m.media), 2)
        for k in 1:nelements(m), n in 1:nnodes(m)
            side, ρ = layer_depth(p, x[n, k], L[a], units)
            ρ > 1e-9 && (found[m.medium[k], side] = true)
        end
        return ntuple(side -> layer_index(m.media[found[:, side]]), 2)
    end
end

"""
    cpml_profile(p, x, L, n, dt, units) -> (b, a, κ⁻¹)

The coefficients at the internal coordinate x of a layer on an axis of internal length L, where
n holds the index of the layers at its two ends.
"""
function cpml_profile(p::CPML, x, L, n, dt, units)
    side, ρ = layer_depth(p, x, L, units)
    m = p.order
    σ = wall_sigma(p, units) / n[side] * ρ^m
    κ = 1 + (p.kappa_max - 1) * ρ^m
    α = internal(units, p.alpha_max, Rate()) * (1 - ρ)
    b = exp(-(σ / κ + α) * dt)
    a = σ * (b - 1) / (σ * κ + κ^2 * α)
    return b, a, 1 / κ
end

# H sites sit at half nodes along an axis and stretch the derivatives of E there; E sites
# sit at nodes and stretch the derivatives of H. The walls (nodes 1 and n + 1) never move.
layer_slices(p::CPML, grid::YeeGrid, a::Int, ::Val{:H}, units) = (ax = grid.axes[a];
    [i for i in 1:ncells(ax) if last(layer_depth(p, half_node(ax, i), axis_length(grid, a), units)) > 0])
layer_slices(p::CPML, grid::YeeGrid, a::Int, ::Val{:E}, units) = (ax = grid.axes[a];
    [j for j in 2:ncells(ax) if last(layer_depth(p, ax.nodes[j], axis_length(grid, a), units)) > 0])

"""
    curl_stretching(cpmls, grid, ctx) -> (; H, E)

What the curl kernels of [`LinearMaxwell`](@ref) need to stretch the derivatives along each
axis: for H (derivatives of E, at half nodes) and for E (derivatives of H, at nodes), one
`(; slot, coeff, ψ)` per axis. `slot[i]` numbers the layer slices among the sites of the
axis, 0 outside the layers; `coeff[:, w]` is (b, a, κ⁻¹) of slice w; `ψ` is the memory of
the two field components whose derivative along the axis is stretched, laid out like the
fields with the slices in place of the axis, so neighbouring threads read neighbouring memory.
"""
function curl_stretching(cpmls, grid::YeeGrid, ctx)
    T, backend, dt, u = field_type(ctx.precision), ctx.backend, grid.dt, ctx.units
    sizes = map(nsites, grid.axes)
    index = map(p -> layer_index(p, grid, ctx.raster, u), cpmls)
    function stretching(a, kind, position)
        ax = grid.axes[a]
        k = findfirst(p -> a in covered_axes(p, grid), cpmls)
        slices = k === nothing ? Int[] : layer_slices(cpmls[k], grid, a, kind, u)
        slot = zeros(Int32, nsites(ax))
        coeff = zeros(Float64, 3, length(slices))
        for (w, i) in enumerate(slices)
            slot[i] = w
            coeff[:, w] .= cpml_profile(cpmls[k], position(ax, i), axis_length(grid, a), index[k][a], dt, u)
        end
        layout = ntuple(b -> b == a ? length(slices) : sizes[b], 3)
        return (slot = to_device(backend, slot), coeff = to_device(backend, T.(coeff)),
                ψ = device_zeros(backend, field_number(ctx), layout..., 2))
    end
    return (H = ntuple(a -> stretching(a, Val(:H), half_node), 3),
            E = ntuple(a -> stretching(a, Val(:E), (ax, j) -> ax.nodes[j]), 3))
end

"Where the layers of a CPML lie: the H and E slices along each covered axis (host)."
struct CPMLState
    layers::Vector{@NamedTuple{axis::Int, h_index::Vector{Int}, e_index::Vector{Int}}}
    ncells::NTuple{3,Int}
end

function instantiate_term(p::CPML, grid::YeeGrid, ctx)
    layers = [(axis = a, h_index = layer_slices(p, grid, a, Val(:H), ctx.units),
               e_index = layer_slices(p, grid, a, Val(:E), ctx.units)) for a in covered_axes(p, grid)]
    return CPMLState(layers, ncells(grid))
end

# The layers change H on their half-node slices and E on their node slices, so a balance
# box must keep clear of both.
function changes_inside(s::CPMLState, box)
    for l in s.layers
        a = l.axis
        box.spans[a] && return true
        lo, hi = box.lo[a], box.hi[a]
        any(i -> lo ≤ i < hi, l.h_index) && return true
        any(j -> lo ≤ j ≤ hi, l.e_index) && return true
    end
    return false
end

"Along each axis of the layers, the first and last node that a balance box may use."
function free_nodes(s::CPMLState)
    return map(s.layers) do l
        h, e, n = l.h_index, l.e_index, s.ncells[l.axis]
        low = i -> 2i ≤ n + 1
        first = 1 + max(maximum(filter(low, h); init = 0), maximum(filter(low, e); init = 1))
        last = min(minimum(filter(!low, h); init = n + 1), minimum(filter(!low, e); init = n + 2) - 1)
        (l.axis, first, last)
    end
end

function box_hint(s::CPMLState, grid, units)
    ranks_of(grid) === nothing || return "; keep the box clear of the absorbing layers"
    ranges = String["$(AXIS_NAMES[a]) from $(format_length(grid.axes[a].nodes_si[f])) to $(format_length(grid.axes[a].nodes_si[l]))"
              for (a, f, l) in free_nodes(s)]
    return string("; keep the box within ", join(ranges, ", "))
end

# =======================================================================================
# Nodal DGTD: the same layers as an unsplit uniaxial PML. With σₐ = σ_max ρᵐ along each
# covered axis (κ = 1, α = 0), at every node of an element that reaches into a layer,
#
#     ∂ₜEˣ = … − (σ_y − σₓ)(Eˣ − Pˣ),    ∂ₜPˣ = σₓ (Eˣ − Pˣ),
#     ∂ₜEʸ = … − (σₓ − σ_y)(Eʸ − Pʸ),    ∂ₜPʸ = σ_y (Eʸ − Pʸ),
#     ∂ₜHᶻ = … − (σₓ + σ_y) Hᶻ − σₓσ_y Qᶻ,  ∂ₜQᶻ = Hᶻ,
#
# which is ε∞ (s_y/sₓ) ∂ₜEˣ = ∂_y Hᶻ (and the like) with sₐ = 1 + σₐ/(−iω). The layers end
# at an absorbing outer face by default. For α > 0 see cfs_pml.jl.

"""
    pml_sigma(p, x, L, n, units)

σ (internal units) at the internal coordinate x on an axis of internal length L whose layers
have the indices n (low end, high end), or 0 outside them.
"""
function pml_sigma(p::CPML, x, L, n, units)
    side, ρ = layer_depth(p, x, L, units)
    return ρ > 1e-9 ? wall_sigma(p, units) / n[side] * ρ^p.order : 0.0
end

covered_axes(p::CPML, m::AbstractDGMesh) = covered_axes(p, m.periodic)

"""
    check_layer_resolution(p::CPML, m, coords, axes_, L, units)

Estimate layer resolution by degree times thickness divided by the largest projected
element width. Start at eight for cubic grading. At fixed thickness and reflection,
σ_max scales with order + 1. Scale the estimate likewise for steeper profiles.
This heuristic cannot certify stability or absorption. Return whether it warned.
"""
function check_layer_resolution(p::CPML, m, coords, axes_, L, units)
    warned = false
    d = internal(units, p.thickness, Length())
    Np = nnodes(m)
    target = max(8.0, 2 * (p.order + 1))
    for a in axes_
        h = 0.0
        for k in 1:nelements(m)
            lo = minimum(coords[a][n, k] for n in 1:Np)
            hi = maximum(coords[a][n, k] for n in 1:Np)
            # Match the normalized cutoff in pml_sigma at conformal layer interfaces.
            (lo < d - 1e-9 * d || hi > L[a] - d + 1e-9 * d) && (h = max(h, hi - lo))
        end
        h > 0 || continue
        across = m.ref.N * d / h
        if across < target * (1 - 1e-10)
            warned = true
            width = format_length(si(units, h, Length()))
            @warn "The CPML layer along :$(AXIS_NAMES[a]) has about $(round(across; digits = 1)) nodes across " *
                  "its thickness (degree $(m.ref.N), elements up to $width along the axis). " *
                  "Under-resolved grading can cause growing modes. Try at least $(ceil(target)) nodes " *
                  "for order $(p.order) and check convergence."
        end
    end
    return warned
end

"""
    check_layer_strength(p::CPML, m, coords, axes_, L, index, units)

Warn if fields can grow where the layers of a 3D mesh overlap. They do when σ rises too steeply
for the elements at the wall. With the width h of such an element along the axis, the change Δσ
across it and the index n of its medium, the growth on cubes cut into six tetrahedra began at
n h Δσ = 9 to 11 for degree 4 and 5, and at 18 to 25 for degree 2 and 3. It is a property of the
semi-discrete equations: a shorter step or an `alpha` does not stop it. A mesh of Gmsh was still
stable at 13 with degree 5.
"""
function check_layer_strength(p::CPML, m, coords, axes_, L, index, units)
    dimension(m) == 3 && length(axes_) > 1 || return nothing
    limit = m.ref.N ≥ 4 ? 9 : 20
    σ(a, x) = pml_sigma(p, x, L[a], index[a], units)
    for a in axes_
        strengths = Float64[]
        for k in 1:nelements(m)
            lo, hi = extrema(@view coords[a][1:nnodes(m), k])
            at_wall = lo < 1e-6 * (hi - lo) || hi > L[a] - 1e-6 * (hi - lo)
            at_wall && any(b -> b != a && σ(b, element_centre(m, k)[b]) > 0, axes_) || continue
            push!(strengths, sqrt(m.media[m.medium[k]].eps_inf) * (hi - lo) * abs(σ(a, hi) - σ(a, lo)))
        end
        isempty(strengths) && continue
        mean = sum(strengths) / length(strengths)
        mean > limit && @warn "The CPML layer along :$(AXIS_NAMES[a]) is too strong for its elements: n h Δσ = $(round(mean; digits = 1)) at the " *
                          "wall. Above $limit, fields of degree $(m.ref.N) can grow where layers overlap in 3D. Put more elements across the layer, or " *
                          "raise `reflection`."
    end
    return nothing
end

function validate_term(p::CPML, model, m::DGMesh)
    p.kappa_max == 1 && p.alpha_max == 0 || throw(ArgumentError(
        "NodalDGTD requires kappa_max = 1 and alpha_max = 0; set alpha for a constant shift"))
    for a in covered_axes(p, m)
        a ≤ 2 || throw(ArgumentError("a CPML along :$(AXIS_NAMES[a]) needs a scene with that axis"))
        m.periodic[a] && throw(ArgumentError("the axis :$(AXIS_NAMES[a]) is periodic and cannot also have a CPML"))
        2p.thickness < model.scene.size[a] || throw(ArgumentError(
            "the CPML layers along :$(AXIS_NAMES[a]) ($(p.thickness) m each) do not fit in the scene"))
    end
    count(t -> t isa CPML, all_terms(model)) == 1 || throw(ArgumentError("with NodalDGTD give one CPML for all its axes"))
    return nothing
end

struct CPMLDGState{L,I,V,K,F}
    layout::L
    elements::I         # elements with a node inside a layer
    slot::I             # position of each element among them, or 0
    σ::V                # Np × 2 × elements: σₓ, σ_y at each node
    aux::V              # npad × (3 or 4) × elements
    r::V                # their Runge–Kutta register
    shift::F
    update!::K
end

function instantiate_term(p::CPML, part::DGMesh, ctx)
    T, backend, u, m = field_type(ctx.precision), ctx.backend, ctx.units, whole(part)
    L = [internal(u, ctx.model.scene.size[a], Length()) for a in 1:2]
    axes_, index = covered_axes(p, m), layer_index(p, m, L, u)
    σ(a, v) = a in axes_ ? pml_sigma(p, v, L[a], index[a], u) : 0.0
    elements = Int[]
    profile = Float64[]
    for k in 1:nelements(m)
        s = [σ(a, (a == 1 ? m.x : m.y)[n, k]) for n in 1:nnodes(m), a in 1:2]
        any(>(0), s) || continue
        is_dispersive(m.media[m.medium[k]]) && throw(ArgumentError(
            "triangle $k holds the $(m.media[m.medium[k]]) inside a CPML layer; NodalDGTD keeps dispersive media out of the layers so far"))
        push!(elements, k)
        append!(profile, vec(s))
    end
    check_layer_resolution(p, m, (m.x, m.y), axes_, L, u)
    shift = cartesian_shift(p, u, T, length(axes_) > 1)
    profile = reshape(profile, nnodes(m), 2, :)[:, :, own_places(part, elements)]
    elements = own_elements(part, elements)
    Kp = length(elements)
    σ = zeros(m.npad, 2, Kp)
    σ[1:nnodes(m), :, :] .= profile
    slot = zeros(Int32, nelements(part))
    slot[elements] = eachindex(elements)
    naux = p.alpha > 0 && length(axes_) > 1 ? 4 : 3
    kernel = isnothing(shift) ? dg_pml!(backend) : dg_cfs!(backend)
    r_el = ctx.local_steps ? 0 : Kp
    return CPMLDGState(dg_layout(backend), to_device(backend, Int32.(elements)), to_device(backend, slot), to_device(backend, T.(σ)),
                       device_zeros(backend, T, m.npad, naux, Kp), device_zeros(backend, T, m.npad, naux, r_el), shift, kernel)
end

"""
    pml_rates(σx, σy, Ex, Ey, Hz, Px, Py, Qz) -> (∂Ex, ∂Ey, ∂Hz, ∂Px, ∂Py, ∂Qz)

The layer's additions to the rates of the fields, and the rates of its memory variables.
"""
@inline function pml_rates(σx, σy, Ex, Ey, Hz, Px, Py, Qz)
    ux, uy = Ex - Px, Ey - Py
    return (-(σy - σx) * ux, -(σx - σy) * uy, -((σx + σy) * Hz + σx * σy * Qz), σx * ux, σy * uy, Hz)
end

"Advance the memory of node i of layer element e with its rates (r ← a r + Δt f, u ← u + b r)."
@inline function pml_advance!(aux, r, i, e, a, b, dt, ∂Px, ∂Py, ∂Qz)
    @inbounds begin
        r1, r2, r3 = a * r[i, 1, e] + dt * ∂Px, a * r[i, 2, e] + dt * ∂Py, a * r[i, 3, e] + dt * ∂Qz
        r[i, 1, e], r[i, 2, e], r[i, 3, e] = r1, r2, r3
        aux[i, 1, e] += b * r1
        aux[i, 2, e] += b * r2
        aux[i, 3, e] += b * r3
    end
    return nothing
end

# CPU: the element kernels of LinearMaxwell apply the layer of their element.
struct PMLLocal{I,V}
    slot::I
    σ::V
    aux::V
    r::V
end
Adapt.@adapt_structure PMLLocal

dg_local(s::CPMLDGState{ElementKernels}) =
    isnothing(s.shift) ? PMLLocal(s.slot, s.σ, s.aux, s.r) : cfs_local(s)

@inline function local_rates!(v::PMLLocal, fx, fy, fH, q, k, ie, a, b, dt, t, ::Val{NP}) where {NP}
    @inbounds begin
        e = Int(v.slot[k])
        e == 0 && return nothing
        σ, aux = v.σ, v.aux
        @simd ivdep for i in 1:NP
            ∂Ex, ∂Ey, ∂Hz, ∂Px, ∂Py, ∂Qz = pml_rates(σ[i, 1, e], σ[i, 2, e], q[i, 1, k], q[i, 2, k], q[i, 3, k],
                                                     aux[i, 1, e], aux[i, 2, e], aux[i, 3, e])
            fx[i] += ∂Ex
            fy[i] += ∂Ey
            fH[i] += ∂Hz
            pml_advance!(aux, v.r, i, e, a, b, dt, ∂Px, ∂Py, ∂Qz)
        end
    end
    return nothing
end

# GPU: one work-item per node.
@kernel function dg_pml!(res, aux, r, @Const(q), @Const(elements), @Const(σ), a, b, dt)
    i, e = @index(Global, NTuple)
    @inbounds begin
        k = Int(elements[e])
        ∂Ex, ∂Ey, ∂Hz, ∂Px, ∂Py, ∂Qz = pml_rates(σ[i, 1, e], σ[i, 2, e], q[i, 1, k], q[i, 2, k], q[i, 3, k],
                                                 aux[i, 1, e], aux[i, 2, e], aux[i, 3, e])
        res[i, 1, k] += dt * ∂Ex
        res[i, 2, k] += dt * ∂Ey
        res[i, 3, k] += dt * ∂Hz
        pml_advance!(aux, r, i, e, a, b, dt, ∂Px, ∂Py, ∂Qz)
    end
end

function apply_term!(s::CPMLDGState{NodeKernels}, ws, ::RKStage, info)
    isempty(s.elements) && return nothing
    isnothing(s.shift) || return apply_cfs!(s, ws, info)
    T = eltype(ws.q)
    s.update!(ws.res, s.aux, s.r, ws.q, s.elements, s.σ, T(info.a), T(info.b), T(info.dt);
              ndrange = (size(ws.q, 1), length(s.elements)))
    return nothing
end

# ---------------------------------------------------------------------------------------
# 3D Nodal DGTD: Cartesian uniaxial PML using the exact one-auxiliary-variable identity
#
#     (s + σₐ)(s + σ_b) / (s + σ_c) = s + (σₐ + σ_b − σ_c) + (σₐ − σ_c)(σ_b − σ_c) / (s + σ_c),
#
# so for every component U_c ∈ {E_c, H_c} with cyclic axes (a, b):
#
#     ∂ₜU_c = (Maxwell curl)_c − (σₐ + σ_b − σ_c) U_c − (σₐ − σ_c)(σ_b − σ_c) P_c,
#     ∂ₜP_c = U_c − σ_c P_c.
#
# Non-dispersive dielectrics (ε∞ > 1) are matched automatically because ε∞ divides only
# ∇×H while coordinate stretching s_k = 1 + σ_k / (−iω) is identical for E and H.

function validate_term(p::CPML, model, m::DGMesh3D)
    p.kappa_max == 1 && p.alpha_max == 0 || throw(ArgumentError(
        "NodalDGTD requires kappa_max = 1 and alpha_max = 0; set alpha for a constant shift"))
    for a in covered_axes(p, m)
        a ≤ 3 || throw(ArgumentError("a CPML along :$(AXIS_NAMES[a]) needs a scene with that axis"))
        m.periodic[a] && throw(ArgumentError("the axis :$(AXIS_NAMES[a]) is periodic and cannot also have a CPML"))
        2p.thickness < model.scene.size[a] || throw(ArgumentError(
            "the CPML layers along :$(AXIS_NAMES[a]) ($(p.thickness) m each) do not fit in the scene"))
    end
    count(t -> t isa CPML, all_terms(model)) == 1 || throw(ArgumentError("with NodalDGTD give one CPML for all its axes"))
    return nothing
end

struct CPMLDG3DState{L,S,I,V,K,F,A,O}
    layout::L
    vnp::S
    elements::I
    elements_host::Vector{Int32}
    slot::I
    σ::V                # npad × Kp × 3: σₓ, σ_y, σ_z at each node
    aux::A              # npad × Kp × (6 or 12)
    r::A                # Runge–Kutta register for aux
    starts_stage::Base.RefValue{Bool}
    shift::F
    dev_ops::O          # KernelOps: pre-adapted device views
    update!::K
end

dg_active_elements(s::CPMLDG3DState, K::Int) = s.elements_host
supports_starts_stage(::CPMLDG3DState) = true
set_starts_stage!(s::CPMLDG3DState, flag::Bool) = (s.starts_stage[] = flag; nothing)

function instantiate_term(p::CPML, part::DGMesh3D, ctx)
    T, backend, u, m = field_type(ctx.precision), ctx.backend, ctx.units, whole(part)
    L = (internal(u, ctx.model.scene.size[1], Length()),
         internal(u, ctx.model.scene.size[2], Length()),
         internal(u, ctx.model.scene.size[3], Length()))
    axes_, index = covered_axes(p, m), layer_index(p, m, L, u)
    has_ax = (1 in axes_, 2 in axes_, 3 in axes_)
    σ_at(a, v) = has_ax[a] ? pml_sigma(p, v, L[a], index[a], u) : 0.0
    Np = nnodes(m)
    elements = Int32[]
    profile = Float64[]
    for k in 1:nelements(m)
        any_in = false
        for n in 1:Np
            if σ_at(1, m.x[n, k]) > 0 || σ_at(2, m.y[n, k]) > 0 || σ_at(3, m.z[n, k]) > 0
                any_in = true
                break
            end
        end
        any_in || continue
        is_dispersive(m.media[m.medium[k]]) && throw(ArgumentError(
            "tetrahedron $k holds the $(m.media[m.medium[k]]) inside a CPML layer; NodalDGTD keeps dispersive media out of the layers so far"))
        push!(elements, Int32(k))
        for n in 1:Np
            push!(profile, σ_at(1, m.x[n, k]), σ_at(2, m.y[n, k]), σ_at(3, m.z[n, k]))
        end
    end
    coords = (m.x, m.y, m.z)
    check_layer_resolution(p, m, coords, axes_, L, u) || check_layer_strength(p, m, coords, axes_, L, index, u)
    shift = cartesian_shift(p, u, T, length(axes_) > 1)
    raw = reshape(profile, 3, Np, :)[:, :, own_places(part, elements)]
    elements = Int32.(own_elements(part, elements))
    Kp = length(elements)
    σ = zeros(m.npad, Kp, 3)
    if Kp > 0
        for a in 1:3, e in 1:Kp, n in 1:Np
            σ[n, e, a] = raw[a, n, e]
        end
    end
    slot = zeros(Int32, nelements(part))
    for (e, k) in enumerate(elements)
        slot[k] = Int32(e)
    end
    naux = p.alpha > 0 && length(axes_) > 1 ? 12 : 6
    kernel = isnothing(shift) ? dg3d_pml!(backend, 256) : dg3d_cfs!(backend, 256)
    layout = dg_layout(backend)
    # Pack short CPU rows by element to avoid streaming 12 distant component
    # planes at once. Longer rows showed no consistent gain in the degree-3
    # benchmark. Logical indices stay (node, element, component) on both backends.
    el_dev = to_device(backend, elements)
    slot_dev = to_device(backend, slot)
    σ_dev = to_device(backend, T.(σ))
    r_el = ctx.local_steps ? 0 : Kp
    if layout isa ElementKernels && naux == 12 && m.npad ≤ 16
        aux_dev = PermutedDimsArray(device_zeros(backend, T, m.npad, naux, Kp), (1, 3, 2))
        r_dev = PermutedDimsArray(device_zeros(backend, T, m.npad, naux, r_el), (1, 3, 2))
        dev_ops = KernelOps(nothing)
        return CPMLDG3DState(layout, Val(m.npad), el_dev, elements, slot_dev,
                             σ_dev, aux_dev, r_dev, Ref(false), shift, dev_ops, kernel)
    end
    aux_dev = device_zeros(backend, T, m.npad, Kp, naux)
    r_dev = device_zeros(backend, T, m.npad, r_el, naux)
    dev_ops = KernelOps(layout isa NodeKernels ?
        (isnothing(shift) ?
            device_view(backend, (; aux = aux_dev, r = r_dev, elements = el_dev, σ = σ_dev)) :
            device_view(backend, (; v = CFSLocal(shift, slot_dev, σ_dev, aux_dev, r_dev), elements = el_dev))) :
        nothing)
    return CPMLDG3DState(layout, Val(m.npad), el_dev, elements, slot_dev,
                         σ_dev, aux_dev, r_dev, Ref(false), shift, dev_ops, kernel)
end

@inline function uniaxial_pml_component(σa, σb, σc, U, P)
    dU = -((σa + σb - σc) * U + (σa - σc) * (σb - σc) * P)
    dP = U - σc * P
    return dU, dP
end

struct PMLLocal3D{I,V}
    slot::I
    σ::V
    aux::V
    r::V
end
Adapt.@adapt_structure PMLLocal3D

dg_local(s::CPMLDG3DState{ElementKernels}) =
    isnothing(s.shift) ? PMLLocal3D(s.slot, s.σ, s.aux, s.r) : cfs_local(s)

@inline function local_rates_3d!(v::PMLLocal3D, f1, f2, f3, f4, f5, f6, q, k, ie, a, b, dt, t, ::Val{NP}) where {NP}
    @inbounds begin
        e = Int(v.slot[k])
        e == 0 && return nothing
        σ, aux, reg = v.σ, v.aux, v.r
        @simd ivdep for i in 1:NP
            σx, σy, σz = σ[i, e, 1], σ[i, e, 2], σ[i, e, 3]
            d1, p1 = uniaxial_pml_component(σy, σz, σx, q[i, 1, k], aux[i, e, 1])
            d2, p2 = uniaxial_pml_component(σz, σx, σy, q[i, 2, k], aux[i, e, 2])
            d3, p3 = uniaxial_pml_component(σx, σy, σz, q[i, 3, k], aux[i, e, 3])
            d4, p4 = uniaxial_pml_component(σy, σz, σx, q[i, 4, k], aux[i, e, 4])
            d5, p5 = uniaxial_pml_component(σz, σx, σy, q[i, 5, k], aux[i, e, 5])
            d6, p6 = uniaxial_pml_component(σx, σy, σz, q[i, 6, k], aux[i, e, 6])
            f1[i] += d1; f2[i] += d2; f3[i] += d3
            f4[i] += d4; f5[i] += d5; f6[i] += d6
            r1 = muladd(a, reg[i, e, 1], dt * p1); reg[i, e, 1] = r1; aux[i, e, 1] = muladd(b, r1, aux[i, e, 1])
            r2 = muladd(a, reg[i, e, 2], dt * p2); reg[i, e, 2] = r2; aux[i, e, 2] = muladd(b, r2, aux[i, e, 2])
            r3 = muladd(a, reg[i, e, 3], dt * p3); reg[i, e, 3] = r3; aux[i, e, 3] = muladd(b, r3, aux[i, e, 3])
            r4 = muladd(a, reg[i, e, 4], dt * p4); reg[i, e, 4] = r4; aux[i, e, 4] = muladd(b, r4, aux[i, e, 4])
            r5 = muladd(a, reg[i, e, 5], dt * p5); reg[i, e, 5] = r5; aux[i, e, 5] = muladd(b, r5, aux[i, e, 5])
            r6 = muladd(a, reg[i, e, 6], dt * p6); reg[i, e, 6] = r6; aux[i, e, 6] = muladd(b, r6, aux[i, e, 6])
        end
    end
    return nothing
end

@kernel unsafe_indices = true function dg3d_pml!(res, ops, @Const(q),
                                                 a, a_res, b, dt, Ntot, ::Val{NP}) where {NP}
    (; aux, r, elements, σ) = ops
    reg = r
    idx = @index(Global, Linear)
    @inbounds if idx ≤ Ntot
        e = (idx - 1) ÷ NP + 1
        i = idx - (e - 1) * NP
        k = Int(elements[e])
        σx, σy, σz = σ[i, e, 1], σ[i, e, 2], σ[i, e, 3]
        a1, a2, a3, a4, a5, a6 = aux[i, e, 1], aux[i, e, 2], aux[i, e, 3], aux[i, e, 4], aux[i, e, 5], aux[i, e, 6]
        d1, p1 = uniaxial_pml_component(σy, σz, σx, q[i, 1, k], a1)
        d2, p2 = uniaxial_pml_component(σz, σx, σy, q[i, 2, k], a2)
        d3, p3 = uniaxial_pml_component(σx, σy, σz, q[i, 3, k], a3)
        d4, p4 = uniaxial_pml_component(σy, σz, σx, q[i, 4, k], a4)
        d5, p5 = uniaxial_pml_component(σz, σx, σy, q[i, 5, k], a5)
        d6, p6 = uniaxial_pml_component(σx, σy, σz, q[i, 6, k], a6)
        z = zero(a)
        if a_res == z
            res[i, 1, k] = dt * d1; res[i, 2, k] = dt * d2; res[i, 3, k] = dt * d3
            res[i, 4, k] = dt * d4; res[i, 5, k] = dt * d5; res[i, 6, k] = dt * d6
        else
            res[i, 1, k] = muladd(a_res, res[i, 1, k], dt * d1)
            res[i, 2, k] = muladd(a_res, res[i, 2, k], dt * d2)
            res[i, 3, k] = muladd(a_res, res[i, 3, k], dt * d3)
            res[i, 4, k] = muladd(a_res, res[i, 4, k], dt * d4)
            res[i, 5, k] = muladd(a_res, res[i, 5, k], dt * d5)
            res[i, 6, k] = muladd(a_res, res[i, 6, k], dt * d6)
        end
        r1 = a == z ? dt * p1 : muladd(a, reg[i, e, 1], dt * p1); reg[i, e, 1] = r1; aux[i, e, 1] = muladd(b, r1, a1)
        r2 = a == z ? dt * p2 : muladd(a, reg[i, e, 2], dt * p2); reg[i, e, 2] = r2; aux[i, e, 2] = muladd(b, r2, a2)
        r3 = a == z ? dt * p3 : muladd(a, reg[i, e, 3], dt * p3); reg[i, e, 3] = r3; aux[i, e, 3] = muladd(b, r3, a3)
        r4 = a == z ? dt * p4 : muladd(a, reg[i, e, 4], dt * p4); reg[i, e, 4] = r4; aux[i, e, 4] = muladd(b, r4, a4)
        r5 = a == z ? dt * p5 : muladd(a, reg[i, e, 5], dt * p5); reg[i, e, 5] = r5; aux[i, e, 5] = muladd(b, r5, a5)
        r6 = a == z ? dt * p6 : muladd(a, reg[i, e, 6], dt * p6); reg[i, e, 6] = r6; aux[i, e, 6] = muladd(b, r6, a6)
    end
end

function apply_term!(s::CPMLDG3DState{NodeKernels}, ws, ::RKStage, info)
    isempty(s.elements) && return nothing
    isnothing(s.shift) || return apply_cfs!(s, ws, info)
    T = eltype(ws.q)
    a = T(info.a)
    a_res = s.starts_stage[] ? a : one(T)
    Ntot = size(ws.q, 1) * length(s.elements)
    GC.@preserve s ws begin
        s.update!(ws.res, s.dev_ops.data, ws.q, a, a_res, T(info.b), T(info.dt), Ntot, s.vnp;
                  ndrange = 256 * cld(Ntot, 256))
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# With ADER_LTS (dgtd/element_series.jl).

struct PMLMemory{D,I,V,A}
    dimension::Val{D}
    slot::I
    σ::V
    aux::A
end
Adapt.@adapt_structure PMLMemory

series_memory(s::CPMLDGState) = isnothing(s.shift) ? PMLMemory(Val(2), s.slot, s.σ, s.aux) : shifted_memory(s, Val(2), s.shift)
series_memory(s::CPMLDG3DState) = isnothing(s.shift) ? PMLMemory(Val(3), s.slot, s.σ, s.aux) : shifted_memory(s, Val(3), s.shift)

@inline memory_slot(v::PMLMemory, k) = Int(@inbounds v.slot[k])
@inline nvariables(::PMLMemory{2}) = Val(3)
@inline nvariables(::PMLMemory{3}) = Val(6)
@inline node_constants(v::PMLMemory{2}, i, d) = @inbounds (v.σ[i, 1, d], v.σ[i, 2, d])
@inline node_constants(v::PMLMemory{3}, i, d) = @inbounds (v.σ[i, d, 1], v.σ[i, d, 2], v.σ[i, d, 3])
@inline node_memory(v::PMLMemory{2}, i, d) = @inbounds (v.aux[i, 1, d], v.aux[i, 2, d], v.aux[i, 3, d])
@inline node_memory(v::PMLMemory{3}, i, d) = ntuple(j -> @inbounds(v.aux[i, d, j]), Val(6))
@inline function save_memory!(v::PMLMemory{2}, i, d, m)
    ntuple(j -> (@inbounds v.aux[i, j, d] = m[j]; nothing), Val(3))
    return nothing
end
@inline function save_memory!(v::PMLMemory{3}, i, d, m)
    ntuple(j -> (@inbounds v.aux[i, d, j] = m[j]; nothing), Val(6))
    return nothing
end

@inline function node_rates(::PMLMemory{2}, (σx, σy), (Ex, Ey, Hz), (Px, Py, Qz))
    ∂Ex, ∂Ey, ∂Hz, ∂Px, ∂Py, ∂Qz = pml_rates(σx, σy, Ex, Ey, Hz, Px, Py, Qz)
    return (∂Ex, ∂Ey, ∂Hz), (∂Px, ∂Py, ∂Qz)
end
@inline function node_rates(::PMLMemory{3}, σ, u, m)
    rates = ntuple(Val(6)) do c
        a = mod1(c, 3)
        @inbounds uniaxial_pml_component(σ[mod1(a + 1, 3)], σ[mod1(a + 2, 3)], σ[a], u[c], m[c])
    end
    return ntuple(c -> @inbounds(rates[c][1]), Val(6)), ntuple(c -> @inbounds(rates[c][2]), Val(6))
end
