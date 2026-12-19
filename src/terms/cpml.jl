@doc raw"""
    CPML(; thickness, axes = (), reflection = 1e-8, order = 3, kappa_max = 1.0, alpha_max = 0.0)

Convolutional perfectly matched layers (the CFS-PML of Roden and Gedney, 2000) of the
given `thickness` (m) at both ends of each axis in `axes` (`:x`, `:y`, `:z`; by default
every axis that is not periodic). Inside a layer the derivative along its axis a is
stretched,

```math
∂_a \;\to\; \frac{1}{κ}\, ∂_a + ψ, \qquad ψ \leftarrow b\, ψ + a\, ∂_a ,
```

with ``b = e^{-(σ/κ + α) Δt}`` and ``a = σ (b - 1) / (σκ + κ^2 α)``. At the depth ρ into a
layer (0 at its inner face, 1 at the wall), ``σ = σ_\max ρ^m``, ``κ = 1 + (κ_\max - 1) ρ^m``
and ``α = α_\max (1 - ρ)``, where m = `order` and ``σ_\max = -(m + 1) \ln R / 2d`` in
internal units, for the theoretical normal-incidence reflection R = `reflection` of a
layer of thickness d. `alpha_max` is in rad/s. The layers end on perfect conductors.

The stretching is a change of the curl: the curl kernels of [`LinearMaxwell`](@ref) apply it
in the same sweep, so it works inside any medium, dispersive ones included. One CPML per axis.
"""
struct CPML <: AbstractTerm
    thickness::Float64
    axes::Vector{Int}
    reflection::Float64
    order::Float64
    kappa_max::Float64
    alpha_max::Float64
end

function CPML(; thickness, axes = (), reflection = 1e-8, order = 3, kappa_max = 1.0, alpha_max = 0.0)
    d = to_si(thickness, Length())
    d > 0 || throw(ArgumentError("a CPML needs a positive thickness"))
    0 < reflection < 1 || throw(ArgumentError("the CPML reflection must lie between 0 and 1"))
    kappa_max ≥ 1 || throw(ArgumentError("kappa_max must be at least 1"))
    return CPML(d, sort!(unique!([axis_index(a) for a in axes])), Float64(reflection), Float64(order),
                Float64(kappa_max), to_si(alpha_max, Rate()))
end

# The stretching is applied inside the curl kernels of LinearMaxwell, in both half steps.
acts_on(::CPML) = ()

"The axes a CPML covers on a grid: its own list, or every bounded axis of the scene."
covered_axes(p::CPML, grid::YeeGrid{N}) where {N} =
    isempty(p.axes) ? [a for a in 1:N if !grid.axes[a].periodic] : p.axes

"Whether the coordinate x (m) along axis a lies inside a CPML layer of the model."
function inside_cpml(model, grid, a, x)
    L = model.scene.size[a]
    for t in all_terms(model)
        t isa CPML && a in covered_axes(t, grid) && (x < t.thickness || x > L - t.thickness) && return true
    end
    return false
end

function validate_term(p::CPML, model, grid::YeeGrid{N}) where {N}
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
    cpml_profile(p, x, L, dt, units) -> (b, a, κ⁻¹) or nothing

The coefficients at the internal coordinate x on an axis of internal length L, or
`nothing` outside the layers.
"""
function cpml_profile(p::CPML, x, L, dt, units)
    d = internal(units, p.thickness, Length())
    ρ = x < d ? (d - x) / d : x > L - d ? (x - (L - d)) / d : 0.0
    ρ > 0 || return nothing
    m = p.order
    σ = -(m + 1) * log(p.reflection) / (2d) * ρ^m
    κ = 1 + (p.kappa_max - 1) * ρ^m
    α = internal(units, p.alpha_max, Rate()) * (1 - ρ)
    b = exp(-(σ / κ + α) * dt)
    a = σ * (b - 1) / (σ * κ + κ^2 * α)
    return b, a, 1 / κ
end

# H sites sit at half nodes along an axis and stretch the derivatives of E there; E sites
# sit at nodes and stretch the derivatives of H. The walls (nodes 1 and n + 1) never move.
layer_slices(p::CPML, ax::YeeAxis, ::Val{:H}, dt, units) =
    [i for i in 1:ncells(ax) if cpml_profile(p, half_node(ax, i), ax.nodes[end], dt, units) !== nothing]
layer_slices(p::CPML, ax::YeeAxis, ::Val{:E}, dt, units) =
    [j for j in 2:ncells(ax) if cpml_profile(p, ax.nodes[j], ax.nodes[end], dt, units) !== nothing]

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
    function stretching(a, kind, position)
        ax = grid.axes[a]
        k = findfirst(p -> a in covered_axes(p, grid), cpmls)
        slices = k === nothing ? Int[] : layer_slices(cpmls[k], ax, kind, dt, u)
        slot = zeros(Int32, nsites(ax))
        coeff = zeros(Float64, 3, length(slices))
        for (w, i) in enumerate(slices)
            slot[i] = w
            coeff[:, w] .= cpml_profile(cpmls[k], position(ax, i), ax.nodes[end], dt, u)
        end
        layout = ntuple(b -> b == a ? length(slices) : sizes[b], 3)
        return (slot = to_device(backend, slot), coeff = to_device(backend, T.(coeff)),
                ψ = device_zeros(backend, T, layout..., 2))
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
    layers = [(axis = a, h_index = layer_slices(p, grid.axes[a], Val(:H), grid.dt, ctx.units),
               e_index = layer_slices(p, grid.axes[a], Val(:E), grid.dt, ctx.units)) for a in covered_axes(p, grid)]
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
    ranges = String["$(AXIS_NAMES[a]) from $(format_length(grid.axes[a].nodes_si[f])) to $(format_length(grid.axes[a].nodes_si[l]))"
              for (a, f, l) in free_nodes(s)]
    return string("; keep the box within ", join(ranges, ", "))
end
