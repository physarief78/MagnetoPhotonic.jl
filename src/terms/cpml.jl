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

The stretching is a change of the curl, so it works inside any medium, dispersive ones
included: the layer's terms run before the poles in each half step.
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

acts_on(::CPML) = (HStep(), EStep())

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
    end
    return nothing
end

# One covered axis: the sites inside its two layers, their coefficients and the memory ψ.
# H sites sit at half nodes along the axis, E sites at nodes; each kind stretches the
# derivatives of the two field components across the axis.
struct CPMLAxis{I,A,P}
    axis::Int
    h_index::I        # half-node index along the axis of each layer slice of H
    h_coeff::A        # (b, a, κ⁻¹ − 1, Δt/Δ) of each slice, 4 × slices
    ψH::P             # slices × the two other axes × 2
    e_index::I        # node index of each layer slice of E
    e_coeff::A        # (b, a, κ⁻¹ − 1, Δt/Δ*) of each slice
    ψE::P
end

struct CPMLState{X<:Tuple,KH,KE}
    layers::X
    ncells::NTuple{3,Int}
    periodic::NTuple{3,Bool}
    update_H!::KH
    update_E!::KE
end

"""
    cpml_profile(p, x, L, dt, units) -> (b, a, κ⁻¹ − 1) or nothing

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
    return b, a, 1 / κ - 1
end

function instantiate_term(p::CPML, grid::YeeGrid, ctx)
    T, backend, dt = field_type(ctx.precision), ctx.backend, grid.dt
    sizes = map(nsites, grid.axes)
    layers = map(Tuple(covered_axes(p, grid))) do a
        ax = grid.axes[a]
        L, n = ax.nodes[end], ncells(ax)
        across = Tuple(sizes[b] for b in 1:3 if b != a)
        slices(positions, widths) = begin
            index, coeff = Int32[], Float64[]
            for (i, x) in positions
                c = cpml_profile(p, x, L, dt, ctx.units)
                c === nothing && continue
                push!(index, i)
                append!(coeff, (c..., dt / widths(i)))
            end
            index, reshape(coeff, 4, :)
        end
        h_index, h_coeff = slices(((i, half_node(ax, i)) for i in 1:n), i -> ax.widths[i])
        e_index, e_coeff = slices(((j, ax.nodes[j]) for j in 2:n), j -> dual_width(ax, j))
        CPMLAxis(a, to_device(backend, h_index), to_device(backend, T.(h_coeff)),
                 device_zeros(backend, T, length(h_index), across..., 2),
                 to_device(backend, e_index), to_device(backend, T.(e_coeff)),
                 device_zeros(backend, T, length(e_index), across..., 2))
    end
    return CPMLState(layers, ncells(grid), periodic_axes(grid), cpml_update_H!(backend), cpml_update_E!(backend))
end

# Along the axis a, with p and q the next two axes in cyclic order, the curl holds
# ∂ₜHᵖ ∋ +∂ₐEᑫ and ∂ₜHᑫ ∋ −∂ₐEᵖ. Add the stretching: (κ⁻¹ − 1) Δt ∂ₐE + ψ.
@kernel function cpml_update_H!(H, @Const(E), ψ, @Const(index), @Const(coeff), a, n)
    w, u, v = @index(Global, NTuple)
    p, q = mod1(a + 1, 3), mod1(a + 2, 3)
    @inbounds begin
        g = Int(index[w])               # one integer type, so `place` is type-stable
        b, α, κ, c = coeff[1, w], coeff[2, w], coeff[3, w], coeff[4, w]
        I = place(a, g, u, v)
        I⁺ = place(a, g + 1, u, v)
        if is_active_H(p, I, n)
            d = c * (E[I⁺..., q] - E[I..., q])
            ψ[w, u, v, 1] = b * ψ[w, u, v, 1] + α * d
            H[I..., p] += κ * d + ψ[w, u, v, 1]
        end
        if is_active_H(q, I, n)
            d = c * (E[I⁺..., p] - E[I..., p])
            ψ[w, u, v, 2] = b * ψ[w, u, v, 2] + α * d
            H[I..., q] -= κ * d + ψ[w, u, v, 2]
        end
    end
end

# ε∞ ∂ₜEᵖ ∋ −∂ₐHᑫ and ε∞ ∂ₜEᑫ ∋ +∂ₐHᵖ, stretched the same way.
@kernel function cpml_update_E!(E, @Const(H), ψ, @Const(index), @Const(coeff), @Const(class),
                                @Const(inv_eps), a, n, periodic)
    w, u, v = @index(Global, NTuple)
    p, q = mod1(a + 1, 3), mod1(a + 2, 3)
    @inbounds begin
        g = Int(index[w])               # one integer type, so `place` is type-stable
        b, α, κ, c = coeff[1, w], coeff[2, w], coeff[3, w], coeff[4, w]
        I = place(a, g, u, v)
        I⁻ = place(a, g - 1, u, v)
        if is_active_E(p, I, n, periodic)
            d = c * (H[I..., q] - H[I⁻..., q])
            ψ[w, u, v, 1] = b * ψ[w, u, v, 1] + α * d
            E[I..., p] -= inv_eps[class[I..., p]] * (κ * d + ψ[w, u, v, 1])
        end
        if is_active_E(q, I, n, periodic)
            d = c * (H[I..., p] - H[I⁻..., p])
            ψ[w, u, v, 2] = b * ψ[w, u, v, 2] + α * d
            E[I..., q] += inv_eps[class[I..., q]] * (κ * d + ψ[w, u, v, 2])
        end
    end
end

function apply_term!(s::CPMLState, ws, ::HStep, info)
    foreach(s.layers) do l
        isempty(l.h_index) || s.update_H!(ws.H, ws.E, l.ψH, l.h_index, l.h_coeff, l.axis, s.ncells;
                                          ndrange = size(l.ψH)[1:3])
    end
    return nothing
end

function apply_term!(s::CPMLState, ws, ::EStep, info)
    m = ws.material
    foreach(s.layers) do l
        isempty(l.e_index) || s.update_E!(ws.E, ws.H, l.ψE, l.e_index, l.e_coeff, m.class, m.inv_eps,
                                          l.axis, s.ncells, s.periodic; ndrange = size(l.ψE)[1:3])
    end
    return nothing
end

# The layers change H on their half-node slices and E on their node slices, so a balance
# box must keep clear of both.
function changes_inside(s::CPMLState, box)
    for l in s.layers
        a = l.axis
        box.spans[a] && return true
        lo, hi = box.lo[a], box.hi[a]
        any(i -> lo ≤ i < hi, Array(l.h_index)) && return true
        any(j -> lo ≤ j ≤ hi, Array(l.e_index)) && return true
    end
    return false
end

"Along each axis of the layers, the first and last node that a balance box may use."
function free_nodes(s::CPMLState)
    return map(s.layers) do l
        h, e, n = Array(l.h_index), Array(l.e_index), s.ncells[l.axis]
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
