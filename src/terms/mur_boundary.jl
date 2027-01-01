@doc raw"""
    MurBoundary()

First-order absorbing boundary of Mur at both ends of a 1D grid. For each transverse
component of E, the condition at the left end is

```math
E_1^{n+1} = E_2^{n} + \frac{S - 1}{S + 1}\left(E_2^{n+1} - E_1^{n}\right),
\qquad S = c_0 Δt / Δx ,
```

and correspondingly at the right end. Outgoing waves in vacuum are absorbed exactly if S =
1. The two end cells have to be vacuum. In 2D and 3D, [`CPML`](@ref) is required instead.
"""
struct MurBoundary <: AbstractTerm end

acts_on(::MurBoundary) = (HStep(), EStep())

function validate_term(::MurBoundary, model, grid::YeeGrid{N}) where {N}
    N == 1 || throw(ArgumentError("MurBoundary works in 1D only; use CPML"))
    ax = grid.axes[1]
    ax.periodic && throw(ArgumentError("MurBoundary needs a bounded axis, not a periodic one"))
    x, L = ax.nodes_si, model.scene.size[1]
    for m in (media_in(model.scene, (0.0,), (1.5 * x[2],))..., media_in(model.scene, (L - 1.5 * (L - x[end-1]),), (L,))...)
        is_vacuum(m) || throw(ArgumentError("MurBoundary needs vacuum in the two end cells; found the $m"))
    end
    return nothing
end

struct MurBoundaryState{T,A,KS,KA}
    k::T             # (S − 1)/(S + 1) at the left and right end
    k_end::T
    saved::A         # E₁, E₂, E_end, E_end−1 of Eʸ and Eᶻ at the start of the step
    ends::NTuple{2,Bool}      # whether this rank has the left and the right end
    save!::KS
    absorb!::KA
end

function instantiate_term(::MurBoundary, grid::YeeGrid, ctx)
    T = field_type(ctx.precision)
    w, p = whole(grid).axes[1].widths, grid.part
    ends = p === nothing ? (true, true) : (p.place[1] == 1, p.place[1] == p.dims[1])
    S₁, S₂ = grid.dt / w[1], grid.dt / w[end]
    return MurBoundaryState(T((S₁ - 1) / (S₁ + 1)), T((S₂ - 1) / (S₂ + 1)), device_zeros(ctx.backend, T, 4, 3), ends,
                            mur_save!(ctx.backend), mur_absorb!(ctx.backend))
end

@kernel function mur_save!(saved, @Const(E))
    c = @index(Global) + 1                        # Eʸ and Eᶻ
    n = size(E, 1)
    @inbounds begin
        saved[1, c], saved[2, c] = E[1, 1, 1, c], E[2, 1, 1, c]
        saved[3, c], saved[4, c] = E[n, 1, 1, c], E[n - 1, 1, 1, c]
    end
end

@kernel function mur_absorb!(E, @Const(saved), k, k_end, ends)
    c = @index(Global) + 1
    n = size(E, 1)
    @inbounds begin
        ends[1] && (E[1, 1, 1, c] = saved[2, c] + k * (E[2, 1, 1, c] - saved[1, c]))
        ends[2] && (E[n, 1, 1, c] = saved[4, c] + k_end * (E[n - 1, 1, 1, c] - saved[3, c]))
    end
end

# E is unchanged during the H half step, so this saves the values at time t.
function apply_term!(s::MurBoundaryState, ws, ::HStep, info)
    s.save!(s.saved, ws.E; ndrange = 2)
    return nothing
end

function apply_term!(s::MurBoundaryState, ws, ::EStep, info)
    s.absorb!(ws.E, s.saved, s.k, s.k_end, s.ends; ndrange = 2)
    return nothing
end

# Mur writes E at the two end nodes, so a balance box must leave them out.
changes_inside(::MurBoundaryState, box) = box.walls[1][1] || box.walls[1][2]
box_hint(::MurBoundaryState, grid, units) = "; keep the box at least one cell away from both ends"
