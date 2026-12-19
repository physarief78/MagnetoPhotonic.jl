@doc raw"""
    MurBoundary()

First-order absorbing boundary of Mur at both ends of a 1D grid. At the left end

```math
E_1^{n+1} = E_2^{n} + \frac{S - 1}{S + 1}\left(E_2^{n+1} - E_1^{n}\right),
\qquad S = c_0 Δt / Δx ,
```

and the same at the right end. It absorbs outgoing waves in vacuum exactly when S = 1.
The two end cells must be vacuum.
"""
struct MurBoundary <: AbstractTerm end

acts_on(::MurBoundary) = (HStep(), EStep())

function validate_term(::MurBoundary, model, settings::YeeFDTD)
    scene, dx = model.scene, settings.dx
    for m in (media_between(scene, 0.0, 1.5dx)..., media_between(scene, scene.length - 1.5dx, scene.length)...)
        is_vacuum(m) || throw(ArgumentError("MurBoundary needs vacuum in the two end cells; found the $m"))
    end
    return nothing
end

struct MurBoundaryState{T,A,KS,KA}
    k::T             # (S − 1)/(S + 1)
    saved::A         # E₁, E₂, E_end, E_end−1 at the start of the step
    save!::KS
    absorb!::KA
end

function instantiate_term(::MurBoundary, grid::YeeGrid1D, ctx)
    T = field_type(ctx.precision)
    S = grid.dt / grid.dx
    return MurBoundaryState(T((S - 1) / (S + 1)), device_zeros(ctx.backend, T, 4),
                            mur_save!(ctx.backend), mur_absorb!(ctx.backend))
end

@kernel function mur_save!(saved, @Const(E))
    n = length(E)
    @inbounds begin
        saved[1], saved[2] = E[1], E[2]
        saved[3], saved[4] = E[n], E[n - 1]
    end
end

@kernel function mur_absorb!(E, @Const(saved), k)
    n = length(E)
    @inbounds begin
        E[1] = saved[2] + k * (E[2] - saved[1])
        E[n] = saved[4] + k * (E[n - 1] - saved[3])
    end
end

# E is unchanged during the H half step, so this saves the values at time t.
function apply_term!(s::MurBoundaryState, ws, ::HStep, info)
    s.save!(s.saved, ws.E; ndrange = 1)
    return nothing
end

function apply_term!(s::MurBoundaryState, ws, ::EStep, info)
    s.absorb!(ws.E, s.saved, s.k; ndrange = 1)
    return nothing
end
