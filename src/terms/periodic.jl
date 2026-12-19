"""
    Periodic(axes...)

Periodic boundaries along the given axes, for example `Periodic(:x, :y)`: the scene
repeats along them, and fields leaving one end enter at the other. Shapes that cross an
end also appear at the other one. Axes not listed end on perfect conductors unless a
[`CPML`](@ref) or another boundary covers them.
"""
struct Periodic <: AbstractTerm
    axes::Vector{Int}
end
Periodic(axes::Symbol...) = Periodic(sort!(unique!([axis_index(a) for a in axes])))

acts_on(::Periodic) = ()

function validate_term(p::Periodic, model, grid::YeeGrid{N}) where {N}
    all(≤(N), p.axes) || throw(ArgumentError("Periodic along an axis that a $(N)D scene does not have"))
    return nothing
end

struct PeriodicState end
instantiate_term(::Periodic, grid, ctx) = PeriodicState()

# The wrap-around is in the curl kernels; this term changes no field itself.
changes_inside(::PeriodicState, box) = false

"Which axes of an N-dimensional model are periodic."
function periodic_axes(model::MaxwellModel, ::Val{N}) where {N}
    marked = falses(N)
    for t in all_terms(model)
        t isa Periodic || continue
        for a in t.axes
            a ≤ N && (marked[a] = true)
        end
    end
    return ntuple(a -> marked[a], N)
end
