# The absorbing layers of the second run of `design_gradient` on a mesh.
#
# A layer acts node by node. At one frequency its part of the rates of an element is D q with a diagonal matrix D, which does not commute with the mass matrix
# Mₖ where the absorption changes along the element. So the weights W of the second run (design/mesh_slopes.jl) do not make it symmetric. Its transpose in
# these weights is
#
#     Mₖ⁻¹ D Mₖ ,
#
# the same layer for the products u = Mₖ q: the rates and the memories follow from u at each node, and Mₖ⁻¹ turns the rates of u into those of q. With the
# layer itself in its place, two elements thick, gradients were off by up to 10⁻³.

"A layer transposed for the second run. The equations at a node and the memories are those of the layer ([`series_memory`](@ref))."
struct TransposedLayerState{M,I,A,U,S,K}
    memory::M
    elements::I
    elements_host::Vector{Int32}
    kind::I              # of the mass matrix: 1 for straight elements, which have the same up to a factor that drops out, or that of a curved element
    mass::A              # nodes × nodes × kinds
    inverse::A
    u::U                 # the products, and then their rates: nodes × components × elements
    register::U          # of the Runge–Kutta steps: nodes × memories × elements
    sizes::S             # the nodes and the components of an element, as values
    kernels::K
end

"The state of a term as the second run on a mesh needs it: a layer transposed, any other state as it is."
transposed_state(state, m, T, backend) = state

function transposed_state(s::SheetFilmState, m::AbstractDGMesh, T, backend)
    s.film.layer === nothing && return s
    mass = to_device(backend, T.(m.film.ref.mass))
    inverse = to_device(backend, T.(inv(m.film.ref.mass)))
    film = merge(s.film, (; layer = TransposedFilmLayer(s.film.layer, mass, inverse)))
    return SheetFilmState(s.mesh, s.fields, film, s.gyration, s.sources, s.sizes, s.slopes!, s.stage!, s.update!, s.fused)
end

function transposed_state(s::Union{CPMLDGState,CPMLDG3DState,SphericalPMLDGState}, m::AbstractDGMesh, T, backend)
    elements, memory, kind, matrices = Int32.(Array(s.elements)), series_memory(s), Int32[], [m.ref.mass]
    for k in elements
        m.curved_id[k] == 0 || push!(matrices, mass_matrix(m, k))
        push!(kind, m.curved_id[k] == 0 ? 1 : length(matrices))
    end
    n, components, device = nnodes(m), ncomponents(m), A -> to_device(backend, T.(A))
    array(variables) = device_zeros(backend, T, n, variables, length(elements))
    # A thread takes the nodes of one element at a time, a graphics card about 256 work-items.
    group(sizes...) = dg_layout(backend) isa ElementKernels ? (n,) : (sizes..., max(1, 256 ÷ prod(sizes)))
    kernels = (to_products! = layer_products!(backend, group(n, components)), rates! = layer_rates!(backend, group(n)),
               add! = add_layer_rates!(backend, group(n, components)))
    return TransposedLayerState(memory, to_device(backend, elements), elements, to_device(backend, kind), device(stack(matrices)), device(stack(inv, matrices)),
                                array(components), array(value_of(nvariables(memory))), (Val(n), Val(components)), kernels)
end
value_of(::Val{N}) where {N} = N

dg_active_elements(s::TransposedLayerState, K::Int) = s.elements_host

@kernel function layer_products!(u, @Const(q), @Const(elements), @Const(kind), @Const(mass), ::Val{NP}) where {NP}
    i, c, d = @index(Global, NTuple)
    @inbounds begin
        total = zero(eltype(u))
        for j in 1:NP
            total = muladd(mass[i, j, kind[d]], q[j, c, elements[d]], total)
        end
        u[i, c, d] = total
    end
end

@kernel function layer_rates!(u, register, memory, a, b, dt, ::Val{NC}) where {NC}
    i, d = @index(Global, NTuple)
    p, variables = node_memory(memory, i, d), nvariables(memory)
    rates, ∂p = node_rates(memory, node_constants(memory, i, d), ntuple(c -> @inbounds(u[i, c, d]), Val(NC)), p)
    r = ntuple(j -> @inbounds(muladd(a, register[i, j, d], dt * ∂p[j])), variables)
    ntuple(j -> (@inbounds register[i, j, d] = r[j]; nothing), variables)
    save_memory!(memory, i, d, p .+ b .* r)
    ntuple(c -> (@inbounds u[i, c, d] = rates[c]; nothing), Val(NC))
end

@kernel function add_layer_rates!(res, @Const(u), @Const(elements), @Const(kind), @Const(inverse), dt, ::Val{NP}) where {NP}
    i, c, d = @index(Global, NTuple)
    @inbounds begin
        total = zero(eltype(u))
        for j in 1:NP
            total = muladd(inverse[i, j, kind[d]], u[j, c, d], total)
        end
        res[i, c, elements[d]] += dt * total
    end
end

function apply_term!(s::TransposedLayerState, ws, ::RKStage, info)
    isempty(s.elements_host) && return nothing
    T, (; kernels, u), (nodes, components) = eltype(ws.q), s, s.sizes
    kernels.to_products!(u, ws.q, s.elements, s.kind, s.mass, nodes; ndrange = size(u))
    kernels.rates!(u, s.register, s.memory, T(info.a), T(info.b), T(info.dt), components; ndrange = (size(u, 1), size(u, 3)))
    kernels.add!(ws.res, u, s.elements, s.kind, s.inverse, T(info.dt), nodes; ndrange = size(u))
    return nothing
end
