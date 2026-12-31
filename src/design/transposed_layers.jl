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
struct TransposedLayerState{L,M,I,A,U,S,O,K}
    layout::L
    memory::M
    elements::I
    elements_host::Vector{Int32}
    kind::I              # of the mass matrix: 1 for straight elements, which have the same up to a factor that drops out, or that of a curved element
    mass::A              # nodes × nodes × kinds
    inverse::A
    register::U          # of the Runge–Kutta steps: nodes × memories × elements
    sizes::S             # (Val(n), Val(components), Val(batch))
    dev_ops::O           # KernelOps: pre-adapted device views for fused GPU kernel
    kernel!::K
end

"The state of a term as the second run on a mesh needs it: a layer transposed, any other state as it is."
transposed_state(state, m, T, backend) = state

function transposed_state(s::SheetFilmState, m::AbstractDGMesh, T, backend)
    s.film.layer === nothing && return s
    mass = to_device(backend, T.(m.film.ref.mass))
    inverse = to_device(backend, T.(inv(m.film.ref.mass)))
    film = merge(s.film, (; layer = TransposedFilmLayer(s.film.layer, mass, inverse)))
    dev_film = KernelOps(s.layout isa NodeKernels ? device_view(backend, film) : nothing)
    return SheetFilmState(s.layout, s.mesh, s.fields, film, s.gyration, s.sources, s.sizes,
                          s.dev_fields, dev_film, s.slopes!, s.stage!, s.update!, s.fused)
end

function transposed_state(s::Union{CPMLDGState,CPMLDG3DState,SphericalPMLDGState}, m::AbstractDGMesh, T, backend)
    elements, memory, kind, matrices = Int32.(Array(s.elements)), series_memory(s), Int32[], [m.ref.mass]
    for k in elements
        m.curved_id[k] == 0 || push!(matrices, mass_matrix(m, k))
        push!(kind, m.curved_id[k] == 0 ? 1 : length(matrices))
    end
    n, components, device = nnodes(m), ncomponents(m), A -> to_device(backend, T.(A))
    layout = dg_layout(backend)
    el_dev = to_device(backend, elements)
    kind_dev = to_device(backend, kind)
    mass_dev = device(stack(matrices))
    inv_dev = device(stack(inv, matrices))
    reg_dev = device_zeros(backend, T, n, value_of(nvariables(memory)), length(elements))
    batch = max(1, min(8, 256 ÷ n))
    if layout isa ElementKernels
        dev_ops = KernelOps(nothing)
        kernel! = transposed_layer_element!(backend)
    else
        dev_ops = KernelOps(device_view(backend, (; register = reg_dev, memory, elements = el_dev,
                                                  kind = kind_dev, mass = mass_dev, inverse = inv_dev)))
        kernel! = transposed_layer_block!(backend, n * batch)
    end
    return TransposedLayerState(layout, memory, el_dev, elements, kind_dev, mass_dev, inv_dev,
                                reg_dev, (Val(n), Val(components), Val(batch)), dev_ops, kernel!)
end
value_of(::Val{N}) where {N} = N

dg_active_elements(s::TransposedLayerState, K::Int) = s.elements_host

@kernel function transposed_layer_element!(res, @Const(q), register, memory, @Const(elements), @Const(kind),
                                           @Const(mass), @Const(inverse), a, b, dt, ::Val{NP}, ::Val{NC}) where {NP,NC}
    d = @index(Global)
    @inbounds begin
        T = eltype(res)
        k, kd = Int(elements[d]), Int(kind[d])
        variables = nvariables(memory)
        rates_buf = WorkMatrix{NP,NC,T}(undef)
        for i in 1:NP
            u_i = ntuple(Val(NC)) do c
                total = zero(T)
                for j in 1:NP
                    total = muladd(mass[i, j, kd], q[j, c, k], total)
                end
                total
            end
            p = node_memory(memory, i, d)
            rates, ∂p = node_rates(memory, node_constants(memory, i, d), u_i, p)
            r = ntuple(j -> (iszero(a) ? dt * ∂p[j] : muladd(a, register[i, j, d], dt * ∂p[j])), variables)
            ntuple(j -> (register[i, j, d] = r[j]; nothing), variables)
            save_memory!(memory, i, d, p .+ b .* r)
            for c in 1:NC
                rates_buf[i, c] = T(rates[c])
            end
        end
        for c in 1:NC, i in 1:NP
            total = zero(T)
            for j in 1:NP
                total = muladd(inverse[i, j, kd], rates_buf[j, c], total)
            end
            res[i, c, k] = muladd(dt, total, res[i, c, k])
        end
    end
end

@kernel unsafe_indices = true function transposed_layer_block!(res, @Const(q), ops, a, b, dt, n_el,
                                                               ::Val{NP}, ::Val{NC}, ::Val{NB}) where {NP,NC,NB}
    (; register, memory, elements, kind, mass, inverse) = ops
    T = eltype(res)
    sh = @localmem T (NP, NC, NB)
    lid = @index(Local, Linear)
    gid = @index(Group, Linear)
    e = (lid - 1) ÷ NP + 1
    i = lid - (e - 1) * NP
    d = (gid - 1) * NB + e
    valid = d ≤ n_el
    k = valid ? Int(@inbounds elements[d]) : 1
    kd = valid ? Int(@inbounds kind[d]) : 1
    if valid
        @inbounds for c in 1:NC
            sh[i, c, e] = q[i, c, k]
        end
    end
    @synchronize()
    rates = ntuple(_ -> zero(T), Val(NC))
    if valid
        @inbounds begin
            u_i = ntuple(Val(NC)) do c
                total = zero(T)
                for j in 1:NP
                    total = muladd(mass[i, j, kd], sh[j, c, e], total)
                end
                total
            end
            p = node_memory(memory, i, d)
            variables = nvariables(memory)
            rates_raw, ∂p = node_rates(memory, node_constants(memory, i, d), u_i, p)
            rates = ntuple(c -> T(rates_raw[c]), Val(NC))
            r = ntuple(j -> (iszero(a) ? dt * ∂p[j] : muladd(a, register[i, j, d], dt * ∂p[j])), variables)
            ntuple(j -> (register[i, j, d] = r[j]; nothing), variables)
            save_memory!(memory, i, d, p .+ b .* r)
        end
    end
    @synchronize()
    if valid
        @inbounds for c in 1:NC
            sh[i, c, e] = rates[c]
        end
    end
    @synchronize()
    if valid
        @inbounds for c in 1:NC
            total = zero(T)
            for j in 1:NP
                total = muladd(inverse[i, j, kd], sh[j, c, e], total)
            end
            res[i, c, k] = muladd(dt, total, res[i, c, k])
        end
    end
end

function apply_term!(s::TransposedLayerState{ElementKernels}, ws, ::RKStage, info)
    n_el = length(s.elements_host)
    n_el == 0 && return nothing
    T = eltype(ws.q)
    nodes, components, _ = s.sizes
    s.kernel!(ws.res, ws.q, s.register, s.memory, s.elements, s.kind, s.mass, s.inverse,
              T(info.a), T(info.b), T(info.dt), nodes, components; ndrange = n_el)
    return nothing
end

function apply_term!(s::TransposedLayerState{NodeKernels}, ws, ::RKStage, info)
    n_el = length(s.elements_host)
    n_el == 0 && return nothing
    T = eltype(ws.q)
    nodes, components, batch = s.sizes
    np, nb = value_of(nodes), value_of(batch)
    GC.@preserve s ws begin
        s.kernel!(ws.res, ws.q, s.dev_ops.data, T(info.a), T(info.b), T(info.dt), n_el,
                  nodes, components, batch; ndrange = cld(n_el, nb) * (np * nb))
    end
    return nothing
end
