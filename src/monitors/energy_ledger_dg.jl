# The EnergyLedger on a DG mesh.
#
# The energy of element k, W = ½ (ε∞ EᵀM E + HᵀM H) with its mass matrix M, changes only
# through its faces and through the work of the field on currents:
#
#     dW/dt = −∮ (S* + D) dA − ∫ E · J dV,    S* = n · (E* × H*),    D = Z⁻ |f_E|² ≥ 0.
#
# E* and H* are the fields of the upwind flux along the face. Both sides of a face share
# them, so S* carries energy from one element to the next without loss. D is what the upwind
# flux removes, with f_E the correction it applies to the element (see `upwind_3d`); it
# vanishes with the jumps between elements. On the boundary of the total field of a pulse, E*
# and H* differ between the two sides by the incident field, and the difference in S* is the
# work of the pulse.
#
# The identity holds to rounding errors, on curved elements with the face rule of the element.
# The ledger evaluates the powers after every step and integrates them over time to fourth
# order, the order of the Runge–Kutta methods.

"The elements whose energy an [`EnergyLedger`](@ref) balances on a DG mesh: which of all held here are `inside`, and a list of those that this rank owns."
struct ElementRegion
    inside::Vector{Bool}
    elements::Vector{Int}
end

function ElementRegion(m::EnergyLedger, mesh::AbstractDGMesh, units)
    (; box, sphere) = m
    inside = box !== nothing ? inside_box(mesh, units, box) :
             sphere !== nothing ? inside_sphere(mesh, units, sphere) : fill(true, held_elements(mesh))
    return ElementRegion(inside, findall(view(inside, 1:nelements(mesh))))
end

"How to integrate a power over one step from its last four samples, newest first: their weights and places in a ring."
struct PowerRule
    weight::NTuple{4,Float64}
    place::NTuple{4,Int}
end

"""
    power_rule(n, dt) -> PowerRule

The fourth-order Adams–Moulton formula for step n of length dt, of lower order in the first
two steps. For n = 0, before the first step, the weights are zero.
"""
function power_rule(n, dt)
    w = n == 0 ? (0.0, 0.0, 0.0, 0.0) : n == 1 ? (1 / 2, 1 / 2, 0.0, 0.0) : n == 2 ? (5 / 12, 8 / 12, -1 / 12, 0.0) :
        (9 / 24, 19 / 24, -5 / 24, 1 / 24)
    return PowerRule(w .* dt, ntuple(j -> mod(n + 1 - j, 4) + 1, 4))
end

"The last four samples of the power of each item (an element or a face), and its time integral so far."
struct PowerIntegral{P,W}
    samples::P                       # items × 4
    work::W
end
Adapt.@adapt_structure PowerIntegral
PowerIntegral(items::Int, Tacc, backend) = PowerIntegral(device_zeros(backend, Tacc, items, 4), device_zeros(backend, Tacc, items))

"Take the new power p of item i and add its integral over the last step."
@inline function add_power!(s::PowerIntegral, i, p, rule::PowerRule)
    @inbounds begin
        w, j = rule.weight, rule.place
        s.work[i] += w[1] * p + w[2] * s.samples[i, j[2]] + w[3] * s.samples[i, j[3]] + w[4] * s.samples[i, j[4]]
        s.samples[i, j[1]] = p
    end
    return nothing
end

device_sum(a) = sum(Float64, Array(a); init = 0.0)

total_work(s::PowerIntegral) = device_sum(s.work)

"The mass matrices of a list of elements: J of each straight one, and that of each curved one."
struct ElementMass{A,M,V,I}
    J::A
    reference::M                     # npad × npad, for the straight elements
    curved::V                        # npad × npad × curved elements
    curved_id::I                     # position of each element among the curved ones, or 0
end
Adapt.@adapt_structure ElementMass

function ElementMass(m::AbstractDGMesh, elements, T, backend)
    is_curved = m.curved_id[elements] .> 0
    curved = elements[is_curved]
    M = zeros(m.npad, m.npad, length(curved))
    Threads.@threads for c in eachindex(curved)
        M[1:nnodes(m), 1:nnodes(m), c] = mass_matrix(m, curved[c])
    end
    id = zeros(Int32, length(elements))
    id[is_curved] = eachindex(curved)
    return ElementMass(to_device(backend, T.(ifelse.(is_curved, 1.0, m.J[elements]))),
                       to_device(backend, T.(padded(m.ref.mass, m.npad, m.npad))), to_device(backend, T.(M)), to_device(backend, id))
end

"Σ x(i) M[i, j] y(j) over i, j = 1, …, N."
@inline function mass_product(x, M::AbstractMatrix, y, ::Val{N}) where {N}
    s = zero(eltype(M))
    @inbounds for j in 1:N
        c = zero(s)
        for i in 1:N
            c = muladd(M[i, j], x(i), c)
        end
        s = muladd(c, y(j), s)
    end
    return s
end

"The same with the mass matrix of element e of the list."
@inline function mass_product(x, M::ElementMass, e, y, vn::Val)
    c = @inbounds Int(M.curved_id[e])
    c == 0 && return @inbounds(M.J[e]) * mass_product(x, M.reference, y, vn)
    return mass_product(x, @inbounds(view(M.curved, :, :, c)), y, vn)
end

# A meter follows what one term does to the energy of the region: `sample_power!` after every
# step, and `energetics` when the ledger records. A term without a meter of its own reports
# through `term_energetics`.

struct TermMeter{S}
    state::S
    region::ElementRegion
end
energy_meter(state, region, mesh, ctx) = TermMeter(state, region)
sample_power!(::TermMeter, ws, rule) = nothing
energetics(m::TermMeter, ws) = term_energetics(m.state, ws, m.region)

# ---------------------------------------------------------------------------------------
# LinearMaxwell: the energy of the fields, the loss D at the faces, and the flow S* out of
# the region.

struct FieldMeter{I,B,F,O,M,V,P,S,K1,K2}
    elements::I                      # of the region
    leaves::B                        # whether energy leaves through a face, (D + 1) × elements
    geometry::F                      # normal and sJ of the faces of straight elements, 4 × (D + 1) × elements
    impedance::F                     # face_impedance, 3 × (D + 1) × elements
    faces::O                         # connectivity, face rule, curved faces and incident fields
    mass::M
    eps_inf::V
    energy::V                        # of each element, when the ledger records
    loss::P
    outflow::P
    sizes::S                         # Val(D), Val(Nfp), Val(Nfq), Val(Np)
    balance!::K1
    energy!::K2
end

"The incident fields of the sources that end the total field at faces of the mesh."
incident_views(ctx) = Tuple(incident_view(p) for p in ctx.states
                            if p isa Union{PlaneWavePulseDGState,PlaneWavePulseDG3DState,HuygensDGState,ModeSourceDGState})

function energy_meter(s::Union{LinearMaxwellDGState,LinearMaxwellDG3DState}, region, m::AbstractDGMesh{D}, ctx) where {D}
    T, Tacc, backend = field_type(ctx.precision), accum_type(ctx.precision), ctx.backend
    n = length(region.elements)
    leaves, geometry, impedance = zeros(Bool, D + 1, n), zeros(4, D + 1, n), zeros(3, D + 1, n)
    for (k, f) in surface_faces(m, region.inside)
        leaves[f, searchsortedfirst(region.elements, k)] = true
    end
    for (e, k) in enumerate(region.elements), f in 1:D+1
        impedance[:, f, e] .= face_impedance(m, k, f)
        m.curved_id[k] == 0 || continue
        normal, sJ = straight_face(m, k, f)
        geometry[:, f, e] .= (normal..., ntuple(_ -> 0.0, 3 - D)..., sJ)
    end
    incidents = incident_views(ctx)
    faces = (; s.face_nodes, s.exterior, s.curved_id, s.nq, s.sJq, s.Vf, incidents,
             weights = to_device(backend, T.(face_weights(m.ref))))
    dev(x) = to_device(backend, T.(x))
    return FieldMeter(to_device(backend, Int32.(region.elements)), to_device(backend, leaves), dev(geometry), dev(impedance),
                      faces, ElementMass(m, region.elements, T, backend), dev([m.media[m.medium[k]].eps_inf for k in region.elements]),
                      device_zeros(backend, T, n), PowerIntegral(n, Tacc, backend), PowerIntegral(n, Tacc, backend),
                      (Val(D), Val(nface_nodes(m.ref)), Val(length(face_weights(m.ref))), Val(nnodes(m))),
                      dg_balance!(backend, element_group(backend)), dg_field_energy!(backend, element_group(backend)))
end

# One element: D over all its faces and S* over those on the surface of the region, at the
# points of the face rule. The fields of a straight face are polynomials that the rule
# integrates exactly, so this equals the product with the face mass matrix in the solver.
@kernel function dg_balance!(loss, outflow, @Const(q), @Const(elements), @Const(leaves), @Const(geometry), @Const(impedance),
                             faces, t, rule, vd::Val{D}, ::Val{NF}, ::Val{NFQ}) where {D,NF,NFQ}
    e = @index(Global)
    T = eltype(q)
    @inbounds begin
        k = Int(elements[e])
        lost, left, any_leaves = zero(T), zero(T), false
        for f in 1:D+1
            α, Z⁻, Z⁺ = impedance[1, f, e], impedance[2, f, e], impedance[3, f, e]
            any_leaves |= leaves[f, e]
            Δ = WorkMatrix{NF,6,T}(undef)
            for l in 1:NF
                p = (f - 1) * NF + l
                jump = node_jumps(q, Int(faces.face_nodes[p]), k, Int(faces.exterior[p, k]), vd) .+
                       incident_jumps(faces.incidents, k, f, l, t, T)
                Base.Cartesian.@nexprs 6 a -> (Δ[l, a] = jump[a])
            end
            for i in 1:NFQ
                Base.Cartesian.@nexprs 6 a -> (Δ_a = zero(T))
                for l in 1:NF
                    v = faces.Vf[i, l]
                    Base.Cartesian.@nexprs 6 a -> (Δ_a = muladd(v, Δ[l, a], Δ_a))
                end
                n, sJ = face_geometry(geometry, faces, (f - 1) * NFQ + i, f, e, k, vd)
                c = upwind_3d(n..., α, Z⁻, Z⁺, Δ_1, Δ_2, Δ_3, Δ_4, Δ_5, Δ_6)
                w = faces.weights[i] * sJ
                lost += w * Z⁻ * (c[1]^2 + c[2]^2 + c[3]^2)
                leaves[f, e] || continue
                Base.Cartesian.@nexprs 6 a -> (u_a = zero(T))
                for l in 1:NF
                    v = faces.Vf[i, l]
                    u = node_fields(q, Int(faces.face_nodes[(f - 1) * NF + l]), k, vd)
                    Base.Cartesian.@nexprs 6 a -> (u_a = muladd(v, u[a], u_a))
                end
                E, H = flux_fields(n, (u_1, u_2, u_3, u_4, u_5, u_6), c)
                left += w * dot3(n, cross3(E, H))
            end
        end
        add_power!(loss, e, lost, rule)
        any_leaves && add_power!(outflow, e, left, rule)
    end
end

"The outward normal and sJ at point p of the face rule of element k, on its face f."
@inline function face_geometry(geometry, faces, p, f, e, k, ::Val{D}) where {D}
    @inbounds begin
        c = Int(faces.curved_id[k])
        c == 0 && return (geometry[1, f, e], geometry[2, f, e], geometry[3, f, e]), geometry[4, f, e]
        nz = D == 3 ? faces.nq[3, p, c] : zero(eltype(faces.nq))
        return (faces.nq[1, p, c], faces.nq[2, p, c], nz), faces.sJq[p, c]
    end
end

@kernel function dg_field_energy!(energy, @Const(q), @Const(elements), mass, @Const(eps_inf), ::Val{D}, vn) where {D}
    e = @index(Global)
    @inbounds energy[e] = element_energy(q, Int(elements[e]), e, mass, eps_inf[e], Val(D), vn)
end

@inline function element_energy(q, k, e, mass, ε, ::Val{D}, vn) where {D}
    W = zero(ε)
    for c in 1:(D == 2 ? 3 : 6)
        u = i -> @inbounds q[i, c, k]
        W += (c ≤ D ? ε : one(ε)) / 2 * mass_product(u, mass, e, u, vn)
    end
    return W
end

function sample_power!(m::FieldMeter, ws, rule)
    vd, vf, vq, _ = m.sizes
    m.balance!(m.loss, m.outflow, sampled_fields(ws), m.elements, m.leaves, m.geometry, m.impedance, m.faces, ws.t, rule, vd, vf, vq;
               ndrange = length(m.elements))
    return nothing
end

function energetics(m::FieldMeter, ws, fields = sampled_fields(ws))
    vd, _, _, vn = m.sizes
    m.energy!(m.energy, fields, m.elements, m.mass, m.eps_inf, vd, vn; ndrange = length(m.elements))
    return (; stored = device_sum(m.energy), dissipated = total_work(m.loss))
end

# ---------------------------------------------------------------------------------------
# DispersivePoles: the energy of the pole currents and the power they take from the field.

struct PoleMeter{S,I,M,V,P,Z,K1,K2}
    state::S
    items::I                         # position in the state of each dispersive element of the region
    mass::M
    energy::V
    loss::P
    sizes::Z                         # Val(D), Val(Np)
    power!::K1
    energy!::K2
end

function energy_meter(s::Union{DispersivePolesDGState,DispersivePolesDG3DState}, region, m::AbstractDGMesh{D}, ctx) where {D}
    T, Tacc, backend = field_type(ctx.precision), accum_type(ctx.precision), ctx.backend
    elements = Int.(Array(s.elements))
    items = [d for (d, k) in enumerate(elements) if region.inside[k]]
    return PoleMeter(s, to_device(backend, Int32.(items)), ElementMass(m, elements[items], T, backend),
                     device_zeros(backend, T, length(items)), PowerIntegral(length(items), Tacc, backend),
                     (Val(D), Val(nnodes(m))), dg_pole_power!(backend, element_group(backend)),
                     dg_pole_energy!(backend, element_group(backend)))
end

"Pole p of component c at node i of dispersive element d, in the array layouts of 2D and 3D."
@inline pole_value(A, i, d, c, p, vd::Val) = @inbounds A[pole_place(i, d, c, p, vd)...]

@inline function element_pole_power(q, J, k, d, e, mass, coeff, md, npoles, vd::Val{D}, vn) where {D}
    power = zero(eltype(q))
    for p in 1:npoles, c in 1:D
        pole = @inbounds coeff[p, md]
        j = i -> pole_value(J, i, d, c, p, vd)
        if iszero(pole.S₁)
            power += pole.γ / pole.S * mass_product(j, mass, e, j, vn)
        else                                        # a critical point: the whole work E · ∂ₜP
            E = i -> @inbounds q[i, c, k]
            power += mass_product(E, mass, e, i -> j(i) + pole.S₁ * E(i), vn)
        end
    end
    return power
end

@inline function element_pole_energy(J, P, d, e, mass, coeff, md, npoles, vd::Val{D}, vn) where {D}
    W = zero(eltype(J))
    for p in 1:npoles, c in 1:D
        pole = @inbounds coeff[p, md]
        iszero(pole.S₁) || continue
        x, y = i -> pole_value(P, i, d, c, p, vd), i -> pole_value(J, i, d, c, p, vd)
        W += (mass_product(y, mass, e, y, vn) + pole.ω₀² * mass_product(x, mass, e, x, vn)) / (2 * pole.S)
    end
    return W
end

@kernel function dg_pole_power!(loss, @Const(q), @Const(J), @Const(items), @Const(elements), @Const(medium), @Const(npoles),
                                @Const(coeff), mass, rule, vd, vn)
    e = @index(Global)
    @inbounds begin
        d = Int(items[e])
        md = Int(medium[d])
        add_power!(loss, e, element_pole_power(q, J, Int(elements[d]), d, e, mass, coeff, md, Int(npoles[md]), vd, vn), rule)
    end
end

@kernel function dg_pole_energy!(energy, @Const(J), @Const(P), @Const(items), @Const(medium), @Const(npoles), @Const(coeff),
                                 mass, vd, vn)
    e = @index(Global)
    @inbounds begin
        d = Int(items[e])
        md = Int(medium[d])
        energy[e] = element_pole_energy(J, P, d, e, mass, coeff, md, Int(npoles[md]), vd, vn)
    end
end

function sample_power!(m::PoleMeter, ws, rule)
    s = m.state
    isempty(m.items) || m.power!(m.loss, sampled_fields(ws), s.J, m.items, s.elements, s.medium, s.npoles, s.coeff, m.mass, rule, m.sizes...;
                                 ndrange = length(m.items))
    return nothing
end

function energetics(m::PoleMeter, ws)
    s = m.state
    isempty(m.items) || m.energy!(m.energy, s.J, s.P, m.items, s.medium, s.npoles, s.coeff, m.mass, m.sizes...;
                                  ndrange = length(m.items))
    return (; stored = device_sum(m.energy), dissipated = total_work(m.loss))
end

# ---------------------------------------------------------------------------------------
# SheetFilmGSTC: the energy of the film elements (terms/sheet_film.jl), what their poles and
# the upwind flux along the film take, and the flow S* along the film out of the region. What
# a film element exchanges with the elements on its two sides cancels in the balance.

struct FilmMeter{S,I,B,M,V,P,K1,K2}
    state::S
    items::I                         # the film elements of the region
    leaves::B                        # whether energy leaves through an edge, D × items
    mass::M                          # of the reference face
    edge_mass::M                     # of an edge of length 1
    area::V                          # of each film element
    edge_length::B                   # of its edges, D × items
    energy::V
    loss::P
    outflow::P
    balance!::K1
    energy!::K2
end

function energy_meter(s::SheetFilmState, region, m::AbstractDGMesh{D}, ctx) where {D}
    T, Tacc, backend, f = field_type(ctx.precision), accum_type(ctx.precision), ctx.backend, s.mesh
    dev(x) = to_device(backend, T.(x))
    inside = films_inside(m, region.inside, "the region of the EnergyLedger")
    items = findall(inside)
    n = length(items)
    leaves = zeros(D, n)
    for (e, side) in surface_edges(f, inside)
        leaves[side, searchsortedfirst(items, e)] = 1
    end
    return FilmMeter(s, to_device(backend, Int32.(items)), dev(leaves), dev(f.ref.mass), dev(f.ref.edge_mass), dev(f.area[items]),
                     dev(f.edge_scale[:, items] .* f.area[items]'), device_zeros(backend, T, n),
                     PowerIntegral(n, Tacc, backend), PowerIntegral(n, Tacc, backend),
                     film_balance!(backend, element_group(backend)), film_stored!(backend, element_group(backend)))
end

@kernel function film_balance!(loss, outflow, fields, film, sources, @Const(items), @Const(leaves), @Const(mass), @Const(edge_mass),
                               @Const(area), @Const(edge_length), t, rule, ::Val{D}, vf::Val{NF}, ::Val{NE}) where {D,NF,NE}
    j = @index(Global)
    @inbounds begin
        (; u, J) = fields
        T, F = eltype(u), size(u, 3) ÷ 2
        e = Int(items[j])
        md = Int(film.medium[e])
        lost, left, any_leaves = zero(T), zero(T), false
        for part in 0:1
            k, d = e + part * F, part == 0 ? 1 / film.slab[1, e] : film.slab[2, e]             # d or d/12
            for p in 1:Int(film.npoles[md]), c in 1:3
                pole = film.coeff[p, md]
                y = i -> @inbounds J[i, c, p, k]
                if iszero(pole.S₁)
                    lost += area[j] * d * pole.γ / pole.S * mass_product(y, mass, y, vf)
                else                                # a critical point: the whole work E · ∂ₜP
                    E = i -> @inbounds u[i, c, k]
                    lost += area[j] * d * mass_product(E, mass, i -> y(i) + pole.S₁ * E(i), vf)
                end
            end
            for s in 1:D
                n = (zero(T), film.edge[1, s, e], film.edge[2, s, e])
                α, Z⁻, Z⁺ = film.edge[4, s, e], film.edge[5, s, e], film.edge[6, s, e]
                f, E⁺, H⁺ = WorkMatrix{3,NE,T}(undef), WorkMatrix{3,NE,T}(undef), WorkMatrix{3,NE,T}(undef)
                for l in 1:NE
                    node = Int(film.edge_nodes[(s - 1) * NE + l])
                    x = part_index(Int(film.exterior[(s - 1) * NE + l, e]), part * 6NF * F)
                    Δ = face_jump_3d(u, node, k, x, NF) .+ incident_jumps(sources, k, s, l, t, T)
                    δ = upwind_3d(n..., α, Z⁻, Z⁺, Δ...)
                    Eₗ, Hₗ = flux_fields(n, node_fields(u, node, k, Val(3)), δ)
                    Base.Cartesian.@nexprs 3 a -> (f[a, l] = δ[a]; E⁺[a, l] = Eₗ[a]; H⁺[a, l] = Hₗ[a])
                end
                D⁻, S = zero(T), zero(T)
                for l in 1:NE, i in 1:NE
                    D⁻ += edge_mass[i, l] * Z⁻ * dot3(frame_vector(f, i), frame_vector(f, l))
                    S += edge_mass[i, l] * dot3(n, cross3(frame_vector(E⁺, i), frame_vector(H⁺, l)))
                end
                lost += d * edge_length[s, j] * D⁻
                leaves[s, j] == 0 && continue
                any_leaves = true
                left += d * edge_length[s, j] * S
            end
        end
        add_power!(loss, j, lost, rule)
        any_leaves && add_power!(outflow, j, left, rule)
    end
end

@kernel function film_stored!(energy, fields, film, @Const(items), @Const(mass), @Const(area), vf::Val)
    j = @index(Global)
    @inbounds begin
        (; u, P, J) = fields
        F, e = size(u, 3) ÷ 2, Int(items[j])
        ε, md, W = film.slab[3, e], Int(film.medium[e]), zero(eltype(u))
        for part in 0:1
            k, d = e + part * F, part == 0 ? 1 / film.slab[1, e] : film.slab[2, e]             # d or d/12
            for c in 1:6
                v = i -> @inbounds u[i, c, k]
                W += d * (c ≤ 3 ? ε : one(ε)) / 2 * mass_product(v, mass, v, vf)
            end
            for p in 1:Int(film.npoles[md]), c in 1:3
                pole = film.coeff[p, md]
                iszero(pole.S₁) || continue
                x, y = i -> (@inbounds P[i, c, p, k]), i -> (@inbounds J[i, c, p, k])
                W += d * (mass_product(y, mass, y, vf) + pole.ω₀² * mass_product(x, mass, x, vf)) / (2 * pole.S)
            end
        end
        energy[j] = area[j] * W
    end
end

function sample_power!(m::FilmMeter, ws, rule)
    s = m.state
    isempty(m.items) || m.balance!(m.loss, m.outflow, s.fields, s.film, s.sources, m.items, m.leaves, m.mass, m.edge_mass, m.area,
                                   m.edge_length, ws.t, rule, s.sizes[1], s.sizes[3], s.sizes[4]; ndrange = length(m.items))
    return nothing
end

function energetics(m::FilmMeter, ws)
    s = m.state
    isempty(m.items) || m.energy!(m.energy, s.fields, s.film, m.items, m.mass, m.area, s.sizes[3]; ndrange = length(m.items))
    return (; stored = device_sum(m.energy), dissipated = total_work(m.loss))
end

# ---------------------------------------------------------------------------------------
# PlaneWavePulse and ModeSource: their work on the boundary of the total field, where both
# sides lie in the region. With n out of the total field and ⟨·⟩ the mean of the two sides, the
# difference in S* is E_inc × ⟨H*⟩ + ⟨E*⟩ × H_inc, so each source has its own share if several
# meet at a face.

struct PulseMeter{Q,F,V,Vs,M,P,Z,K}
    q::Q                             # the fields of the film elements for edges of films; `nothing` for faces of elements
    faces::F                         # seen from the total-field side
    pulse::V                         # the incident field of this source
    incidents::Vs                    # of all sources
    mass::M                          # of the reference face (size 1 along the last axis) or of each face
    injected::P
    sizes::Z                         # Val(D), Val(Nfp)
    power!::K
end

function PulseMeter(q, faces::FaceSet, pulse, incidents, mass, sizes, T, Tacc, backend)
    return PulseMeter(q, faces, pulse, incidents, to_device(backend, T.(mass)), PowerIntegral(length(faces), Tacc, backend), sizes,
                      dg_pulse_power!(backend, element_group(backend)))
end

"The faces (element, face) that end the total field of a source, seen from the total field."
function inner_faces(s::Union{PlaneWavePulseDGState,PlaneWavePulseDG3DState})
    side, elements = Array(s.side), Array(s.elements)
    return [(Int(k), f) for (e, k) in enumerate(elements) for f in axes(side, 1) if side[f, e] == 1]
end
inner_faces(s::HuygensDGState) = s.inner

function energy_meter(s::Union{PlaneWavePulseDGState,PlaneWavePulseDG3DState,HuygensDGState}, region, m::AbstractDGMesh{D}, ctx) where {D}
    T, Tacc, backend = field_type(ctx.precision), accum_type(ctx.precision), ctx.backend
    faces = filter(((k, f),) -> region.inside[k] && region.inside[neighbour(m, k, f)], inner_faces(s))
    return PulseMeter(nothing, FaceSet(m, faces, T, backend), incident_view(s), incident_views(ctx), face_mass(m.ref)[:, :, :],
                      (Val(D), Val(nface_nodes(m.ref))), T, Tacc, backend)
end

"The meters of a `ModeSource`: of the faces of its port, and of the film edges in it, if any."
struct ModeMeter{F<:PulseMeter,E<:Union{Nothing,PulseMeter}}
    faces::F
    edges::E
end

function energy_meter(s::ModeSourceDGState, region, m::AbstractDGMesh{D}, ctx) where {D}
    T, Tacc, backend = field_type(ctx.precision), accum_type(ctx.precision), ctx.backend
    (; inner, order, mass, film) = s.section
    here = [(own_element(m, k), f) for (k, f) in inner]
    chosen = [j for (j, (k, f)) in enumerate(here) if k > 0 && region.inside[k] && region.inside[neighbour(m, k, f)]]
    masses = zeros(size(mass[1])..., length(chosen))
    for (i, j) in enumerate(chosen)
        masses[:, :, i] = mass[j][order[:, j], order[:, j]]
    end
    faces = PulseMeter(nothing, FaceSet(m, here[chosen], T, backend; geometry = flat_face), incident_view(s), incident_views(ctx), masses,
                       (Val(D), Val(nface_nodes(m.ref))), T, Tacc, backend)
    film === nothing && return ModeMeter(faces, nothing)
    f = m.film
    inside = films_inside(m, region.inside, "the region of the EnergyLedger")
    edges = filter(((e, side),) -> inside[e] && inside[neighbour(f, e, side)], film.inner)
    q = only(x for x in ctx.states if x isa SheetFilmState).fields.u
    return ModeMeter(faces, PulseMeter(q, FaceSet(f, edges, T, backend), s.film, film_sources(ctx), f.ref.edge_mass[:, :, :],
                                       (Val(3), Val(nedge_nodes(f))), T, Tacc, backend))
end

@kernel function dg_pulse_power!(injected, @Const(q), faces, pulse, incidents, @Const(mass), t, rule, vd, ::Val{NF}) where {NF}
    j = @index(Global)
    T = eltype(q)
    @inbounds begin
        k, f = Int(faces.element[j]), Int(faces.face[j])
        n, t₁, t₂ = frame_vector(faces.frame, 1, j), frame_vector(faces.frame, 2, j), frame_vector(faces.frame, 3, j)
        # (E·t₁, H·t₂, E·t₂, H·t₁) at the nodes, of this source (1–4) and of the mean flux fields (5–8).
        u = WorkMatrix{NF,8,T}(undef)
        for l in 1:NF
            node = Int(faces.node[l, j])
            own = incident_jump(pulse, k, f, l, t)
            all = incident_jumps(incidents, k, f, l, t, T)
            Δ = node_jumps(q, node, k, Int(faces.exterior[l, j]), vd) .+ all
            E, H = flux_fields(n, node_fields(q, node, k, vd), upwind_3d(n..., frame_vector(faces.impedance, j)..., Δ...))
            Ē, H̄ = E .- (all[1], all[2], all[3]) ./ 2, H .- (all[4], all[5], all[6]) ./ 2
            Eᵢ, Hᵢ = (own[1], own[2], own[3]), (own[4], own[5], own[6])
            u[l, 1], u[l, 2], u[l, 3], u[l, 4] = dot3(Eᵢ, t₁), dot3(Hᵢ, t₂), dot3(Eᵢ, t₂), dot3(Hᵢ, t₁)
            u[l, 5], u[l, 6], u[l, 7], u[l, 8] = dot3(Ē, t₁), dot3(H̄, t₂), dot3(Ē, t₂), dot3(H̄, t₁)
        end
        S, i = zero(T), min(j, size(mass, 3))
        for b in 1:NF, a in 1:NF
            S += mass[a, b, i] * (u[a, 1] * u[b, 6] - u[a, 3] * u[b, 8] + u[a, 5] * u[b, 2] - u[a, 7] * u[b, 4])
        end
        add_power!(injected, j, -faces.sJ[j] * S, rule)
    end
end

function sample_power!(m::PulseMeter, ws, rule)
    isempty(m.faces.element) || m.power!(m.injected, m.q === nothing ? sampled_fields(ws) : m.q, m.faces, m.pulse, m.incidents, m.mass, ws.t, rule,
                                         m.sizes...; ndrange = length(m.faces))
    return nothing
end
sample_power!(::Nothing, ws, rule) = nothing
sample_power!(m::ModeMeter, ws, rule) = (sample_power!(m.faces, ws, rule); sample_power!(m.edges, ws, rule))

injected_work(m::PulseMeter) = total_work(m.injected)
injected_work(::Nothing) = 0.0
energetics(m::PulseMeter, ws) = (; stored = 0.0, dissipated = -injected_work(m))
energetics(m::ModeMeter, ws) = (; stored = 0.0, dissipated = -injected_work(m.faces) - injected_work(m.edges))

# ---------------------------------------------------------------------------------------
# PointDipole: the power −E(r₀) · ṗ, one item for each copy of the scene.

struct DipoleMeter{S,P,K}
    state::S
    inside::Bool
    injected::P
    power!::K
end

# Of several ranks only the one with the dipole counts its power.
energy_meter(s::PointDipoleDGState, region, m, ctx) =
    DipoleMeter(s, s.element > 0 && region.inside[s.element], PowerIntegral(s.element > 0 ? ncopies(m) : 0, accum_type(ctx.precision), ctx.backend),
                dg_dipole_power!(ctx.backend))

@kernel function dg_dipole_power!(injected, @Const(q), @Const(basis), elements, c, J, rule)
    i = @index(Global)
    E = zero(eltype(q))
    @inbounds for n in eachindex(basis)
        E = muladd(basis[n], q[n, c, elements[i]], E)
    end
    add_power!(injected, i, -E * J[i], rule)
end

function sample_power!(m::DipoleMeter, ws, rule)
    s = m.state
    m.inside && m.power!(m.injected, sampled_fields(ws), s.basis, (s.element, something(s.twin, s.element)), s.component, dipole_parts(s, ws.t),
                         rule; ndrange = length(s.elements_host))
    return nothing
end

energetics(m::DipoleMeter, ws) = (; stored = 0.0, dissipated = -total_work(m.injected))

# ---------------------------------------------------------------------------------------
# The monitor.

function validate_monitor(m::EnergyLedger, model, ::AbstractDGMesh{D}) where {D}
    check_region(m, D)
    return nothing
end

changes_inside(s::Union{CPMLDGState,CPMLDG3DState,SphericalPMLDGState}, region::ElementRegion) =
    any(k -> region.inside[k], Array(s.elements))
box_hint(::Union{CPMLDGState,CPMLDG3DState,SphericalPMLDGState}, ::AbstractDGMesh, units) = "; keep it clear of the layer"

# Store the ledger once by reference. With a large tuple of meters, passing
# an inline ledger from the monitor tuple to sample! can box it on every step.
mutable struct EnergyLedgerDGState{R,M<:Tuple}
    const ranks::R                   # that share the mesh, or nothing
    const every::Int
    const reporting::Vector{Int}
    const meters::M                  # one for each term in `reporting`
    const t::Vector{Float64}
    const stored::Vector{Vector{Float64}}
    const dissipated::Vector{Vector{Float64}}
    const outflow::Vector{Float64}
end

function instantiate_monitor(m::EnergyLedger, mesh::AbstractDGMesh, ctx)
    region = ElementRegion(m, mesh, ctx.units)
    any_rank(ranks_of(mesh), !isempty(region.elements)) || throw(ArgumentError("the EnergyLedger finds no element in $(describe_region(m))"))
    reporting = reporting_terms(m, region, mesh, ctx)
    meters = Tuple(energy_meter(ctx.states[i], region, mesh, ctx) for i in reporting)
    return EnergyLedgerDGState(ranks_of(mesh), m.every, reporting, meters, Float64[], Vector{Float64}[], Vector{Float64}[], Float64[])
end

surface_outflow(m) = 0.0
surface_outflow(m::Union{FieldMeter,FilmMeter}) = total_work(m.outflow)

function sample!(s::EnergyLedgerDGState, ws)
    rule = power_rule(ws.n, ws.mesh.dt)
    foreach(m -> sample_power!(m, ws, rule), s.meters)
    ws.n % s.every == 0 || return nothing
    energies = map(m -> energetics(m, ws), s.meters)
    push!(s.t, ws.t)
    push!(s.stored, all_sum(s.ranks, Float64[e.stored for e in energies]))
    push!(s.dissipated, all_sum(s.ranks, Float64[e.dissipated for e in energies]))
    push!(s.outflow, all_sum(s.ranks, sum(surface_outflow, s.meters)))
    return nothing
end

# The mean of the energy of Re(F e^{iφ}) over φ is half the sum of those of the two parts of F.
result(s::EnergyLedgerDGState, ws::DGWorkspace) = ledger_table(s, ws, dimension(ws), 1 / ncopies(ws.mesh))
