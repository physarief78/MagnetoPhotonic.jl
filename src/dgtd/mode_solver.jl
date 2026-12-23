# The guided modes of a cross-section.
#
# Along its axis a, with the unit vector â, a guide does not change. Its modes at the angular
# frequency ω are the fields E, H ∝ e^{i(βx_a − ωt)}. With ∇± = ∇ₜ ± iβâ they satisfy
#
#     ∇₊ × (η ∇₊ × H) = ω² H,    E = (i/ω) η ∇₊ × H,    η = ε⁻¹(ω, m),
#
# where ε is the whole tensor of a magnetized medium. H does not jump at an interface (μ = 1),
# so continuous finite elements hold all its components. Their weak form is
#
#     ∫ (∇₋ × F) · η (∇₊ × H) + s (∇₋ · F)(∇₊ · H) − ω² F · H dA = 0    for every F,
#
# a quadratic eigenvalue problem (A₀ + iβ A₁ + β² A₂) u = 0. The term in s keeps ∇ · H = 0: it
# moves the solutions H = ∇φ, which are no modes, to β² = ω²/s − k², k their wavenumber across.
#
# The transposed problem has the same β. Its solutions H′, E′ are the modes ∝ e^{−iβx_a} of εᵀ,
# the medium with m reversed. By Lorentz reciprocity the integral of (E × H′ − E′ × H) · â over
# the cross-section does not depend on x_a, so it vanishes between two modes with different β.
# It measures the amplitude of one mode in any field, also in a lossy or magnetized guide.

"""
    ModeElement(d, p, λ)

The Lagrange element of degree p on the simplex with d corners (an interval or a triangle) in
barycentric coordinates λ₁ … λ_d, for a cross-section made of the faces of DG elements, whose
nodes lie at `λ` (nodes × d).

- `weights`, `values`, `slopes[α]`: a rule for integrals of degree 3p, the basis at its points
  and ∂/∂λ_{α+1} of it; `face_slopes` the same for the polynomials on the face;
- `at_nodes`, `slopes_at_nodes`, `face_slopes_at_nodes`: the same at the nodes of the face;
- `positions`: the nodes of this element from those of the face;
- `corners`: which node of the face and which node of this element each corner is.
"""
struct ModeElement
    p::Int
    weights::Vector{Float64}
    values::Matrix{Float64}
    slopes::Vector{Matrix{Float64}}
    face_slopes::Vector{Matrix{Float64}}
    at_nodes::Matrix{Float64}
    slopes_at_nodes::Vector{Matrix{Float64}}
    face_slopes_at_nodes::Vector{Matrix{Float64}}
    positions::Matrix{Float64}
    corners::Vector{NTuple{2,Int}}
end

function ModeElement(d, p, λ)
    n = cld(3p + 1, 2)
    if d == 2
        x, w = gauss_jacobi(n, 0, 0)
        points, weights = [(1 .- x) ./ 2 (1 .+ x) ./ 2], w ./ 2
    else
        r, s, w = stroud_rule(n)
        points, weights = [-(r .+ s) ./ 2 (1 .+ r) ./ 2 (1 .+ s) ./ 2], w ./ 4
    end
    nodes = simplex_nodes(p, d)
    N = simplex_degree(size(λ, 1), d)
    values, slopes = lagrange_basis(p, nodes, points)
    at_nodes, slopes_at_nodes = lagrange_basis(p, nodes, λ)
    return ModeElement(p, weights, values, slopes, lagrange_basis(N, λ, points)[2], at_nodes, slopes_at_nodes,
                       lagrange_basis(N, λ, λ)[2], lagrange_basis(N, λ, nodes)[1],
                       [(argmax(view(λ, :, i)), argmax(view(nodes, :, i))) for i in 1:d])
end

"The degree of the polynomials with n nodes on the simplex with d corners, an interval or a triangle."
simplex_degree(n, d) = d == 2 ? n - 1 : (isqrt(8n + 1) - 3) ÷ 2

"The interpolation nodes of degree p on the simplex with d corners, nodes × d."
simplex_nodes(p, d) = reduce(vcat, (isaac_node(a)' for a in multi_indices(p, d)))

"The Lagrange polynomials of degree p with the given `nodes`, and their slopes ∂/∂λ_{α+1}, at the points X."
function lagrange_basis(p, nodes, X)
    powers = multi_indices(p, size(nodes, 2))
    to_bernstein = inv([bernstein(a, x) for x in eachrow(nodes), a in powers])
    values = [bernstein(a, x) for x in eachrow(X), a in powers] * to_bernstein
    slopes = [[dbernstein(a, x, α + 1) - dbernstein(a, x, 1) for x in eachrow(X), a in powers] * to_bernstein
              for α in 1:size(nodes, 2)-1]
    return values, slopes
end

"""
    CrossSection(axis, D, faces, medium, λ, size, periodic, conducting; degree)

The finite elements of a cross-section normal to `axis` of a D-dimensional scene, one on each
face of a DG mesh in it. `faces[e]` holds the positions of its nodes (nodes × axes across), at
the barycentric coordinates λ, and `medium[e]` the index of its medium. Along the axis t
across, the scene has the size `size[t]`; it repeats if `periodic[t]`, and otherwise ends at a
conductor on the low (high) side if `conducting[t][1]` (`[2]`).

- `across`: the axes across; `components`: those of H (Hᶻ alone in 2D);
- `node`: the number of each node of each element, `nodes` in all;
- `mass`, `slope_mass`, `stiffness`: ∫ φᵢφⱼ, ∫ ∂ₜφᵢ φⱼ and ∫ ∂ₜφᵢ ∂ᵤφⱼ of each element;
- `gradient`: ∂/∂xₜ of the basis at the nodes of the face;
- `fixed`: the unknowns that vanish: H normal to a conductor, and H where the section ends
  elsewhere, at the nodes `open`.
"""
struct CrossSection
    axis::Int
    across::Vector{Int}
    components::Vector{Int}
    element::ModeElement
    node::Matrix{Int}
    nodes::Int
    medium::Vector{Int}
    mass::Array{Float64,3}
    slope_mass::Array{Float64,4}
    stiffness::Array{Float64,5}
    gradient::Array{Float64,4}
    fixed::Vector{Int}
    open::Vector{Int}
end

function CrossSection(axis, D, faces, medium, λ, size, periodic, conducting; degree)
    across = [t for t in 1:D if t != axis]
    components = D == 2 ? [3] : [1, 2, 3]
    el = ModeElement(D, degree, λ)
    nt, nn, ne = D - 1, Base.size(el.values, 2), length(faces)
    mass, slope_mass = zeros(nn, nn, ne), zeros(nn, nn, nt, ne)
    stiffness, gradient = zeros(nn, nn, nt, nt, ne), zeros(Base.size(λ, 1), nn, nt, ne)
    for (e, x) in enumerate(faces)
        slopes, J = physical_slopes(el.slopes, el.face_slopes, x)
        W = Diagonal(el.weights .* J)
        mass[:, :, e] = el.values' * W * el.values
        for t in 1:nt
            slope_mass[:, :, t, e] = slopes[t]' * W * el.values
            for u in 1:nt
                stiffness[:, :, t, u, e] = slopes[t]' * W * slopes[u]
            end
        end
        for (t, slope) in enumerate(first(physical_slopes(el.slopes_at_nodes, el.face_slopes_at_nodes, x)))
            gradient[:, :, t, e] = slope
        end
    end
    tol = 1e-7 * maximum(size)
    wrap(x) = ntuple(t -> periodic[t] && x[t] > size[t] - tol ? x[t] - size[t] : x[t], nt)
    position = [wrap(Tuple(view(el.positions, i:i, :) * faces[e])) for i in 1:nn, e in 1:ne]
    number, nodes = number_points(vec(position), tol)
    node = reshape(number, nn, ne)
    fixed, open = section_ends(node, nodes, position, size, tol, across, components, conducting)
    return CrossSection(axis, across, components, el, node, nodes, medium, mass, slope_mass, stiffness, gradient, fixed, open)
end

"∂/∂xₜ of functions with the given slopes along the barycentric coordinates, on a face with nodes at x, and its Jacobian."
function physical_slopes(slopes, face_slopes, x)
    nt = length(slopes)
    physical, J = [zero(slopes[1]) for _ in 1:nt], zeros(size(slopes[1], 1))
    tangent = [face_slopes[α] * view(x, :, t) for t in 1:nt, α in 1:nt]
    for q in eachindex(J)
        A = [tangent[t, α][q] for t in 1:nt, α in 1:nt]
        J[q] = abs(det(A))
        to_λ = inv(A)
        for t in 1:nt, α in 1:nt
            @views physical[t][q, :] .+= to_λ[α, t] .* slopes[α][q, :]
        end
    end
    return physical, J
end

"Equal numbers for points that agree within `tol`, and how many there are."
function number_points(points, tol)
    order, number, n = sortperm(points), zeros(Int, length(points)), 0
    for (i, p) in enumerate(order)
        number[p] == 0 || continue
        number[p] = n += 1
        for q in @view order[i+1:end]
            points[q][1] - points[p][1] > tol && break
            maximum(abs, points[q] .- points[p]) < tol && (number[q] = n)
        end
    end
    return number, n
end

# The unknowns that vanish at the ends of a section, and the nodes where it ends away from a conductor.
function section_ends(node, nodes, position, size, tol, across, components, conducting)
    nt = length(across)
    corners = nt + 1
    sides = [findall(a -> a[i] == 0, multi_indices(simplex_degree(Base.size(node, 1), corners), corners)) for i in 1:corners]
    owners = Dict{Vector{Int},Vector{NTuple{2,Int}}}()
    for e in axes(node, 2), (s, side) in enumerate(sides)
        push!(get!(() -> NTuple{2,Int}[], owners, sort(node[side, e])), (e, s))
    end
    fixed, open = Set{Int}(), Set{Int}()
    unknown(c, i) = (something(findfirst(==(c), components)) - 1) * nodes + i
    for (ids, list) in owners
        length(list) == 1 || continue
        (e, s) = only(list)
        at = position[sides[s], e]
        t = findfirst(t -> all(x -> abs(x[t] - at[1][t]) < tol, at), 1:nt)
        conductor = t !== nothing && (abs(at[1][t]) < tol && conducting[t][1] || abs(at[1][t] - size[t]) < tol && conducting[t][2])
        if !conductor
            union!(open, ids)
            union!(fixed, unknown(c, i) for i in ids for c in components)
        elseif across[t] in components                    # in 2D Hᶻ lies along the wall
            union!(fixed, unknown(across[t], i) for i in ids)
        end
    end
    return sort!(collect(fixed)), sort!(collect(open))
end

unit_vector(a) = ntuple(b -> b == a ? 1.0 : 0.0, 3)

"""
    mode_matrices(cs, ω, η, s) -> (A₀, A₁, A₂), free

The matrices of the eigenvalue problem at the frequency ω (internal units) for the inverse
permittivity tensors `η[medium]`, and the unknowns they act on.
"""
function mode_matrices(cs::CrossSection, ω, η, s)
    (; axis, across, components, node, nodes, medium, mass, slope_mass, stiffness) = cs
    nn, ne, nc = size(node, 1), size(node, 2), length(components)
    entries = nn^2 * nc^2 * ne
    I, J = zeros(Int, entries), zeros(Int, entries)
    V = ntuple(_ -> zeros(ComplexF64, entries), 3)
    curl(t, c) = collect(cross3(unit_vector(t), unit_vector(c)))              # t̂ × ĉ
    along = [curl(axis, c) for c in components]
    turned = [curl(t, c) for t in across, c in components]
    a₀, a₁, a₂ = (zeros(ComplexF64, nn, nn) for _ in 1:3)
    k = 0
    for e in 1:ne, (j, c) in enumerate(components), (i, d) in enumerate(components)
        H, M = η[medium[e]], @view mass[:, :, e]
        a₂ .= dot(along[i], H, along[j]) .* M
        a₀ .= c == d ? -ω^2 .* M : zero(M)
        a₁ .= 0
        for t in eachindex(across)
            B = @view slope_mass[:, :, t, e]
            a₁ .+= dot(turned[t, i], H, along[j]) .* B .- dot(along[i], H, turned[t, j]) .* transpose(B)
            for u in eachindex(across)
                a₀ .+= dot(turned[t, i], H, turned[u, j]) .* @view stiffness[:, :, t, u, e]
            end
        end
        if nc == 3                                                            # s (∇₋ · F)(∇₊ · H)
            t, u = findfirst(==(d), across), findfirst(==(c), across)
            t !== nothing && u !== nothing && (a₀ .+= s .* @view stiffness[:, :, t, u, e])
            t !== nothing && u === nothing && (a₁ .+= s .* @view slope_mass[:, :, t, e])
            t === nothing && u !== nothing && (a₁ .-= s .* transpose(@view slope_mass[:, :, u, e]))
            t === nothing && u === nothing && (a₂ .+= s .* M)
        end
        for m in 1:nn, l in 1:nn
            k += 1
            I[k], J[k] = (i - 1) * nodes + node[l, e], (j - 1) * nodes + node[m, e]
            V[1][k], V[2][k], V[3][k] = a₀[l, m], a₁[l, m], a₂[l, m]
        end
    end
    n = nc * nodes
    free = setdiff(1:n, cs.fixed)
    return map(v -> sparse(I, J, v, n, n)[free, free], V), free
end

"""
    nearest_modes(solve, Q₁, Q₂, count) -> (δ, U)

The `count` smallest δ with (Q₀ + δ Q₁ + δ² Q₂) u = 0, and their vectors: an Arnoldi iteration
finds 1/δ; `solve(x)` returns Q₀⁻¹ x.
"""
function nearest_modes(solve, Q₁, Q₂, count; tol = 1e-13, steps = 200)
    n = size(Q₁, 1)
    steps = min(steps, 2n - 1)
    X, h = zeros(ComplexF64, 2n, steps + 1), zeros(ComplexF64, steps + 1, steps)
    X[:, 1] = [complex(sin(1.7i^1.3), cos(0.9i^1.1)) for i in 1:2n]           # holds a part of every mode
    X[:, 1] ./= norm(view(X, :, 1))
    for m in 1:steps
        u, v = view(X, 1:n, m), view(X, n+1:2n, m)
        y = [v; -solve(Q₁ * v + Q₂ * u)]                                       # (u, u/δ) → (u/δ, u/δ²)
        for _ in 1:2
            c = view(X, :, 1:m)' * y
            mul!(y, view(X, :, 1:m), c, -1, 1)
            h[1:m, m] += c
        end
        h[m+1, m] = norm(y)
        last = m == steps || abs(h[m+1, m]) < 1e-14
        last || (X[:, m+1] = y ./ h[m+1, m])
        m ≥ min(count + 8, steps) && m % 4 == 0 || last || continue
        F = eigen(h[1:m, 1:m])
        best = sortperm(F.values; by = abs, rev = true)[1:min(count, m)]
        error = maximum(abs(h[m+1, m] * F.vectors[m, j] / F.values[j]) for j in best)
        if error < tol || last
            error < 1e-6 || throw(ErrorException("the search for guided modes did not converge; give the ModePort an `index` close to that of the mode"))
            return 1 ./ F.values[best], X[1:n, 1:m] * F.vectors[:, best]
        end
    end
end

"""
    face_fields(cs, u, β, ω, η) -> (E, H, div)

H, E = (i/ω) η (∇ₜ + iβâ) × H and (∇ₜ + iβâ) · H at the nodes of the faces, from the unknowns u
of the finite elements.
"""
function face_fields(cs::CrossSection, u, β, ω, η)
    (; axis, across, components, element, node, nodes, medium, gradient) = cs
    nf, ne = size(gradient, 1), size(node, 2)
    E, H, div = zeros(ComplexF64, nf, 3, ne), zeros(ComplexF64, nf, 3, ne), zeros(ComplexF64, nf, ne)
    curl, ∂H = zeros(ComplexF64, nf, 3), zeros(ComplexF64, nf)
    for e in 1:ne
        curl .= 0
        for (j, c) in enumerate(components)
            h = view(u, (j - 1) * nodes .+ view(node, :, e))
            mul!(view(H, :, c, e), element.at_nodes, h)
            for t in (axis, across...)
                t == axis ? (∂H .= im * β .* view(H, :, c, e)) : mul!(∂H, view(gradient, :, :, findfirst(==(t), across), e), h)
                t == c && (div[:, e] .+= ∂H)
                t̂ĉ = cross3(unit_vector(t), unit_vector(c))
                for b in 1:3
                    iszero(t̂ĉ[b]) || (view(curl, :, b) .+= t̂ĉ[b] .* ∂H)
                end
            end
        end
        E[:, :, e] = im / ω .* curl * transpose(η[medium[e]])
    end
    return E, H, div
end

"""
    reaction(E, H, E′, H′, axis, mass; pairs) -> ∫ (E × H′ − E′ × H) · â dA

over faces with the mass matrices `mass[e]`, for fields at their nodes (nodes × 3 × faces).
"""
function reaction(E, H, E′, H′, axis, mass; pairs = ((1, 2, 1), (2, 1, -1)))
    product(a, b, c, d, e) = @views transpose(a[:, c, e]) * mass[e] * b[:, d, e]
    along(i) = mod1(axis + i, 3)
    return sum(sign * (product(E, H′, along(c), along(d), e) - product(E′, H, along(c), along(d), e))
               for (c, d, sign) in pairs for e in eachindex(mass))
end
