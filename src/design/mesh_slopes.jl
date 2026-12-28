# The derivatives of an objective by the spectra on a DG mesh, and the currents that send the light back.
#
# With the discrete rates ∂ₜq = L(m) q of the fields q = (E, H) and the matrix W of ε∞ Mₖ for E and −Mₖ for H, where Mₖ is the mass matrix of element k,
#
#     W L(m) = [W L(−m)]ᵀ ,
#
# so with the derivatives a of an objective by the spectra at the nodes the light of the second run has the sources W⁻¹a: rates Mₖ⁻¹a/ε∞ of E and −Mₖ⁻¹a of H.
#
# The monitors on surfaces take the fields of the upwind flux on faces, which depend on both elements at a face.

"The derivatives a of an objective by the spectra at the nodes of the elements of a mesh: nodes × components × frequencies for each element that takes part."
struct ElementSlopes
    ω::Vector{Float64}
    size::NTuple{2,Int}                          # nodes and components of an element
    a::Dict{Int,Array{ComplexF64,3}}
end
field_slopes(m::AbstractDGMesh, ω) = ElementSlopes(ω, (nnodes(m), ncomponents(m)), Dict{Int,Array{ComplexF64,3}}())
has_slopes(d::ElementSlopes, w) = any(a -> any(!iszero, view(a, :, :, w)), values(d.a))
in_element!(d::ElementSlopes, k) = get!(() -> zeros(ComplexF64, d.size..., length(d.ω)), d.a, Int(k))

spectra(::FluxSpectrumDGState, r) = (; r.flux)
spectra(::SParameterState, r) = (; r.S)
monitor_frequencies(s::FluxSpectrumDGState) = Vector{Float64}(Array(s.ω))
monitor_frequencies(s::SParameterState) = s.ω

"The node, the component and the element of a place in the field array."
site_indices(m::AbstractDGMesh, site) = Tuple(CartesianIndices((m.npad, ncomponents(m), nelements(m) + nghosts(m)))[site])

# With two copies of the scene the slopes are those by the complex spectra, so the second copy adds nothing.
function add_slopes!(d::ElementSlopes, m::FieldSpectrumState, run, s)
    scale, first_copy = field_scale(run), nelements(run.grid) ÷ ncopies(run.grid)
    for (i, site) in enumerate(Array(m.spectra.site))
        node, c, k = site_indices(run.grid, site)
        k > first_copy && continue
        for (j, ω) in enumerate(monitor_frequencies(m))
            in_element!(d, k)[node, c, searchsortedfirst(d.ω, ω)] += conj(s.E[m.component[i], j]) * m.weight[i] * scale
        end
    end
    return nothing
end

"""
    face_matrices(n, t₁, t₂, Z, e, Val(D)) -> (own, across)

The fields of the upwind flux along a face, (E·t₁, H·t₂) and in 3D also (E·t₂, H·t₁), are `own` times the fields at a node of the element and `across` times
those at the node behind the face. `n`, `t₁`, `t₂` and `Z` are its frame and impedances, and e ≤ 0 is the code of an outer face.
"""
function face_matrices(n, t₁, t₂, Z, e, ::Val{D}) where {D}
    none, components = ntuple(_ -> 0.0, 6), D == 2 ? (1, 2, 6) : (1, 2, 3, 4, 5, 6)
    unit(c) = Base.setindex(none, 1.0, c)
    function along_face(own, across)
        Δ = e == 0 ? (-2own[1], -2own[2], -2own[3], 0.0, 0.0, 0.0) : across .- own
        E, H = flux_fields(n, own, upwind_3d(n..., Z..., Δ...))
        return collect((dot3(E, t₁), dot3(H, t₂), dot3(E, t₂), dot3(H, t₁))[1:2(D-1)])
    end
    return stack(c -> along_face(unit(c), none), components), stack(c -> along_face(none, unit(c)), components)
end

"""
Adds the derivatives by the fields on both sides of the faces of a [`FaceSet`](@ref) at the frequency ω, from those by the fields of the upwind flux there,
`by_u` (nodes × faces × components).
"""
function add_face_slopes!(d::ElementSlopes, faces::FaceSet, m::AbstractDGMesh{D}, ω, by_u) where {D}
    element, node, exterior, frame, impedance = map(name -> Array(getfield(faces, name)), (:element, :node, :exterior, :frame, :impedance))
    w = searchsortedfirst(d.ω, ω)
    for j in axes(by_u, 2)
        all(iszero, view(by_u, :, j, :)) && continue
        vectors = ntuple(c -> Float64.(frame_vector(frame, c, j)), 3)
        own, across = face_matrices(vectors..., Float64.(frame_vector(impedance, j)), exterior[1, j], Val(D))
        for l in axes(by_u, 1)
            a = view(by_u, l, j, :)
            view(in_element!(d, element[j]), node[l, j], :, w) .+= transpose(own) * a
            exterior[l, j] > 0 || continue
            node2, k, phase = node_across(m, exterior[l, j])
            view(in_element!(d, k), node2, :, w) .+= phase .* (transpose(across) * a)
        end
    end
    return nothing
end

"The node and the element behind a face, from the `exterior` index, and the phase of the field there: a ghost holds that at the other end of a Bloch-periodic axis."
function node_across(m::AbstractDGMesh, e)
    node, _, k = site_indices(m, e)
    k ≤ nelements(m) && return node, k, complex(1.0)
    g = k - nelements(m)
    node, _, k = site_indices(m, m.bloch.source[node, g])
    return node, k, complex(m.bloch.factor[1, g], -m.bloch.factor[2, g])
end

"The faces of elements in a monitor, for `design_gradient`."
function element_surface(s::FluxSpectrumDGState)
    length(s.surfaces) == 1 || throw(ArgumentError("design_gradient does not take a monitor or a port that crosses a film"))
    return only(s.surfaces)
end

# The flux Σ sJ Re(u_bᴴ M u_a).
function add_slopes!(d::ElementSlopes, m::FluxSpectrumDGState, run, s)
    all(iszero, s.flux) && return nothing
    surface = element_surface(m)
    scale = spectral_weight(run.model) * flux_scale(run.units, dimension(run.grid))
    for (w, ω) in enumerate(monitor_frequencies(m))
        u = surface_spectra(surface, ncopies(run.grid), w)
        by_u = zero(u)
        for j in axes(u, 2), (a, b, sign) in poynting_products(surface.dim)
            factor = s.flux[w] * scale * sign * surface.sJ[j]
            view(by_u, :, j, a) .+= factor .* (surface.mass * conj.(view(u, :, j, b)))
            view(by_u, :, j, b) .+= factor .* (surface.mass * conj.(view(u, :, j, a)))
        end
        add_face_slopes!(d, surface.faces, run.grid, ω, by_u)
    end
    return nothing
end

# The currents J = u₄ t₂ − u₂ t₁ and M = u₃ t₁ − u₁ t₂ at the points of the face rule.
function add_slopes!(d::ElementSlopes, m::NearToFarState, run, s)
    add_slopes!(d, m.near, run, s)
    surface, mesh = element_surface(m.near), run.grid
    (; ref) = mesh
    x, weights, element, face, frame = coordinates(mesh), face_weights(ref), (Array(getfield(surface.faces, name)) for name in (:element, :face, :frame))...
    faces = length(element) ÷ ncopies(mesh)
    for (ω, by_wave) in zip(monitor_frequencies(m.near), radiation_slopes(m, run, s))
        isempty(by_wave) && continue
        by_u = zeros(ComplexF64, nface_nodes(ref), faces, size(surface.u, 3))
        Threads.@threads for j in 1:faces
            nodes = ref.face_nodes[:, face[j]]
            r = stack(c -> ref.Vf * c[nodes, element[j]], x)
            t₁, t₂ = Float64.(frame_vector(frame, 2, j)), Float64.(frame_vector(frame, 3, j))
            by_point = zeros(ComplexF64, length(weights), size(by_u, 3))
            for (q, weight) in enumerate(weights), (K, by_N, by_L) in by_wave
                factor = weight * surface.sJ[j] * cis(-sum(K[a] * r[q, a] for a in eachindex(x)))
                by_point[q, 1] -= factor * dot3(by_L, t₂)
                by_point[q, 2] -= factor * dot3(by_N, t₁)
                size(by_u, 3) == 4 || continue
                by_point[q, 3] += factor * dot3(by_L, t₁)
                by_point[q, 4] += factor * dot3(by_N, t₂)
            end
            by_u[:, j, :] .= transpose(ref.Vf) * by_point
        end
        add_face_slopes!(d, surface.faces, mesh, ω, by_u)
    end
    return nothing
end

# The amplitudes ∫ (E × H′ − E′ × H)·â dA of the modes, with E = u₁ t₁ + u₃ t₂ and H = u₂ t₂ + u₄ t₁.
function add_slopes!(d::ElementSlopes, m::SParameterState, run, s)
    _, entering = entering_mode(m)
    for (port, S) in zip(m.ports, s.S)
        length(port.surfaces) == 1 || throw(ArgumentError("design_gradient does not take a monitor or a port that crosses a film"))
        surface, (; section, frame) = only(port.surfaces), port
        along(i) = mod1(section.port.axis + i, 3)
        for (w, ω) in enumerate(m.ω)
            by_u = zeros(ComplexF64, size(surface.u))
            for mode in axes(S, 2)
                iszero(S[w, mode]) && continue
                (; E′, H′) = port.out(mode, ω)
                factor = conj(S[w, mode]) / entering[w]
                for j in axes(by_u, 2)
                    by_E, by_H = zeros(ComplexF64, size(by_u, 1), 3), zeros(ComplexF64, size(by_u, 1), 3)
                    for (c, e, sign) in ((along(1), along(2), factor), (along(2), along(1), -factor))
                        view(by_E, :, c) .+= sign .* (section.mass[j] * view(H′, :, e, j))
                        view(by_H, :, e) .-= sign .* (section.mass[j] * view(E′, :, c, j))
                    end
                    t₁, t₂ = view(frame, :, 2, j), view(frame, :, 3, j)
                    view(by_u, :, j, 1) .+= by_E * t₁
                    view(by_u, :, j, 2) .+= by_H * t₂
                    size(by_u, 3) == 4 || continue
                    view(by_u, :, j, 3) .+= by_E * t₂
                    view(by_u, :, j, 4) .+= by_H * t₁
                end
            end
            add_face_slopes!(d, surface.faces, run.grid, ω, by_u)
        end
    end
    return nothing
end

# On a mesh the sites of the currents are places in the array of all fields: J = −Mₖ⁻¹a for E, and K = Mₖ⁻¹a for H.
function current_spectra(m::AbstractDGMesh{D}, d::ElementSlopes, used) where {D}
    elements, (n, components) = sort!(collect(keys(d.a))), d.size
    place = LinearIndices((m.npad, components, nelements(m)))
    currents(parts, sign) = (site = vec(place[1:n, parts, elements]), spectrum = zeros(ComplexF64, length(used), n * length(parts) * length(elements)), sign, parts)
    J, K = currents(1:D, -1), currents(D+1:components, 1)
    Threads.@threads for i in eachindex(elements)
        M, a = cholesky(Symmetric(mass_matrix(m, elements[i]))), d.a[elements[i]]
        for (; spectrum, sign, parts) in (J, K), (c, part) in enumerate(parts), (j, w) in enumerate(used)
            columns = (i - 1) * n * length(parts) + (c - 1) * n
            spectrum[j, columns+1:columns+n] .= sign .* (M \ a[:, part, w])
        end
    end
    return (; J.site, J.spectrum), (; K.site, K.spectrum)
end

# The second run takes the mesh of the first one, with the phases of a Bloch-periodic axis reversed, and Runge–Kutta steps of the same length. After a first
# run with local steps their length has to be found.
function return_discretize(m::AbstractDGMesh, model, run, (; backend, precision, units, verbose); reverse)
    (; mesh, degree, courant, boundary, film) = run.settings
    settings, free = NodalDGTD(; mesh, degree, courant, boundary, film), free_memory(backend)
    m = reverse ? reversed_ghosts(m) : m
    build(m; report) = _build_dg_workspace(model, m, settings, backend, precision, units, verbose, free; report, transposed = true)
    run.settings.stepper isa RungeKutta && return build(m; report = true)
    ws = build(m; report = false)
    limit = dimension(m) == 2 ? maxwell_step_limit(m) : stable_time_step(ws)
    return with_mesh(ws, with_time_step(m, limit, dg_step_limits(run.model, m, units, limit, courant, rk_method(ws)).dt))
end

function reversed_ghosts(m::AbstractDGMesh)
    m.bloch === nothing && return m
    (; exterior, source, twin, factor) = m.bloch
    return remade(m; bloch = BlochHalo(exterior, source, twin, factor .* [1, -1]))
end
