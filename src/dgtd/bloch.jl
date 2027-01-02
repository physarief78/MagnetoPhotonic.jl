# Bloch-periodic boundaries on a DG mesh.
#
# Complex fields take two copies of the mesh: the elements 1, …, K hold the real part and
# K + 1, …, 2K the imaginary part, so all kernels, poles and layers work on them as they are. The two
# parts meet only at the ends of a Bloch-periodic axis. A face there sees the field q′ of the other
# end times w = e^{iφ}, φ = k·(r − r′) for its place r and the place r′ of the other end,
#
#     Re(w q′) = cos φ Re q′ − sin φ Im q′,        Im(w q′) = cos φ Im q′ + sin φ Re q′ .
#
# Ghost elements behind the others in the field array hold these values, one for each such face.
# They are filled again whenever the fields change.

"The columns behind those of the own elements in the field array: the elements of other ranks, then one for each face at an end of a Bloch-periodic axis."
nghosts(m) = held_elements(m) - nelements(m) + nbloch(m)
nbloch(m) = m.bloch === nothing ? 0 : length(m.bloch.twin)
"The number of copies of the scene in a mesh."
ncopies(m) = m.bloch === nothing ? 1 : 2

"The index of the node across each face node, for the kernels: in the ghosts at the ends of a Bloch-periodic axis."
exterior_nodes(m) = m.bloch === nothing ? m.exterior : m.bloch.exterior

"The same site of the field array in the copy for the imaginary part; 0 with real fields."
twin_site(m, site) = m.bloch === nothing ? 0 : site + ncomponents(m) * m.npad * (nelements(m) ÷ 2)

"The mesh for a model: `mesh` itself, or two joined copies of it with a [`BlochPeriodic`](@ref)."
function bloch_mesh(mesh::AbstractDGMesh, model, units)
    return bloch_term(model) === nothing ? mesh : two_copies(mesh, bloch_vector(model, units))
end

"An array with one entry per element, or per curved element, along its last axis twice in a row; anything else as it is."
doubled(x::Array) = cat(x, x; dims = ndims(x))
doubled(x) = x

function two_copies(m::AbstractDGMesh{D}, k) where {D}
    K, Kc, Nfp, stride = nelements(m), length(m.curved), nface_nodes(m.ref), ncomponents(m) * m.npad
    twice = (; (f => doubled(getfield(m, f)) for f in fieldnames(typeof(m)) if f ∉ (:media, :exterior, :curved, :curved_id, :bloch, :part))...)
    offset(j, by) = j > 0 ? j + by : j                             # keeps the codes of outer faces and of straight elements
    exterior = [m.exterior offset.(m.exterior, stride * K)]
    curved, curved_id = [m.curved; m.curved .+ K], [m.curved_id; offset.(m.curved_id, Kc)]

    x, inner = coordinates(m), copy(exterior)
    source, twin, factor = Vector{Int}[], Int[], NTuple{2,Float64}[]
    for part in 0:1, e in 1:K, f in 1:D+1
        rows, e2 = (f - 1) * Nfp + 1:f * Nfp, neighbour(m, e, f)
        e2 > 0 || continue
        n, n2 = m.ref.face_nodes[1, f], mod1(m.exterior[first(rows), e], stride)
        φ = sum(k[a] * (x[a][n, e] - x[a][n2, e2]) for a in 1:D)
        abs(φ) > 1e-9 || continue                                  # rounding, or the same phase at both ends
        push!(source, exterior[rows, e + part * K])
        push!(twin, part == 0 ? stride * K : -stride * K)
        push!(factor, (cos(φ), part == 0 ? -sin(φ) : sin(φ)))
        inner[rows, e + part * K] = stride * (2K + length(twin) - 1) .+ (1:Nfp)
    end
    halo = BlochHalo(inner, reduce(hcat, source; init = zeros(Int, Nfp, 0)), twin,
                     reduce(hcat, collect.(factor); init = zeros(2, 0)))
    return remade(m; twice..., exterior, curved, curved_id, bloch = halo)
end

"The ghosts of a workspace on its device."
struct GhostFill{I,V,A,K}
    source::I
    twin::V
    factor::A
    fill!::K
end

function ghost_fill(m::AbstractDGMesh, T, backend)
    nbloch(m) == 0 && return nothing
    (; source, twin, factor) = m.bloch
    return GhostFill(to_device(backend, Int32.(source)), to_device(backend, Int32.(twin)), to_device(backend, T.(factor)), fill_ghosts!(backend))
end

@kernel function fill_ghosts!(q, @Const(source), @Const(twin), @Const(factor), K)
    l, c, g = @index(Global, NTuple)
    @inbounds begin
        n = Int(source[l, g]) + (c - 1) * size(q, 1)
        q[l, c, K + g] = factor[1, g] * q[n] + factor[2, g] * q[n + Int(twin[g])]
    end
end

"Fill the ghost elements from the fields, or those of another array laid out like them."
fill_halo!(ws, q = ws.q) = fill_halo!(ws.ghosts, ws, q)
fill_halo!(::Nothing, ws, q) = nothing
function fill_halo!(g::GhostFill, ws, q)
    g.fill!(q, g.source, g.twin, g.factor, held_elements(ws.mesh); ndrange = (size(g.source, 1), size(q, 2), size(g.source, 2)))
    return nothing
end

"The fields of a mesh from the values of its elements (their last axis), complex with two copies."
function joined_copies(q::AbstractArray, m)
    ncopies(m) == 1 && return q
    n = size(q, ndims(q)) ÷ 2
    return complex.(selectdim(q, ndims(q), 1:n), selectdim(q, ndims(q), n+1:2n))
end

function validate_term(p::BlochPeriodic, model, m::AbstractDGMesh{D}) where {D}
    check_bloch(p, model, D)
    m.film === nothing || throw(ArgumentError(
        "a SheetFilmGSTC does not take BlochPeriodic boundaries yet: mesh the film, or give NodalDGTD film = VolumetricFilm()"))
    return nothing
end

# The ghosts hold all of it.
instantiate_term(::BlochPeriodic, m::AbstractDGMesh, ctx) = PeriodicState()

# The ghosts of a part of a mesh (parallel/mesh_part.jl): the faces of its own elements, with their columns behind those of all elements here.
part_halo(::Nothing, m, part, exterior) = nothing
function part_halo(b::BlochHalo, m::AbstractDGMesh{D}, p::MeshPart, outside) where {D}
    stride, Nfp, K = ncomponents(m) * m.npad, nface_nodes(m.ref), nelements(m)
    exterior, chosen = copy(outside), Int[]
    for (k, e) in enumerate(view(p.elements, 1:p.owned)), f in 1:D+1
        rows = (f - 1) * Nfp + 1:f * Nfp
        site = b.exterior[first(rows), e]
        site > stride * K || continue
        push!(chosen, (site - 1) ÷ stride + 1 - K)
        exterior[rows, k] = stride * (length(p.elements) + length(chosen) - 1) .+ (1:Nfp)
    end
    source = own_site.(Ref(p), b.source[:, chosen], stride)
    twin = [own_site(p, b.source[1, g] + b.twin[g], stride) - source[1, i] for (i, g) in enumerate(chosen)]
    return BlochHalo(exterior, source, twin, b.factor[:, chosen])
end
