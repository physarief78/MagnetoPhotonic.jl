abstract type DGGeometryMesh end

abstract type AbstractDGMesh{D} end

dimension(::AbstractDGMesh{D}) where {D} = D

# Physical IDs follow cell order. Facets refer to the same vertices as the cells.
struct MeshTags{D}
    regions::Vector{Int}
    names::Dict{Int,String}
    facet_ids::Dict{String,Int}
    facets::Dict{String,Vector{NTuple{D,Int}}}
end

"""
    GmshMesher(; h_max = nothing, h_min = 0, h_media = (), curvature_grading = nothing, growth = 0.3, refine_pml = true)

Host meshing options for [`NodalDGTD`](@ref). Lengths are in metres. The default
maximum target is one eighth of the shortest side. `h_media = (nitride => 0.12e-6,)` gives a
smaller target h to the elements of some media, such as the core of a guide, where light has a shorter
wavelength. At the distance d from them the target is min(h_max, h + growth d). Curvature grading requests
elements per full circle on curved material interfaces, by default 64 in 2D and 48
in 3D. Set it to zero to disable curvature sizing. Away from such an interface of
radius R the target grows with the distance d as
min(h_max, 2πR / curvature_grading + growth d). A small `growth` resolves the near
field with more elements. A large one makes poorly shaped elements.
The PML target depends on the polynomial degree and layer grading order.
"""
struct GmshMesher <: DGGeometryMesh
    h_max::Union{Nothing,Float64}
    h_min::Float64
    h_media::Vector{Pair{Medium,Float64}}
    curvature_grading::Union{Nothing,Int}
    growth::Float64
    refine_pml::Bool
    function GmshMesher(; h_max = nothing, h_min = 0, h_media = (),
                        curvature_grading::Union{Nothing,Integer} = nothing,
                        growth::Real = 0.3, refine_pml::Bool = true)
        lo = to_si(h_min, Length())
        hi = isnothing(h_max) ? nothing : to_si(h_max, Length())
        isfinite(lo) && lo ≥ 0 || throw(ArgumentError("h_min must be finite and nonnegative"))
        isnothing(hi) || (isfinite(hi) && hi > 0 && hi ≥ lo) ||
            throw(ArgumentError("h_max must be finite, positive and at least h_min"))
        isnothing(curvature_grading) || curvature_grading ≥ 0 ||
            throw(ArgumentError("curvature_grading must be nonnegative"))
        isfinite(growth) && growth > 0 || throw(ArgumentError("growth must be finite and positive"))
        media = Pair{Medium,Float64}[m => to_si(h, Length()) for (m, h) in (h_media isa Pair ? (h_media,) : h_media)]
        all(p -> lo ≤ last(p) < Inf && last(p) > 0, media) ||
            throw(ArgumentError("h_media needs finite, positive sizes of at least h_min"))
        new(hi, lo, media, curvature_grading, growth, refine_pml)
    end
end

function gmsh_extension()
    ext = Base.get_extension(@__MODULE__, :MagnetoPhotonicGmshExt)
    isnothing(ext) && throw(ArgumentError(
        "For automatic DG meshing install Gmsh and run `using Gmsh`, or supply a TriangleMesh or TetrahedronMesh."))
    return ext
end

"""
    generate_mesh(model, options = GmshMesher(); degree = 4, film = nothing, save = nothing)

Generate a linear triangle or tetrahedron mesh with physical groups. The optional
`save` path writes a .msh file in metres. The solver elevates curved interfaces
when discretizing. Load Gmsh first. Use the same `degree` and `film` for meshing and
solving: with a `film` setting of [`NodalDGTD`](@ref) the mesh leaves the layers of the thin
films empty and is the same on both sides of each layer.
"""
function generate_mesh(model::MaxwellModel, options::GmshMesher = GmshMesher();
                       degree::Integer = 4, film = nothing, save = nothing)
    degree > 0 || throw(ArgumentError("degree must be positive"))
    refuse_design_region(model.scene)
    return gmsh_extension().generate(model, options, degree, save, film)
end

"""
    read_msh(path; scale = 1.0, regions = Dict{Int,String}())

Read a first-order .msh simplex mesh with Gmsh. Multiply coordinates by `scale`
to convert to metres. Supply physical ID => medium name pairs in `regions` for
unnamed groups or overrides. Discretization checks the names against the scene.
"""
read_msh(path::AbstractString; scale = 1.0, regions = Dict{Int,String}()) =
    gmsh_extension().read_mesh(path, scale, regions)

# Discrete harmonic extension on the regular reference simplex. In the usual
# right-simplex coordinates the inverse metric is proportional to I - 11ᵀ/(D+1).
# Only interior nodes move, so adjacent elements keep identical face traces.
function blend_interior!(ref, curved, coordinates...)
    face = unique(vec(ref.face_nodes))
    interior = setdiff(1:nnodes(ref), face)
    (isempty(interior) || !any(curved)) && return
    derivatives = length(coordinates) == 2 ? (ref.Dr, ref.Ds) : (ref.Dr, ref.Ds, ref.Dt)
    total = sum(derivatives)
    K = sum(d' * ref.mass * d for d in derivatives) -
        total' * ref.mass * total / (length(derivatives) + 1)
    extension = -(cholesky(Symmetric(K[interior, interior])) \ K[interior, face])
    for k in findall(curved), x in coordinates
        x[interior, k] = extension * view(x, face, k)
    end
end
