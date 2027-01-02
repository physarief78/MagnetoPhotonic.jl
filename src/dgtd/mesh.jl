"""
    TriangleMesh(points, triangles)

A 2D mesh of triangles, where `points` are the vertices (x, y) in m and `triangles` the
vertex indices of each triangle, in either orientation. The mesh has to follow the
interfaces of the scene, so that no triangle contains two media. Edges on the boundary of
the mesh are perfect electric conductors, or absorbing behind an absorbing layer (see the
`boundary` setting of [`NodalDGTD`](@ref)). If both ends of an edge lie on the circle of a
2D [`Sphere`](@ref) and the edge is an interface or belongs to the boundary of the mesh,
[`NodalDGTD`](@ref) bends it onto the circle.
"""
struct TriangleMesh <: DGGeometryMesh
    points::Vector{NTuple{2,Float64}}
    triangles::Vector{NTuple{3,Int}}
    tags::Union{Nothing,MeshTags{2}}
    function TriangleMesh(points::AbstractVector, triangles::AbstractVector; tags = nothing)
        p = [(to_si(q[1], Length()), to_si(q[2], Length())) for q in points]
        t = NTuple{3,Int}[]
        for (k, v) in enumerate(triangles)
            length(v) == 3 || throw(ArgumentError("triangle $k has $(length(v)) vertices"))
            a, b, c = Int(v[1]), Int(v[2]), Int(v[3])
            all(i -> 1 ≤ i ≤ length(p), (a, b, c)) || throw(ArgumentError("triangle $k refers to a point that does not exist"))
            area = signed_area(p[a], p[b], p[c])
            area == 0 && throw(ArgumentError("triangle $k has no area"))
            push!(t, area > 0 ? (a, b, c) : (a, c, b))          # counterclockwise
        end
        isempty(t) && throw(ArgumentError("a mesh needs at least one triangle"))
        return new(p, t, tags)
    end
end

signed_area(a, b, c) = ((b[1] - a[1]) * (c[2] - a[2]) - (c[1] - a[1]) * (b[2] - a[2])) / 2

"The elements of a mesh as tuples of vertices, and the vertices of the faces of an element."
simplices(m::TriangleMesh) = m.triangles
simplex_faces(::TriangleMesh) = FACE_VERTICES

"The elements at each face of a mesh, as (element, face), under the sorted vertices of the face."
function face_owners(mesh::DGGeometryMesh)
    faces = simplex_faces(mesh)
    owners = Dict{typeof(faces[1]),Vector{NTuple{2,Int}}}()
    sizehint!(owners, 2length(simplices(mesh)))
    for (k, t) in enumerate(simplices(mesh)), (f, vertices) in enumerate(faces)
        push!(get!(() -> NTuple{2,Int}[], owners, face_key(map(i -> t[i], vertices))), (k, f))
    end
    for (face, inc) in owners
        length(inc) ≤ 2 || throw(ArgumentError("the face of points $face belongs to $(length(inc)) elements"))
    end
    return owners
end

Base.show(io::IO, m::TriangleMesh) = print(io, "TriangleMesh(", length(m.points), " points, ", length(m.triangles), " triangles)")

"""
    RungeKutta()

The default time stepping of [`NodalDGTD`](@ref): a low-storage Runge–Kutta method of fourth order with one step for all
elements, which the smallest of them determines.
"""
struct RungeKutta end

"""
    ADER_LTS(; levels = 8, overhead = 200)

Local time steps for [`NodalDGTD`](@ref). Every element takes steps close to its own stability limit, so a few small elements, for
example in the gap between two particles or in a thin film, no longer restrict the others. The steps are Δt, Δt/2, Δt/4, …, with at
most `levels` different values, and those of neighbouring elements differ by at most a factor of two. All elements are synchronized
after each Δt, when the monitors sample and the magnets take their step. Δt and the number of levels are chosen to minimize the
computing time, where `overhead` is the time required to start the kernels of one level, expressed in updates of elements. `levels = 1`
gives all elements the same step. Monitors do not affect the steps.

A step begins with the rate at which the neighbours of an element change its fields. With this rate, the element extrapolates its
fields, and the variables of its poles or of its absorbing layer, by a Taylor series of order degree + 1. Neighbours then exchange the
fluxes of the time integrals (ADER-DG; Dumbser, Käser and Toro 2007, Geophys. J. Int. 171, 695), which ensures that whatever leaves
one element enters the other, irrespective of their steps. The Courant factor of `NodalDGTD` scales the limit of each element, which
is 1 to 1.8 times 2/(c μ) with the speed c = 1/√ε∞ and the largest eigenvalue μ of its lifted face mass matrix, as well as the limits
imposed by its poles and its layer.

The errors are close to those of [`RungeKutta`](@ref), as is the energy that a wave loses on a coarse mesh: 0.2 % per wavelength at
degree 3 with 2.7 elements per wavelength. The total of an [`EnergyLedger`](@ref) drifts more strongly, by 10⁻⁵ to 10⁻² of the largest
energy it contains, and less on finer meshes.

All media, sources, layers, monitors and magnets support local steps, with two exceptions. [`SheetFilmGSTC`](@ref) requires
`RungeKutta`, whereas a [`VolumetricFilm`](@ref) does not. A [`PointDipole`](@ref) has to lie outside dispersive media.
"""
struct ADER_LTS
    levels::Int
    overhead::Float64
    function ADER_LTS(; levels::Integer = 8, overhead::Real = 200)
        1 ≤ levels ≤ 16 || throw(ArgumentError("ADER_LTS takes 1 to 16 levels, not $levels"))
        0 ≤ overhead < Inf || throw(ArgumentError("the overhead of a level must be zero or more; got $overhead"))
        return new(levels, overhead)
    end
end

"""
    RefinementPolicy(; tolerance = 1e-2, halvings = 3, every = 4, amplitude = nothing, max_elements = nothing)

Adapts the mesh of a [`NodalDGTD`](@ref) to the fields, with small elements only where and for as long as the fields require them.
It has to be combined with `stepper = ADER_LTS()`.

In every element, the part of the fields that has the highest degree indicates how well the element resolves them. Every `every` longest steps, the
root mean square of this part is compared with √(A² + the mean square of the fields in the element), where A is the `amplitude`. If the ratio exceeds
`tolerance`, or will exceed it because of light arriving from a neighbouring element, the element is split, together with those required to keep the
mesh conforming. Elements that have not needed their size for half a period of the light are merged again. The part of degree N is approximately the
error that a polynomial of degree N - 1 would make, so the fields themselves are more accurate. With a tolerance of 1e-2, their errors relative to
exact solutions are 4e-4 to 2e-3 between two gold spheres 5 nm apart, and 1.3e-2 for a pulse that has travelled 25 wavelengths.

Refinement saves time if a short pulse crosses a long scene, and at sharp edges, where the field is unbounded and the mesher cannot predict which
elements have to be small. Around smooth curved metals, a [`GmshMesher`](@ref) already generates small elements, and a fixed mesh performs equally
well.

The mesh given to `NodalDGTD` is the coarsest one, and its edges are halved at most `halvings` times. It has to resolve the light far from small
structures, particularly in absorbing layers, which are not refined. A curved surface retains the shape given by the first mesh, so the
`curvature_grading` also has to match the required accuracy: for the two spheres 24 is sufficient, whereas with 16 the errors remain above 1e-3. Where
polynomials cannot represent the field, as at the edges of a metal, more `halvings` are advisable.

By default, `amplitude` (V/m) is the largest amplitude of the incident waves or, in their absence, the largest value of E and Z₀H in the initial
field. With a [`PointDipole`](@ref) it has to be specified.

The accepted mesh has at most `max_elements` elements. The old mesh is retained until the new one is complete.
On CUDA, the estimated array storage for both meshes has to fit into 90 % of the memory that was initially
free; this estimate excludes temporary allocations during a rebuild. If a proposed refinement exceeds either
limit, the tolerance is relaxed until the mesh fits. A coarsening that exceeds the memory limit is skipped.

Splitting preserves the represented field, whereas coarsening projects it onto a smaller basis. An [`EnergyLedger`](@ref) counts the resulting
decrease in stored energy as dissipation. On curved elements, quadrature can produce a small apparent increase. Reading fields and results does not
affect a run. A [`FieldTrace`](@ref) remains at its position, and faces on the surface of a [`FluxSpectrum`](@ref) or [`NearToFarMonitor`](@ref) are
not merged. For every change, the list `ws.refinement.history` of a workspace contains the step, the time and the numbers of elements.

Magnets that change, [`ModeSource`](@ref), [`SParameterMonitor`](@ref) and films specified with `film` are not yet
supported.
"""
struct RefinementPolicy
    tolerance::Float64
    halvings::Int
    every::Int
    amplitude::Union{Nothing,Float64}
    max_elements::Union{Nothing,Int}
    function RefinementPolicy(; tolerance::Real = 1e-2, halvings::Integer = 3, every::Integer = 4, amplitude = nothing,
                              max_elements::Union{Nothing,Integer} = nothing)
        0 < Float64(tolerance) < 1 || throw(ArgumentError("the tolerance of a RefinementPolicy must lie between 0 and 1 in Float64, got $tolerance"))
        1 ≤ halvings ≤ 8 || throw(ArgumentError("a RefinementPolicy halves edges 1 to 8 times, not $halvings"))
        every > 0 || throw(ArgumentError("RefinementPolicy every must be positive"))
        A = amplitude === nothing ? nothing : to_si(amplitude, ElectricField())
        A === nothing || 0 < A < Inf || throw(ArgumentError("the amplitude of a RefinementPolicy must be positive; got $amplitude"))
        max_elements === nothing || max_elements > 0 || throw(ArgumentError("max_elements must be positive"))
        return new(tolerance, halvings, every, A, max_elements)
    end
end

"""
    NodalDGTD(; mesh = GmshMesher(), degree = 4, courant = 0.9, boundary = :auto, film = nothing, stepper = RungeKutta(), refinement = nothing)

If `mesh` is omitted and Gmsh is loaded (`using Gmsh`), a conformal mesh is generated from
the model. A [`GmshMesher`](@ref) controls its grading.

Nodal discontinuous Galerkin time domain on `mesh`, which is a [`TriangleMesh`](@ref) for 2D scenes
(Eˣ, Eʸ, Hᶻ) or a [`TetrahedronMesh`](@ref) for 3D scenes (Eˣ, Eʸ, Eᶻ, Hˣ, Hʸ, Hᶻ). Each element
contains Lagrange polynomials of the given `degree`, and neighbours are coupled through the upwind
flux. Time advances with a fourth-order low-storage Runge–Kutta method. In 3D with
[`Float64Precision`](@ref), this is the fourteen-stage method of Niegemann, Diehl and Busch (2012),
whose larger stability region permits a step about four times longer on these spectra. In all other
cases it is the five-stage method of Carpenter and Kennedy (1994), whose small coefficients limit the
rounding errors of Float32 fields. Elements that touch a curved interface are curved (isoparametric)
and use energy-stable weight-adjusted mass inverses (WADG, Chan, Hewett and Warburton 2017).

The Courant factor scales an estimate of the Maxwell step, which is obtained from the
inscribed radii and the Lobatto spacing in 2D and from an Arnoldi iteration in 3D.
Dispersive media and absorbing layers can reduce this step in both dimensions, and the
preflight summary names the limiting mechanism. Convergence in time should be verified for
the observable of interest.

`boundary` determines the outer faces of the mesh: `:conductor` (a perfect electric
conductor), `:absorbing` (zero field outside, the first-order Silver–Müller condition) or
`:auto`, which is absorbing behind a [`CPML`](@ref) or [`SphericalPML`](@ref) and a
conductor elsewhere, for example at the side walls of a waveguide. Behind a layer, the
absorbing condition removes the part of the wave that crosses it, which a conductor would
reflect.

`film` determines how the thin films of the scene are treated: [`SheetFilmGSTC`](@ref)`()`
represents them as sheets, which need no element across their thickness, and
[`VolumetricFilm`](@ref)`(layers = 2)` uses layers of flat elements. By default, a film is
meshed like any other shape.

`stepper` = [`ADER_LTS`](@ref)`()` gives each element a time step that matches its size, which saves time if a few
elements are much smaller than the rest.

`refinement` = [`RefinementPolicy`](@ref)`()` adapts the mesh to the fields, with small elements only where and while they are needed.
"""
struct NodalDGTD{M<:DGGeometryMesh}
    mesh::M
    degree::Int
    courant::Float64
    boundary::Symbol
    film::Union{Nothing,SheetFilmGSTC,VolumetricFilm}
    stepper::Union{RungeKutta,ADER_LTS}
    refinement::Union{Nothing,RefinementPolicy}
    function NodalDGTD(mesh::M, degree::Integer, courant::Real, boundary::Symbol = :auto, film = nothing,
                       stepper = RungeKutta(), refinement = nothing) where {M<:DGGeometryMesh}
        boundary in (:auto, :absorbing, :conductor) ||
            throw(ArgumentError("boundary must be :auto, :absorbing or :conductor; got :$boundary"))
        film isa Union{Nothing,SheetFilmGSTC,VolumetricFilm} ||
            throw(ArgumentError("film must be SheetFilmGSTC(), VolumetricFilm() or nothing; got $film"))
        stepper isa Union{RungeKutta,ADER_LTS} ||
            throw(ArgumentError("stepper must be RungeKutta() or ADER_LTS(); got $stepper"))
        refinement isa Union{Nothing,RefinementPolicy} ||
            throw(ArgumentError("refinement must be a RefinementPolicy or nothing; got $refinement"))
        new{M}(mesh, Int(degree), checked_courant(courant), boundary, film, stepper, refinement)
    end
end
NodalDGTD(; mesh::DGGeometryMesh = GmshMesher(), degree::Integer = 4, courant = 0.9, boundary::Symbol = :auto, film = nothing,
          stepper = RungeKutta(), refinement = nothing) = NodalDGTD(mesh, Int(degree), Float64(courant), boundary, film, stepper, refinement)

"The same settings with another mesh."
with_mesh(s::NodalDGTD, mesh; film = s.film) = NodalDGTD(mesh, s.degree, s.courant, s.boundary, film, s.stepper, s.refinement)

"""
    medium_at(scene, p) -> Medium

The medium at the point `p` (m): that of the last shape added that contains it, or the
background.
"""
function medium_at(scene::Scene{N}, p::NTuple{N}) where {N}
    for shape in Iterators.reverse(scene.shapes)
        is_inside(shape, p) && return shape.medium
    end
    return scene.background
end

"""
    BlochHalo

How a mesh with a [`BlochPeriodic`](@ref) joins the ends of its axes (`dgtd/bloch.jl`): the ghost
elements behind the others in the field arrays hold the fields across such an end, one for each face there.
"""
struct BlochHalo
    exterior::Matrix{Int}          # as in the mesh, with the ghosts at the ends of the Bloch-periodic axes
    source::Matrix{Int}            # the node of the same copy at the other end, Nfp × ghosts
    twin::Vector{Int}              # how much further the node of the other copy is
    factor::Matrix{Float64}        # what the ghost takes of each of the two, 2 × ghosts
end

"""
    DGMesh

The mesh of a [`NodalDGTD`](@ref) workspace in internal units, with what every term needs:
node positions, media, connectivity and geometric factors. Straight elements carry one set
of factors; curved ones carry their factors at the quadrature points of the
[`ReferenceTriangle`](@ref).

- `x`, `y`: node positions, Np × K; field arrays hold `npad` ≥ Np nodes per element
  ([`padded_nodes`](@ref)), the extra ones staying zero;
- `medium`: index of each element's medium in `media` (sorted by name);
- `exterior`: for each face node, the linear index n + 3 npad (k′ − 1) of the matching node of
  the neighbouring element k′ in a (Np, 3, K) field array; on the outer boundary 0 for a
  conductor and −1 for an absorbing boundary;
- `rx, sx, ry, sy`, `J`: metric of each straight element; `nx`, `ny`, `fscale` = sJ/J of
  its faces (3 × K);
- `curved`: the curved elements; `curved_id[k]` is the position of element k among them, or 0;
- `Gq` (Nq × 4 × Kc): J rₓ, J sₓ, J r_y, J s_y at the volume points; `Wk` (Np × Np × Kc):
  the weight-adjusted inverse mass, M⁻¹ M₁/J; `nq` (2 × 3Nfq × Kc) and `sJq` (3Nfq × Kc):
  normals and length factors at the face points;
- `size`: the size r of each element used for the time step; `dt`;
- `centre` (2 × K): the mean position of the nodes of each element, which says on which side of a surface the element lies
  ([`element_centre`](@ref));
- `periodic`: the periodic axes, whose two ends `exterior` joins;
- `film`: the film elements ([`FilmMesh`](@ref)) of a model with [`SheetFilmGSTC`](@ref), or
  nothing. The film acts on the faces they join, where `exterior` holds the nodes themselves;
- `bloch`: with a [`BlochPeriodic`](@ref) the mesh holds two copies of the scene, one after the
  other, for the real and the imaginary part of the fields, and this [`BlochHalo`](@ref); else nothing;
- `part`: on several ranks, which part of the whole mesh this is ([`MeshPart`](@ref)). Ghost elements then stand behind the own ones.
"""
struct DGMesh <: AbstractDGMesh{2}
    ref::ReferenceTriangle
    mesh::TriangleMesh
    npad::Int
    x::Matrix{Float64}
    y::Matrix{Float64}
    medium::Vector{Int}
    media::Vector{Medium}
    exterior::Matrix{Int}
    rx::Vector{Float64}
    sx::Vector{Float64}
    ry::Vector{Float64}
    sy::Vector{Float64}
    J::Vector{Float64}
    nx::Matrix{Float64}
    ny::Matrix{Float64}
    fscale::Matrix{Float64}
    curved::Vector{Int}
    curved_id::Vector{Int}
    Gq::Array{Float64,3}
    Wk::Array{Float64,3}
    nq::Array{Float64,3}
    sJq::Matrix{Float64}
    size::Vector{Float64}
    centre::Matrix{Float64}
    dt_limit::Float64
    dt::Float64
    periodic::NTuple{2,Bool}
    film::Union{Nothing,FilmMesh}
    bloch::Union{Nothing,BlochHalo}
    part::Union{Nothing,MeshPart}
end

"The same mesh, or state of a term, with other values of the named fields."
remade(m::M; changes...) where {M} = M((get(changes, f, getfield(m, f)) for f in fieldnames(M))...)

"The same mesh with the measured limit `dt_limit` and the time step `dt` set."
with_time_step(m::AbstractDGMesh, dt_limit, dt) =
    remade(m; dt_limit = Float64(dt_limit), dt = Float64(dt), part = with_time_step(m.part, dt_limit, dt))
with_time_step(::Nothing, dt_limit, dt) = nothing
with_time_step(p::MeshPart, dt_limit, dt) = remade(p; whole = with_time_step(p.whole, dt_limit, dt))
with_film(m::AbstractDGMesh, film) = remade(m; film)

"""
    padded_nodes(Np)

The nodes per element in the field arrays: Np rounded up to a multiple of 8 (to 4 for
degree 1), so that loops over the nodes of an element fill whole SIMD vectors.
"""
padded_nodes(Np) = Np ≤ 4 ? 4 : 8cld(Np, 8)

nnodes(m::DGMesh) = size(m.x, 1)
ncomponents(::DGMesh) = 3

# Faces f = 1, 2, 3 join the vertices (1, 2), (2, 3), (1, 3) of a counterclockwise triangle.
const FACE_VERTICES = ((1, 2), (2, 3), (1, 3))

"""
    curved_edges(scene, mesh, owners, element_medium, joined) -> Dict(edge => circle)

The edges to bend: both ends on the circle (center, radius) of a 2D `Sphere` of the scene,
and the edge either on the boundary of the mesh or between two media. The edges `joined`
across a periodic axis or a film stay straight.
"""
function curved_edges(scene::Scene{2}, mesh::TriangleMesh, owners, element_medium, joined)
    circles = [(s.center, s.radius) for s in scene.shapes if s isa Sphere{2}]
    result = Dict{NTuple{2,Int},Tuple{NTuple{2,Float64},Float64}}()
    isempty(circles) && return result
    on_circle(p, (c, R)) = abs(hypot(p[1] - c[1], p[2] - c[2]) - R) ≤ 1e-8 * R
    for (edge, faces) in owners
        a, b = mesh.points[edge[1]], mesh.points[edge[2]]
        interface = length(faces) == 1 || element_medium[faces[1][1]] != element_medium[faces[2][1]]
        interface && !(edge in joined) || continue
        for circle in circles
            if on_circle(a, circle) && on_circle(b, circle)
                result[edge] = circle
                break
            end
        end
    end
    return result
end

"""
    element_nodes(ref, mesh, bent) -> (x, y, curved)

Node positions (m) of every element. An edge in `bent` follows its circle, and its shift
from the straight edge is blended into the element; the other edges stay straight.
"""
function element_nodes(ref::ReferenceTriangle, mesh::TriangleMesh, bent)
    r, s = ref.r, ref.s
    K, Np = length(mesh.triangles), length(r)
    λ = hcat(-(r .+ s) ./ 2, (1 .+ r) ./ 2, (1 .+ s) ./ 2)      # barycentric coordinates of the nodes
    x, y, curved = zeros(Np, K), zeros(Np, K), falses(K)
    for (k, t) in enumerate(mesh.triangles)
        v = [mesh.points[i] for i in t]
        x[:, k] = λ * first.(v)
        y[:, k] = λ * last.(v)
        for (a, b) in FACE_VERTICES
            circle = get(bent, minmax(t[a], t[b]), nothing)
            circle === nothing && continue
            (cx, cy), R = circle
            curved[k] = true
            θa = atan(v[a][2] - cy, v[a][1] - cx)
            Δθ = rem2pi(atan(v[b][2] - cy, v[b][1] - cx) - θa, RoundNearest)
            for n in 1:Np
                la, lb = λ[n, a], λ[n, b]
                la * lb < 1e-14 && continue
                ξ = lb - la
                θ, w = θa + Δθ * (1 + ξ) / 2, 4la * lb / (1 - ξ^2)
                x[n, k] += w * (cx + R * cos(θ) - ((1 - ξ) * v[a][1] + (1 + ξ) * v[b][1]) / 2)
                y[n, k] += w * (cy + R * sin(θ) - ((1 - ξ) * v[a][2] + (1 + ξ) * v[b][2]) / 2)
            end
        end
    end
    isnothing(mesh.tags) || blend_interior!(ref, curved, x, y)
    return x, y, curved
end

"The outward normal and the length factor of face f at a point, from the derivatives there."
function face_geometry(f, xr, xs, yr, ys)
    a, b = f == 1 ? (yr, -xr) : f == 2 ? (ys - yr, xr - xs) : (-ys, xs)
    l = hypot(a, b)
    return a / l, b / l, l
end

"""
    check_conforming(mesh, owners)

Refuse a hanging node: a point of the mesh inside an edge that only one triangle has. The
two sides of such an edge would not be coupled, and the edge would act as a conductor.
"""
function check_conforming(mesh::TriangleMesh, owners)
    boundary = [edge for (edge, faces) in owners if length(faces) == 1]
    corners = unique!(reduce(vcat, collect.(boundary); init = Int[]))
    p = mesh.points
    for (i, j) in boundary
        a, b = p[i], p[j]
        ex, ey = b[1] - a[1], b[2] - a[2]
        l2 = ex^2 + ey^2
        for v in corners
            (v == i || v == j) && continue
            dx, dy = p[v][1] - a[1], p[v][2] - a[2]
            along = dx * ex + dy * ey
            0 < along < l2 && abs(ex * dy - ey * dx) ≤ 1e-9 * l2 && throw(ArgumentError(
                "point $v lies on the edge between points $i and $j: the mesh has a hanging node and is not conforming"))
        end
    end
    return nothing
end

"""
    dg_mesh(scene, settings, units; periodic = (false, false)) -> DGMesh

Build the elements of `settings.mesh` in internal units: nodes (curved where edges lie on
circles), media, neighbours (across the `periodic` axes too) and geometric factors, and the
time step. With `settings.film = SheetFilmGSTC()`, add the film elements ([`film_mesh!`](@ref)).
"""
function dg_mesh(scene::Scene{2}, settings::NodalDGTD, units::OpticalUnits; periodic::NTuple{2,Bool} = (false, false))
    layers = film_layers(scene, settings.film)
    scene = with_images(scene, periodic)
    mesh, ref = settings.mesh, ReferenceTriangle(settings.degree)
    K, Np, Nfp = length(mesh.triangles), nnodes(ref), nface_nodes(ref)
    npad = padded_nodes(Np)
    L = scene.size
    for (i, p) in enumerate(mesh.points)
        all(-1e-9 * L[a] ≤ p[a] ≤ (1 + 1e-9) * L[a] for a in 1:2) || throw(ArgumentError(
            "mesh point $i at $(p) m lies outside the scene, which spans 0 ≤ x ≤ $(L[1]) m and 0 ≤ y ≤ $(L[2]) m"))
    end
    owners = Dict{NTuple{2,Int},Vector{NTuple{2,Int}}}()
    for (k, t) in enumerate(mesh.triangles), (f, (a, b)) in enumerate(FACE_VERTICES)
        push!(get!(() -> NTuple{2,Int}[], owners, minmax(t[a], t[b])), (k, f))
    end
    for (edge, faces) in owners
        length(faces) ≤ 2 || throw(ArgumentError("the edge between points $(edge[1]) and $(edge[2]) belongs to $(length(faces)) triangles"))
    end
    check_face_sides(mesh.points, mesh.triangles, owners)
    check_conforming(mesh, owners)
    wrapped = periodic_faces(mesh.points, owners, L, periodic)
    sheets = film_faces(mesh.points, mesh.triangles, owners, layers, L, mesh.tags)
    joined = Set(edge for (low, high, _) in [wrapped; sheets] for edge in (low, high))

    # Media, from the straight centroid; checked below at the quadrature points.
    names = Dict{String,Medium}()
    element_medium = element_media(scene, mesh.points, mesh.triangles, mesh.tags)
    isnothing(mesh.tags) || check_facet_tags(mesh.tags, owners)
    for m in element_medium
        haskey(names, m.name) && names[m.name] != m && throw(ArgumentError("two different media are named \"$(m.name)\""))
        names[m.name] = m
    end
    media = sort!(collect(values(names)); by = m -> m.name)
    medium = [findfirst(==(m), media) for m in element_medium]

    bent = curved_edges(scene, mesh, owners, element_medium, joined)
    x_si, y_si, is_curved = element_nodes(ref, mesh, bent)
    x, y = internal.(Ref(units), x_si, Ref(Length())), internal.(Ref(units), y_si, Ref(Length()))

    # Neighbours: match the face nodes of the two elements by position.
    exterior = zeros(Int, 3Nfp, K)
    tol = 1e-9 * max(L...) / unit_scale(units, Length())
    function connect!((k, f), (k2, f2), shift)       # `shift` leads from face f of k to face f2 of k2
        for i in 1:Nfp
            n = ref.face_nodes[i, f]
            px, py = x[n, k] + shift[1], y[n, k] + shift[2]
            d, j = findmin(m -> hypot(x[m, k2] - px, y[m, k2] - py), ref.face_nodes[:, f2])
            d < tol || error("the nodes of the face shared by triangles $k and $k2 do not match")
            exterior[(f-1)*Nfp+i, k] = ref.face_nodes[j, f2] + 3npad * (k2 - 1)
        end
    end
    for faces in values(owners)
        length(faces) == 2 || continue
        connect!(faces[1], faces[2], (0.0, 0.0))
        connect!(faces[2], faces[1], (0.0, 0.0))
    end
    for (low, high, a) in wrapped
        shift = Base.setindex((0.0, 0.0), internal(units, L[a], Length()), a)
        connect!(only(owners[low]), only(owners[high]), shift)
        connect!(only(owners[high]), only(owners[low]), .-shift)
    end

    factors = element_factors(ref, x, y, is_curved)

    # Each element must hold one medium: check the medium at its volume points.
    for k in 1:K
        X, Y = ref.Vq * x_si[:, k], ref.Vq * y_si[:, k]
        for q in eachindex(X)
            m = medium_at(scene, (X[q], Y[q]))
            m == media[medium[k]] || throw(ArgumentError(
                "triangle $k lies partly in $(media[medium[k]]) and partly in $m: the mesh must follow the interfaces"))
        end
    end

    ε_min = minimum(m.eps_inf for m in media)
    limit = triangle_step_factor(ref.N) * minimum(factors.size) * sqrt(min(1.0, ε_min))
    m = DGMesh(ref, mesh, npad, x, y, medium, media, exterior, factors..., mean_positions(ref, (x, y)),
               limit, settings.courant * limit, periodic, nothing, nothing, nothing)
    isempty(sheets) && return m
    return with_film(m, film_mesh!(m, scene, layers, sheets, owners, units))
end

"""
    triangle_step_factor(N) -> C

The stable step of the five-stage method on triangles of degree N, over the smallest inscribed radius: 2/3 of the first gap between
the Lobatto points, and 0.7 and 0.8 times this at degrees 1 and 2. The eigenvalues of the whole operator, on regular and irregular meshes
of degree 1 to 6, allow at least this step, and 0.987 of it for flat triangles of 1:60. The default `courant = 0.9` leaves 9 % or more.
"""
function triangle_step_factor(N)
    lobatto = lobatto_points(N)
    return 2 / 3 * (lobatto[2] - lobatto[1]) * (N == 1 ? 0.7 : N == 2 ? 0.8 : 1.0)
end

"The mean position of the nodes of each element, D × K."
mean_positions(ref, x) = [sum(@view xa[:, k]) / nnodes(ref) for xa in x, k in axes(first(x), 2)]

"""
    element_factors(ref::ReferenceTriangle, x, y, is_curved) -> NamedTuple

The geometric factors of triangles with nodes at `x`, `y`, straight or curved: the fields `rx` to `size` of a [`DGMesh`](@ref), in their order.
"""
function element_factors(ref::ReferenceTriangle, x, y, is_curved)
    K, Np = size(x, 2), nnodes(ref)
    xr, xs, yr, ys = ref.Dr * x, ref.Ds * x, ref.Dr * y, ref.Ds * y
    Jn = @. xr * ys - xs * yr
    curved = findall(is_curved)
    curved_id = zeros(Int, K)
    curved_id[curved] = eachindex(curved)
    Nq, Nfq = length(ref.wq), length(ref.tf)
    rx, sx, ry, sy, J = zeros(K), zeros(K), zeros(K), zeros(K), zeros(K)
    nx, ny, fscale = zeros(3, K), zeros(3, K), zeros(3, K)
    Gq, Wk = zeros(Nq, 4, length(curved)), zeros(Np, Np, length(curved))
    nq, sJq = zeros(2, 3Nfq, length(curved)), zeros(3Nfq, length(curved))
    sizes = zeros(K)
    # Derivatives at the face points of the reference triangle, for curved faces.
    face_r = [f == 1 ? t : f == 2 ? -t : -1.0 for f in 1:3 for t in ref.tf]
    face_s = [f == 1 ? -1.0 : t for f in 1:3 for t in ref.tf]
    Vfaces = interpolation_matrix(ref, face_r, face_s)
    Dfr, Dfs = Vfaces * ref.Dr, Vfaces * ref.Ds
    for k in 1:K
        if !is_curved[k]
            minimum(view(Jn, :, k)) > 0 || throw(ArgumentError("triangle $k is inverted"))
            j = Jn[1, k]
            rx[k], sx[k], ry[k], sy[k], J[k] = ys[1, k] / j, -yr[1, k] / j, -xs[1, k] / j, xr[1, k] / j, j
            perimeter = 0.0
            for f in 1:3
                n1 = ref.face_nodes[1, f]
                a, b, l = face_geometry(f, xr[n1, k], xs[n1, k], yr[n1, k], ys[n1, k])
                nx[f, k], ny[f, k], fscale[f, k] = a, b, l / j
                perimeter += l
            end
            sizes[k] = 2j / perimeter
            continue
        end
        c = curved_id[k]
        Xr, Xs, Yr, Ys = ref.VqDr * x[:, k], ref.VqDs * x[:, k], ref.VqDr * y[:, k], ref.VqDs * y[:, k]
        Jq = @. Xr * Ys - Xs * Yr
        minimum(Jq) > 0 || throw(ArgumentError("curved triangle $k is inverted: make the mesh finer along the circle"))
        Gq[:, 1, c], Gq[:, 2, c], Gq[:, 3, c], Gq[:, 4, c] = Ys, -Yr, -Xs, Xr
        Wk[:, :, c] = ref.Pq * (ref.Vq ./ Jq)
        fxr, fxs, fyr, fys = Dfr * x[:, k], Dfs * x[:, k], Dfr * y[:, k], Dfs * y[:, k]
        longest = 0.0
        for f in 1:3
            longest_f = 0.0
            for i in 1:Nfq
                q = (f - 1) * Nfq + i
                fxr[q] * fys[q] - fxs[q] * fyr[q] > 0 || throw(ArgumentError(
                    "curved triangle $k is inverted on face $f: make the mesh finer along the circle"))
                a, b, l = face_geometry(f, fxr[q], fxs[q], fyr[q], fys[q])
                nq[1, q, c], nq[2, q, c], sJq[q, c] = a, b, l
                longest_f = max(longest_f, l)
            end
            longest += longest_f
        end
        sizes[k] = 2minimum(Jq) / longest
    end
    return (; rx, sx, ry, sy, J, nx, ny, fscale, curved, curved_id, Gq, Wk, nq, sJq, size = sizes)
end

"""
    mass_matrix(m::DGMesh, k)

The mass matrix of element k that measures the discrete energy: J M for a straight
element, M (M₁/J)⁻¹ M = M Wₖ⁻¹ for a curved one (weight-adjusted).
"""
mass_matrix(m::DGMesh, k) = m.curved_id[k] == 0 ? m.J[k] * m.ref.mass : m.ref.mass / m.Wk[:, :, m.curved_id[k]]
