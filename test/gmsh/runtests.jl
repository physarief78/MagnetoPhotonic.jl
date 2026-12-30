using MagnetoPhotonic, Test
import Gmsh: gmsh
const MP = MagnetoPhotonic
include("../setup.jl")
include("../dg_meshes.jl")
include("../reference/cylinder.jl")
include("../reference/slab_rt.jl")
include("../reference/guide.jl")
include("../reference/layered_guide.jl")
include("../reference/fibre.jl")
const glass = Medium("glass"; eps_inf = 2.25)
model(scene; kwargs...) = MaxwellModel(scene; terms = (LinearMaxwell(),), kwargs...)
assemble(scene, mesh; degree = 3) = MP.dg_mesh(scene, NodalDGTD(; mesh, degree), OpticalUnits())

function smallest_angle(points, cell)
    a, b, c = (points[v] for v in cell)
    angle(p, q, r) = acosd(clamp(sum((q .- p) .* (r .- p)) / hypot((q .- p)...) / hypot((r .- p)...), -1, 1))
    return min(angle(a, b, c), angle(b, c, a), angle(c, a, b))
end

@testset "Stop 2.3 automatic meshing" begin
    @testset "Options and isolation" begin
        @test_throws ArgumentError GmshMesher(h_min = 2e-6, h_max = 1e-6)
        @test_throws ArgumentError GmshMesher(curvature_grading = -1)
        @test_throws ArgumentError GmshMesher(growth = 0)
        @test_throws ArgumentError GmshMesher(h_media = glass => 0.0)
        @test_throws ArgumentError GmshMesher(h_min = 2e-7, h_media = (glass => 1e-7,))
        @test_throws ArgumentError generate_mesh(model(Scene(size = 1e-6)))
        gmsh.initialize(String[], false)
        try
            gmsh.model.add("existing")
            gmsh.model.occ.addPoint(1.0, 0.0, 0.0)
            gmsh.model.occ.synchronize()
            gmsh.option.setNumber("Mesh.MeshSizeMax", 33.0)
            generate_mesh(model(Scene(size = (1e-6, 1e-6))))
            @test_throws ArgumentError generate_mesh(model(Scene(size = (1e-6, 1e-6));
                boundaries = (CPML(thickness = 0.6e-6),)))
            @test gmsh.model.getCurrent() == "existing"
            @test length(gmsh.model.getEntities(0)) == 1
            @test gmsh.option.getNumber("Mesh.MeshSizeMax") == 33.0
        finally
            gmsh.finalize()
        end
    end

    @testset "Clipping, precedence, physical tags and SI round trip" begin
        s = Scene(size = (1e-6, 1e-6)) do s
            add!(s, Slab(glass; from = -1e-6, to = 0.55e-6))
            add!(s, Box(vacuum; from = (0.3e-6, 0.4e-6), to = (0.7e-6, 0.6e-6)))
        end
        mktempdir() do dir
            save = joinpath(dir, "device.msh")
            m = generate_mesh(model(s); save)
            copy = read_msh(save)
            @test m.tags.names == copy.tags.names == Dict(1 => "glass", 2 => "vacuum")
            @test m.tags.regions == copy.tags.regions
            @test haskey(copy.tags.facets, "interface/1/2")
            @test copy.tags.facet_ids == m.tags.facet_ids
            push!(m.tags.facets["outer"], first(m.tags.facets["interface/1/2"]))
            @test_throws ArgumentError assemble(s, m)
            @test maximum(first, copy.points) ≈ 1e-6
            g = assemble(s, copy)
            @test g.medium == copy.tags.regions
            @test sum(2g.J[k] for k in eachindex(g.medium) if g.medium[k] == 1) ≈ 0.5
            wrong = read_msh(save; regions = Dict(1 => "air"))
            @test_throws ArgumentError assemble(s, wrong)
        end
    end

    @testset "Source, trace and automatic discretization" begin
        s = Scene(size = (1e-6, 1e-6))
        pulse = PlaneWavePulse(wavelength = 0.6e-6, duration = 1e-15, position = 0.2e-6,
                               box = ((0.2e-6, 0.2e-6), (0.8e-6, 0.8e-6)))
        p = (0.375e-6, 0.44e-6)
        trace = FieldTrace(position = p, component = :Ey)
        m = model(s; sources = (pulse,), monitors = (probe = trace,))
        mesh = generate_mesh(m)
        @test !isempty(mesh.tags.facets["source/2"])
        @test any(v -> all(isapprox.(p, v)), mesh.points)
        ws = discretize(m, NodalDGTD(degree = 2); verbose = false)
        step!(ws)
        @test ws.n == 1
        @test all(isfinite, ws.q)
    end

    @testset "Curved interfaces, harmonic interiors and positive metrics" begin
        for kind in (:disk, :sphere, :cylinder)
            d = kind == :disk ? 2 : 3
            s = Scene(size = ntuple(_ -> 1e-6, d))
            c = s.size ./ 2
            shape = kind == :cylinder ? Cylinder(glass; center = c, radius = 0.22e-6, axis = :y) :
                                       Sphere(glass; center = c, radius = 0.22e-6)
            add!(s, shape)
            mesh = generate_mesh(model(s), GmshMesher(h_max = 0.21e-6))
            g = assemble(s, mesh; degree = 4)
            @test !isempty(g.curved)
            @test all(>(0), g.size)
            @test g.medium == mesh.tags.regions
            d == 3 && @test all(>(0), g.invJq)
            measure = sum(sum(MP.mass_matrix(g, k)) for k in eachindex(g.medium) if g.medium[k] == 1)
            exact = kind == :sphere ? 4π * 0.22^3 / 3 : π * 0.22^2
            @test measure ≈ exact rtol = 1e-4
        end
    end

    @testset "Sizes grow gradually from a curved interface" begin
        R, n, h_max = 0.075e-6, 96, 0.1e-6
        for d in (2, 3)
            s = Scene(size = ntuple(_ -> 0.8e-6, d))
            add!(s, Sphere(glass; center = s.size ./ 2, radius = R))
            grading = d == 2 ? n : n ÷ 2
            mesh = generate_mesh(model(s), GmshMesher(; h_max, curvature_grading = grading))
            cells = d == 2 ? mesh.triangles : mesh.tetrahedra
            excess = maximum(cells) do cell
                p = [mesh.points[v] for v in cell]
                centroid = reduce(.+, p) ./ (d + 1)
                far = abs(sqrt(sum(abs2, centroid .- s.size ./ 2)) - R)
                edge = maximum(sqrt(sum(abs2, a .- b)) for a in p for b in p)
                edge / min(h_max, 2π * R / grading + 0.3 * far)
            end
            @test excess < 3.5         # a longest edge is up to 3 times the target
            d == 2 && @test minimum(smallest_angle(mesh.points, t) for t in cells) > 20
        end
    end

    @testset "Sizes of single media" begin
        h_max, h, growth = 0.3e-6, 0.06e-6, 0.3
        for d in (2, 3)
            s = Scene(size = (0.5e-6, ntuple(_ -> 1.2e-6, d - 1)...))
            from, to = (0.0, ntuple(_ -> 0.5e-6, d - 1)...), (0.5e-6, ntuple(_ -> 0.7e-6, d - 1)...)
            add!(s, Box(glass; from, to))
            sized(h_media) = generate_mesh(model(s), GmshMesher(; h_max, h_media, growth))
            mesh, coarse = sized((glass => h,)), sized(())
            cells(m) = d == 2 ? m.triangles : m.tetrahedra
            edges(m, cell) = (sqrt(sum(abs2, m.points[a] .- m.points[b])) for (i, a) in enumerate(cell) for b in cell[i+1:end])
            away(m, cell) = begin                               # the distance of the centroid from the core
                p = reduce(.+, (m.points[v] for v in cell)) ./ (d + 1)
                sqrt(sum(abs2, max.(from .- p, p .- to, 0.0)))
            end
            excess = maximum(maximum(edges(mesh, c)) / min(h_max, h + growth * away(mesh, c)) for c in cells(mesh))
            @test excess < 3
            inside = [sum(edges(mesh, c)) / binomial(d + 1, 2) for c in cells(mesh) if away(mesh, c) == 0]
            @test 0.7h < sum(inside) / length(inside) < 1.3h
            far = [sum(edges(mesh, c)) / binomial(d + 1, 2) for c in cells(mesh) if away(mesh, c) > 0.3e-6]
            @test sum(far) / length(far) > 2h                   # the rest stays coarse
            fine = generate_mesh(model(s), GmshMesher(; h_max = h))
            @test length(cells(coarse)) < length(cells(mesh)) < length(cells(fine)) / (d == 2 ? 2 : 4)
            @test all(>(0), assemble(s, mesh).J)
            @test sized(glass => h).points == mesh.points       # a single pair also works
            @test_throws ArgumentError sized((Medium("nowhere"; eps_inf = 3.0) => h,))
        end
        # Beside a curved wall and an absorbing layer the smallest of the targets counts.
        s = Scene(size = (1.6e-6, 1.6e-6))
        add!(s, Sphere(glass; center = (0.8e-6, 0.8e-6), radius = 0.2e-6))
        m = model(s; boundaries = (CPML(thickness = 0.3e-6),))
        count(; kwargs...) = length(generate_mesh(m, GmshMesher(; h_max = 0.2e-6, kwargs...)).triangles)
        @test count(h_media = (glass => 0.5e-6,)) == count()
        @test count(h_media = (glass => 0.01e-6,)) > 1.5count()
    end

    @testset "Default curvature grading by dimension" begin
        for (d, n) in ((2, 64), (3, 48))
            s = Scene(size = ntuple(_ -> 1e-6, d))
            add!(s, Sphere(glass; center = s.size ./ 2, radius = 0.22e-6))
            points(; kwargs...) = generate_mesh(model(s), GmshMesher(; kwargs...)).points
            @test points() == points(curvature_grading = n)
            @test points() != points(curvature_grading = 112 - n)
        end
    end

    @testset "Spherical domain keeps a faceted outer boundary" begin
        s = Scene(size = ntuple(_ -> 1.8e-6, 3))
        c = s.size ./ 2
        add!(s, Sphere(glass; center = c, radius = 0.1e-6))
        layer = SphericalPML(center = c, inner_radius = 0.45e-6, outer_radius = 0.8e-6)
        pulse = PlaneWavePulse(wavelength = 0.55e-6, duration = 4e-15, position = c[1],
                               sphere = (c, 0.35e-6))
        p = (1.05e-6, 0.95e-6, 0.93e-6)
        m = model(s; sources = (pulse,), boundaries = (layer,),
                  monitors = (probe = FieldTrace(position = p, component = :Ey),))
        mesh = generate_mesh(m)
        @test any(v -> all(isapprox.(p, v)), mesh.points)
        ws = discretize(m, NodalDGTD(; mesh); verbose = false)
        r(k) = maximum(sqrt(sum(abs2, mesh.points[v] .- c)) for v in mesh.tetrahedra[k])
        @test !isempty(ws.mesh.curved)
        @test maximum(r, ws.mesh.curved) < 0.45e-6
        step!(ws)
        @test all(isfinite, ws.q)
    end

    @testset "Two same-medium particles and a masked particle" begin
        s = Scene(size = (1e-6, 1e-6))
        for x in (0.2e-6, 0.5e-6, 0.8e-6)
            add!(s, Sphere(glass; center = (x, 0.5e-6), radius = 10e-9))
        end
        add!(s, Slab(vacuum; from = 0.4e-6, to = 0.6e-6))
        g = assemble(s, generate_mesh(model(s)))
        area = sum(sum(MP.mass_matrix(g, k)) for k in eachindex(g.medium) if g.medium[k] == 1)
        @test area ≈ 2π * 0.01^2 rtol = 1e-4
        @test any(k -> g.medium[k] == 1 && g.x[1,k] < 0.4, eachindex(g.medium))
        @test any(k -> g.medium[k] == 1 && g.x[1,k] > 0.6, eachindex(g.medium))
    end

    @testset "Layer grading with a through-going dielectric" begin
        s = Scene(size = (1e-6, 1e-6))
        add!(s, Slab(glass; from = 0.4e-6, to = 0.6e-6, axis = :y))
        m = model(s; boundaries = (CPML(thickness = 0.32e-6, axes = (:x,)),))
        ws = @test_logs min_level=Base.CoreLogging.Warn discretize(m,
            NodalDGTD(mesh = GmshMesher(h_max = 0.21e-6), degree = 3); verbose = false)
        @test length(ws.mesh.media) == 2
        @test any(<(0), ws.mesh.exterior)
        @test_throws ArgumentError generate_mesh(m, GmshMesher(h_min = 0.1e-6); degree = 3)
    end
end

include("monitors.jl")
include("films.jl")
include("ports.jl")
include("polygons.jl")
include("guide.jl")
include("oblique.jl")
include("shape_design.jl")
include("convergence.jl")
include("external.jl")
include("hybrid.jl")
