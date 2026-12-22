# Stop 2.4: meshes that follow the surfaces of sources and monitors, periodic cells, and the
# scattering of a cylinder on an automatic mesh.

"A shape that the mesher does not know."
struct Blob <: MP.Shape
    medium::Medium
end
MP.shape_dimension(::Blob) = 2
MP.bounds(::Blob, ::Val{2}) = (0.0, 0.0), (1e-6, 1e-6)

@testset "Stop 2.4 sources, monitors and periodic cells" begin
    flux(; kwargs...) = FluxSpectrum(; wavelengths = [600e-9], kwargs...)
    pulse(; kwargs...) = PlaneWavePulse(; wavelength = 600e-9, duration = 4e-15, position = 0.35e-6, kwargs...)

    @testset "The mesh follows every surface" begin
        for d in (2, 3)
            L, c = 1e-6, ntuple(_ -> 0.5e-6, d)
            cube(a) = (c .- a, c .+ a)
            on_box(a) = p -> maximum(abs, p .- c) ≈ a
            on_ball(r) = p -> hypot((p .- c)...) ≈ r
            monitors = (plane = flux(position = 0.9e-6), box = flux(box = cube(0.3e-6)), ball = flux(sphere = (c, 0.25e-6)),
                        ledger = EnergyLedger(box = cube(0.35e-6)), whole = EnergyLedger())
            m = model(Scene(size = ntuple(_ -> L, d)); monitors, sources = (pulse(box = cube(0.2e-6)),))
            mesh = generate_mesh(m, GmshMesher(h_max = 0.2e-6))
            facets, points = mesh.tags.facets, mesh.points
            for (name, on) in ("source/2" => on_box(0.2e-6), "monitor/plane" => p -> p[1] ≈ 0.9e-6, "monitor/box" => on_box(0.3e-6),
                               "monitor/ball" => on_ball(0.25e-6), "monitor/ledger" => on_box(0.35e-6))
                @test !isempty(facets[name])
                @test all(on(points[v]) for facet in facets[name] for v in facet)
            end
            @test !haskey(facets, "monitor/whole")
            g = assemble(m.scene, mesh; degree = 2)
            # The regions of the monitors are the solids themselves.
            units = OpticalUnits()
            volume(inside) = sum(sum(MP.mass_matrix(g, k)) for k in findall(inside))
            @test volume(MP.inside_box(g, units, cube(0.3e-6))) ≈ 0.6^d
            @test length(MP.surface_faces(g, MP.inside_box(g, units, cube(0.3e-6)))) == length(facets["monitor/box"])
        end
    end

    @testset "Shapes across the ends of a periodic cell" begin
        glass4 = Medium("glass"; eps_inf = 4.0)
        # A row of rods under a plane wave along x: where the cell is cut makes no difference.
        a = 0.4e-6
        spectra = map((0.5a, 0.0, 0.2a)) do y
            s = Scene(size = (2.4e-6, a)) do s
                add!(s, Sphere(glass4; center = (1.2e-6, y), radius = 0.1e-6))
            end
            m = model(s; sources = (pulse(position = 0.7e-6),), boundaries = (Periodic(:y), CPML(thickness = 0.4e-6)),
                      monitors = (r = FluxSpectrum(position = 0.6e-6, wavelengths = [600e-9, 700e-9], field_domain = :scattered),
                                  t = FluxSpectrum(position = 1.8e-6, wavelengths = [600e-9, 700e-9]),
                                  probe = FieldTrace(position = (1.5e-6, 0.0), component = :Ey)))
            ws = discretize(m, NodalDGTD(mesh = GmshMesher(h_max = 80e-9, curvature_grading = 24), degree = 3); verbose = false)
            r = solve!(ws; tstop = 50e-15)
            [-r.r.flux; r.t.flux]
        end
        for s in spectra[2:3]
            @test s ≈ spectra[1] rtol = 2e-4
        end
        # A sphere at the corner of a square lattice keeps its volume, and no outer face is left across x and y.
        c, R = (0.0, 0.0, 0.5e-6), 0.15e-6
        s = Scene(size = (0.5e-6, 0.5e-6, 1.0e-6)) do s
            add!(s, Sphere(glass4; center = c, radius = R))
        end
        boundaries = (Periodic(:x, :y),)
        mesh = generate_mesh(model(s; boundaries), GmshMesher(h_max = 0.12e-6, curvature_grading = 24); degree = 3)
        g = MP.dg_mesh(s, NodalDGTD(; mesh, degree = 3), OpticalUnits(); periodic = (true, true, false))
        @test sum(sum(MP.mass_matrix(g, k)) for k in eachindex(g.medium) if g.medium[k] == mesh.tags.regions[k] && g.media[g.medium[k]].name == "glass") ≈
              4π / 3 * 0.15^3 rtol = 1e-3
        outer = [(k, f) for k in 1:MP.nelements(g) for f in 1:4 if MP.neighbour(g, k, f) ≤ 0]
        @test all(((k, f),) -> all(z -> abs(z) < 1e-9 || abs(z - 1) < 1e-9, g.z[g.ref.face_nodes[:, f], k]), outer)
        # A box that touches one end only would need different meshes at the two ends.
        half = flux(box = ((0.1e-6, 0.0, 0.2e-6), (0.4e-6, 0.3e-6, 0.8e-6)))
        @test_throws "differ" generate_mesh(model(s; boundaries, monitors = (; half)))
    end

    @testset "Scattering and absorption of a cylinder" begin
        wavelengths, L, c = [600e-9, 700e-9, 800e-9], 1.4e-6, (0.7e-6, 0.7e-6)
        box(a) = (c .- a, c .+ a)
        source = PlaneWavePulse(wavelength = 700e-9, duration = 5e-15, position = c[1], box = box(0.15e-6))
        for (medium, R) in ((Medium("rod"; eps_inf = 4.0), 100e-9), (gold_cp(), 50e-9))
            s = Scene(size = (L, L)) do s
                add!(s, Sphere(medium; center = c, radius = R))
            end
            m = MaxwellModel(s; terms = (LinearMaxwell(), DispersivePoles()), sources = (source,), boundaries = (CPML(thickness = 0.4e-6),),
                             monitors = (scattered = FluxSpectrum(; box = box(0.2e-6), wavelengths, field_domain = :scattered),
                                         absorbed = FluxSpectrum(; sphere = (c, 0.12e-6), wavelengths)))
            ws = discretize(m, NodalDGTD(mesh = GmshMesher(h_max = 100e-9, curvature_grading = 16), degree = 3); verbose = false)
            r = solve!(ws; tstop = 70e-15)
            exact = [cylinder_widths(permittivity(medium, 2π * c0 / λ), R, λ) for λ in wavelengths]
            incident = [pulse_spectrum(source, λ) for λ in wavelengths]
            scattering, absorption = r.scattered.flux ./ incident, -r.absorbed.flux ./ incident
            @test scattering ≈ [w.scattering for w in exact] rtol = 1e-3
            @test maximum(abs.(absorption .- [w.absorption for w in exact])) < 1e-3 * maximum(scattering)
        end
    end

    @testset "A shape without a drawing" begin
        s = Scene(size = (1e-6, 1e-6))
        add!(s, Blob(glass))
        @test_throws "cannot draw a Blob" generate_mesh(model(s))
    end
end
