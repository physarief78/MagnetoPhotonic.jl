# Stop 3.3: waves at an angle, Bloch-periodic cells and far fields on automatic meshes.

@testset "Stop 3.3 waves at an angle, cells and far fields" begin
    at_angle(φ) = (cosd(φ), sind(φ))
    ring(n) = [at_angle(φ) for φ in range(0, 360; length = n + 1)[1:end-1]]
    rod = Medium("rod"; eps_inf = 4.0)

    @testset "The mesh follows the surfaces" begin
        for d in (2, 3)
            c = ntuple(_ -> 0.5e-6, d)
            cube(a) = (c .- a, c .+ a)
            wave = PlaneWave(wavelength = 600e-9, duration = 4e-15, direction = (1, 0.5, 0.2)[1:d], polarization = :y)
            m = model(Scene(size = 2 .* c); sources = (HuygensSurfaceSource(wave; box = cube(0.2e-6)),),
                      monitors = (box = NearToFarMonitor(box = cube(0.3e-6), wavelengths = [600e-9], directions = :x),
                                  plane = NearToFarMonitor(position = 0.9e-6, wavelengths = [600e-9])))
            mesh = generate_mesh(m, GmshMesher(h_max = 0.2e-6))
            for (name, on) in ("source/2" => p -> maximum(abs, p .- c) ≈ 0.2e-6, "monitor/box" => p -> maximum(abs, p .- c) ≈ 0.3e-6,
                               "monitor/plane" => p -> p[1] ≈ 0.9e-6)
                @test !isempty(mesh.tags.facets[name])
                @test all(on(mesh.points[v]) for facet in mesh.tags.facets[name] for v in facet)
            end
        end
    end

    @testset "A cylinder lit at 30°, in every direction" begin
        # The complex far field against the exact series, for a dielectric and a metal.
        L, R, λs = 1.5e-6, 0.15e-6, [600e-9, 750e-9]
        c, square = (L / 2, L / 2), b -> ((L / 2 - b, L / 2 - b), (L / 2 + b, L / 2 + b))
        wave = PlaneWave(wavelength = 660e-9, duration = 4e-15, direction = at_angle(30), polarization = :y, delay = 24e-15, origin = c)
        for medium in (rod, Medium("metal"; eps_inf = 2.0, poles = (Drude(omega_p = 6e15, gamma = 5e14),)))
            scene = Scene(size = (L, L)) do s
                add!(s, Sphere(medium; center = c, radius = R))
            end
            m = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()), sources = (HuygensSurfaceSource(wave; box = square(0.22e-6)),), boundaries = (CPML(thickness = 0.4e-6),),
                             monitors = (; far = NearToFarMonitor(; box = square(0.3e-6), wavelengths = λs, directions = ring(36), field_domain = :scattered)))
            (; far) = solve!(discretize(m, NodalDGTD(mesh = GmshMesher(h_max = 150e-9, curvature_grading = 16), degree = 4); backend = BACKEND, verbose = false); tstop = 90e-15)
            for (w, λ) in enumerate(λs)
                k, s = 2π / λ, cylinder_coefficients(permittivity(medium, 2π * c0 / λ), R, λ)
                incident = sqrt(incident_spectrum(wave, [λ])[1] * MP.Z₀) * cis(2π * c0 / λ * wave.delay)
                exact = map(far.directions) do d
                    φ = atan(d[2], d[1]) - deg2rad(30)
                    incident * sqrt(2 / (π * k)) * cispi(-1 / 4) * (s[1] + 2sum(s[n+1] * cos(n * φ) for n in 1:length(s)-1)) * cis(-k * (d[1] + d[2]) * L / 2)
                end
                along = [-far.directions[i][2] * far.E[1, i, w] + far.directions[i][1] * far.E[2, i, w] for i in eachindex(far.directions)]
                error = maximum(abs, along .- exact) / maximum(abs, exact)
                @info "far field of a cylinder of $(medium.name) at $(λ * 1e9) nm: error $error"
                @test error < 1e-3
            end
        end
    end

    @testset "A row of rods in a Bloch-periodic cell" begin
        # Where the cell is cut makes no difference, and the ledger stays constant.
        a, wave = 0.7e-6, PlaneWave(wavelength = 600e-9, duration = 8e-15, direction = at_angle(25), polarization = :y)
        runs = map((0.5a, 0.0)) do y
            scene = Scene(size = (2.0e-6, a)) do s
                add!(s, Sphere(rod; center = (1.0e-6, y), radius = 0.1e-6))
            end
            orders(position; kw...) = NearToFarMonitor(; position, wavelengths = [580e-9, 620e-9], orders = [0, -1], kw...)
            m = model(scene; sources = (HuygensSurfaceSource(wave; position = 0.6e-6),), boundaries = (CPML(thickness = 0.4e-6, reflection = 1e-6), BlochPeriodic(wave, :y)),
                      monitors = (r = orders(0.5e-6; field_domain = :scattered), t = orders(1.4e-6), ledger = EnergyLedger(every = 50, box = ((0.45e-6, 0.0), (1.55e-6, a)))))
            solve!(discretize(m, NodalDGTD(mesh = GmshMesher(h_max = 100e-9, curvature_grading = 24), degree = 4); backend = BACKEND, verbose = false); tstop = 110e-15)
        end
        a, b = runs
        top = maximum(a.t.forward.flux)
        @test maximum(abs, a.t.forward.flux .- b.t.forward.flux) < 1e-4 * top
        @test maximum(abs, a.r.backward.flux .- b.r.backward.flux) < 1e-4 * top
        @test all(a.r.backward.flux .> 1e-4 * top)
        @test all(e -> maximum(abs, e.total .- e.total[1]) < 1e-5 * maximum(e.stored), (a.ledger, b.ledger))
    end
end
