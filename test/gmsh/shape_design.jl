# Derivatives by the shapes of a scene on generated meshes.

@testset "6.2-H. derivatives by shapes on generated meshes" begin
    λ, polarized = [600e-9, 700e-9], (; polarization = (0, 1, 0), direction = (1, 0, 0))
    around(c, b) = (c .- b, c .+ b)

    # The light that a gold cylinder scatters and absorbs, by its radius, against Mie.
    metal, R, c = gold_drude(), 0.15e-6, (0.75e-6, 0.75e-6)
    wave = PlaneWave(; wavelength = 650e-9, duration = 4e-15, polarized...)
    cylinder(θ) = MaxwellModel(Scene(s -> add!(s, Sphere(metal; center = c, θ.radius)); size = 2 .* c);
        terms = (LinearMaxwell(), DispersivePoles()), sources = (HuygensSurfaceSource(wave; box = around(c, 0.35e-6)),), boundaries = (CPML(thickness = 0.3e-6),),
        monitors = (scattered = FluxSpectrum(box = around(c, 0.42e-6), wavelengths = λ, field_domain = :scattered),
                    absorbed = FluxSpectrum(box = around(c, 0.28e-6), wavelengths = λ)))
    widths(R, λ) = cylinder_widths(permittivity(metal, 2π * c0 / λ)[1], R, λ)
    exact(R) = log(widths(R, λ[1]).scattering) + 2log(widths(R, λ[2]).absorption)
    mesher = GmshMesher(h_max = 100e-9, curvature_grading = 16)
    light(r) = log(r.scattered.flux[1]) + 2log(-r.absorbed.flux[2])
    (; gradient, unsettled) = design_gradient(light, cylinder, (; radius = R), NodalDGTD(; mesh = mesher, degree = 5); tstop = 60e-15, backend = BACKEND)
    @test gradient.radius ≈ (exact(R + 1e-12) - exact(R - 1e-12)) / 2e-12 rtol = 3e-4
    @test unsettled < 1e-6

    # A gold rod beside a magnet: the light sent up and down by both radii and the gap, against centred differences on moved meshes.
    magnet = Medium("magnet"; eps_inf = 3.5, poles = (Lorentz(delta_eps = 1.8, omega_0 = 4.2e15, gamma = 4e14, omega_c = 1.5e14),))
    c = (0.55e-6, 0.5e-6)
    pair(θ) = MaxwellModel(Scene(size = 2 .* c) do s
            add!(s, Sphere(metal; center = c .- (θ.gap / 2 + θ.gold, 0.0), radius = θ.gold))
            add!(s, Sphere(magnet; center = c .+ (θ.gap / 2 + θ.magnet, 0.0), radius = θ.magnet))
        end; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = (0, 0, 1))),
        sources = (HuygensSurfaceSource(wave; box = around(c, 0.24e-6)),), boundaries = (CPML(thickness = 0.2e-6),),
        monitors = (; far = NearToFarMonitor(box = around(c, 0.27e-6); wavelengths = λ, field_domain = :scattered, directions = [(0, 1), (0, -1)])))
    upwards(r) = log(r.far.intensity[1, 2] / r.far.intensity[2, 2])
    θ, d, h, tstop = (gold = 50e-9, magnet = 60e-9, gap = 20e-9), (gold = 1.0, magnet = -0.6, gap = 0.8), 1e-11, 90e-15
    mesh = generate_mesh(pair(θ), GmshMesher(h_max = 150e-9, curvature_grading = 12); degree = 3)
    settings(mesh) = NodalDGTD(; mesh, degree = 3)
    (; gradient) = design_gradient(upwards, pair, θ, settings(mesh); tstop, backend = BACKEND)
    function beside(h)
        θ′ = map((x, y) -> x + h * y, θ, d)
        return upwards(solve!(discretize(pair(θ′), settings(moved_mesh(mesh, pair, θ, θ′; degree = 3)); verbose = false, backend = BACKEND); tstop))
    end
    @test sum(values(map(*, gradient, d))) ≈ (beside(h) - beside(-h)) / 2h rtol = 1e-4

    @test_throws "moved_mesh takes a mesh" moved_mesh(mesher, pair(θ), pair((; θ..., gap = 21e-9)))
end
