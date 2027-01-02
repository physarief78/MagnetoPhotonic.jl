# Stop 7.1: automatic Gmsh meshing of cropped HybridFDTD_DGTD inner boxes (2D & 3D).

include("../reference/sphere.jl")

@testset "Stop 7.1 hybrid automatic meshing" begin
    @testset "2D curved gold cylinder vs exact Bessel-Hankel Mie (< 0.5%)" begin
        R = 80e-9
        c = (1.10e-6, 1.00e-6)
        s = Scene(size = (2.20e-6, 2.00e-6)) do sc
            add!(sc, Sphere(gold_cp(); center = c, radius = R))
        end
        λs = [600e-9, 700e-9, 800e-9]
        wave = PlaneWave(wavelength = 700e-9, duration = 6e-15, delay = 22e-15, direction = :x, polarization = :y)
        m = MaxwellModel(s;
            terms = (LinearMaxwell(), DispersivePoles()),
            sources = (HuygensSurfaceSource(wave; box = ((0.55e-6, 0.45e-6), (1.65e-6, 1.55e-6))),),
            boundaries = (CPML(thickness = 0.24e-6),),
            monitors = (sca = FluxSpectrum(box = ((0.40e-6, 0.35e-6), (1.80e-6, 1.65e-6)), wavelengths = λs, field_domain = :scattered),
                        abs_f = FluxSpectrum(box = ((0.96e-6, 0.86e-6), (1.24e-6, 1.14e-6)), wavelengths = λs, field_domain = :total)))
        ws = discretize(m, HybridFDTD_DGTD(
            yee = YeeFDTD(dx = 12.5e-9, courant = 0.95),
            dg = NodalDGTD(mesh = GmshMesher(h_max = 60e-9, curvature_grading = 36), degree = 4),
            box = ((0.80e-6, 0.70e-6), (1.40e-6, 1.30e-6))); verbose = false)
        @test !isempty(ws.dg.mesh.curved)
        res = solve!(ws; tstop = 90e-15)
        inc = incident_spectrum(wave, λs)
        ex_sca = [cylinder_widths(permittivity(gold_cp(), 2π * MP.c₀ / λ), R, λ).scattering for λ in λs]
        ex_abs = [cylinder_widths(permittivity(gold_cp(), 2π * MP.c₀ / λ), R, λ).absorption for λ in λs]
        sim_sca = res.sca.flux ./ inc
        sim_abs = -res.abs_f.flux ./ inc
        @test sqrt(sum(abs2, sim_sca .- ex_sca)) / sqrt(sum(abs2, ex_sca)) < 0.005
        @test sqrt(sum(abs2, sim_abs .- ex_abs)) / sqrt(sum(abs2, ex_abs)) < 0.005
    end

    @testset "2D 8 nm GdFeCo SheetFilmGSTC + FourTemperatureLLB + EnergyLedger" begin
        d = 8e-9
        Lx, Ly = 2.00e-6, 0.40e-6
        gd = Medium("GdFeCo"; eps_inf = 4.545,
            poles = (Drude(omega_p = 1.006e16, gamma = 1e15, omega_c = -5.1e13),
                     Lorentz(delta_eps = 8.458, omega_0 = 2.5e15, gamma = 2e15, omega_c = -5.3e13),
                     Lorentz(delta_eps = 3.228, omega_0 = 5e15, gamma = 4e15)))
        s = Scene(size = (Lx, Ly)) do sc
            add!(sc, Box(gd; from = (1.00e-6, 0.0), to = (1.00e-6 + d, Ly / 2)))
        end
        m = MaxwellModel(s;
            terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(),
                     FourTemperatureLLB(gd; easy_axis = :z, cell = 25e-9, every = 4),
                     InverseFaradayTorque(gd; strength = 1e-15, wavelength = 800e-9)),
            sources = (PlaneWavePulse(wavelength = 800e-9, duration = 6e-15, position = 0.40e-6, axis = :x, polarization = :y, amplitude = 5e9),),
            boundaries = (CPML(thickness = 0.24e-6, axes = (:x,)), Periodic(:y)),
            monitors = (ledger = EnergyLedger(every = 10, box = ((0.88e-6, 0.0), (1.14e-6, Ly))),
                        mtrace = MagnetTrace(every = 10)))
        ws = discretize(m, HybridFDTD_DGTD(
            yee = YeeFDTD(dx = 20e-9, courant = 0.95),
            dg = NodalDGTD(mesh = GmshMesher(h_max = 60e-9), degree = 3, film = SheetFilmGSTC()),
            box = ((0.76e-6, 0.0), (1.26e-6, Ly))); verbose = false)
        res = solve!(ws; tstop = 45e-15)
        ld = res.ledger
        ld_drift = maximum(abs, ld.total .- ld.total[1]) / max(maximum(abs, ld.stored), maximum(abs, ld.dissipated), maximum(abs, ld.outflow))
        @test ld_drift < 1e-6
        @test maximum(res.mtrace.Te) > 310.0
    end

    @testset "3D curved gold sphere vs exact 3D Mie" begin
        R = 80e-9
        c = (0.80e-6, 0.65e-6, 0.65e-6)
        s = Scene(size = (1.60e-6, 1.30e-6, 1.30e-6)) do sc
            add!(sc, Sphere(gold_cp(); center = c, radius = R))
        end
        λs = [600e-9, 700e-9]
        wave = PlaneWave(wavelength = 650e-9, duration = 6e-15, delay = 22e-15, direction = :x, polarization = :y)
        m = MaxwellModel(s;
            terms = (LinearMaxwell(), DispersivePoles()),
            sources = (HuygensSurfaceSource(wave; box = ((0.35e-6, 0.25e-6, 0.25e-6), (1.25e-6, 1.05e-6, 1.05e-6))),),
            boundaries = (CPML(thickness = 0.20e-6),),
            monitors = (sca = FluxSpectrum(box = ((0.275e-6, 0.225e-6, 0.225e-6), (1.325e-6, 1.075e-6, 1.075e-6)), wavelengths = λs, field_domain = :scattered),
                        abs_f = FluxSpectrum(box = ((0.68e-6, 0.53e-6, 0.53e-6), (0.92e-6, 0.77e-6, 0.77e-6)), wavelengths = λs, field_domain = :total)))
        ws = discretize(m, HybridFDTD_DGTD(
            yee = YeeFDTD(dx = 25e-9, courant = 0.95),
            dg = NodalDGTD(mesh = GmshMesher(h_max = 90e-9, curvature_grading = 24), degree = 3),
            box = ((0.55e-6, 0.40e-6, 0.40e-6), (1.05e-6, 0.90e-6, 0.90e-6))); verbose = false)
        @test !isempty(ws.dg.mesh.curved)
        res = solve!(ws; tstop = 55e-15)
        inc = incident_spectrum(wave, λs)
        ex_sca = [sphere_cross_sections(permittivity(gold_cp(), 2π * MP.c₀ / λ), R, λ).scattering for λ in λs]
        ex_abs = [sphere_cross_sections(permittivity(gold_cp(), 2π * MP.c₀ / λ), R, λ).absorption for λ in λs]
        sim_sca = res.sca.flux ./ inc
        sim_abs = -res.abs_f.flux ./ inc
        @test sqrt(sum(abs2, sim_sca .- ex_sca)) / sqrt(sum(abs2, ex_sca)) < 0.025
        @test sqrt(sum(abs2, sim_abs .- ex_abs)) / sqrt(sum(abs2, ex_abs)) < 0.01
    end
end
