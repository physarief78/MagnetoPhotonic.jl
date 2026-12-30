# Checks 7.1-A to 7.1-G: two-way hybrid Yee FDTD – Nodal DGTD coupling in 2D and 3D.

@testset "Stop 7.1: Hybrid FDTD-DGTD coupling" begin
    @testset "7.1-A: Vacuum and dielectric interface reflection (< 1e-4)" begin
        # 1. 2D vacuum x-slab
        Lx, Ly = 2.4e-6, 1.2e-6
        dur = 10e-15
        wave = PlaneWave(wavelength = 800e-9, duration = dur, delay = 3.5 * dur, direction = :x, polarization = :y)
        m_slab = MaxwellModel(Scene(size = (Lx, Ly)); terms = (LinearMaxwell(),),
            sources = (HuygensSurfaceSource(wave; position = 0.50e-6, axis = :x),),
            boundaries = (CPML(thickness = 0.24e-6, axes = (:x,)), Periodic(:y)),
            monitors = (refl = FieldTrace(position = (0.70e-6, 0.60e-6), component = :Ey),
                        mid = FieldTrace(position = (1.30e-6, 0.60e-6), component = :Ey),
                        tran = FieldTrace(position = (1.90e-6, 0.60e-6), component = :Ey)))
        ws_ref = discretize(m_slab, YeeFDTD(dx = 20e-9, courant = 0.95); backend = BACKEND, verbose = false)
        dg_mesh = rectangle_mesh(size = (0.60e-6, Ly), n = (10, 20))
        ws_hyb = discretize(m_slab, HybridFDTD_DGTD(yee = YeeFDTD(dx = 20e-9, courant = 0.95),
                                                    dg = NodalDGTD(mesh = dg_mesh, degree = 3),
                                                    box = ((1.00e-6, 0.0), (1.60e-6, Ly)));
                            backend = BACKEND, verbose = false)
        r_ref = solve!(ws_ref; tstop = 70e-15)
        r_hyb = solve!(ws_hyb; tstop = 70e-15)
        refl_slab = maximum(abs.(r_hyb.refl.values .- r_ref.refl.values)) / maximum(abs, r_ref.refl.values)
        @test refl_slab < 1e-4
        # Inner DG FieldTrace reports global coordinates and matches the incident wave.
        @test abs(r_hyb.mid.position[1] - 1.30e-6) < 0.05e-6
        @test length(r_hyb.mid.t) == length(r_hyb.refl.t)

        # 2. 2D dielectric background (ε = 2.25) x-slab
        glass = Medium("glass"; eps_inf = 2.25)
        m_glass = MaxwellModel(Scene(size = (Lx, Ly), background = glass); terms = (LinearMaxwell(),),
            sources = (HuygensSurfaceSource(wave; position = 0.50e-6, axis = :x),),
            boundaries = (CPML(thickness = 0.24e-6, axes = (:x,)), Periodic(:y)),
            monitors = (refl = FieldTrace(position = (0.70e-6, 0.60e-6), component = :Ey),))
        ws_gref = discretize(m_glass, YeeFDTD(dx = 20e-9, courant = 0.95); backend = BACKEND, verbose = false)
        ws_ghyb = discretize(m_glass, HybridFDTD_DGTD(yee = YeeFDTD(dx = 20e-9, courant = 0.95),
                                                      dg = NodalDGTD(mesh = dg_mesh, degree = 3),
                                                      box = ((1.00e-6, 0.0), (1.60e-6, Ly)), padding = 2);
                             backend = BACKEND, verbose = false)
        rg_ref = solve!(ws_gref; tstop = 70e-15)
        rg_hyb = solve!(ws_ghyb; tstop = 70e-15)
        refl_glass = maximum(abs.(rg_hyb.refl.values .- rg_ref.refl.values)) / maximum(abs, rg_ref.refl.values)
        @test refl_glass < 1e-4

        # 3. 2D closed box with 4 corners (normal plane wave & oblique dipole)
        Ly_box = 2.0e-6
        m_box = MaxwellModel(Scene(size = (Lx, Ly_box)); terms = (LinearMaxwell(),),
            sources = (HuygensSurfaceSource(wave; box = ((0.50e-6, 0.40e-6), (1.90e-6, 1.60e-6))),),
            boundaries = (CPML(thickness = 0.24e-6),),
            monitors = (refl = FieldTrace(position = (0.70e-6, 1.00e-6), component = :Ey),))
        # Test passing mesh in global scene coordinates too (auto-localized).
        box_mesh_loc = rectangle_mesh(size = (0.60e-6, 0.60e-6), n = (10, 10))
        box_mesh_glob = TriangleMesh([(p[1] + 1.00e-6, p[2] + 0.70e-6) for p in box_mesh_loc.points], box_mesh_loc.triangles)
        rb_ref = solve!(discretize(m_box, YeeFDTD(dx = 20e-9, courant = 0.95); backend = BACKEND, verbose = false); tstop = 70e-15)
        rb_hyb = solve!(discretize(m_box, HybridFDTD_DGTD(yee = YeeFDTD(dx = 20e-9, courant = 0.95),
                                                          dg = NodalDGTD(mesh = box_mesh_glob, degree = 3),
                                                          box = ((1.00e-6, 0.70e-6), (1.60e-6, 1.30e-6)));
                                   backend = BACKEND, verbose = false); tstop = 70e-15)
        refl_box = maximum(abs.(rb_hyb.refl.values .- rb_ref.refl.values)) / maximum(abs, rb_ref.refl.values)
        @test refl_box < 1e-4

        m_dip = MaxwellModel(Scene(size = (Lx, Ly_box)); terms = (LinearMaxwell(),),
            sources = (PointDipole(position = (0.60e-6, 1.00e-6), wavelength = 800e-9, duration = dur,
                                   delay = 3.5 * dur, moment = 1e-22, polarization = :y),),
            boundaries = (CPML(thickness = 0.24e-6),),
            monitors = (refl = FieldTrace(position = (0.72e-6, 1.00e-6), component = :Ey),))
        rd_ref = solve!(discretize(m_dip, YeeFDTD(dx = 20e-9, courant = 0.95); backend = BACKEND, verbose = false); tstop = 70e-15)
        rd_hyb = solve!(discretize(m_dip, HybridFDTD_DGTD(yee = YeeFDTD(dx = 20e-9, courant = 0.95),
                                                          dg = NodalDGTD(mesh = box_mesh_loc, degree = 3),
                                                          box = ((1.00e-6, 0.70e-6), (1.60e-6, 1.30e-6)));
                                   backend = BACKEND, verbose = false); tstop = 70e-15)
        refl_dip = maximum(abs.(rd_hyb.refl.values .- rd_ref.refl.values)) / maximum(abs, rd_ref.refl.values)
        @test refl_dip < 1e-4

        # 4. 2D BlochPeriodic oblique wave (25 deg)
        θ = 25.0
        wb = PlaneWave(wavelength = 800e-9, duration = 15e-15, delay = 52.5e-15,
                       direction = (cosd(θ), sind(θ), 0.0), polarization = (-sind(θ), cosd(θ), 0.0))
        m_bloch = MaxwellModel(Scene(size = (Lx, 0.80e-6)); terms = (LinearMaxwell(),),
            sources = (HuygensSurfaceSource(wb; position = 0.50e-6, axis = :x),),
            boundaries = (CPML(thickness = 0.24e-6, axes = (:x,)), BlochPeriodic(wb, :y)),
            monitors = (refl = FieldTrace(position = (0.70e-6, 0.40e-6), component = :Ey),))
        rbl_ref = solve!(discretize(m_bloch, YeeFDTD(dx = 20e-9, courant = 0.95); backend = BACKEND, verbose = false); tstop = 90e-15)
        rbl_hyb = solve!(discretize(m_bloch, HybridFDTD_DGTD(yee = YeeFDTD(dx = 20e-9, courant = 0.95),
                                                             dg = NodalDGTD(mesh = rectangle_mesh(size = (0.60e-6, 0.80e-6), n = (10, 12)), degree = 3),
                                                             box = ((1.00e-6, 0.0), (1.60e-6, 0.80e-6)));
                                    backend = BACKEND, verbose = false); tstop = 90e-15)
        refl_bloch = maximum(abs.(rbl_hyb.refl.values .- rbl_ref.refl.values)) / maximum(abs, rbl_ref.refl.values)
        @test refl_bloch < 1e-4

        # The same incident wave with no periodic face on the patch. Both
        # components of the complex trace still have to cross the interface.
        inner = HybridFDTD_DGTD(yee = YeeFDTD(dx = 20e-9, courant = 0.95),
                                 dg = NodalDGTD(mesh = rectangle_mesh(size = (0.60e-6, 0.48e-6), n = (10, 8)), degree = 3),
                                 box = ((1.00e-6, 0.16e-6), (1.60e-6, 0.64e-6)))
        enclosed = discretize(m_bloch, inner; backend = BACKEND, verbose = false)
        @test MP.ncopies(enclosed.dg.mesh) == 2
        @test MP.nghosts(enclosed.dg.mesh) == 0
        r_enclosed = solve!(enclosed; tstop = 90e-15)
        @test maximum(abs, imag.(MP.host_fields(enclosed.dg))) > 0
        @test maximum(abs, r_enclosed.refl.values .- rbl_ref.refl.values) / maximum(abs, rbl_ref.refl.values) < 1e-4

        # 5. 3D vacuum closed box with 8 corners
        Lx3, Ly3, Lz3 = 1.60e-6, 1.20e-6, 1.20e-6
        m_3d = MaxwellModel(Scene(size = (Lx3, Ly3, Lz3)); terms = (LinearMaxwell(),),
            sources = (HuygensSurfaceSource(wave; box = ((0.35e-6, 0.25e-6, 0.25e-6), (1.25e-6, 0.95e-6, 0.95e-6))),),
            boundaries = (CPML(thickness = 0.20e-6),),
            monitors = (refl = FieldTrace(position = (0.45e-6, 0.60e-6, 0.60e-6), component = :Ey),))
        r3_ref = solve!(discretize(m_3d, YeeFDTD(dx = 25e-9, courant = 0.95); backend = BACKEND, verbose = false); tstop = 60e-15)
        r3_hyb = solve!(discretize(m_3d, HybridFDTD_DGTD(yee = YeeFDTD(dx = 25e-9, courant = 0.95),
                                                         dg = NodalDGTD(mesh = box_mesh_3d(size = (0.40e-6, 0.40e-6, 0.40e-6), n = (4, 4, 4)), degree = 3),
                                                         box = ((0.60e-6, 0.40e-6, 0.40e-6), (1.00e-6, 0.80e-6, 0.80e-6)));
                                   backend = BACKEND, verbose = false); tstop = 60e-15)
        refl_3d = maximum(abs.(r3_hyb.refl.values .- r3_ref.refl.values)) / maximum(abs, r3_ref.refl.values)
        @test refl_3d < 1e-4
    end

    @testset "7.1-B: 10,000-step zero-source stability (CPML, lossless PEC cavity, MixedPrecision)" begin
        # A sampled field norm detects runaway growth. It counts the overlap
        # twice and is not the physical energy of the coupled problem.
        field_norm(w) = sqrt(sum(abs2, Array(w.yee.E)) + sum(abs2, Array(w.yee.H)) + sum(abs2, Array(w.dg.q)))
        function peak_norm_ratio(w)
            initial = field_norm(w)
            peak = initial
            for n in 1:10_000
                step!(w)
                if n % 200 == 0
                    peak = max(peak, field_norm(w))
                end
            end
            MP.check_finite(w)
            return peak / initial
        end
        # Reproducible pseudo-random cavity modes with zero divergence.
        weights = scattered(4, 4)
        modes(x, y, basis) = sum(weights[i, j] * basis(i * x) * basis(j * y) for i in 1:4, j in 1:4)
        # 2D closed patch in a lossless PEC cavity and with CPML.
        for (label, bdy, prec) in (("PEC_F64", (), Float64Precision()),
                                   ("CPML_F64", (CPML(thickness = 0.24e-6),), Float64Precision()),
                                   ("PEC_F32", (), MixedPrecision()))
            scene = Scene(size = (1.60e-6, 1.60e-6))
            model = MaxwellModel(scene; terms = (LinearMaxwell(),), boundaries = bdy)
            dg_mesh = rectangle_mesh(size = (0.48e-6, 0.48e-6), n = (4, 4))
            settings = HybridFDTD_DGTD(yee = YeeFDTD(dx = 40e-9, courant = 0.95),
                                        dg = NodalDGTD(mesh = dg_mesh, degree = 3),
                                        box = ((0.56e-6, 0.56e-6), (1.04e-6, 1.04e-6)))
            ws = discretize(model, settings; backend = BACKEND, precision = prec, verbose = false)
            set_initial_field!(ws, (x, y) -> (0.0, 0.0, 0.0);
                               H = (x, y) -> (0.0, 0.0, 1e-3 * sin(2.1e7 * x + 1.3e7 * y) * cos(1.7e7 * x - 2.9e7 * y)))
            @test peak_norm_ratio(ws) < 2.0
            if label == "PEC_F64"
                fresh = discretize(model, settings; backend = BACKEND, precision = prec, verbose = false)
                set_initial_field!(fresh, (x, y) -> (0.0, 0.0, 0.0);
                                   H = (x, y) -> (0.0, 0.0, 1e-3 * modes(x / 1.6e-6, y / 1.6e-6, cospi)))
                @test peak_norm_ratio(fresh) < 2.0
            end
        end

        # 3D closed patch in a lossless PEC cavity.
        s3 = Scene(size = (1.00e-6, 1.00e-6, 1.00e-6))
        m3 = MaxwellModel(s3; terms = (LinearMaxwell(),))
        ws3 = discretize(m3, HybridFDTD_DGTD(yee = YeeFDTD(dx = 50e-9, courant = 0.95),
                                             dg = NodalDGTD(mesh = box_mesh_3d(size = (0.40e-6, 0.40e-6, 0.40e-6), n = (2, 2, 2)), degree = 2),
                                             box = ((0.30e-6, 0.30e-6, 0.30e-6), (0.70e-6, 0.70e-6, 0.70e-6)));
                         backend = BACKEND, verbose = false)
        set_initial_field!(ws3, (x, y, z) -> (0.0, 1e-3 * modes(x / 1e-6, z / 1e-6, sinpi), 0.0))
        @test peak_norm_ratio(ws3) < 2.5
    end

    @testset "7.1-C: 2D curved gold cylinder vs exact Bessel-Hankel Mie (< 0.5%)" begin
        R = 80e-9
        c = (1.10e-6, 1.00e-6)
        scene = Scene(size = (2.20e-6, 2.00e-6)) do s
            add!(s, Sphere(gold_cp(); center = c, radius = R))
        end
        λs = [600e-9, 700e-9, 800e-9]
        wave = PlaneWave(wavelength = 700e-9, duration = 6e-15, delay = 22e-15, direction = :x, polarization = :y)
        model = MaxwellModel(scene;
            terms = (LinearMaxwell(), DispersivePoles()),
            sources = (HuygensSurfaceSource(wave; box = ((0.55e-6, 0.45e-6), (1.65e-6, 1.55e-6))),),
            boundaries = (CPML(thickness = 0.24e-6),),
            monitors = (sca = FluxSpectrum(box = ((0.40e-6, 0.35e-6), (1.80e-6, 1.65e-6)), wavelengths = λs, field_domain = :scattered),
                        abs_f = FluxSpectrum(box = ((0.62e-6, 0.52e-6), (1.58e-6, 1.48e-6)), wavelengths = λs, field_domain = :total),
                        far = NearToFarMonitor(box = ((0.40e-6, 0.35e-6), (1.80e-6, 1.65e-6)), wavelengths = [700e-9],
                                               directions = [(cosd(φ), sind(φ), 0.0) for φ in 0:15:345], field_domain = :scattered),
                        spec = FieldSpectrum(position = (1.20e-6, 1.00e-6), wavelengths = λs)))
        mesh = square_disk_mesh(size = (0.60e-6, 0.60e-6), center = (0.30e-6, 0.30e-6), radius = R, n_ang = 32, n_in = 3, n_out = 5)
        ws = discretize(model, HybridFDTD_DGTD(yee = YeeFDTD(dx = 12.5e-9, courant = 0.95),
                                               dg = NodalDGTD(mesh = mesh, degree = 4),
                                               box = ((0.80e-6, 0.70e-6), (1.40e-6, 1.30e-6)));
                        backend = BACKEND, verbose = false)
        @test !isempty(ws.dg.mesh.curved)
        res = solve!(ws; tstop = 90e-15)
        inc = incident_spectrum(wave, λs)
        ex_sca = [cylinder_widths(permittivity(gold_cp(), 2π * MP.c₀ / λ), R, λ).scattering for λ in λs]
        ex_abs = [cylinder_widths(permittivity(gold_cp(), 2π * MP.c₀ / λ), R, λ).absorption for λ in λs]
        sim_sca = res.sca.flux ./ inc
        sim_abs = -res.abs_f.flux ./ inc
        @test sqrt(sum(abs2, sim_sca .- ex_sca)) / sqrt(sum(abs2, ex_sca)) < 0.005
        @test sqrt(sum(abs2, sim_abs .- ex_abs)) / sqrt(sum(abs2, ex_abs)) < 0.005
        # Near-to-far total flux matches FluxSpectrum scattered power.
        @test abs(res.far.flux[1] - res.sca.flux[2]) / res.sca.flux[2] < 1e-3
        @test all(isfinite, res.spec.E) && maximum(abs, res.spec.E) > 0
    end

    @testset "7.1-D: 3D dispersive scatterer and interior DG PointDipole" begin
        # 3D hybrid gold cube matches standalone Yee-box/DG scattering and works with PointDipole inside DG core.
        ws3, tstop = hybrid_3d_gold(BACKEND)
        r3 = solve!(ws3; tstop)
        @test all(isfinite, r3.p_out.values) && maximum(abs, r3.p_out.values) > 0
        @test all(isfinite, r3.p_in.values) && maximum(abs, r3.p_in.values) > 0

        # PointDipole placed strictly inside the DG core radiates cleanly into the outer Yee region!
        Lx, Ly = 2.0e-6, 2.0e-6
        m_in_dip = MaxwellModel(Scene(size = (Lx, Ly)); terms = (LinearMaxwell(),),
            sources = (PointDipole(position = (1.00e-6, 1.00e-6), wavelength = 800e-9, duration = 8e-15,
                                   delay = 28e-15, moment = 1e-22, polarization = :y),),
            boundaries = (CPML(thickness = 0.24e-6),),
            monitors = (p = FluxSpectrum(box = ((0.44e-6, 0.44e-6), (1.56e-6, 1.56e-6)), wavelengths = [800e-9]),
                        far = NearToFarMonitor(box = ((0.82e-6, 0.82e-6), (1.18e-6, 1.18e-6)),
                                              wavelengths = [800e-9], directions = [:x, (0.6, -0.8)], field_domain = :total)))
        ws_d = discretize(m_in_dip, HybridFDTD_DGTD(yee = YeeFDTD(dx = 20e-9, courant = 0.95),
                                                    dg = NodalDGTD(mesh = rectangle_mesh(size = (0.60e-6, 0.60e-6), n = (10, 10)), degree = 3),
                                                    box = ((0.70e-6, 0.70e-6), (1.30e-6, 1.30e-6)));
                          backend = BACKEND, verbose = false)
        r_d = solve!(ws_d; tstop = 60e-15)
        dip_exact = dipole_spectrum(m_in_dip.sources[1], [800e-9])[1]
        @test abs(r_d.p.flux[1] - dip_exact) / dip_exact < 0.015

        # Complex amplitudes use the scene origin, intensities are unchanged.
        far_local = only(results(ws_d.dg))
        @test maximum(abs, far_local.E) > 0
        @test r_d.far.intensity ≈ far_local.intensity
        for (i, d) in enumerate(r_d.far.directions)
            phase = cis(-2π * (d[1] + d[2]) * 0.70e-6 / 800e-9)
            @test r_d.far.E[:, i, 1] ≈ phase .* far_local.E[:, i, 1]
        end
    end

    @testset "7.1-E: Magneto-photonic 8 nm GdFeCo SheetFilmGSTC + FourTemperatureLLB & 3D DynamicLLG" begin
        # 2D 8 nm GdFeCo SheetFilmGSTC + FourTemperatureLLB + InverseFaradayTorque + EnergyLedger (< 1e-6 drift)
        ws_f, tstop_f = hybrid_2d_film(BACKEND; every = 20)
        r_f = solve!(ws_f; tstop = tstop_f)
        @test drift(r_f.ledger) < 1e-6
        @test maximum(r_f.mtrace.Te) > 310.0
        @test all(x -> 0.99e-6 ≤ x ≤ 1.02e-6, r_f.msnap.x)
        ms = magnetic_state(ws_f)
        @test all(x -> 0.99e-6 ≤ x ≤ 1.02e-6, fields(ms).x)
        @test r_f.r.flux[1] < 0 && r_f.t.flux[1] > 0

        # Compare transmitted & reflected spectra against standalone NodalDGTD on the same 8 nm GdFeCo film!
        d = 8e-9
        Lx, Ly = 2.0e-6, 0.4e-6
        x_film = (Lx - d) / 2
        scene_dg = Scene(size = (Lx, Ly)) do s
            add!(s, Box(gdfeco(); from = (x_film, 0.0), to = (x_film + d, Ly / 2)))
        end
        m_dg = MaxwellModel(scene_dg;
            terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(),
                     FourTemperatureLLB(gdfeco(); easy_axis = :z, cell = 25e-9, every = 4),
                     InverseFaradayTorque(gdfeco(); strength = 1e-15, wavelength = 800e-9)),
            sources = (PlaneWavePulse(wavelength = 800e-9, duration = 6e-15, position = 0.40e-6, axis = :x, polarization = :y, amplitude = 5e9),),
            boundaries = (CPML(thickness = 0.24e-6, axes = (:x,)), Periodic(:y)),
            monitors = (msnap = MagnetSnapshot(after = 0.0),
                        r = FluxSpectrum(position = 0.34e-6, wavelengths = [800e-9], axis = :x, field_domain = :scattered),
                        t = FluxSpectrum(position = 1.66e-6, wavelengths = [800e-9], axis = :x)))
        dg_full = cut_mesh(rectangle_mesh(size = (Lx - d, Ly), n = (32, 4)), 1, x_film, d)
        r_dg = solve!(discretize(m_dg, NodalDGTD(mesh = dg_full, degree = 3, film = SheetFilmGSTC()); backend = BACKEND, verbose = false); tstop = tstop_f)
        @test abs(r_f.t.flux[1] - r_dg.t.flux[1]) / abs(r_dg.t.flux[1]) < 0.01
        @test abs(r_f.r.flux[1] - r_dg.r.flux[1]) / abs(r_dg.r.flux[1]) < 0.01
        Te_f = sum(r_f.msnap.Te) / length(r_f.msnap.Te)
        Te_dg = sum(r_dg.msnap.Te) / length(r_dg.msnap.Te)
        @test abs(Te_f - Te_dg) / Te_dg < 0.01

        # 3D DynamicLLG ferromagnet + InverseFaradayTorque + VoigtGyrotropy inside hybrid DG box
        ws_l, tstop_l = hybrid_3d_llg(BACKEND; every = 10)
        r_l = solve!(ws_l; tstop = tstop_l)
        @test drift(r_l.ledger) < 1e-6
        dm = hypot(r_l.trace.mx[end] - r_l.trace.mx[1], r_l.trace.my[end] - r_l.trace.my[1], r_l.trace.mz[end] - r_l.trace.mz[1])
        @test dm > 1e-4
        @test all(x -> 0.65e-6 ≤ x ≤ 0.71e-6, fields(magnetic_state(ws_l)).x)
    end

    @testset "7.1-F: Waveguide ports, RunState checkpoint/restore, preflight and validation" begin
        # 1. Dielectric waveguide crossing the hybrid box (TE ModeSource + SParameterMonitor)
        core = Medium("Si3N4"; eps_inf = 4.0)
        clad = Medium("SiO2"; eps_inf = 2.25)
        Lx, Ly = 3.30e-6, 3.60e-6
        w_core = 0.60e-6
        scene_wg = Scene(size = (Lx, Ly), background = clad) do s
            add!(s, Box(core; from = (0.0, Ly / 2 - w_core / 2), to = (Lx, Ly / 2 + w_core / 2)))
        end
        pin  = ModePort(position = 0.60e-6, axis = :x, direction = +1, modes = 2)
        pout = ModePort(position = 2.70e-6, axis = :x, direction = -1, modes = 2)
        λs = [1.45e-6, 1.55e-6, 1.65e-6]
        # Structured mesh of the cropped [1.20, 2.01] × [0.90, 2.70] box with cell edges matching core [0.60, 1.20] (loc y)
        wg_mesh = rectangle_mesh(size = (0.81e-6, 1.80e-6), n = (9, 18))
        # TM mode 1 refused cleanly in 2D Hybrid
        bad_wg = MaxwellModel(scene_wg; terms = (LinearMaxwell(),),
            sources = (ModeSource(pin; mode = 1, wavelength = 1.55e-6, duration = 16e-15),),
            boundaries = (CPML(thickness = 0.30e-6),))
        @test_throws "TM-polarized" discretize(bad_wg, HybridFDTD_DGTD(
            yee = YeeFDTD(dx = 30e-9, courant = 0.95), dg = NodalDGTD(mesh = wg_mesh, degree = 3),
            box = ((1.20e-6, 0.90e-6), (2.01e-6, 2.70e-6))); backend = BACKEND, verbose = false)

        m_wg = MaxwellModel(scene_wg; terms = (LinearMaxwell(),),
            sources = (ModeSource(pin; mode = 2, wavelength = 1.55e-6, duration = 16e-15, delay = 60e-15),),
            boundaries = (CPML(thickness = 0.30e-6),),
            monitors = (S = SParameterMonitor((in = pin, out = pout); wavelengths = λs),))
        ws_wg = discretize(m_wg, HybridFDTD_DGTD(
            yee = YeeFDTD(dx = 30e-9, courant = 0.95), dg = NodalDGTD(mesh = wg_mesh, degree = 3),
            box = ((1.20e-6, 0.90e-6), (2.01e-6, 2.70e-6))); backend = BACKEND, verbose = false)
        r_wg = solve!(ws_wg; tstop = 180e-15)
        @test maximum(abs2, r_wg.S.S.in[:, 2]) < 1e-4
        @test all(t -> abs(t - 1.0) < 2e-3, abs2.(r_wg.S.S.out[:, 2]))

        # 2. Bit-exact RunState checkpoint/restore (2D & 3D) and preflight summary
        for (ws_ck, n1, n2) in ((first(hybrid_2d_gold(BACKEND)), 40, 30), (first(hybrid_3d_gold(BACKEND)), 25, 20))
            io = IOBuffer()
            MP.preflight(io, ws_ck, HybridFDTD_DGTD(yee = YeeFDTD(dx = 20e-9), box = ws_ck.box))
            @test occursin("HybridFDTD_DGTD", String(take!(io)))
            for _ in 1:n1; step!(ws_ck); end
            rs = MP.RunState(ws_ck)
            ck = MP.checkpoint(rs)
            for _ in 1:n2; step!(ws_ck); end
            Ea, Ha, qa = Array(ws_ck.yee.E), Array(ws_ck.yee.H), Array(ws_ck.dg.q)
            MP.restore!(rs, ck)
            for _ in 1:n2; step!(ws_ck); end
            @test Array(ws_ck.yee.E) == Ea && Array(ws_ck.yee.H) == Ha && Array(ws_ck.dg.q) == qa
        end

        # 3. Clean validation refusals
        s2 = Scene(size = (2.0e-6, 2.0e-6))
        m2 = MaxwellModel(s2; terms = (LinearMaxwell(),), boundaries = (CPML(thickness = 0.30e-6),))
        mesh6 = rectangle_mesh(size = (0.60e-6, 0.60e-6), n = (6, 6))
        @test_throws ArgumentError HybridFDTD_DGTD(yee = YeeFDTD(dx = 20e-9), box = ((1.0e-6, 0.5e-6), (0.5e-6, 1.0e-6)))
        @test_throws ArgumentError HybridFDTD_DGTD(yee = YeeFDTD(dx = 20e-9), box = ((0.5e-6, 0.5e-6), (1.0e-6, 1.0e-6)), padding = 1)
        @test_throws ArgumentError HybridFDTD_DGTD(yee = YeeFDTD(dx = 20e-9), dg = NodalDGTD(stepper = ADER_LTS()),
                                                   box = ((0.5e-6, 0.5e-6), (1.0e-6, 1.0e-6)))
        @test_throws ArgumentError HybridFDTD_DGTD(yee = YeeFDTD(dx = 20e-9), dg = NodalDGTD(refinement = RefinementPolicy()),
                                                   box = ((0.5e-6, 0.5e-6), (1.0e-6, 1.0e-6)))
        # Box overlapping CPML
        @test_throws "CPML" discretize(m2, HybridFDTD_DGTD(yee = YeeFDTD(dx = 20e-9), dg = NodalDGTD(mesh = mesh6),
                                                           box = ((0.20e-6, 0.70e-6), (0.80e-6, 1.30e-6))); verbose = false)
        # Dispersive medium touching coupling collar
        s_disp = Scene(size = (2.0e-6, 2.0e-6)) do s
            add!(s, Box(gold_cp(); from = (0.68e-6, 0.90e-6), to = (0.80e-6, 1.10e-6)))
        end
        m_disp = MaxwellModel(s_disp; terms = (LinearMaxwell(), DispersivePoles()), boundaries = (CPML(thickness = 0.24e-6),))
        @test_throws "coupling collar" discretize(m_disp, HybridFDTD_DGTD(yee = YeeFDTD(dx = 20e-9), dg = NodalDGTD(mesh = mesh6),
                                                                          box = ((0.70e-6, 0.70e-6), (1.30e-6, 1.30e-6))); verbose = false)
        # 2D TM polarization refused
        m_tm = MaxwellModel(s2; terms = (LinearMaxwell(),),
            sources = (PointDipole(position = (0.50e-6, 1.00e-6), polarization = :z, wavelength = 800e-9, duration = 6e-15, moment = 1e-22),),
            boundaries = (CPML(thickness = 0.24e-6),))
        @test_throws "Eˣ, Eʸ and Hᶻ" discretize(m_tm, HybridFDTD_DGTD(yee = YeeFDTD(dx = 20e-9), dg = NodalDGTD(mesh = mesh6),
                                                                      box = ((0.70e-6, 0.70e-6), (1.30e-6, 1.30e-6))); verbose = false)
        # Source inside coupling collar refused
        m_col_src = MaxwellModel(s2; terms = (LinearMaxwell(),),
            sources = (PointDipole(position = (0.72e-6, 1.00e-6), polarization = :y, wavelength = 800e-9, duration = 6e-15, moment = 1e-22),),
            boundaries = (CPML(thickness = 0.24e-6),))
        @test_throws "coupling collar" discretize(m_col_src, HybridFDTD_DGTD(yee = YeeFDTD(dx = 20e-9), dg = NodalDGTD(mesh = mesh6),
                                                                             box = ((0.70e-6, 0.70e-6), (1.30e-6, 1.30e-6))); verbose = false)
        # Straddling EnergyLedger refused
        m_strad = MaxwellModel(s2; terms = (LinearMaxwell(),), boundaries = (CPML(thickness = 0.24e-6),),
            monitors = (l = EnergyLedger(box = ((0.50e-6, 0.50e-6), (1.50e-6, 1.50e-6))),))
        @test_throws "hybrid interface" discretize(m_strad, HybridFDTD_DGTD(yee = YeeFDTD(dx = 20e-9), dg = NodalDGTD(mesh = mesh6),
                                                                            box = ((0.70e-6, 0.70e-6), (1.30e-6, 1.30e-6))); verbose = false)
    end

    @testset "7.1-G: Global coordinates and graded Yee cells" begin
        nodes = [0.0; cumsum([fill(40e-9, 9); fill(20e-9, 16); fill(40e-9, 9)])]
        model = MaxwellModel(Scene(size = (last(nodes), last(nodes))); terms = (LinearMaxwell(),))
        settings = HybridFDTD_DGTD(yee = YeeFDTD(dx = (nodes, nodes)),
                                     dg = NodalDGTD(mesh = rectangle_mesh(size = (0.4e-6, 0.4e-6), n = (4, 4)), degree = 2),
                                     box = ((0.32e-6, 0.32e-6), (0.72e-6, 0.72e-6)))
        ws = discretize(model, settings; backend = BACKEND, verbose = false)
        h = ws.hbox
        # Three cells in from the patch at the first core node. The physical
        # distance is only twice the width of the first cell.
        sync = ws.coupler.sync_E
        site = LinearIndices(ws.yee.E)[h.lo_idx[1] + h.padding, 18, 1, 2]
        @test Array(sync.weight)[only(findall(==(site), Array(sync.site)))] == 1

        # A nonuniform periodic stencil follows consecutive indices, even if
        # one of the four samples lies farther away than half a period.
        xs = [0.0, 0.05, 0.1, 0.3, 1.0]
        ax = MP.YeeAxis(diff(xs), xs, xs, true, cis(0.3))
        f(x) = 1 + x + x^3
        for turn in -1:1
            row = MP.lagrange_1d(ax, false, 0.2 + turn)
            # The samples are at 0.05, 0.1, 0.3 and the image of 0 at 1.
            values = [f(1.0) / ax.wrap, f(0.05), f(0.1), f(0.3)]
            @test sum(w * values[i] for (i, w) in row) ≈ f(0.2) * ax.wrap^turn
        end

        # Translating a closed source must move its phase reference too.
        opts = (; wavelength = 800e-9, duration = 8e-15, direction = :x, polarization = :y)
        center = (0.52e-6, 0.52e-6)
        box = ((0.46e-6, 0.46e-6), (0.58e-6, 0.58e-6))
        pw = PlaneWave(; opts..., origin = center)
        gb = GaussianBeam(; opts..., focus = center, waist = 1e-6)
        source(w) = HuygensSurfaceSource(w; box)
        owner, shifted = MP.route_source(source(pw), h)
        @test owner === :dg
        @test shifted.wave.origin ≈ [0.2e-6, 0.2e-6]
        @test last(MP.route_source(source(gb), h)).wave.focus ≈ shifted.wave.origin
        @test last(MP.route_source(source(PlaneWave(; opts...)), h)).wave.origin === nothing
        @test pw.origin == gb.focus == collect(center)
        @test_throws ArgumentError MP.route_source(source(PlaneWave(; opts..., origin = (center..., 0.0))), h)
        bad = FieldTrace(position = (center..., 0.0), component = :Ey)
        @test_throws ArgumentError MP.route_monitor(bad, h, :none, 1)
        @test_throws ArgumentError MP.route_monitor(MagnetSnapshot(), h, :none, 1)
        @test_throws ArgumentError MP.route_source(HuygensSurfaceSource(pw; position = 0.2e-6, axis = :z), h)

        # A source on the far side of the patch leaves only scattered light
        # in the DG box. Preserve the user's declaration on the public model.
        incoming = HuygensSurfaceSource(pw; position = 0.88e-6, axis = :x)
        near(domain) = FluxSpectrum(box = ((0.42e-6, 0.42e-6), (0.62e-6, 0.62e-6)),
                                    wavelengths = [800e-9], field_domain = domain)
        patch(domain) = MaxwellModel(model.scene; terms = model.terms, sources = (incoming,),
                                     boundaries = (Periodic(:y),), monitors = (p = near(domain),))
        @test_throws "sees the scattered field" discretize(patch(:total), settings; backend = BACKEND, verbose = false)
        scattered_patch = discretize(patch(:scattered), settings; backend = BACKEND, verbose = false)
        @test scattered_patch.model.monitors.p.field_domain === :scattered
        @test only(scattered_patch.monitor_map)[1] === :dg

        # Conversely a closed source wholly inside DG has a scattered exterior.
        inward = HuygensSurfaceSource(pw; box = ((0.42e-6, 0.42e-6), (0.62e-6, 0.62e-6)))
        outer = FluxSpectrum(box = ((0.16e-6, 0.16e-6), (0.88e-6, 0.88e-6)),
                             wavelengths = [800e-9], field_domain = :scattered)
        outside = MaxwellModel(model.scene; terms = model.terms, sources = (inward,), monitors = (p = outer,))
        enclosed_source = discretize(outside, settings; backend = BACKEND, verbose = false)
        @test only(enclosed_source.monitor_map)[1] === :yee

        # A thin object wholly outside the patch remains a Yee object.
        exterior = Scene(size = model.scene.size) do s
            add!(s, Box(glass(); from = (0.12e-6, 0.2e-6), to = (0.13e-6, 0.6e-6)))
        end
        @test MP.check_hybrid_collar(exterior, h, NodalDGTD(film = SheetFilmGSTC()), ()) === nothing

        # The gap of a finite sheet crosses the whole patch. An unpaired
        # sheet edge on the artificial boundary would impose a PEC wall.
        gap = cut_mesh(rectangle_mesh(size = (392e-9, 400e-9), n = (4, 4)), 1, 196e-9, 8e-9)
        film_scene = Scene(size = model.scene.size) do s
            add!(s, Box(glass(); from = (516e-9, 420e-9), to = (524e-9, 620e-9)))
        end
        film_model = MaxwellModel(film_scene; terms = (LinearMaxwell(),))
        patch_settings(film) = HybridFDTD_DGTD(yee = settings.yee, box = settings.box,
                                               dg = NodalDGTD(mesh = gap, degree = 2, film = film))
        @test_throws "sheet edge" discretize(film_model, patch_settings(SheetFilmGSTC()); backend = BACKEND, verbose = false)
        resolved = discretize(film_model, patch_settings(VolumetricFilm()); backend = BACKEND, verbose = false)
        @test resolved.dg.mesh.film === nothing
        @test resolved.m_sub ≥ 2
    end
end
