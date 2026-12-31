# Checks 7.3-A to 7.3-F: Roofline telemetry, STREAM benchmark, uniform-grid LLG/IFE fast path,
# analytic magnetic energies, batched GPU SheetFilmGSTC, fused TransposedLayerState, ADER_LTS
# register elision, 3D DG DynamicLLG two-level stage-current replay, and the straight 3D DG kernel (7.3-F).

using LinearAlgebra

@testset "7.3 performance engineering and Roofline telemetry" begin
    @testset "7.3-A STREAM benchmark, step_work, roofline_report and preflight" begin
        for T in (Float32, Float64)
            sb = stream_bandwidth(BACKEND, T; n = 1 << 16, warmup_seconds = 0.01, batch_seconds = 0.005, batches = 3)
            @test sb.eltype === T
            @test sb.length == 1 << 16
            @test isfinite(sb.copy_gbs) && sb.copy_gbs > 0
            @test isfinite(sb.triad_gbs) && sb.triad_gbs > 0
            @test sb.peak_gbs == max(sb.copy_gbs, sb.triad_gbs)
        end

        if ON_CUDA
            @test MP.yee_workgroup(BACKEND, (128, 128, 128), Float32) == (32, 4, 1)
            @test MP.yee_workgroup(BACKEND, (128, 128, 128), Float64) === nothing
        end
        # 3D Yee with CPML and anisotropic subpixel smoothing.
        sc3 = Scene(; size = (0.4e-6, 0.4e-6, 0.4e-6))
        add!(sc3, Sphere(Medium("glass"; eps_inf = 2.25); center = (0.2e-6, 0.2e-6, 0.2e-6), radius = 0.08e-6))
        m_yee = MaxwellModel(sc3; terms = (LinearMaxwell(),), boundaries = (CPML(; thickness = 0.08e-6),))
        ws_yee = discretize(m_yee, YeeFDTD(; dx = 20e-9, subpixel = AnisotropicSubpixel());
                            backend = BACKEND, precision = MixedPrecision(), verbose = false)
        for bad in ((; batches = 0), (; warmup_seconds = NaN), (; warmup_seconds = Inf),
                    (; batch_seconds = Inf), (; batch_seconds = -1.0))
            @test_throws ArgumentError stream_bandwidth(BACKEND; n = 16, bad...)
            @test_throws ArgumentError roofline_report(ws_yee; bad...)
        end
        @test ws_yee.n == 0
        wy = step_work(ws_yee)
        @test wy.bytes > 0 && wy.flops > 0 && wy.dofs > 0 && wy.arithmetic_intensity > 0
        ry = roofline_report(ws_yee; warmup_seconds = 0.02, batch_seconds = 0.01, batches = 3,
                             measure_stream = !ON_CUDA, measure_peak = true)
        if ry.device_used_bytes === nothing
            @test ry.device_peak_used_bytes === nothing
        else
            @test ry.device_peak_used_bytes >= ry.device_used_bytes
            @test occursin("peak pool use", sprint(show, ry))
        end
        if !ON_CUDA
            @test ry.roofline_bound == :unknown && isnan(ry.roofline_efficiency)
            @test ry.bandwidth_fraction ≈ ry.effective_bandwidth_gbs / ry.stream_bandwidth_gbs
        end
        @test ry isa RooflineReport
        @test ry.solver == "YeeFDTD" && ry.dimension == 3
        @test isfinite(ry.step_time_s) && ry.step_time_s > 0
        @test isfinite(ry.effective_bandwidth_gbs) && ry.effective_bandwidth_gbs > 0
        @test isfinite(ry.effective_gflops) && ry.effective_gflops > 0
        @test isfinite(ry.dofs_per_second) && ry.dofs_per_second > 0
        @test ry.workspace_bytes > 0
        @test ry.roofline_bound in (:memory, :compute, :unknown)
        ON_CUDA || @test ry.host_alloc_bytes == 0
        txt = sprint(show, ry)
        @test occursin("RooflineReport", txt) && occursin("GB/s", txt) && occursin("GFLOP/s", txt) && occursin("GDOF/s", txt)

        # Active poles per entry can differ even when all sites share a rectangular buffer.
        scene = Scene(; size = (0.6e-6,))
        add!(scene, Slab(gold_drude(); from = 0.1e-6, to = 0.2e-6))
        add!(scene, Slab(gold_cp(); from = 0.3e-6, to = 0.4e-6))
        model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()))
        ws_p = discretize(model, YeeFDTD(; dx = 10e-9); backend = BACKEND, verbose = false)
        poles = only(s for s in ws_p.states if s isa MP.DispersivePolesState)
        np = sum(Array(poles.npoles)[Array(poles.entry_medium)])
        @test 0 < np == poles.active_poles < length(poles.J)
        lm = only(s for s in ws_p.states if s isa MP.LinearMaxwellState)
        # For a sweep without CPML or subpixel tensors, both three-component
        # fields are loaded three times in total and each material index once.
        @test first(MP.term_step_work(lm, ws_p)) ==
              3 * (sizeof(ws_p.E) + sizeof(ws_p.H)) + sizeof(ws_p.material.class)
        @test last(MP.term_step_work(poles, ws_p)) == 6 * length(poles.site_index) + 18 * np

        # Preflight reports work estimate line
        pf = sprint(io -> MP.preflight(io, ws_yee, YeeFDTD(; dx = 20e-9, subpixel = AnisotropicSubpixel())))
        @test occursin("work", pf) && occursin("FLOP/B", pf)
        fill!(ws_yee.E, NaN)
        @test_throws "simulation is unstable" roofline_report(ws_yee; warmup_seconds = 0, batch_seconds = 0.001, batches = 1)

        # 2D & 3D NodalDGTD (RK and ADER_LTS) and HybridFDTD_DGTD
        mesh2 = rectangle_mesh(; size = (0.8e-6, 0.8e-6), n = (4, 4))
        m_dg2 = MaxwellModel(Scene(; size = (0.8e-6, 0.8e-6)); terms = (LinearMaxwell(),), boundaries = (Periodic(:x, :y),))
        ws_dg2 = discretize(m_dg2, NodalDGTD(; mesh = mesh2, degree = 3); backend = BACKEND, verbose = false)
        r_dg2 = roofline_report(ws_dg2; warmup_seconds = 0.01, batch_seconds = 0.005, batches = 2)
        @test r_dg2.solver == "NodalDGTD" && r_dg2.dimension == 2 && r_dg2.effective_bandwidth_gbs > 0
        @test r_dg2.bytes_with_exterior >= r_dg2.bytes_per_step
        @test r_dg2.device_peak_used_bytes === nothing

        stages = length(MP.rk_method(ws_dg2).A)
        @test MP._dg_field_passes(ws_dg2, stages) == 6 * stages
        ws_loss, _ = dg_cell(BACKEND)
        w_loss = step_work(ws_loss)
        base = MP.term_stage_work(first(ws_loss.states), ws_loss, w_loss.stages)
        pml = only(s for s in ws_loss.states if s isa MP.CPMLDGState)
        poles2 = only(s for s in ws_loss.states if s isa MP.DispersivePolesDGState)
        # 3 fields, read q and read/write res, plus the profile and two RK arrays.
        pml_values = 9 * size(ws_loss.q, 1) * length(pml.elements) + length(pml.σ) + 4 * length(pml.aux)
        pole_values = 6 * size(ws_loss.q, 1) * length(poles2.elements) + 8 * length(poles2.J)
        extra = w_loss.stages * sizeof(eltype(ws_loss.q)) * (pml_values + pole_values)
        @test extra > 0 && w_loss.bytes == base[1] + extra
        @test w_loss.bytes_with_exterior == base[2] + extra && w_loss.flops > base[3]

        mesh3 = box_mesh_3d(; size = (0.8e-6, 0.8e-6, 0.8e-6), n = (3, 3, 3))
        m_dg3 = MaxwellModel(Scene(; size = (0.8e-6, 0.8e-6, 0.8e-6)); terms = (LinearMaxwell(),), boundaries = (Periodic(:x, :y, :z),))
        for stp in (RungeKutta(), ADER_LTS())
            ws_dg3 = discretize(m_dg3, NodalDGTD(; mesh = mesh3, degree = 2, stepper = stp); backend = BACKEND, verbose = false)
            if stp isa RungeKutta
                # On the straight mesh, a stage reads two Vec4s of geometry per face
                # on the GPU, six scalars on the CPU. Neighbour reads stay separate.
                w = step_work(ws_dg3)
                np, _, K = size(ws_dg3.q)
                nf = MP.nface_nodes(ws_dg3.mesh.ref)
                nb = sizeof(eltype(ws_dg3.q))
                passes = ON_CUDA ? 4 * w.stages - 1 : 6 * w.stages
                metadata = (11 + 4 * (ON_CUDA ? 8 : 6)) * nb + 1 + 4 * nf * sizeof(Int32)
                @test w.bytes == K * (passes * 6 * np * nb + w.stages * metadata)
                @test w.bytes_with_exterior - w.bytes == K * w.stages * 4 * nf * 6 * nb
            end
            r_dg3 = roofline_report(ws_dg3; warmup_seconds = 0.01, batch_seconds = 0.005, batches = 2)
            @test r_dg3.solver == "NodalDGTD" && r_dg3.dimension == 3 && r_dg3.effective_gflops > 0
        end

        ws_hyb, _ = hybrid_2d_gold(BACKEND)
        r_hyb = roofline_report(ws_hyb; warmup_seconds = 0.01, batch_seconds = 0.005, batches = 2)
        @test r_hyb.solver == "HybridFDTD_DGTD" && r_hyb.dimension == 2 && r_hyb.dofs > 0
        pf_dg = sprint(io -> MP.preflight(io, ws_dg2, NodalDGTD(; mesh = mesh2, degree = 3)))
        @test occursin("work", pf_dg) && occursin("FLOP/B", pf_dg)
    end

    @testset "7.3-B Uniform-grid DynamicLLG + InverseFaradayTorque and analytic energies" begin
        # Analytic magnetic energy fields match ForwardDiff to machine precision.
        Ms = 1.4e5
        m0 = (0.3, -0.5, sqrt(1 - 0.34))
        m1 = (-0.2, 0.6, sqrt(1 - 0.40))
        rvec = (5e-9, 0.0, 0.0)
        for e in (Zeeman((0.1, -0.2, 0.3)), UniaxialAnisotropy(2.5e4; axis = (1.0, 2.0, -1.0)))
            h_ana = MP.local_energy_field(e, m0, Ms)
            g_fd = MP.ForwardDiff.gradient(v -> MP.energy_density(e, (v[1], v[2], v[3]), Ms), collect(m0))
            h_fd = ntuple(a -> -g_fd[a] / Ms, 3)
            @test maximum(abs.(h_ana .- h_fd)) < 1e-13 * maximum(abs, h_fd)
        end
        ex = Exchange(1.3e-11)
        h_ex = MP.joint_energy_field(ex, m0, m1, rvec, Ms)
        g_ex = MP.ForwardDiff.gradient(v -> MP.energy_density(ex, (v[1], v[2], v[3]), m1, rvec, Ms), collect(m0))
        h_ex_fd = ntuple(a -> -g_ex[a] / Ms, 3)
        @test maximum(abs.(h_ex .- h_ex_fd)) < 1e-13 * maximum(abs, h_ex_fd)

        # Uniform fast path vs general SparseRows path: bit-exact / machine precision on both
        # Periodic AND non-periodic PEC wall (half-cell wall volume).
        dims = (16, 10, 10); dx = 10e-9; L = dims .* dx
        mag = Medium("garnet"; eps_inf = 4.0)
        llg = DynamicLLG(mag; saturation = 1.4e5, damping = 0.02, cell = (20e-9, 20e-9, 20e-9),
                         energies = (Zeeman((0.0, 0.0, 0.1)), UniaxialAnisotropy(1e4; axis = :z), Exchange(4e-12)),
                         initial = (0.2, 0.1, sqrt(1 - 0.05)))
        ife = InverseFaradayTorque(mag; strength = 1e-12, wavelength = 800e-9)
        s1 = PlaneWavePulse(; wavelength = 800e-9, duration = 0.4e-15, position = 11 * dx, axis = :x, polarization = :y, amplitude = 1e8, delay = 0.5e-15)
        s2 = PlaneWavePulse(; wavelength = 800e-9, duration = 0.4e-15, position = 11 * dx, axis = :x, polarization = :z, amplitude = 1e8, delay = 0.5e-15 + 0.25 * 800e-9 / MP.c₀)

        strip_uniform(x) = Base.typename(typeof(x)).wrapper((f == :uniform ? nothing : getfield(x, f) for f in fieldnames(typeof(x)))...)
        for (xlo, xhi, bnd) in ((4 * dx, 8 * dx, (Periodic(:x, :y, :z),)), (0.0, 4 * dx, (Periodic(:y, :z),)))
            sc = Scene(; size = L); add!(sc, Slab(mag; axis = :x, from = xlo, to = xhi))
            model = MaxwellModel(sc; terms = (LinearMaxwell(), llg, ife), sources = (s1, s2), boundaries = bnd)
            ws_u = discretize(model, YeeFDTD(; dx); backend = BACKEND, verbose = false)
            ws_g = discretize(model, YeeFDTD(; dx); backend = BACKEND, verbose = false)
            llg_u = only(s for s in ws_u.states if s isa MP.DynamicLLGState)
            ife_u = only(s for s in ws_u.states if s isa MP.InverseFaradayState)
            @test llg_u.uniform !== nothing
            @test MP.array_bytes(llg_u) >= sizeof(llg_u.spins.m) + sizeof(llg_u.coupling.gather.col)
            @test MP.array_bytes(ife_u) >= sizeof(only(ife_u.parts).meter.corner)
            @test (xlo > 0) == (only(ife_u.parts).meter.uniform !== nothing)

            states_g = map(ws_g.states) do st
                if st isa MP.DynamicLLGState
                    strip_uniform(st)
                elseif st isa MP.InverseFaradayState
                    parts_g = map(p -> MP.LightSpin(p.rows, p.product, strip_uniform(p.meter)), st.parts)
                    Base.typename(typeof(st)).wrapper((f == :parts ? parts_g : getfield(st, f) for f in fieldnames(typeof(st)))...)
                else
                    st
                end
            end
            # step! dispatches on the phase schedule. Rebuild it with the sparse states
            # so the reference really runs both general kernels.
            terms = MP.all_terms(ws_g.model)[MP.execution_order(ws_g.model)]
            entries(phase) = MP.phase_entries(phase, terms, states_g)
            schedule = (H = entries(MP.HStep()), E = entries(MP.EStep()), End = entries(MP.EndStep()))
            ws_g2 = MP.YeeWorkspace((f == :states ? states_g : f == :schedule ? schedule : getfield(ws_g, f)
                                     for f in fieldnames(typeof(ws_g)))...)
            lg = only(s for (s, _) in ws_g2.schedule.H if s isa MP.DynamicLLGState)
            ig = only(s for (s, _) in ws_g2.schedule.End if s isa MP.InverseFaradayState)
            @test lg.uniform === nothing && only(ig.parts).meter.uniform === nothing
            initial_m = Array(lg.spins.m)
            # Track optical error across the pulse. A single sample can be near a
            # zero crossing, especially at the wall before the second pulse arrives.
            peak, error_peak = 0.0, 0.0
            for _ in 1:70
                step!(ws_u); step!(ws_g2)
                reference = Array(ig.field)
                peak = max(peak, norm(reference))
                error_peak = max(error_peak, norm(Array(ife_u.field) .- reference))
            end
            @test norm(Array(ws_u.E) .- Array(ws_g2.E)) ≤ 1e-13 * max(norm(Array(ws_g2.E)), 1e-30)
            @test norm(Array(ws_u.H) .- Array(ws_g2.H)) ≤ 1e-13 * max(norm(Array(ws_g2.H)), 1e-30)
            @test Array(lg.spins.m) != initial_m
            mu = [v[a] for a in 1:3, v in Array(llg_u.spins.m)]
            mg = [v[a] for a in 1:3, v in Array(lg.spins.m)]
            @test norm(mu .- mg) ≤ 1e-13 * max(norm(mg), 1e-30)
            @test peak > 0
            @test error_peak ≤ 1e-13 * peak
        end

        # Graded Yee grid falls back cleanly to general SparseRows path.
        xs = [0.0; cumsum([fill(dx, 6); fill(1.2 * dx, 4); fill(dx, 6)])]
        sc_gr = Scene(; size = (xs[end], L[2], L[3])); add!(sc_gr, Slab(mag; axis = :x, from = xs[5], to = xs[9]))
        m_gr = MaxwellModel(sc_gr; terms = (LinearMaxwell(), llg, ife), boundaries = (Periodic(:x, :y, :z),))
        ws_gr = discretize(m_gr, YeeFDTD(; dx = (xs, dx, dx)); backend = BACKEND, verbose = false)
        @test only(s for s in ws_gr.states if s isa MP.DynamicLLGState).uniform === nothing
        @test only(only(s for s in ws_gr.states if s isa MP.InverseFaradayState).parts).meter.uniform === nothing
        for _ in 1:5; step!(ws_gr); end
        @test all(isfinite, Array(ws_gr.E))
    end

    @testset "7.3-C Fused TransposedLayerState exactness and ADER_LTS zero RK registers" begin
        # Fused TransposedLayerState matches discrete M^-1 D M on 3D CPML (both alpha = 0 and alpha > 0).
        L = (1.2e-6, 1.2e-6, 1.2e-6)
        mesh = box_mesh_3d(; size = L, n = (4, 4, 4))
        for α in (0.0, 0.05 * MP.c₀ / 1e-6)
            sc = Scene(; size = L)
            src = PointDipole(; position = L .* 0.5, polarization = :z, wavelength = 800e-9, duration = 4e-15, moment = 1e-22)
            model = MaxwellModel(sc; terms = (LinearMaxwell(),), sources = (src,),
                                 boundaries = (CPML(; thickness = 0.3e-6, alpha = α),))
            s_set = NodalDGTD(; mesh, degree = 2)
            ws_fwd = discretize(model, s_set; backend = BACKEND, verbose = false)
            ws_tr = MP._build_dg_workspace(model, ws_fwd.mesh, s_set, BACKEND, Float64Precision(), OpticalUnits(), false, nothing;
                                           report = false, transposed = true)
            tl = only(s for s in ws_tr.states if s isa MP.TransposedLayerState)
            @test !isempty(tl.elements_host)
            for _ in 1:15; step!(ws_tr); end
            @test all(isfinite, Array(ws_tr.q))
            ON_CUDA || @test minimum(_ -> @allocated(step!(ws_tr)), 1:5) == 0

            # Independent dense reference on every layer element. Exercise a nonzero
            # RK history and nonuniform fields so dropping either mass transform fails.
            n = MP.nnodes(ws_tr.mesh)
            q = reshape(sin.(1:length(ws_tr.q)), size(ws_tr.q))
            copyto!(ws_tr.q, q)
            fill!(ws_tr.res, 0)
            fill!(tl.register, 0.15)
            fill!(tl.memory.aux, 0.2)
            info = MP.StageInfo(ws_tr.n, ws_tr.t, ws_tr.mesh.dt, -0.25, 0.5)
            memory = MP.Adapt.adapt(Array, tl.memory)
            mass, kinds = Array(tl.mass), Array(tl.kind)
            expected, reg = zeros(size(q)), zeros(size(tl.register))
            for (d, k) in enumerate(tl.elements_host)
                M = mass[:, :, kinds[d]]
                u = M * q[1:n, :, k]
                rates = similar(u)
                for i in 1:n
                    du, dp = MP.node_rates(memory, MP.node_constants(memory, i, d),
                                           Tuple(u[i, :]), MP.node_memory(memory, i, d))
                    rates[i, :] .= du
                    reg[i, :, d] .= info.a * 0.15 .+ info.dt .* dp
                end
                expected[1:n, :, k] .= info.dt .* (M \ rates)
            end
            MP.apply_term!(tl, ws_tr, MP.RKStage(), info)
            @test norm(expected) > 0
            @test Array(ws_tr.res) ≈ expected rtol = 1e-13
            @test Array(tl.register) ≈ reg rtol = 1e-13
            @test Array(tl.memory.aux)[1:n, :, :] ≈ 0.2 .+ info.b .* permutedims(reg, (1, 3, 2)) rtol = 1e-13
        end

        # ADER_LTS elides unused RK registers on 3D CPML and DispersivePoles.
        mesh_p = box_mesh_3d(; size = L, n = (6, 6, 6))
        sc_p = Scene(; size = L)
        add!(sc_p, Box(gold_drude(); from = (0.4e-6, 0.4e-6, 0.4e-6), to = (0.8e-6, 0.8e-6, 0.8e-6)))
        m_p = MaxwellModel(sc_p; terms = (LinearMaxwell(), DispersivePoles()),
                           boundaries = (CPML(; thickness = 0.2e-6),))
        ws_rk = discretize(m_p, NodalDGTD(; mesh = mesh_p, degree = 2, stepper = RungeKutta()); backend = BACKEND, verbose = false)
        ws_lts = discretize(m_p, NodalDGTD(; mesh = mesh_p, degree = 2, stepper = ADER_LTS()); backend = BACKEND, verbose = false)
        @test sizeof(only(s for s in ws_rk.states if s isa MP.CPMLDG3DState).r) > 0
        @test sizeof(only(s for s in ws_lts.states if s isa MP.CPMLDG3DState).r) == 0
        @test sizeof(only(s for s in ws_rk.states if s isa MP.DispersivePolesDG3DState).rP) > 0
        @test sizeof(only(s for s in ws_lts.states if s isa MP.DispersivePolesDG3DState).rP) == 0
        @test sizeof(only(s for s in ws_lts.states if s isa MP.DispersivePolesDG3DState).rJ) == 0
        for _ in 1:3; step!(ws_lts); end
        @test all(isfinite, Array(ws_lts.q))
    end

    @testset "7.3-D 3D DG DynamicLLG two-level stage-current replay" begin
        L = (0.6e-6, 0.6e-6, 0.6e-6)
        mag = Medium("garnet"; eps_inf = 4.0, poles = [Drude(omega_p = 2e15, gamma = 1e14, omega_c = 1.2e14)])
        sc = Scene(; size = L); add!(sc, Box(mag; from = (0.2e-6, 0.2e-6, 0.2e-6), to = (0.4e-6, 0.4e-6, 0.4e-6)))
        mesh = box_mesh_3d(; size = L, n = (3, 3, 3))
        settings = NodalDGTD(; mesh, degree = 2)
        function mk(θ)
            llg = DynamicLLG(mag; saturation = 1.4e5, damping = 0.05, cell = (0.2e-6, 0.2e-6, 0.2e-6),
                             energies = (Zeeman((0.0, 0.0, 0.2)), UniaxialAnisotropy(1e4; axis = :z)),
                             initial = (0.3, 0.1, sqrt(1 - 0.1)))
            src = PointDipole(; position = (0.1e-6, 0.3e-6, 0.3e-6), wavelength = 800e-9, duration = 2e-15, moment = θ.moment)
            MaxwellModel(sc; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(), llg),
                         sources = (src,), boundaries = (Periodic(:x, :y, :z),),
                         monitors = (snap = MagnetSnapshot(; after = 0.0),))
        end
        θ0 = (moment = 1e-20,)
        ws0 = discretize(mk(θ0), settings; backend = BACKEND, verbose = false)
        tstop = 7 * MP.si(ws0.units, ws0.mesh.dt, MP.Time())
        opts = (; backend = BACKEND, precision = Float64Precision(), units = OpticalUnits(), verbose = false)
        obj(r) = sum(abs2, r.snap.m[1, :]) + 0.3 * sum(r.snap.m[2, :])
        g_full = MP.switching_gradient(obj, mk, θ0, settings; tstop, steps = nothing, options = opts, stage_window = 7)
        g_sw2 = MP.switching_gradient(obj, mk, θ0, settings; tstop, steps = nothing, options = opts, stage_window = 2)
        g_sw3 = MP.switching_gradient(obj, mk, θ0, settings; tstop, steps = nothing, options = opts, stage_window = 3)
        @test abs(g_full.gradient.moment) > 0
        @test abs(g_sw2.gradient.moment - g_full.gradient.moment) ≤ 1e-13 * max(abs(g_full.gradient.moment), 1e-30)
        @test abs(g_sw3.gradient.moment - g_full.gradient.moment) ≤ 1e-13 * max(abs(g_full.gradient.moment), 1e-30)
        # Force two outer boundaries and a short tail as well as inner replay.
        g_nested = MP.switching_gradient(obj, mk, θ0, settings; tstop, steps = nothing, options = opts, stretch = 3, stage_window = 2)
        @test g_nested.gradient.moment ≈ g_full.gradient.moment rtol = 1e-13
        run_full = MP.magnet_run(mk(θ0), settings, tstop, opts, nothing; stage_window = 7)
        run_sw2 = MP.magnet_run(mk(θ0), settings, tstop, opts, nothing; stage_window = 2)
        @test sizeof(run_full.record.currents) * 2 == sizeof(run_sw2.record.currents) * 7
        MP.give_back!(run_full); MP.give_back!(run_sw2)
    end

    @testset "7.3-E KernelOps hygiene and zero-copy CPU host helpers" begin
        sc = Scene(; size = (0.32e-6, 0.32e-6, 0.32e-6))
        m = MaxwellModel(sc; terms = (LinearMaxwell(),), boundaries = (CPML(; thickness = 0.06e-6),))
        ws = discretize(m, YeeFDTD(; dx = 20e-9); backend = BACKEND, verbose = false)
        rs = MP.RunState(ws)
        @test !any(x -> x isa MP.KernelOps, rs.objects)
        ON_CUDA && @test !any(x -> MP.present(x) isa CUDA.CuDeviceArray, rs.arrays)
        lm = only(s for s in ws.states if s isa MP.LinearMaxwellState)
        saved = MP.checkpoint_state(lm, ws)
        io_state = MP.checkpoint_state_io(lm, ws)
        @test saved["stretch_H_1"] !== lm.stretch_H[1].ψ
        @test (io_state["stretch_H_1"] === lm.stretch_H[1].ψ) == !ON_CUDA
        @test MP.array_bytes(MP.KernelOps((; storage = zeros(10)))) == 0
        a = zeros(Float64, 4, 4)
        @test MP.host_array(a) === a
    end

    @testset "7.3-F Straight 3D DG elements with two flux numbers per face node" begin
        # The two numbers and the tangents give the six components of upwind_3d.
        face = zeros(6, 4, 5)
        for k in 1:5, f in 1:4
            n = k == 5 ? [Float64(a == min(f, 3)) for a in 1:3] : normalize([sin(3f + k), cos(5f - k), sin(f * k + 1)])
            Z⁻, Z⁺ = 1 / k, 0.3 + 0.2f
            face[:, f, k] = [n; 2.5 / (Z⁻ + Z⁺); Z⁻; Z⁺]
        end
        # A curved element has zero affine scale and normal. Mixed meshes keep
        # a slot for it between the straight elements in global element order.
        mixed = cat(face[:, :, 1:2], zeros(6, 4, 1), face[:, :, 3:5]; dims = 3)
        for T in (Float32, Float64)
            slots = MP.face_frames(T, mixed)
            @test all(v -> all(iszero, MP.numbers(v)), slots[:, :, 3])
            @test slots[:, :, [1, 2, 4, 5, 6]] == MP.face_frames(T, face)
        end
        frame, worst = MP.face_frames(Float64, face), 0.0
        for k in 1:5, f in 1:4
            Δ = [cos(7c + f + 2k) for c in 1:6]
            t₁..., κ = MP.numbers(frame[1, f, k])
            t₂..., κZ = MP.numbers(frame[2, f, k])
            y₁, y₂ = κ * dot(t₁, Δ[1:3]) - κZ * dot(t₂, Δ[4:6]), κ * dot(t₂, Δ[1:3]) + κZ * dot(t₁, Δ[4:6])
            flux = [y₁ .* t₁ .+ y₂ .* t₂...; face[5, f, k] .* (y₂ .* t₁ .- y₁ .* t₂)...]
            worst = max(worst, norm(flux .- MP.upwind_3d(face[:, f, k]..., Δ...)) / norm(flux))
        end
        @test worst < 1e-14

        # On a card: steps from the same field as on the processor, with two media, metal walls or open
        # boundaries, layers and poles, so that all three kinds of update take part.
        L = (0.8e-6, 0.8e-6, 0.8e-6)
        gold = Medium("Drude"; eps_inf = 2.0, poles = (Drude(; omega_p = 5e15, gamma = 1e14),))
        for degree in (ON_CUDA ? (1:5) : ()), layered in (false, true)
            # 162 elements leave a partial last workgroup at every degree.
            mesh = box_mesh_3d(; size = L, n = layered ? (4, 4, 4) : (3, 3, 3))
            sc = Scene(; size = L)
            from = layered ? (0.2e-6, 0.2e-6, 0.2e-6) : L ./ 3
            to = layered ? (0.6e-6, 0.4e-6, 0.6e-6) : 2 .* L ./ 3
            add!(sc, Box(Medium("glass"; eps_inf = 2.25); from, to))
            layered && add!(sc, Box(gold; from = (0.2e-6, 0.4e-6, 0.2e-6), to = (0.6e-6, 0.6e-6, 0.6e-6)))
            model = MaxwellModel(sc; terms = layered ? (LinearMaxwell(), DispersivePoles()) : (LinearMaxwell(),),
                                 boundaries = layered ? (CPML(; thickness = 0.2e-6),) : ())
            for (precision, limit) in ((Float64Precision(), 1e-12), (MixedPrecision(), 5e-6))
                runs = map((MP.CPU(), BACKEND)) do backend
                    ws = discretize(model, NodalDGTD(; mesh, degree); backend, precision, verbose = false)
                    x, y, z = (Array(c)[1:MP.nnodes(ws.mesh), :] for c in MP.coordinates(ws.mesh))
                    q = zeros(eltype(ws.q), size(ws.q))
                    for c in 1:6
                        q[1:size(x, 1), c, :] .= sin.(9e6 .* x .+ c) .* cos.(7e6 .* y .- c) .* sin.(8e6 .* z .+ 0.5c)
                    end
                    copyto!(ws.q, q)
                    if backend === BACKEND && !layered
                        # Stage 1 must overwrite the old bulk residual, even in the tail.
                        fill!(ws.res, eltype(ws.res)(NaN))
                    end
                    foreach(_ -> step!(ws), 1:3)
                    Float64.(Array(ws.q)[1:size(x, 1), :, :])
                end
                for c in 1:6
                    reference = @view runs[1][:, c, :]
                    result = @view runs[2][:, c, :]
                    @test norm(result - reference) < limit * norm(reference)
                end
                @test norm(runs[1]) > 1                # the field is still there
            end
        end
    end
end
