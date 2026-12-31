# Checks 7.2-A to 7.2-F: persistent HDF5 checkpointing, schema/provenance validation,
# bit-exact mid-pulse/odd-step restart across YeeFDTD, NodalDGTD (including ADER_LTS and
# adaptive RefinementPolicy), magneto-photonics (with thermal noise and standalone
# MagneticState/SpinState), HybridFDTD_DGTD, and periodic checkpointing via solve!.

using HDF5

"Recursive bit-exact equality check (treating NaN == NaN in non-travelling diffraction directions)."
function exact_equal(a, b)
    typeof(a) == typeof(b) || return false
    if a isa NamedTuple
        keys(a) == keys(b) || return false
        return all(k -> exact_equal(getfield(a, k), getfield(b, k)), keys(a))
    elseif a isa Tuple
        length(a) == length(b) || return false
        return all(((x, y),) -> exact_equal(x, y), zip(a, b))
    elseif a isa AbstractArray
        size(a) == size(b) || return false
        return isequal(Array(a), Array(b))
    else
        return isequal(a, b)
    end
end

"Advance `ws` by `n` steps."
function step_n!(ws, n::Int)
    for _ in 1:n
        step!(ws)
    end
    return ws
end

"Compare continuous run (`n1 + n2` steps) against split run (save at `n1`, load/resume, run `n2`)."
function check_restart_exact(build::Function, n1::Int, n2::Int; dir::String, name::String,
                             use_resume::Bool = false, model = nothing, settings = nothing,
                             precision = nothing, units = nothing)
    ws_ref = build()
    step_n!(ws_ref, n1 + n2)
    f_ref, r_ref = fields(ws_ref), results(ws_ref)

    ws_split = build()
    step_n!(ws_split, n1)
    path = joinpath(dir, "$(name).h5")
    saved = save_checkpoint(path, ws_split)
    @test isfile(saved)

    ws_loaded = if use_resume
        resume_from(saved, model, settings; backend = BACKEND, precision, units, verbose = false)
    else
        ws_fresh = build()
        load_checkpoint!(ws_fresh, saved)
        ws_fresh
    end
    @test ws_loaded.n == n1
    @test ws_loaded.t == ws_split.t
    step_n!(ws_loaded, n2)
    @test ws_loaded.n == ws_ref.n
    @test ws_loaded.t == ws_ref.t
    @test exact_equal(fields(ws_loaded), f_ref)
    @test exact_equal(results(ws_loaded), r_ref)
    return ws_loaded, saved
end

@testset "7.2 persistent HDF5 checkpointing and restart" begin
    mktempdir() do dir
        @testset "7.2-A schema, provenance, SHA-256, atomic writes and validation" begin
            # NIST FIPS 180-4 SHA-256 vectors.
            @test MP.sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
            @test MP.sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
            @test MP.utc_timestamp_iso8601(0) == "1970-01-01T00:00:00Z"
            @test MP.utc_timestamp_iso8601(1700000000) == "2023-11-14T22:13:20Z"

            scene = Scene1D(length = 4e-6) do s
                add!(s, Slab(gold_drude(); from = 2.0e-6, to = 2.02e-6))
            end
            model = MaxwellModel(scene;
                terms = (LinearMaxwell(), DispersivePoles()),
                sources = (PlaneWavePulse(wavelength = 800e-9, duration = 5e-15, position = 1.0e-6),),
                boundaries = (MurBoundary(),),
                monitors = (r = FluxSpectrum(position = 0.8e-6, wavelengths = [800e-9], field_domain = :scattered),
                            p = FieldTrace(position = (1.5e-6,), component = :Ey),
                            l = EnergyLedger(every = 5, box = ((0.5e-6,), (3.5e-6,)))))
            settings = YeeFDTD(dx = 10e-9, courant = 1.0)
            units = OpticalUnits(L₀ = 500e-9, E₀ = 1e6)
            ws = discretize(model, settings; backend = BACKEND, units, verbose = false)

            # Pre-step (n = 0) round-trip with custom units and metadata.
            p0 = joinpath(dir, "step0.h5")
            meta = (run_id = "test-001", iteration = 7, fluence = 3.5, active = true, tags = [1, 2, 3], z = 1.5 - 2.5im)
            save_checkpoint(p0, ws; metadata = meta)
            info0 = checkpoint_info(p0)
            @test info0.format == "MagnetoPhotonic.Checkpoint"
            @test info0.schema_version == 1
            @test info0.kind == "yee"
            @test info0.dimension == 1
            @test info0.step == 0
            @test info0.t == 0.0
            @test info0.units_L0 == 500e-9
            @test info0.units_E0 == 1e6
            @test info0.precision == "Float64Precision"
            @test info0.field_type == "Float64"
            @test info0.accum_type == "Float64"
            @test info0.complex_fields == false
            @test info0.mpi_ranks == 1
            @test info0.refined == false
            @test length(info0.solver_fingerprint) == length(info0.mesh_hash) == 64
            @test info0.manifest_hash == "unknown" || length(info0.manifest_hash) == 64
            @test occursin(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$", info0.timestamp_utc)
            @test info0.metadata["run_id"] == "test-001"
            @test info0.metadata["iteration"] == 7
            @test info0.metadata["fluence"] == 3.5
            @test info0.metadata["active"] === true
            @test info0.metadata["tags"] == [1, 2, 3]
            @test info0.metadata["z"] == 1.5 - 2.5im

            ws0 = resume_from(p0, model, settings; backend = BACKEND, verbose = false)
            @test ws0.units.L₀ == 500e-9 && ws0.units.E₀ == 1e6
            step_n!(ws, 35)
            step_n!(ws0, 35)
            @test exact_equal(fields(ws), fields(ws0))
            @test exact_equal(results(ws), results(ws0))

            # Exercise the generic hook on the same HDF5 value encoding as a custom term.
            custom = (gain = Ref((2.0, -1.0)), samples = UInt16[], active = Ref(true))
            saved_custom = MP.checkpoint_state(custom, ws)
            pcustom = save_checkpoint(joinpath(dir, "custom.h5"), ws; metadata = saved_custom)
            custom.gain[] = (0.0, 0.0)
            custom.active[] = false
            MP.restore_checkpoint_state!(custom, checkpoint_info(pcustom).metadata, ws)
            @test custom.gain[] == (2.0, -1.0) && custom.active[]
            @test checkpoint_info(pcustom).metadata["samples"] isa Vector{UInt16}

            # Atomic overwrite leaves no temporary sibling files.
            save_checkpoint(p0, ws; metadata = Dict("note" => "overwritten"))
            @test checkpoint_info(p0).step == 35
            @test checkpoint_info(p0).metadata["note"] == "overwritten"
            @test isempty(filter(f -> occursin(".tmp.", f), readdir(dir)))

            # Error handling on missing, corrupted, wrong-version, and mismatched checkpoints.
            @test_throws ArgumentError checkpoint_info(joinpath(dir, "does_not_exist.h5"))
            @test_throws ArgumentError load_checkpoint(p0)

            bad_fmt = joinpath(dir, "bad_format.h5")
            HDF5.h5open(bad_fmt, "w") do f
                HDF5.attrs(f)["format"] = "OtherFormat"
                HDF5.attrs(f)["schema_version"] = Int32(1)
            end
            @test_throws ArgumentError checkpoint_info(bad_fmt)

            bad_ver = joinpath(dir, "bad_version.h5")
            HDF5.h5open(bad_ver, "w") do f
                HDF5.attrs(f)["format"] = MP.CHECKPOINT_FORMAT
                HDF5.attrs(f)["schema_version"] = Int32(99)
            end
            @test_throws ArgumentError checkpoint_info(bad_ver)

            # Mismatched grid / model rejected under check_model = true.
            ws_other = discretize(model, YeeFDTD(dx = 20e-9, courant = 1.0); backend = BACKEND, units, verbose = false)
            @test_throws ArgumentError load_checkpoint!(ws_other, p0)
            ws_other_u = discretize(model, settings; backend = BACKEND, units = OpticalUnits(), verbose = false)
            @test_throws ArgumentError load_checkpoint!(ws_other_u, p0)

            # A misdirected or failed save must leave the last good file intact.
            original = read(p0)
            siblings = readdir(dir)
            @test_throws ArgumentError save_checkpoint(dir, ws)
            @test_throws ArgumentError save_checkpoint(p0, ws; metadata = (invalid = nothing,))
            @test_throws ArgumentError save_checkpoint(p0, ws; metadata = Dict("/outside" => 1))
            unstable = discretize(model, settings; backend = BACKEND, units, verbose = false)
            fill!(unstable.H, NaN)
            @test_throws ArgumentError save_checkpoint(p0, unstable)
            @test readdir(dir) == siblings && read(p0) == original

            # Same shapes and state types, different source or monitor parameters.
            changed = MaxwellModel(scene; model.terms, model.boundaries, model.monitors,
                sources = (PlaneWavePulse(wavelength = 750e-9, duration = 5e-15, position = 1.0e-6),))
            @test_throws ArgumentError resume_from(p0, changed, settings; backend = BACKEND)
            moved = MaxwellModel(scene; model.terms, model.sources, model.boundaries,
                monitors = merge(model.monitors, (p = FieldTrace(position = (1.6e-6,), component = :Ey),)))
            @test_throws ArgumentError resume_from(p0, moved, settings; backend = BACKEND)

            # Same endpoint, number of sites and minimum spacing. Only interior nodes differ.
            gridmodel = MaxwellModel(Scene1D(length = 1e-6); terms = (LinearMaxwell(),))
            graded(x) = discretize(gridmodel, YeeFDTD(dx = [0.0, 1e-7, x, 1e-6]);
                                   backend = BACKEND, verbose = false)
            ga, gb = graded(3e-7), graded(4e-7)
            @test ga.grid.dt == gb.grid.dt
            pg = save_checkpoint(joinpath(dir, "graded.h5"), ga)
            @test_throws ArgumentError load_checkpoint!(gb, pg)
            @test load_checkpoint!(gb, pg; check_model = false) === gb

            # Late errors must be discovered before touching the live fields and clock.
            target = discretize(model, settings; backend = BACKEND, units, verbose = false)
            fill!(target.E, 0.125)
            initial = fields(target)
            broken = joinpath(dir, "broken.h5")
            for (group, key, value) in (("monitors", "count", 0), ("clock", "step", -1),
                                        ("clock", "t_internal", NaN), ("provenance", "mpi_ranks", 2))
                write(broken, original)
                HDF5.h5open(broken, "r+") do file
                    HDF5.attrs(file[group])[key] = value
                end
                @test_throws ArgumentError load_checkpoint!(target, broken; check_model = false)
                @test target.n == 0 && target.t == 0 && exact_equal(fields(target), initial)
            end
            for (group, key) in (("fields", "H"), ("monitors/002", "values"))
                write(broken, original)
                HDF5.h5open(broken, "r+") do file
                    HDF5.delete_object(file[group], key)
                end
                @test_throws ArgumentError load_checkpoint!(target, broken)
                @test target.n == 0 && target.t == 0 && exact_equal(fields(target), initial)
            end

            write(broken, original)
            HDF5.h5open(broken, "r+") do file
                file["fields/H"][1, 1, 1, 1] = Inf
            end
            @test_throws ArgumentError load_checkpoint!(target, broken)
            @test target.n == 0 && exact_equal(fields(target), initial)

            # Invalid checkpoint_every arguments on solve!.
            @test_throws ArgumentError solve!(target; tstop = 1e-15, checkpoint_path = dir)
            @test target.n == 0
            @test_throws ArgumentError solve!(ws; tstop = 1e-15, checkpoint_every = 10)
            @test_throws ArgumentError solve!(ws; tstop = 1e-15, checkpoint_path = p0, checkpoint_every = -1)
        end

        @testset "7.2-B YeeFDTD bit-exact restart (1D/2D/3D, custom term, Bloch, ports, MixedPrecision)" begin
            # 1D slab with MurBoundary + custom AbstractTerm (ToyElectronHeat) + EnergyLedger + FluxSpectrum + FieldTrace.
            scene1 = Scene1D(length = 3e-6) do s
                add!(s, Slab(gold_drude(); from = 1.4013e-6, to = 1.4313e-6))
            end
            m1 = MaxwellModel(scene1;
                terms = (LinearMaxwell(), DispersivePoles(damping_scale = :hot_damping),
                         ToyElectronHeat(heat_capacity = 2e4, damping_per_kelvin = 0.02)),
                sources = (PlaneWavePulse(wavelength = 800e-9, duration = 5e-15, position = 0.7e-6, amplitude = 1e9),),
                boundaries = (MurBoundary(),),
                monitors = (r = FluxSpectrum(position = 0.5e-6, wavelengths = [700e-9, 800e-9], field_domain = :scattered),
                            t = FluxSpectrum(position = 2.5e-6, wavelengths = [700e-9, 800e-9]),
                            p = FieldTrace(position = (1.42e-6,), component = :Ey, every = 3),
                            spec = FieldSpectrum(position = (2.1e-6,), wavelengths = [800e-9]),
                            ledger = EnergyLedger(every = 7, box = ((0.3e-6,), (2.7e-6,)))))
            s1 = YeeFDTD(dx = 10e-9, courant = 0.9)
            check_restart_exact(() -> discretize(m1, s1; backend = BACKEND, verbose = false), 73, 45;
                                dir, name = "yee_1d_custom", use_resume = true, model = m1, settings = s1)

            # 2D TotalFieldBox + CPML + box FluxSpectrum + EnergyLedger + FieldSpectrum + FieldTrace.
            scene2 = Scene(size = (1.2e-6, 1.0e-6)) do s
                add!(s, Sphere(gold_cp(); center = (0.6e-6, 0.5e-6), radius = 0.08e-6))
            end
            m2 = MaxwellModel(scene2;
                terms = (LinearMaxwell(), DispersivePoles()),
                sources = (PlaneWavePulse(wavelength = 700e-9, duration = 4e-15, position = 0.6e-6, axis = :x, polarization = :y,
                                          box = ((0.4e-6, 0.3e-6), (0.8e-6, 0.7e-6))),),
                boundaries = (CPML(thickness = 0.2e-6),),
                monitors = (scat = FluxSpectrum(box = ((0.3e-6, 0.25e-6), (0.9e-6, 0.75e-6)), wavelengths = [700e-9], field_domain = :scattered),
                            abs = FluxSpectrum(box = ((0.45e-6, 0.35e-6), (0.75e-6, 0.65e-6)), wavelengths = [700e-9]),
                            ledger = EnergyLedger(every = 9, box = ((0.25e-6, 0.25e-6), (0.95e-6, 0.75e-6))),
                            spec = FieldSpectrum(position = (0.7e-6, 0.5e-6), wavelengths = [700e-9]),
                            probe = FieldTrace(position = (0.6e-6, 0.5e-6), component = :Ey)))
            s2 = YeeFDTD(dx = 20e-9, courant = 0.99)
            check_restart_exact(() -> discretize(m2, s2; backend = BACKEND, verbose = false), 57, 43;
                                dir, name = "yee_2d_tfbox", use_resume = true, model = m2, settings = s2)

            # 2D BlochPeriodic + HuygensSurfaceSource + NearToFarMonitor + complex FieldTrace.
            check_restart_exact(() -> first(lit_cell(2, :yee, BACKEND; every = 11)), 63, 41;
                                dir, name = "yee_2d_bloch")

            # 2D ModeSource + SParameterMonitor on Yee.
            check_restart_exact(() -> first(lit_guide(2, :yee, BACKEND; every = 11)), 59, 45;
                                dir, name = "yee_2d_ports")

            # 3D AnisotropicSubpixel + CPML + Periodic + PointDipole in Float64Precision and MixedPrecision.
            scene3 = Scene(size = (0.4e-6, 0.4e-6, 1.2e-6)) do s
                add!(s, Sphere(Medium("glass"; eps_inf = 2.25); center = (0.2e-6, 0.2e-6, 0.55e-6), radius = 0.1e-6))
                add!(s, Sphere(gold_drude(); center = (0.2e-6, 0.2e-6, 0.75e-6), radius = 0.07e-6))
            end
            m3 = MaxwellModel(scene3;
                terms = (LinearMaxwell(), DispersivePoles()),
                sources = (PlaneWavePulse(wavelength = 800e-9, duration = 5e-15, position = 0.35e-6, axis = :z, polarization = :x),
                           PointDipole(position = (0.2e-6, 0.2e-6, 0.85e-6), wavelength = 700e-9, duration = 4e-15, moment = 1e-22)),
                boundaries = (CPML(thickness = 0.2e-6), Periodic(:x, :y)),
                monitors = (t = FluxSpectrum(position = 0.9e-6, wavelengths = [700e-9, 800e-9], axis = :z),
                            p = FieldTrace(position = (0.2e-6, 0.2e-6, 0.6e-6), component = :Ex)))
            s3 = YeeFDTD(dx = 25e-9, courant = 0.95, subpixel = AnisotropicSubpixel())
            for (tag, prec) in (("f64", Float64Precision()), ("mixed", MixedPrecision()))
                ws_loaded, pth = check_restart_exact(
                    () -> discretize(m3, s3; backend = BACKEND, precision = prec, verbose = false), 37, 29;
                    dir, name = "yee_3d_subpixel_$(tag)", use_resume = true, model = m3, settings = s3)
                @test ws_loaded.precision === prec
                @test checkpoint_info(pth).precision == MP.precision_name(prec)
            end
        end

        @testset "7.2-C NodalDGTD bit-exact restart (2D/3D, CFS-PML, SphericalPML, Film, Bloch, Ports, LTS, Refinement)" begin
            alpha = 0.1 * MP.c₀ / 1e-6

            # 2D DG + DispersivePoles + CPML(alpha > 0) + EnergyLedger + FluxSpectrum + FieldSpectrum + FieldTrace.
            scene_dg2 = Scene(size = (2.0e-6, 1.6e-6)) do s
                add!(s, Box(gold_cp(); from = (0.9e-6, 0.7e-6), to = (1.1e-6, 0.9e-6)))
            end
            m_dg2 = MaxwellModel(scene_dg2;
                terms = (LinearMaxwell(), DispersivePoles()),
                sources = (PlaneWavePulse(wavelength = 0.7e-6, duration = 4e-15, position = 1.0e-6, axis = :x, polarization = :y,
                                          delay = 4.2e-6 / MP.c₀, box = ((0.6e-6, 0.5e-6), (1.4e-6, 1.1e-6))),),
                boundaries = (CPML(thickness = 0.3e-6, alpha = alpha),),
                monitors = (p = FieldTrace(position = (1.0e-6, 0.8e-6), component = :Ey, every = 2),
                            spec = FieldSpectrum(position = (1.25e-6, 0.8e-6), wavelengths = [700e-9]),
                            f = FluxSpectrum(box = ((0.5e-6, 0.4e-6), (1.5e-6, 1.2e-6)), wavelengths = [700e-9], field_domain = :scattered),
                            l = EnergyLedger(every = 7, box = ((0.4e-6, 0.35e-6), (1.6e-6, 1.25e-6)))))
            s_dg2 = NodalDGTD(mesh = rectangle_mesh(size = (2.0e-6, 1.6e-6), n = (20, 16)), degree = 3)
            check_restart_exact(() -> discretize(m_dg2, s_dg2; backend = BACKEND, verbose = false), 41, 27;
                                dir, name = "dg_2d_cfspml", use_resume = true, model = m_dg2, settings = s_dg2)

            # Permuting the same triangles would assign the saved q columns to other elements.
            reordered = TriangleMesh(s_dg2.mesh.points, reverse(s_dg2.mesh.triangles))
            reordered_settings = NodalDGTD(mesh = reordered, degree = 3)
            @test_throws ArgumentError resume_from(joinpath(dir, "dg_2d_cfspml.h5"), m_dg2,
                                                    reordered_settings; backend = BACKEND)

            # 2D SheetFilmGSTC + FluxSpectrum (film edges) + EnergyLedger.
            check_restart_exact(() -> first(dg_film(2, BACKEND; every = 11)), 39, 25; dir, name = "dg_2d_film")

            # 2D BlochPeriodic + NearToFarMonitor on DG.
            check_restart_exact(() -> first(lit_cell(2, :dg, BACKEND; every = 11)), 37, 23; dir, name = "dg_2d_bloch")

            # 2D ModeSource + SParameterMonitor on DG.
            check_restart_exact(() -> first(lit_guide(2, :dg, BACKEND; every = 11)), 35, 25; dir, name = "dg_2d_ports")

            # 3D DG + CPML(alpha > 0) (PermutedDimsArray on CPU / q_next ping-pong on CUDA) in Float64 (LSRK14) & Mixed (LSRK5).
            L = 1.6e-6
            scene_dg3 = Scene(size = (L, L, L)) do s
                add!(s, Box(gold_cp(); from = (0.6e-6, 0.6e-6, 0.6e-6), to = (1.0e-6, 1.0e-6, 1.0e-6)))
            end
            m_dg3 = MaxwellModel(scene_dg3;
                terms = (LinearMaxwell(), DispersivePoles()),
                sources = (PlaneWavePulse(wavelength = 0.7e-6, duration = 4e-15, position = 0.8e-6, axis = :z, polarization = :x,
                                          delay = 4.2e-6 / MP.c₀, box = ((0.4e-6, 0.4e-6, 0.4e-6), (1.2e-6, 1.2e-6, 1.2e-6))),),
                boundaries = (CPML(thickness = 0.2e-6, alpha = alpha),),
                monitors = (p = FieldTrace(position = (0.8e-6, 0.8e-6, 0.8e-6), component = :Ex),
                            l = EnergyLedger(every = 5, box = ((0.3e-6, 0.3e-6, 0.3e-6), (1.3e-6, 1.3e-6, 1.3e-6)))))
            s_dg3 = NodalDGTD(mesh = box_mesh_3d(size = (L, L, L), n = (8, 8, 8)), degree = 2)
            for (tag, prec) in (("f64", Float64Precision()), ("mixed", MixedPrecision()))
                check_restart_exact(
                    () -> Base.CoreLogging.with_logger(Base.CoreLogging.NullLogger()) do
                        discretize(m_dg3, s_dg3; backend = BACKEND, precision = prec, verbose = false)
                    end, 19, 13; dir, name = "dg_3d_cfspml_$(tag)")
            end

            # 3D curved ball with SphericalPML(alpha > 0) + PointDipole + FluxSpectrum(sphere) + EnergyLedger.
            check_restart_exact(() -> first(dg_ball(BACKEND; every = 7)), 21, 15; dir, name = "dg_3d_ball")

            # ADER_LTS (2D and 3D).
            check_restart_exact(() -> first(dg_cell(BACKEND; every = 7, LOCAL_STEPS...)), 17, 13; dir, name = "dg_2d_lts")
            check_restart_exact(() -> first(dg_cell_3d(BACKEND; every = 7, LOCAL_STEPS...)), 11, 9; dir, name = "dg_3d_lts")

            # Adaptive RefinementPolicy: checkpoint AFTER mesh has adapted, restore into a brand-new unrefined
            # coarse workspace, verify exact tree/history/metrics restoration, and continue through further adaptation!
            ref_opts = (; stepper = ADER_LTS(), refinement = RefinementPolicy(tolerance = 3e-2, halvings = 3, amplitude = 1.0))
            ws_ref_a = first(dg_cell(BACKEND; every = 7, ref_opts...))
            r_ref_a = solve!(ws_ref_a; tstop = 27e-15)
            f_ref_a = fields(ws_ref_a)
            @test length(ws_ref_a.refinement.history) ≥ 2

            ws_sp_a = first(dg_cell(BACKEND; every = 7, ref_opts...))
            solve!(ws_sp_a; tstop = 18e-15)
            @test length(ws_sp_a.refinement.history) ≥ 1
            p_ref = joinpath(dir, "dg_2d_adaptive.h5")
            save_checkpoint(p_ref, ws_sp_a)
            @test checkpoint_info(p_ref).refined === true

            ws_fresh_a = first(dg_cell(BACKEND; every = 7, ref_opts...))
            @test length(ws_fresh_a.refinement.history) == 0
            @test MP.nelements(ws_fresh_a.mesh) != MP.nelements(ws_sp_a.mesh)
            bad_tree = joinpath(dir, "bad_tree.h5")
            cp(p_ref, bad_tree)
            HDF5.h5open(bad_tree, "r+") do file
                file["refinement/leaves"][1] = 0
            end
            before = copy(ws_fresh_a.refinement.leaves)
            @test_throws ArgumentError load_checkpoint!(ws_fresh_a, bad_tree)
            @test MP.present_leaves(ws_fresh_a.refinement.tree) == before
            @test ws_fresh_a.n == 0 && ws_fresh_a.refinement.leaves == before
            load_checkpoint!(ws_fresh_a, p_ref)
            @test ws_fresh_a.refinement.leaves == ws_sp_a.refinement.leaves
            @test ws_fresh_a.refinement.history == ws_sp_a.refinement.history
            @test ws_fresh_a.refinement.looks == ws_sp_a.refinement.looks
            @test ws_fresh_a.refinement.own == ws_sp_a.refinement.own
            @test ws_fresh_a.refinement.peaks == ws_sp_a.refinement.peaks
            r_fresh_a = solve!(ws_fresh_a; tstop = 27e-15)
            @test ws_fresh_a.refinement.leaves == ws_ref_a.refinement.leaves
            @test ws_fresh_a.refinement.history == ws_ref_a.refinement.history
            @test exact_equal(fields(ws_fresh_a), f_ref_a)
            @test exact_equal(r_fresh_a, r_ref_a)

            # Curved 3D adaptive RefinementPolicy (dg_ball with curved elements).
            ref_ball_opts = (; stepper = ADER_LTS(), refinement = RefinementPolicy(tolerance = 3e-1, halvings = 2, amplitude = 1.0))
            ws_ref_b = first(dg_ball(BACKEND; every = 5, ref_ball_opts...))
            r_ref_b = solve!(ws_ref_b; tstop = 22e-15)
            @test length(ws_ref_b.refinement.history) ≥ 2
            n_split_b = ws_ref_b.refinement.history[1].n + 3
            @test n_split_b < ws_ref_b.n
            ws_sp_b = first(dg_ball(BACKEND; every = 5, ref_ball_opts...))
            step_n!(ws_sp_b, n_split_b)
            @test length(ws_sp_b.refinement.history) ≥ 1
            p_ball = joinpath(dir, "dg_3d_adaptive_ball.h5")
            save_checkpoint(p_ball, ws_sp_b)
            ws_fresh_b = first(dg_ball(BACKEND; every = 5, ref_ball_opts...))
            @test MP.nelements(ws_fresh_b.mesh) != MP.nelements(ws_sp_b.mesh)
            load_checkpoint!(ws_fresh_b, p_ball)
            @test ws_fresh_b.refinement.leaves == ws_sp_b.refinement.leaves
            @test ws_fresh_b.refinement.history == ws_sp_b.refinement.history
            step_n!(ws_fresh_b, ws_ref_b.n - n_split_b)
            r_fresh_b = results(ws_fresh_b)
            @test ws_fresh_b.refinement.leaves == ws_ref_b.refinement.leaves
            @test ws_fresh_b.refinement.history == ws_ref_b.refinement.history
            @test exact_equal(fields(ws_fresh_b), fields(ws_ref_b))
            @test exact_equal(r_fresh_b, r_ref_b)
        end

        @testset "7.2-D magneto-photonics, Philox noise continuation and standalone magnet states" begin
            # FourTemperatureLLB(noise = true) + VoigtGyrotropy + InverseFaradayTorque on Yee, DG volume, and DG SheetFilmGSTC.
            # Odd split step (not divisible by every = 8!) proves partial-window heat and Philox counter preservation.
            for (tag, D, solver) in (("yee_1d", 1, :yee), ("dg_vol_2d", 2, :volume), ("dg_sheet_2d", 2, :sheet))
                check_restart_exact(() -> first(noisy_magnet(D, solver, BACKEND; every = 7)), 29, 27;
                                    dir, name = "llb_$(tag)")
            end

            # DynamicLLG(temperature > 0) + VoigtGyrotropy + InverseFaradayTorque on Yee 1D and DG 3D.
            check_restart_exact(() -> first(lit_ferromagnet(1, :yee, BACKEND; every = 7)), 31, 25;
                                dir, name = "llg_yee_1d")
            check_restart_exact(() -> first(lit_ferromagnet(3, :dg, BACKEND; every = 7)), 17, 13;
                                dir, name = "llg_dg_3d")

            # Standalone MagneticState: save -> load_checkpoint & load_checkpoint! -> bit-exact noisy evolve!.
            ws_llb = first(noisy_magnet(1, :yee, BACKEND; every = 7))
            step_n!(ws_llb, 45)
            ms_ref = magnetic_state(ws_llb)
            ms_copy = magnetic_state(ws_llb)
            p_ms = joinpath(dir, "magnetic_state.h5")
            save_checkpoint(p_ms, ms_copy; metadata = (sample = "GdFeCo",))
            @test checkpoint_info(p_ms).kind == "magnetic_state"
            ms_loaded = load_checkpoint(p_ms)
            @test ms_loaded isa MagneticState
            @test exact_equal(fields(ms_loaded), fields(ms_ref))
            t_ref = evolve!(ms_ref, 20e-15; step = 1e-16, noise = true, every = 2e-15, backend = BACKEND)
            t_loaded = evolve!(ms_loaded, 20e-15; step = 1e-16, noise = true, every = 2e-15, backend = BACKEND)
            @test exact_equal(fields(ms_loaded), fields(ms_ref))
            @test exact_equal(t_loaded, t_ref)

            # In-place load_checkpoint! into an existing MagneticState.
            ms_inplace = magnetic_state(first(noisy_magnet(1, :yee, BACKEND; every = 7)))
            load_checkpoint!(ms_inplace, p_ms)
            @test exact_equal(fields(ms_inplace), fields(ms_copy))
            @test ms_inplace.t == ms_copy.t && ms_inplace.substeps == ms_copy.substeps

            # Standalone SpinState with Zeeman, UniaxialAnisotropy, Exchange, temperature = 300 K.
            ss_ref = SpinState(; saturation = 8e5, damping = 0.05, cell = 10e-9, count = (3, 2, 1),
                               energies = (Zeeman((0.0, 0.0, 0.2)), UniaxialAnisotropy(2e4; axis = :z), Exchange(1.3e-11)),
                               initial = (0.3, 0.2, 0.9), demagnetization = (0.0, 0.0, 1.0), temperature = 300.0, seed = 42)
            evolve!(ss_ref, 20e-15; step = 2e-15, backend = BACKEND)
            p_ss = joinpath(dir, "spin_state.h5")
            save_checkpoint(p_ss, ss_ref)
            @test checkpoint_info(p_ss).kind == "spin_state"
            ss_loaded = load_checkpoint(p_ss)
            @test ss_loaded isa SpinState
            @test exact_equal(fields(ss_loaded), fields(ss_ref))
            tr_ref = evolve!(ss_ref, 30e-15; step = 2e-15, every = 6e-15, backend = BACKEND)
            tr_loaded = evolve!(ss_loaded, 30e-15; step = 2e-15, every = 6e-15, backend = BACKEND)
            @test exact_equal(fields(ss_loaded), fields(ss_ref))
            @test exact_equal(tr_loaded, tr_ref)

            # In-place load_checkpoint! into an existing SpinState.
            ss_inplace = SpinState(; saturation = 8e5, damping = 0.05, cell = 10e-9, count = (3, 2, 1),
                                   energies = (Zeeman((0.0, 0.0, 0.2)), UniaxialAnisotropy(2e4; axis = :z), Exchange(1.3e-11)),
                                   initial = (0.0, 0.0, 1.0), demagnetization = (0.0, 0.0, 1.0), temperature = 300.0, seed = 42)
            load_checkpoint!(ss_inplace, p_ss)
            @test ss_inplace.steps == 10

            # A second normalization of this direction changes the stored axis by one ulp.
            spin(B) = SpinState(; saturation = 8e5, damping = 0.05, cell = 10e-9,
                energies = (Zeeman((0.0, 0.0, B)), UniaxialAnisotropy(2e4; axis = (0.1, 0.3, 0.1))))
            s = spin(0.2)
            save_checkpoint(p_ss, s)
            @test_throws ArgumentError load_checkpoint!(spin(0.4), p_ss)
            restored = load_checkpoint(p_ss)
            @test restored.law == s.law
            evolve!(s, 10e-15; step = 1e-15, backend = BACKEND)
            evolve!(restored, 10e-15; step = 1e-15, backend = BACKEND)
            @test exact_equal(fields(s), fields(restored))
        end

        @testset "7.2-E HybridFDTD_DGTD bit-exact restart (2D, Bloch, Film, 3D, 3D DynamicLLG)" begin
            for (tag, build, n1, n2) in (
                ("hybrid_2d_gold",  () -> first(hybrid_2d_gold(BACKEND)), 27, 21),
                ("hybrid_2d_bloch", () -> first(hybrid_2d_bloch(BACKEND)), 23, 19),
                ("hybrid_2d_film",  () -> first(hybrid_2d_film(BACKEND; every = 7)), 23, 19),
                ("hybrid_3d_gold",  () -> first(hybrid_3d_gold(BACKEND)), 11, 9),
                ("hybrid_3d_llg",   () -> first(hybrid_3d_llg(BACKEND; every = 5)), 9, 7),
            )
                _, pth = check_restart_exact(build, n1, n2; dir, name = tag)
                @test checkpoint_info(pth).kind == "hybrid"
            end
        end

        @testset "7.2-F periodic checkpointing in solve! and resume_from" begin
            # Yee periodic solve!
            scene = Scene1D(length = 4e-6) do s
                add!(s, Slab(gold_drude(); from = 2.0e-6, to = 2.02e-6))
            end
            model = slab_setup(scene)
            settings = YeeFDTD(dx = 10e-9, courant = 1.0)
            ws_full = discretize(model, settings; backend = BACKEND, verbose = false)
            r_full = solve!(ws_full; tstop = 30e-15)

            p_yee = joinpath(dir, "periodic_yee.h5")
            ws_p = discretize(model, settings; backend = BACKEND, verbose = false)
            solve!(ws_p; tstop = 15e-15, checkpoint_path = p_yee, checkpoint_every = 17)
            @test isfile(p_yee) && checkpoint_info(p_yee).step == ws_p.n
            ws_res = resume_from(p_yee, model, settings; backend = BACKEND, verbose = false)
            r_res = solve!(ws_res; tstop = 30e-15)
            @test exact_equal(fields(ws_res), fields(ws_full))
            @test exact_equal(r_res, r_full)

            # DG periodic solve!
            ws_dg_full = first(dg_cell(BACKEND; every = 7))
            r_dg_full = solve!(ws_dg_full; tstop = 12e-15)
            p_dg = joinpath(dir, "periodic_dg.h5")
            ws_dg_p = first(dg_cell(BACKEND; every = 7))
            solve!(ws_dg_p; tstop = 6e-15, checkpoint_path = p_dg, checkpoint_every = 13)
            ws_dg_res = first(dg_cell(BACKEND; every = 7))
            load_checkpoint!(ws_dg_res, p_dg)
            r_dg_res = solve!(ws_dg_res; tstop = 12e-15)
            @test exact_equal(fields(ws_dg_res), fields(ws_dg_full))
            @test exact_equal(r_dg_res, r_dg_full)

            # Hybrid periodic solve!
            ws_h_full = first(hybrid_2d_gold(BACKEND))
            r_h_full = solve!(ws_h_full; tstop = 10e-15)
            p_h = joinpath(dir, "periodic_hybrid.h5")
            ws_h_p = first(hybrid_2d_gold(BACKEND))
            solve!(ws_h_p; tstop = 5e-15, checkpoint_path = p_h, checkpoint_every = 9)
            ws_h_res = first(hybrid_2d_gold(BACKEND))
            load_checkpoint!(ws_h_res, p_h)
            r_h_res = solve!(ws_h_res; tstop = 10e-15)
            @test exact_equal(fields(ws_h_res), fields(ws_h_full))
            @test exact_equal(r_h_res, r_h_full)

            # Monitor-less ADER_LTS (empty `steps.sample`) save and resume must remain safe and bit-exact.
            sc_lts = Scene(; size = (0.8e-6, 0.8e-6))
            m_lts = MaxwellModel(sc_lts; terms = (LinearMaxwell(),), boundaries = (Periodic(:x, :y),))
            s_lts = NodalDGTD(; mesh = rectangle_mesh(; size = (0.8e-6, 0.8e-6), n = (4, 4)), degree = 2, stepper = ADER_LTS())
            check_restart_exact(() -> begin
                ws_l = discretize(m_lts, s_lts; backend = BACKEND, verbose = false)
                @test isempty(ws_l.steps.sample)
                set_initial_field!(ws_l, (x, y) -> (sin(2π * y / 0.8e-6), 0.0, 0.0))
                ws_l
            end, 5, 5; dir, name = "dg_lts_no_monitor")
        end
    end
end
