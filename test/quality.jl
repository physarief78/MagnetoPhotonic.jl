using Aqua
using JET

"A gold slab between a pulse and two flux monitors on a line of length `L` (m)."
function slab_line(L)
    scene = Scene1D(length = L) do s
        add!(s, Slab(gold_drude(); from = 2.0013e-6, to = 2.0213e-6))
    end
    return discretize(slab_setup(scene), YeeFDTD(dx = 2e-9, courant = 1.0); backend = BACKEND, verbose = false)
end

"The heated slab of check 4 without its ledger: every kind of term and the lagged loop."
function coupled_line()
    scene = Scene1D(length = 3e-6) do s
        add!(s, Slab(gold_drude(); from = 1.4013e-6, to = 1.4313e-6))
    end
    heat = ToyElectronHeat(heat_capacity = 2e4, damping_per_kelvin = 0.02)
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(damping_scale = :hot_damping), heat))
    return discretize(model, YeeFDTD(dx = 2e-9, courant = 0.9); backend = BACKEND, verbose = false)
end

"""
    spheres_3d(n) -> workspace

Gold spheres on a periodic n × n lattice under a plane wave along z, with CPML layers,
flux planes and a field trace: every kind of 3D term and monitor at once.
"""
function spheres_3d(n)
    p = 0.4e-6
    scene = Scene(size = (n * p, n * p, 2.0e-6)) do s
        for i in 1:n, j in 1:n
            add!(s, Sphere(gold_drude(); center = ((i - 0.5) * p, (j - 0.5) * p, 1.2e-6), radius = 0.1e-6))
        end
    end
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()),
        sources = (PlaneWavePulse(wavelength = 800e-9, duration = 5e-15, position = 0.5e-6, axis = :z, polarization = :x),
                   PointDipole(position = (0.5p, 0.5p, 1.6e-6), wavelength = 700e-9, duration = 5e-15, moment = 1e-22)),
        boundaries = (CPML(thickness = 0.3e-6), Periodic(:x, :y)),
        monitors = (r = FluxSpectrum(position = 0.4e-6, wavelengths = [700e-9, 800e-9], axis = :z, field_domain = :scattered),
                    t = FluxSpectrum(position = 1.6e-6, wavelengths = [700e-9, 800e-9], axis = :z),
                    probe = FieldTrace(position = (0.5p, 0.5p, 1.0e-6), component = :Ex)))
    return discretize(model, YeeFDTD(dx = 25e-9, courant = 0.95); backend = BACKEND, verbose = false)
end

"A glass sphere and a gold one in a periodic cell, CPML along z, with smoothed interfaces."
function smoothed_3d()
    scene = Scene(size = (0.5e-6, 0.5e-6, 1.5e-6)) do s
        add!(s, Sphere(Medium("glass"; eps_inf = 2.25); center = (0.2e-6, 0.25e-6, 0.7e-6), radius = 0.12e-6))
        add!(s, Sphere(gold_drude(); center = (0.35e-6, 0.25e-6, 0.95e-6), radius = 0.08e-6))
    end
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()),
        sources = (PlaneWavePulse(wavelength = 800e-9, duration = 5e-15, position = 0.4e-6, axis = :z, polarization = :x),),
        boundaries = (CPML(thickness = 0.25e-6), Periodic(:x, :y)))
    return discretize(model, YeeFDTD(dx = 25e-9, courant = 0.95, subpixel = AnisotropicSubpixel()); backend = BACKEND, verbose = false)
end

"A gold rod under a pulse from a total-field box on a Yee grid, with CPML layers, box fluxes and a trace."
function yee_rod()
    scene = Scene(size = (1.2e-6, 1.0e-6)) do s
        add!(s, Sphere(gold_cp(); center = (0.6e-6, 0.5e-6), radius = 0.08e-6))
    end
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()),
        sources = (PlaneWavePulse(wavelength = 700e-9, duration = 4e-15, position = 0.6e-6, axis = :x, polarization = :y,
                                  box = ((0.4e-6, 0.3e-6), (0.8e-6, 0.7e-6))),),
        boundaries = (CPML(thickness = 0.2e-6),),
        monitors = (scattered = FluxSpectrum(box = ((0.3e-6, 0.25e-6), (0.9e-6, 0.75e-6)), wavelengths = [700e-9],
                                             field_domain = :scattered),
                    absorbed = FluxSpectrum(box = ((0.45e-6, 0.35e-6), (0.75e-6, 0.65e-6)), wavelengths = [700e-9]),
                    probe = FieldTrace(position = (0.6e-6, 0.5e-6), component = :Ey)))
    return discretize(model, YeeFDTD(dx = 10e-9, courant = 0.99); backend = BACKEND, verbose = false)
end

"A gold square under a pulse from a total-field box, with CPML layers and a trace: every NodalDGTD term."
function dg_square(; alpha = 0.0, stepper = RungeKutta())
    scene = Scene(size = (2.0e-6, 1.6e-6)) do s
        add!(s, Box(gold_cp(); from = (0.9e-6, 0.7e-6), to = (1.1e-6, 0.9e-6)))
    end
    source = PlaneWavePulse(wavelength = 0.7e-6, duration = 4e-15, position = 1.0e-6, axis = :x, polarization = :y,
                            delay = 4.2e-6 / MP.c₀, box = ((0.6e-6, 0.5e-6), (1.4e-6, 1.1e-6)))
    return dg_workspace(scene, rectangle_mesh(size = (2.0e-6, 1.6e-6), n = (20, 16)); terms = (LinearMaxwell(), DispersivePoles()),
                        sources = (source,), boundaries = (CPML(; thickness = 0.3e-6, alpha),),
                        monitors = (p = FieldTrace(position = (1.0e-6, 0.8e-6), component = :Ey),), stepper)
end

"A dielectric rod in a circular cavity: curved elements on a conductor and between two media."
function dg_rod()
    R, c = 1e-6, (1.1e-6, 1.1e-6)
    scene = Scene(size = (2.2e-6, 2.2e-6)) do s
        add!(s, Sphere(vacuum; center = c, radius = R))
        add!(s, Sphere(Medium("rod"; eps_inf = 12.0); center = c, radius = R / 2))
    end
    return dg_workspace(scene, disk_mesh(center = c, radius = R, rings = 4))
end

"A 3D gold cube under a total-field box pulse with 3D CPML layers and a trace."
function dg_box_3d(; alpha = 0.0, stepper = RungeKutta())
    L = 1.6e-6
    scene = Scene(size = (L, L, L)) do s
        add!(s, Box(gold_cp(); from = (0.6e-6, 0.6e-6, 0.6e-6), to = (1.0e-6, 1.0e-6, 1.0e-6)))
    end
    source = PlaneWavePulse(wavelength = 0.7e-6, duration = 4e-15, position = 0.8e-6,
                            axis = :z, polarization = :x, delay = 4.2e-6 / MP.c₀,
                            box = ((0.4e-6, 0.4e-6, 0.4e-6), (1.2e-6, 1.2e-6, 1.2e-6)))
    # This small allocation fixture has just one element across the layer.
    build() = dg_workspace(scene, box_mesh_3d(size = (L, L, L), n = (8, 8, 8)); degree = 3,
                        terms = (LinearMaxwell(), DispersivePoles()),
                        sources = (source,), boundaries = (CPML(; thickness = 0.2e-6, alpha),),
                        monitors = (p = FieldTrace(position = (0.8e-6, 0.8e-6, 0.8e-6), component = :Ex),), stepper)
    return @test_logs (:warn, r"layer along :x") (:warn, r"layer along :y") (:warn, r"layer along :z") build()
end

"A curved 3D gold sphere in a SphericalPML ball with a total-field sphere pulse."
function dg_sphere_3d(; alpha = 0.0, stepper = RungeKutta())
    c = (1.1e-6, 1.1e-6, 1.1e-6)
    scene = Scene(size = (2.2e-6, 2.2e-6, 2.2e-6)) do s
        add!(s, Sphere(gold_cp(); center = c, radius = 0.25e-6))
    end
    mesh = ball_mesh_3d(center = c, radii = (0.25e-6, 0.40e-6, 0.55e-6, 0.80e-6, 1.00e-6), subdiv = 1)
    src = PlaneWavePulse(wavelength = 0.7e-6, duration = 4e-15, position = c[3],
                         axis = :z, polarization = :x, delay = 4.2e-6 / MP.c₀,
                         sphere = (c, 0.55e-6))
    return dg_workspace(scene, mesh; degree = 3,
                        terms = (LinearMaxwell(), DispersivePoles()),
                        sources = (src,),
                        boundaries = (SphericalPML(; center = c, inner_radius = 0.80e-6, outer_radius = 1.00e-6, alpha),),
                        monitors = (p = FieldTrace(position = (c[1] + 0.65e-6, c[2], c[3]), component = :Ex),), stepper)
end

"""
    step_allocation(ws) -> bytes

The fewest bytes that one of five `step!(ws)` allocates. `@allocated` counts all tasks, and
a background task may allocate during a step: Revise, which JET loads, polls for a REPL in
its first second. The minimum, as BenchmarkTools reports allocations, leaves that out; an
allocation in every step still shows.
"""
step_allocation(ws) = minimum(_ -> @allocated(step!(ws)), 1:5)

"Magnets that light heats, on Yee grids and on DG meshes with films of both kinds."
hot_magnets() = (first(noisy_magnet(D, solver)) for (D, solver) in ((1, :yee), (3, :yee), (2, :sheet), (3, :sheet), (2, :volume), (3, :volume)))

"Ferromagnets that precess in the light, on Yee grids and on a DG mesh."
turning_magnets() = (first(lit_ferromagnet(D, solver)) for (D, solver) in ((1, :yee), (3, :yee), (3, :dg)))

"Bloch-periodic cells, particles in a beam and guides with ports, for both solvers in 2D and 3D."
lit_models() = (first(build(D, solver)) for build in (lit_cell, lit_particle, lit_guide), D in (2, 3), solver in (:yee, :dg))

"The models that DG meshes take with local time steps, on several levels."
function local_models(alpha)
    (; stepper) = LOCAL_STEPS
    return (dg_square(; alpha, stepper), dg_box_3d(; alpha, stepper), dg_sphere_3d(; alpha, stepper),
            first(dg_cell(; LOCAL_STEPS...)), first(dg_cavity(; LOCAL_STEPS...)), first(dg_cell_3d(; LOCAL_STEPS...)), first(dg_ball(; LOCAL_STEPS...)),
            (first(build(D, :dg; LOCAL_STEPS...)) for build in (lit_cell, lit_particle, lit_guide), D in (2, 3))...,
            (first(noisy_magnet(D, :volume; stepper)) for D in (2, 3))..., first(lit_ferromagnet(3, :dg; stepper)))
end

"Both runs of a design gradient."
design_runs() = (design_workspace(D, run) for D in (2, 3), run in (1, 2))

"The second runs of gradients by shapes, with absorbing layers of each kind and in a tilted cell."
function shape_runs()
    prism = prism_on_plate(prism_sizes())
    walled = MaxwellModel(prism.scene; prism.terms, prism.sources, prism.monitors, boundaries = (CPML(thickness = 0.2e-6, reflection = 1e-2, axes = (:x, :y)),))
    return (returning_light(tilted_rods((at = 0.3e-6, width = 0.2e-6, height = 0.1e-6)), rods_mesh()), returning_light(slotted_guide(slot_sizes(), :left), slotted_mesh()),
            returning_light(walled, prism_mesh()), returning_light(lit_ball(ball_sizes()), lit_ball_mesh()))
end

"Runs that change a magnet, whose gradients go back through it: with light of each kind, and with the inverse Faraday effect."
switching_runs() = (switching_run(:film; behind = gold_cp()), switching_run(:circular; D = 3), switching_run(:oblique), switching_mesh_run(:film), switching_mesh_run(:circular),
                    switching_mesh_run(:oblique), switching_mesh_run(:dipole), switching_mesh_run(:guide))

"Coupled Maxwell-DynamicLLG runs whose reverse steps go back through the magnet on Yee grids and 3D meshes."
spin_runs() = (spin_run(:film), spin_run(:circular; D = 3), spin_run(:sphere), spin_mesh_run(:circular), spin_mesh_run(:sphere))

"DG meshes that follow the fields."
changing_models() = (first(build(; stepper = LOCAL_STEPS.stepper, refinement = RefinementPolicy(amplitude = 1.0))) for build in (dg_cell, dg_ball))

"Hybrid Yee FDTD – Nodal DGTD models in 2D, Bloch-periodic 2D, with a thin film, and in 3D."
hybrid_models() = (first(hybrid_2d_gold()), first(hybrid_2d_bloch()), first(hybrid_2d_film()), first(hybrid_3d_gold()), first(hybrid_3d_llg()))

@testset "7. no allocations, type stability, package quality" begin
    alpha = 0.1 * MP.c₀ / 1e-6
    # step! allocates nothing, on small and large grids, in 1D and 3D, with smoothing too,
    # and on triangles.
    for (i, ws) in enumerate((slab_line(4e-6), slab_line(400e-6), coupled_line(), spheres_3d(1), spheres_3d(3), smoothed_3d(), yee_rod(),
               dg_square(), dg_rod(), dg_box_3d(), dg_sphere_3d(),
               dg_square(; alpha), dg_box_3d(; alpha), dg_sphere_3d(; alpha),
               first(dg_cell()), first(dg_cavity()), first(dg_cell_3d()), first(dg_ball()), first(dg_film(2)), first(dg_film(3)),
               lit_models()..., hot_magnets()..., turning_magnets()..., design_runs()..., shape_runs()..., local_models(alpha)..., hybrid_models()...))
        for _ in 1:20
            step!(ws)
        end
        bytes = step_allocation(ws)
        iszero(bytes) || @info "Allocating step!" case = i workspace = nameof(typeof(ws)) bytes
        @test bytes == 0
    end

    # No runtime dispatch and no possible method errors inside step!.
    for ws in (slab_line(4e-6), coupled_line(), spheres_3d(1), smoothed_3d(), yee_rod(), dg_square(), dg_rod(), dg_box_3d(), dg_sphere_3d(),
               dg_square(; alpha), dg_box_3d(; alpha), dg_sphere_3d(; alpha),
               first(dg_cell()), first(dg_cavity()), first(dg_cell_3d()), first(dg_ball()), first(dg_film(2)), first(dg_film(3)),
               lit_models()..., hot_magnets()..., turning_magnets()..., design_runs()..., shape_runs()..., local_models(alpha)..., hybrid_models()...)
        @test_opt target_modules = (MagnetoPhotonic,) step!(ws)
        @test_call target_modules = (MagnetoPhotonic,) step!(ws)
    end
    # On a mesh that changes, the steps between two looks at the fields allocate nothing.
    for ws in changing_models()
        foreach(_ -> step!(ws), 1:20)
        @test step_allocation(ws) == 0
    end
    # The same for a window of the way back through a magnet that changed.
    for run in switching_runs()
        back, windows = way_back(run)
        window(w) = MP.take_back!(back, 0, w)
        foreach(window, windows:-1:windows-5)
        @test minimum(w -> @allocated(window(w)), windows-6:-1:windows-10) == 0
        @test_opt target_modules = (MagnetoPhotonic,) MP.take_back!(back, 0, windows - 11)
        @test_call target_modules = (MagnetoPhotonic,) MP.take_back!(back, 0, windows - 11)
    end
    # The same for a step of the way back through a DynamicLLG ferromagnet.
    for run in spin_runs()
        back, n = spin_way_back(run)
        function back_step(k)
            MP.ensure_stage_currents!(back.run, 0, n, k)        # as in `go_back!`
            MP.take_spin_step_back!(back, 0, k)
        end
        foreach(back_step, n-1:-1:n-5)
        @test minimum(k -> @allocated(back_step(k)), n-6:-1:n-10) == 0
        @test_opt target_modules = (MagnetoPhotonic,) MP.take_spin_step_back!(back, 0, n - 11)
        @test_call target_modules = (MagnetoPhotonic,) MP.take_spin_step_back!(back, 0, n - 11)
        # After the reverse checks the first slot can be reused to test stage recording.
        if back.run.ws isa MP.DGWorkspace && back.run.record.currents !== nothing
            replay() = MP.recorded_spin_step!(MP.repeated_step!, back.run.ws, 1, back.run.record, 1)
            replay()
            @test minimum(_ -> @allocated(replay()), 1:5) == 0
        end
    end
    JET.test_package(MagnetoPhotonic; target_modules = (MagnetoPhotonic,))

    Aqua.test_all(MagnetoPhotonic)
end
