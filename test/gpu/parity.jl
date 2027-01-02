# The CPU and CUDA backends give the same results in Float64, on problems in 1D, 2D and
# 3D that use every term and monitor, with YeeFDTD and with NodalDGTD (whose CPU and GPU
# kernels share out the work differently); and a CUDA step allocates little on the host.
# Not part of Pkg.test. Run it with MagnetoPhotonic and CUDA, plus HDF5 for checkpoint parity:
#
#     julia --project=<environment with CUDA> test/gpu/parity.jl
#
# The whole test suite also runs on CUDA with MP_TEST_BACKEND=cuda (quality checks skipped).

using MagnetoPhotonic, CUDA, Test, Printf
if isempty(ARGS) || "checkpoint_parity" in ARGS
    using HDF5
end
const MP = MagnetoPhotonic
include(joinpath(@__DIR__, "..", "setup.jl"))
include(joinpath(@__DIR__, "..", "toy_electron_heat.jl"))
include(joinpath(@__DIR__, "..", "dg_meshes.jl"))
include(joinpath(@__DIR__, "..", "dg_meshes3d.jl"))
include(joinpath(@__DIR__, "..", "dg_models.jl"))
include(joinpath(@__DIR__, "..", "oblique_models.jl"))
include(joinpath(@__DIR__, "..", "magnet_models.jl"))
include(joinpath(@__DIR__, "..", "design_models.jl"))
include(joinpath(@__DIR__, "..", "switching_models.jl"))
include(joinpath(@__DIR__, "..", "spin_models.jl"))
include(joinpath(@__DIR__, "..", "hybrid_models.jl"))

"A 30 nm gold slab in a closed 3 µm box, an initial pulse, lagged electron heating and a ledger."
function heated_line(backend)
    scene = Scene1D(length = 3e-6) do s
        add!(s, Slab(gold_drude(); from = 1.4013e-6, to = 1.4313e-6))
    end
    model = MaxwellModel(scene;
        terms = (LinearMaxwell(), DispersivePoles(damping_scale = :hot_damping),
                 ToyElectronHeat(heat_capacity = 2e4, damping_per_kelvin = 0.02)),
        monitors = (ledger = EnergyLedger(every = 50),))
    ws = discretize(model, YeeFDTD(dx = 2e-9, courant = 0.9); backend, verbose = false)
    set_initial_field!(ws, x -> (0.0, 1e9 * exp(-((x - 0.7e-6) / 0.08e-6)^2) * cos(2π * x / 0.8e-6), 0.0))
    return ws, 60e-15
end

"A z dipole above a gold half-space that runs into CPML layers, with two field traces."
function dipole_plane(backend)
    scene = Scene(size = (2.8e-6, 2.8e-6)) do s
        add!(s, Box(silver_like(); from = (-1.0, -1.0), to = (4.0, 1.1e-6)))
    end
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()),
        sources = (PointDipole(position = (1.4e-6, 1.4e-6), wavelength = 800e-9, duration = 5e-15, moment = 1e-20),),
        boundaries = (CPML(thickness = 0.4e-6),),
        monitors = (a = FieldTrace(position = (1.9e-6, 1.4e-6), component = :Ez),
                    b = FieldTrace(position = (1.4e-6, 1.2e-6), component = :Hx)))
    ws = discretize(model, YeeFDTD(dx = 20e-9, courant = 0.99); backend, verbose = false)
    return ws, 40e-15
end

"""
Gold and silver-like spheres in a periodic cell on a graded z axis, under a plane wave and
a dipole, with CPML along z, heating on the poles, flux planes and a field trace.
"""
function sphere_cell(backend)
    z = [0.0; cumsum([fill(40e-9, 20); fill(20e-9, 30); fill(40e-9, 20)])]
    scene = Scene(size = (0.6e-6, 0.5e-6, z[end])) do s
        add!(s, Sphere(gold_drude(); center = (0.20e-6, 0.25e-6, 1.10e-6), radius = 0.14e-6))
        add!(s, Sphere(silver_like(); center = (0.43e-6, 0.22e-6, 1.25e-6), radius = 0.12e-6))
    end
    model = MaxwellModel(scene;
        terms = (LinearMaxwell(), DispersivePoles(damping_scale = :hot_damping),
                 ToyElectronHeat(heat_capacity = 2e4, damping_per_kelvin = 0.02)),
        sources = (PlaneWavePulse(wavelength = 800e-9, duration = 5e-15, position = 0.6e-6, axis = :z, polarization = :x,
                                  amplitude = 1e9),
                   PointDipole(position = (0.3e-6, 0.25e-6, 1.6e-6), wavelength = 700e-9, duration = 4e-15, moment = 1e-22)),
        boundaries = (CPML(thickness = 0.4e-6), Periodic(:x, :y)),
        monitors = (r = FluxSpectrum(position = 0.5e-6, wavelengths = [650e-9, 800e-9], axis = :z, field_domain = :scattered),
                    t = FluxSpectrum(position = 1.8e-6, wavelengths = [650e-9, 800e-9], axis = :z),
                    probe = FieldTrace(position = (0.3e-6, 0.25e-6, 0.9e-6), component = :Ex)))
    ws = discretize(model, YeeFDTD(dx = (25e-9, 25e-9, z), courant = 0.95); backend, verbose = false)
    return ws, 40e-15
end

"Glass and gold spheres with smoothed interfaces under a plane wave, with CPML along z."
function smoothed_cell(backend)
    scene = Scene(size = (0.5e-6, 0.5e-6, 1.5e-6)) do s
        add!(s, Sphere(Medium("glass"; eps_inf = 2.25); center = (0.2e-6, 0.25e-6, 0.7e-6), radius = 0.12e-6))
        add!(s, Sphere(gold_drude(); center = (0.35e-6, 0.25e-6, 0.95e-6), radius = 0.08e-6))
    end
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()),
        sources = (PlaneWavePulse(wavelength = 800e-9, duration = 5e-15, position = 0.4e-6, axis = :z, polarization = :x,
                                  amplitude = 1e9),),
        boundaries = (CPML(thickness = 0.25e-6), Periodic(:x, :y)),
        monitors = (t = FluxSpectrum(position = 1.2e-6, wavelengths = [650e-9, 800e-9], axis = :z),
                    probe = FieldTrace(position = (0.2e-6, 0.25e-6, 0.85e-6), component = :Ex)))
    ws = discretize(model, YeeFDTD(dx = 25e-9, courant = 0.95, subpixel = AnisotropicSubpixel()); backend, verbose = false)
    return ws, 30e-15
end

"Yee: a gold rod with critical points under a pulse from a total-field box, with box fluxes and a ledger."
function yee_rod(backend)
    scene = Scene(size = (1.2e-6, 1.0e-6)) do s
        add!(s, Sphere(gold_cp(); center = (0.6e-6, 0.5e-6), radius = 0.08e-6))
    end
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()),
        sources = (PlaneWavePulse(wavelength = 700e-9, duration = 4e-15, position = 0.6e-6, axis = :x, polarization = :y,
                                  box = ((0.4e-6, 0.3e-6), (0.8e-6, 0.7e-6))),),
        boundaries = (CPML(thickness = 0.2e-6),),
        monitors = (scattered = FluxSpectrum(box = ((0.3e-6, 0.25e-6), (0.9e-6, 0.75e-6)), wavelengths = [650e-9, 750e-9],
                                             field_domain = :scattered),
                    absorbed = FluxSpectrum(box = ((0.45e-6, 0.35e-6), (0.75e-6, 0.65e-6)), wavelengths = [650e-9, 750e-9]),
                    ledger = EnergyLedger(every = 50, box = ((0.25e-6, 0.25e-6), (0.95e-6, 0.75e-6)))))
    ws = discretize(model, YeeFDTD(dx = 10e-9, courant = 0.99); backend, verbose = false)
    return ws, 40e-15
end

"NodalDGTD: a gold square under a pulse from a total-field box, with CPML layers and a trace."
function dg_square(backend)
    scene = Scene(size = (2.0e-6, 1.6e-6)) do s
        add!(s, Box(gold_cp(); from = (0.9e-6, 0.7e-6), to = (1.1e-6, 0.9e-6)))
    end
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()),
        sources = (PlaneWavePulse(wavelength = 0.7e-6, duration = 4e-15, position = 1.0e-6, axis = :x, polarization = :y,
                                  delay = 4.2e-6 / MP.c₀, box = ((0.6e-6, 0.5e-6), (1.4e-6, 1.1e-6))),),
        boundaries = (CPML(thickness = 0.3e-6),),
        monitors = (p = FieldTrace(position = (1.0e-6, 0.8e-6), component = :Ey),
                    q = FieldTrace(position = (1.5e-6, 0.8e-6), component = :Hz)))
    ws = discretize(model, NodalDGTD(mesh = rectangle_mesh(size = (2.0e-6, 1.6e-6), n = (20, 16)), degree = 4);
                    backend, verbose = false)
    return ws, 19e-15
end

"NodalDGTD: a curved gold rod in a circular cavity, from a pulse of Hᶻ."
function dg_rod(backend)
    R, c = 1e-6, (1.1e-6, 1.1e-6)
    scene = Scene(size = (2.2e-6, 2.2e-6)) do s
        add!(s, Sphere(vacuum; center = c, radius = R))
        add!(s, Sphere(gold_cp(); center = c, radius = R / 2))
    end
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()),
                         monitors = (p = FieldTrace(position = (c[1] + 0.75R, c[2]), component = :Ex),))
    ws = discretize(model, NodalDGTD(mesh = disk_mesh(center = c, radius = R, rings = 6), degree = 4); backend, verbose = false)
    set_initial_field!(ws, (x, y) -> (0.0, 0.0, 0.0);
                       H = (x, y) -> (0.0, 0.0, exp(-((x - c[1] - 0.7R)^2 + (y - c[2])^2) / (0.15R)^2)))
    return ws, 15e-15
end

"NodalDGTD 3D: a gold cube under a total-field box pulse, with 3D CPML layers and traces."
function dg3d_box(backend)
    L = 1.6e-6
    scene = Scene(size = (L, L, L)) do s
        add!(s, Box(gold_cp(); from = (0.6e-6, 0.6e-6, 0.6e-6), to = (1.0e-6, 1.0e-6, 1.0e-6)))
    end
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()),
        sources = (PlaneWavePulse(wavelength = 0.7e-6, duration = 4e-15, position = 0.8e-6, axis = :z, polarization = :x,
                                  delay = 4.2e-6 / MP.c₀, box = ((0.4e-6, 0.4e-6, 0.4e-6), (1.2e-6, 1.2e-6, 1.2e-6))),),
        boundaries = (CPML(thickness = 0.2e-6, reflection = 1e-6),),
        monitors = (p = FieldTrace(position = (0.8e-6, 0.8e-6, 0.8e-6), component = :Ex),
                    q = FieldTrace(position = (1.3e-6, 0.8e-6, 0.8e-6), component = :Hy)))
    ws = discretize(model, NodalDGTD(mesh = box_mesh_3d(size = (L, L, L), n = (8, 8, 8)), degree = 3);
                    backend, verbose = false)
    return ws, 16.5e-15
end

"NodalDGTD 3D: a curved gold sphere inside a SphericalPML ball with a total-field sphere pulse."
function dg3d_sphere(backend)
    c = (1.1e-6, 1.1e-6, 1.1e-6)
    scene = Scene(size = (2.2e-6, 2.2e-6, 2.2e-6)) do s
        add!(s, Sphere(gold_cp(); center = c, radius = 0.25e-6))
    end
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()),
        sources = (PlaneWavePulse(wavelength = 0.7e-6, duration = 4e-15, position = c[3], axis = :z, polarization = :x,
                                  delay = 4.2e-6 / MP.c₀, sphere = (c, 0.55e-6)),),
        boundaries = (SphericalPML(center = c, inner_radius = 0.80e-6, outer_radius = 1.00e-6),),
        monitors = (p = FieldTrace(position = (c[1] + 0.65e-6, c[2], c[3]), component = :Ex),
                    q = FieldTrace(position = (c[1], c[2], c[3] + 0.65e-6), component = :Hy)))
    ws = discretize(model, NodalDGTD(mesh = ball_mesh_3d(center = c, radii = (0.25e-6, 0.40e-6, 0.55e-6, 0.80e-6, 1.00e-6), subdiv = 1),
                                     degree = 3); backend, verbose = false)
    return ws, 19.5e-15
end

# The models with a dipole, flux spectra, a ledger and periodic axes. The two cells stop while
# the pulse is inside, so that the fields compared are not a weak remainder.
cell(backend) = (dg_cell(backend; every = 50)[1], 27e-15)
cavity(backend) = dg_cavity(backend; every = 50)
cell_3d(backend) = (dg_cell_3d(backend; every = 50)[1], 27e-15)
ball(backend) = dg_ball(backend; every = 50)
film(backend) = (dg_film(2, backend; every = 50)[1], 27e-15)
film_3d(backend) = (dg_film(3, backend; every = 50)[1], 27e-15)
# Cells with complex fields, particles in a beam and guides, stopped while the pulse is inside.
oblique(build, D, solver) = backend -> (first(build(D, solver, backend; every = 50)), build === lit_cell ? 42e-15 : 28e-15)
lit = [Symbol(build, "_$(D)d_", solver) => oblique(build, D, solver) for build in (lit_cell, lit_particle) for D in (2, 3) for solver in (:yee, :dg)]
guides = [Symbol("guide_$(D)d_", solver) => backend -> lit_guide(D, solver, backend; every = 50) for D in (2, 3) for solver in (:yee, :dg)]
magnets = [Symbol("magnet_$(D)d_", solver) => backend -> noisy_magnet(D, solver, backend; every = 50) for D in (2, 3) for solver in (:yee, :sheet, :volume)]
ferromagnets = [Symbol("spins_$(D)d_", solver) => backend -> (first(lit_ferromagnet(D, solver, backend; every = 50)), 25e-15)       # the pulse is in the film
                for (D, solver) in ((1, :yee), (2, :yee), (3, :yee), (3, :dg))]

# The models of DG meshes with local time steps on several levels, some with sources and monitors of all kinds.
stepped = [Symbol("steps_", name) => build for (name, build) in (
    :cell => backend -> (first(dg_cell(backend; every = 50, LOCAL_STEPS...)), 27e-15), :cavity => backend -> dg_cavity(backend; every = 50, LOCAL_STEPS...),
    :cavity_5 => backend -> dg_cavity(backend; every = 50, degree = 5, LOCAL_STEPS...), :ball => backend -> dg_ball(backend; every = 50, LOCAL_STEPS...),
    :cell_3d => backend -> (first(dg_cell_3d(backend; every = 50, LOCAL_STEPS...)), 27e-15),
    (Symbol(build, "_$(D)d") => backend -> (first(build(D, :dg, backend; every = 50, LOCAL_STEPS...)), build === lit_cell ? 42e-15 : 28e-15)
     for build in (lit_cell, lit_particle) for D in (2, 3))...,
    (Symbol("guide_$(D)d") => backend -> lit_guide(D, :dg, backend; every = 50, LOCAL_STEPS...) for D in (2, 3))...,
    (Symbol("magnet_$(D)d") => backend -> noisy_magnet(D, :volume, backend; every = 50, LOCAL_STEPS.stepper) for D in (2, 3))...,
    :spins => backend -> (first(lit_ferromagnet(3, :dg, backend; every = 50, LOCAL_STEPS.stepper)), 25e-15))]

# Meshes that follow the fields.
following(tolerance, halvings) = (; stepper = ADER_LTS(), refinement = RefinementPolicy(; tolerance, halvings, amplitude = 1.0))
changing = [
    :mesh_cell => backend -> (first(dg_cell(backend; every = 50, following(3e-2, 3)...)), 27e-15),
    :mesh_lit_cell => backend -> (first(lit_cell(2, :dg, backend; every = 50, following(3e-2, 3)...)), 42e-15),
    :mesh_lit_particle => backend -> (first(lit_particle(2, :dg, backend; every = 50, following(3e-2, 3)...)), 28e-15),
    :mesh_ball => backend -> (first(dg_ball(backend; every = 50, following(3e-1, 2)...)), 20e-15),
    :mesh_cell_3d => backend -> (first(dg_cell_3d(backend; every = 50, following(3e-1, 2)...)), 27e-15)]

designs = [[Symbol(:design_, D, :d_run_, run) => backend -> (design_workspace(D, run, backend), 60e-15) for D in (2, 3) for run in (1, 2)];
           [:shape_2d_run_2 => backend -> (returning_light(tilted_rods((at = 0.3e-6, width = 0.2e-6, height = 0.1e-6)), rods_mesh(); backend), 40e-15),
            :shape_3d_run_2 => backend -> (returning_light(lit_ball(ball_sizes()), lit_ball_mesh(); backend), 20e-15)]]

hybrids = [:hybrid_2d_gold => backend -> hybrid_2d_gold(backend),
           :hybrid_2d_bloch => backend -> hybrid_2d_bloch(backend),
           :hybrid_2d_film => backend -> hybrid_2d_film(backend; every = 20),
           :hybrid_3d_gold => backend -> hybrid_3d_gold(backend),
           :hybrid_3d_llg => backend -> hybrid_3d_llg(backend; every = 10)]

"The fields of either kind of workspace, as one array."
state(ws::MP.YeeWorkspace) = (Array(ws.E), Array(ws.H))
state(ws::MP.DGWorkspace{MP.DGMesh}) = (f = MP.fields(ws); (cat(f.E.x, f.E.y; dims = 3), f.H.z))
state(ws::MP.DGWorkspace{MP.DGMesh3D}) = (f = MP.fields(ws); (cat(f.E.x, f.E.y, f.E.z; dims = 3), cat(f.H.x, f.H.y, f.H.z; dims = 3)))
function state(ws::MP.HybridWorkspace)
    Ey, Hy = state(ws.yee)
    Ed, Hd = state(ws.dg)
    return (vcat(vec(Ey), vec(Ed)), vcat(vec(Hy), vec(Hd)))
end

"Largest difference of two arrays relative to the largest entry of the first."
relative(a, b) = maximum(abs.(a .- b)) / maximum(abs, a)

"""
Largest relative difference over the arrays in two monitor results. The total of a ledger
that starts empty is zero up to rounding, so it is compared with the stored energies.
"""
function result_difference(r1, r2)
    d = 0.0
    named(r) = map(x -> x isa AbstractArray ? (; light = x) : x, r)
    r1, r2 = named(r1), named(r2)
    for name in keys(r1), field in keys(r1[name])
        if field in (:forward, :backward)                      # diffraction orders: one scale for the waves of both sides
            for part in (:E, :flux)
                x, y = (vcat(vec(r.forward[part]), vec(r.backward[part])) for r in (r1[name], r2[name]))
                d = max(d, maximum(abs.(x .- y)) / maximum(abs, x))
            end
            continue
        end
        x, y = getfield(r1[name], field), getfield(r2[name], field)
        x isa NamedTuple && ((x, y) = map(z -> reduce(vcat, map(vec, Tuple(z))), (x, y)))           # the entries of the ports
        x isa AbstractArray{<:Number} || continue
        scale = maximum(abs, field === :total ? r1[name].stored : x)
        scale > 0 && (d = max(d, maximum(abs.(x .- y)) / scale))
    end
    return d
end

@testset "CPU and CUDA agree in Float64" begin
    builds = (heated_line, dipole_plane, sphere_cell, smoothed_cell, yee_rod, dg_square, dg_rod, dg3d_box, dg3d_sphere,
              cell, cavity, cell_3d, ball, film, film_3d)
    for (name, build) in [(nameof.(builds) .=> builds)...; lit; guides; magnets; ferromagnets; stepped; changing; designs; hybrids]
        isempty(ARGS) || string(name) in ARGS || continue
        cpu, tstop = build(MP.KernelAbstractions.CPU())
        gpu, _ = build(CUDABackend())
        r_cpu, r_gpu = solve!(cpu; tstop), solve!(gpu; tstop)
        (E_cpu, H_cpu), (E_gpu, H_gpu) = state(cpu), state(gpu)
        dE, dH = relative(E_cpu, E_gpu), relative(H_cpu, H_gpu)
        dR = result_difference(r_cpu, r_gpu)
        for _ in 1:10
            step!(gpu)
        end
        CUDA.synchronize()
        bytes = @allocated begin
            step!(gpu)
            CUDA.synchronize()
        end
        @printf("%-19s %5d steps   E %.1e   H %.1e   monitors %.1e   %d bytes per CUDA step\n",
                name, cpu.n, dE, dH, dR, bytes)
        @test cpu.n == gpu.n - 11
        startswith(string(name), "mesh_") && @test length(cpu.refinement.history) > 2
        @test dE < 1e-11 && dH < 1e-11 && dR < 1e-11
    end
end

@testset "CPU and CUDA give the same design gradient" begin
    # Check convergence in time alongside agreement across devices.
    function settled(result)
        @test result.unsettled < 0.01
        return result.gradient
    end
    if isempty(ARGS) || "design_gradient" in ARGS
        density, tstop = 0.5 .+ 0.8 .* scattered(4, 3), 400e-15
        both = map(port -> one_way_guide(density, port), (:left, :right))
        gradient(backend, precision) = settled(design_gradient(isolation, both, YeeFDTD(dx = 50e-9); backend, tstop, precision))
        exact = gradient(MP.KernelAbstractions.CPU(), Float64Precision())
        double, single = (relative(exact, gradient(CUDABackend(), p)) for p in (Float64Precision(), MixedPrecision()))
        @printf("%-19s Float64 %.1e   Float32 fields %.1e\n", "design_gradient", double, single)
        @test double < 1e-9
        @test single < 1e-3
    end
    if isempty(ARGS) || "shape_gradient" in ARGS
        for (name, f, model, θ, settings, tstop) in (
                ("shape_gradient_2d", light_around, lit_triangle, triangle_corners(), NodalDGTD(mesh = triangle_mesh()), 90e-15),
                ("shape_gradient_3d", light_of_ball, lit_ball, ball_sizes(), NodalDGTD(mesh = lit_ball_mesh(), degree = 2), 60e-15))
            by_shapes(backend, precision) = MP.parameters(settled(design_gradient(f, model, θ, settings; backend, tstop, precision)))
            exact = by_shapes(MP.KernelAbstractions.CPU(), Float64Precision())
            double, single = (relative(exact, by_shapes(CUDABackend(), p)) for p in (Float64Precision(), MixedPrecision()))
            @printf("%-19s Float64 %.1e   Float32 fields %.1e\n", name, double, single)
            @test double < 1e-8
            @test single < 1e-3
        end
    end
    if isempty(ARGS) || "switching_gradient" in ARGS
        for (name, base) in (("switching_yee_3d", switching_run(:circular; D = 3)), ("switching_mesh_2d", switching_mesh_run(:oblique)), ("switching_mesh_3d", switching_mesh_run(:circular)))
            # Start before the incident pulse and keep the observation time relative to its peak.
            extra_delay = base.θ.duration
            run = merge(base, (; θ = merge(base.θ, (; delay = base.θ.delay + extra_delay)), tstop = base.tstop + extra_delay))
            by_numbers(backend, precision) = collect(switching_check(run; backend, precision, differences = false).gradient)
            # In 3D a mesh takes other steps with fields in Float32, and the magnet with it.
            double, single = (relative(by_numbers(MP.KernelAbstractions.CPU(), p), by_numbers(CUDABackend(), p)) for p in (Float64Precision(), MixedPrecision()))
            @printf("%-19s Float64 %.1e   Float32 fields %.1e\n", name, double, single)
            @test double < 1e-8
            @test single < 1e-4
        end
    end
    if isempty(ARGS) || "spin_gradient" in ARGS
        for (name, run) in (("spin_yee_3d", spin_run(:circular; D = 3, after = 1e-14)),
                            ("spin_mesh_3d", spin_mesh_run(:circular; after = 1e-14)))
            by_numbers(backend, precision) = collect(switching_check(run; backend, precision, differences = false).gradient)
            double, single = (relative(by_numbers(MP.KernelAbstractions.CPU(), p), by_numbers(CUDABackend(), p)) for p in (Float64Precision(), MixedPrecision()))
            @printf("%-19s Float64 %.1e   Float32 fields %.1e\n", name, double, single)
            @test double < 1e-8
            @test single < 1e-4
        end
    end
end

@testset "Cross-backend CPU <-> CUDA HDF5 checkpoint restart parity" begin
    if isempty(ARGS) || "checkpoint_parity" in ARGS
        mktempdir() do dir
            cases = (
                ("ckpt_yee_3d",      backend -> sphere_cell(backend), 20e-15, 40e-15),
                ("ckpt_dg3d_box",    backend -> dg3d_box(backend), 8e-15, 16.5e-15),
                ("ckpt_dg3d_spins",  backend -> (first(lit_ferromagnet(3, :dg, backend; every = 50)), 25e-15), 14e-15, 25e-15),
                ("ckpt_dg_adaptive", backend -> (first(dg_cell(backend; every = 7, following(3e-2, 3)...)), 27e-15), 18e-15, 27e-15),
                ("ckpt_hybrid_3d",   backend -> hybrid_3d_llg(backend; every = 10), 12e-15, 24e-15),
            )
            advance_case!(ws, x::Int) = (for _ in 1:x; step!(ws); end; ws)
            advance_case!(ws, t::Float64) = (solve!(ws; tstop = t); ws)
            for (name, build, a1, a2) in cases
                ws_ref, _ = build(MP.KernelAbstractions.CPU())
                a1 isa Int ? advance_case!(ws_ref, a1 + a2) : advance_case!(ws_ref, a2)
                (E_ref, H_ref), r_ref = state(ws_ref), results(ws_ref)

                # CPU -> save -> load on CUDA -> finish on CUDA.
                ws_c, _ = build(MP.KernelAbstractions.CPU())
                advance_case!(ws_c, a1)
                name == "ckpt_dg_adaptive" && @test length(ws_c.refinement.history) ≥ 1
                p_c2g = joinpath(dir, "$(name)_c2g.h5")
                save_checkpoint(p_c2g, ws_c)
                ws_g, _ = build(CUDABackend())
                load_checkpoint!(ws_g, p_c2g)
                advance_case!(ws_g, a2)
                (E_g, H_g), r_g = state(ws_g), results(ws_g)
                dE_cg, dH_cg, dR_cg = relative(E_ref, E_g), relative(H_ref, H_g), result_difference(r_ref, r_g)

                # CUDA -> save -> load on CPU -> finish on CPU.
                ws_g2, _ = build(CUDABackend())
                advance_case!(ws_g2, a1)
                p_g2c = joinpath(dir, "$(name)_g2c.h5")
                save_checkpoint(p_g2c, ws_g2)
                ws_c2, _ = build(MP.KernelAbstractions.CPU())
                load_checkpoint!(ws_c2, p_g2c)
                advance_case!(ws_c2, a2)
                (E_c2, H_c2), r_c2 = state(ws_c2), results(ws_c2)
                dE_gc, dH_gc, dR_gc = relative(E_ref, E_c2), relative(H_ref, H_c2), result_difference(r_ref, r_c2)

                @printf("%-19s CPU->GPU E %.1e H %.1e M %.1e | GPU->CPU E %.1e H %.1e M %.1e\n",
                        name, dE_cg, dH_cg, dR_cg, dE_gc, dH_gc, dR_gc)
                @test dE_cg < 1e-11 && dH_cg < 1e-11 && dR_cg < 1e-11
                @test dE_gc < 1e-11 && dH_gc < 1e-11 && dR_gc < 1e-11
            end
        end
    end
end
