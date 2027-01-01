# The runs that several ranks have to repeat, for ranks.jl (tasks of one process) and mpi/parity.jl (processes of MPI).
using HDF5

const RANK_GLASS = Medium("glass"; eps_inf = 2.25)
const RANK_METAL = Medium("metal"; eps_inf = 3.0, poles = (Drude(omega_p = 5e15, gamma = 2e14),))

"A sphere in a cube with a side of 480 nm."
rank_sphere(medium, radius = 60e-9) = Scene(s -> add!(s, Sphere(medium; center = (230e-9, 250e-9, 240e-9), radius)); size = (480e-9, 480e-9, 480e-9))

"The model and settings of a workspace of the other tests, so that ranks can build it too."
as_case(ws, settings; kwargs...) = (; model = ws.model, settings, kwargs...)

"""
Each case has a model, the settings, two ways to cut the grid, the steps before and after a restart, and the largest relative difference from the run on one rank
that rounding explains. Together they use every term, source, boundary and monitor that runs on several ranks.
"""
function rank_cases()
    λs, film = [600e-9, 750e-9], YeeFDTD(dx = (4e-9, 20e-9, 20e-9), courant = 0.9)
    inside, around = ((120e-9, 120e-9, 120e-9), (360e-9, 360e-9, 360e-9)), ((80e-9, 80e-9, 80e-9), (400e-9, 400e-9, 400e-9))
    layers = (CPML(thickness = 60e-9),)
    watch = (ledger = EnergyLedger(box = around, every = 11), point = FieldSpectrum(position = (251e-9, 233e-9, 307e-9), wavelengths = λs),
             far = NearToFarMonitor(box = around, wavelengths = λs, directions = [(1.0, 0.0, 0.0), (0.0, 0.6, 0.8)], field_domain = :scattered),
             trace = FieldTrace(position = (300e-9, 260e-9, 240e-9), component = :Ez))
    light, poles = LinearMaxwell(), DispersivePoles()
    pulse = PlaneWavePulse(wavelength = 700e-9, duration = 3e-15, position = 120e-9, amplitude = 1e8, delay = 8e-15, axis = :x, polarization = :z, box = inside)
    wave = PlaneWave(wavelength = 700e-9, duration = 4e-15, direction = (0.6, 0.0, 0.8), polarization = :y, amplitude = 1e8, delay = 10e-15)
    dipole = PointDipole(position = (330e-9, 200e-9, 150e-9), polarization = :z, wavelength = 700e-9, duration = 3e-15, delay = 4e-15, moment = 1e-30)
    near = PointDipole(position = (40e-9, 40e-9, 40e-9), polarization = :z, wavelength = 700e-9, duration = 1e-15, delay = 2e-15, moment = 1e-24)
    ball = Scene(s -> add!(s, Sphere(gdfeco(); center = (100e-9, 80e-9, 83e-9), radius = 45e-9)); size = (200e-9, 160e-9, 160e-9))
    spins = DynamicLLG(gdfeco(); saturation = 8e5, damping = 0.1, cell = 20e-9, initial = (0.3, 0.1, 1.0), demagnetization = (1/3, 1/3, 1/3),
                       temperature = 300, seed = 5, energies = (Zeeman((0.1, 0.2, 1.0)), Exchange(1.3e-11)))
    slab = [(silica(), 1.0e-6, 0), (sin3n4(), 0.5e-6, 0), (silica(), 1.0e-6, 0)]
    flux = (ahead = FluxSpectrum(position = 2.5e-6, wavelengths = [1.5e-6]), ledger = EnergyLedger(every = 50, box = ((1.1e-6, 0.0), (3.9e-6, 2.5e-6))))
    line = Scene1D(s -> add!(s, Slab(RANK_METAL; from = 1000e-9, to = 1100e-9)); length = 2000e-9)
    disk = Scene(s -> add!(s, Sphere(RANK_METAL; center = (700e-9, 150e-9), radius = 70e-9)); size = (1200e-9, 300e-9))
    sheet_wave(; kwargs...) = PlaneWavePulse(; wavelength = 700e-9, duration = 3e-15, amplitude = 1e8, delay = 4e-15, kwargs...)
    magnet = noisy_magnet(3, :yee, MP.KernelAbstractions.CPU(); every = 20)[1].model
    magnet = MaxwellModel(magnet.scene; magnet.terms, magnet.sources, magnet.boundaries, monitors = merge(magnet.monitors, (; last = MagnetSnapshot())))
    return (
        box = (model = MaxwellModel(rank_sphere(RANK_METAL); terms = (light, poles), sources = (pulse,), boundaries = layers, monitors = watch),
               settings = YeeFDTD(dx = 20e-9), splits = ((2, 2, 2), (3, 1, 1)), steps = (90, 50)),
        smooth = (model = MaxwellModel(rank_sphere(RANK_GLASS); terms = (light,), sources = (HuygensSurfaceSource(wave; box = inside),), boundaries = layers, monitors = watch),
                  settings = YeeFDTD(dx = 20e-9, courant = 0.7, subpixel = AnisotropicSubpixel()), splits = ((1, 3, 1), (2, 1, 2)), steps = (100, 50)),
        bloch = (model = MaxwellModel(rank_sphere(gdfeco(), 120e-9); terms = (light, poles, VoigtGyrotropy(magnetization = (0.6, 0.48, 0.64))), sources = (dipole,),
                                      boundaries = (BlochPeriodic(x = 4e6, y = -2e6),), monitors = (ledger = EnergyLedger(every = 20),)),
                 settings = YeeFDTD(dx = 20e-9), splits = ((2, 2, 1), (1, 2, 2)), steps = (70, 40)),
        ferrimagnet = (model = magnet, settings = film, splits = ((4, 2, 1), (3, 1, 1)), steps = (203, 117)),
        spins = (model = MaxwellModel(ball; terms = (light, poles, VoigtGyrotropy(), spins, InverseFaradayTorque(gdfeco(); strength = 1e-13, wavelength = 700e-9)), sources = (near,),
                                      boundaries = (Periodic(:x),), monitors = (ledger = EnergyLedger(every = 20), trace = MagnetTrace(every = 20))),
                 settings = YeeFDTD(dx = 10e-9), splits = ((2, 2, 2), (1, 1, 3)), steps = (61, 40),
                 results_within = 1e-10),       # the heat that the magnet gives off is a small difference of large energies
        guide = (model = driven_guide(2, slab; build = (D; layers, kw...) -> strip_model(D; layers, dz = 0.1e-6, kw...), modes = 2, mode = 2, more = flux),
                 settings = YeeFDTD(dx = 50e-9, courant = 0.6), splits = ((4, 1), (2, 2)), steps = (400, 200)),
        line = (model = MaxwellModel(line; terms = (light, poles), sources = (sheet_wave(position = 100e-9),), boundaries = (MurBoundary(),),
                                     monitors = (ledger = EnergyLedger(box = ((50e-9,), (1900e-9,))), sent = FluxSpectrum(position = 1500e-9, wavelengths = λs))),
                settings = YeeFDTD(dx = 10e-9), splits = ((3,), (5,)), steps = (200, 200)),
        sheet = (model = MaxwellModel(disk; terms = (light, poles), sources = (sheet_wave(position = 300e-9, axis = :x, polarization = :y),),
                                      boundaries = (CPML(thickness = 100e-9, axes = (:x,)), Periodic(:y)),
                                      monitors = (ledger = EnergyLedger(box = ((150e-9, 0.0), (1050e-9, 300e-9))),
                                                  back = FluxSpectrum(position = 150e-9, wavelengths = λs, field_domain = :scattered))),
                 settings = YeeFDTD(dx = 10e-9), splits = ((4, 2), (3, 1)), steps = (150, 100), precision = MixedPrecision()),
    )
end

"The same for a DG workspace of the other tests: its mesh and degree, the method in time, and a refinement that changes the mesh."
function mesh_case(ws; stepper = RungeKutta(), refinement = nothing, kwargs...)
    first_mesh = ws.refinement === nothing ? ws.mesh : ws.refinement.first_mesh
    return (; model = ws.model, settings = NodalDGTD(; first_mesh.mesh, degree = ws.mesh.ref.N, stepper, refinement), splits = (3, 2), kwargs...)
end

"""
Oblique light on a magnetized patch in a cell with `BlochPeriodic` ends: the wave from a `HuygensSurfaceSource`, a dipole, a CPML, far fields and values at a point.
"""
function oblique_cell(D; spectrum = true, more...)
    wave = PlaneWave(wavelength = 700e-9, duration = 16e-15, delay = 20e-15, direction = (0.6, 0.8), polarization = (-0.8, 0.6, 0.0), amplitude = 1.0)
    cut(x) = x[1:D]
    size, point = cut((1.6e-6, 0.4e-6, 0.4e-6)), cut((1.13e-6, 0.23e-6, 0.11e-6))
    scene = Scene(s -> add!(s, Box(gdfeco(); from = cut((0.7e-6, 0.1e-6, 0.1e-6)), to = cut((0.9e-6, 0.3e-6, 0.3e-6)))); size)
    monitors = (ledger = EnergyLedger(every = 7, box = (cut((0.3e-6, 0.0, 0.0)), cut((1.3e-6, 0.4e-6, 0.4e-6)))),
                far = NearToFarMonitor(position = 1.2e-6, wavelengths = [650e-9, 750e-9], orders = [ntuple(_ -> 0, D - 1)]),
                trace = FieldTrace(position = point, component = :Ey))
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = D == 2 ? (0, 0, 1) : (0.6, 0.48, 0.64))),
        sources = (HuygensSurfaceSource(wave; position = 0.4e-6), dg_dipole(cut((1.03e-6, 0.21e-6, 0.17e-6)), :y)),
        boundaries = (CPML(thickness = 0.2e-6, axes = (:x,), alpha = 1e13), BlochPeriodic(wave, cut((:y, :z, :z))[1:D-1]...)),
        monitors = spectrum ? (; monitors..., point = FieldSpectrum(position = point, wavelengths = [650e-9])) : monitors)
    return discretize(model, NodalDGTD(; mesh = uniform_mesh(size, cut((16, 4, 4))), degree = 2, more...); verbose = false)
end

"Functions that make the runs on meshes, with the numbers of ranks before and after a restart as `splits`."
function mesh_cases()
    local_steps, cpu = LOCAL_STEPS.stepper, MP.KernelAbstractions.CPU()
    thin = (; LOCAL_STEPS.thin)
    changing(amplitude) = RefinementPolicy(; every = 4, halvings = 1, tolerance = 1e-2, amplitude)
    slab = [(silica(), 1.0e-6, 2), (sin3n4(), 0.5e-6, 1), (silica(), 1.0e-6, 2)]
    flux = (ahead = FluxSpectrum(position = 2.5e-6, wavelengths = [1.5e-6]), ledger = EnergyLedger(every = 9, box = ((1.1e-6, 0.0), (3.9e-6, 2.5e-6))))
    of(x) = first(x)
    return (
        rods = () -> mesh_case(of(dg_cell(cpu; every = 11, thin...)); stepper = local_steps, steps = (60, 30), precision = MixedPrecision(), splits = (4, 2)),
        oblique = () -> mesh_case(oblique_cell(2); steps = (500, 200)),
        oblique_3d = () -> mesh_case(oblique_cell(3); steps = (100, 40), splits = (4, 3)),
        ball = () -> mesh_case(of(dg_ball(cpu; every = 11, thin...)); stepper = local_steps, steps = (20, 10)),
        mesh_guide = () -> mesh_case(driven_guide(2, slab; degree = 3, modes = 2, mode = 2, more = flux); steps = (400, 100)),
        film = () -> mesh_case(of(noisy_magnet(2, :volume, cpu; every = 20)); steps = (1510, 730)),
        ferromagnet = () -> mesh_case(of(lit_ferromagnet(3, :dg, cpu; every = 5)); stepper = local_steps, steps = (22, 11), results_within = 1e-10),
        changing_cavity = () -> mesh_case(of(dg_cavity(cpu; every = 11)); stepper = local_steps, refinement = changing(1e-3), steps = (60, 30)),
        changing_cell = () -> mesh_case(oblique_cell(2; spectrum = false); stepper = local_steps, refinement = changing(1e-3), steps = (80, 40)),
    )
end

relative_gap(a::Number, b::Number) = isequal(a, b) ? 0.0 : abs(a - b) / max(abs(b), 1e-300)
relative_gap(a::AbstractArray{<:Number}, b) =
    size(a) == size(b) && isnan.(a) == isnan.(b) ? (ok = .!isnan.(b); any(ok) ? maximum(abs, a[ok] .- b[ok]) / max(maximum(abs, b[ok]), 1e-300) : 0.0) : Inf
relative_gap(a::NamedTuple, b) = haskey(a, :stored) ?     # the terms of an energy balance, relative to the largest one
    maximum(maximum(abs, a[k] .- b[k]) for k in (:total, :stored, :dissipated, :outflow)) / max(maximum(abs, b.stored), maximum(abs, b.dissipated), 1e-300) :
    maximum((relative_gap(a[k], b[k]) for k in keys(b)); init = 0.0)
relative_gap(a::Tuple, b::Tuple) = length(a) == length(b) ? maximum(map(relative_gap, a, b); init = 0.0) : Inf
relative_gap(a, b) = isequal(a, b) ? 0.0 : Inf

"The largest relative difference of the arrays in two restart files with the same names."
function file_gap(a::Union{HDF5.File,HDF5.Group}, b)
    keys(a) == keys(b) || return Inf
    return maximum((a[k] isa HDF5.Group ? file_gap(a[k], b[k]) : relative_gap(read(a[k]), read(b[k])) for k in keys(a)); init = 0.0)
end
file_gap(a::String, b::String) = h5open(A -> h5open(B -> file_gap(A, B), b), a)

"What this rank owns in the arrays of `fields`."
own_part(ws::MP.YeeWorkspace) = MP.owned_nodes_whole(ws.grid)[1:length(ws.model.scene.size)]
own_part(ws::MP.DGWorkspace) = (:, ws.mesh.part.elements[1:MP.nelements(ws.mesh) ÷ MP.ncopies(ws.mesh)])

"The fields of a rank against its part of those of the whole run."
function field_gap(ws, whole)
    own, here = own_part(ws), fields(ws)
    return maximum(maximum(maximum(abs, getfield(here, F)[c] .- view(getfield(whole, F)[c], own...)) for c in keys(getfield(whole, F))) /
                   maximum(x -> maximum(abs, x), getfield(whole, F)) for F in (:E, :H))
end
"The keywords that cut a grid; a mesh finds its parts by itself."
cut_as(case, split) = case.settings isa NodalDGTD ? (;) : (; split)

results_within(case) = get(case, :results_within, 1e-12)
case_precision(case) = get(case, :precision, Float64Precision())
go!(ws, n) = (foreach(_ -> step!(ws), 1:n); ws)

"The run on one rank, which leaves a restart file in `dir`."
function whole_run(case, dir, backend = BACKEND)
    ws = go!(discretize(case.model, case.settings; backend, precision = case_precision(case), verbose = false), case.steps[1])
    save_checkpoint(joinpath(dir, "one.h5"), ws)
    go!(ws, case.steps[2])
    return (fields = fields(ws), results = results(ws))
end

"""
The same on `ranks`, with a grid cut as `split` says. Returns the largest differences of the fields, the results and the restart file. `resumed_gaps`
continues from the distributed file by default. Pass `file = "one.h5"` to exercise the serial writer.
"""
function rank_gaps(case, whole, dir, ranks, split, backend = BACKEND)
    ws = go!(discretize(case.model, case.settings; backend, precision = case_precision(case), verbose = false, ranks, cut_as(case, split)...), case.steps[1])
    # All ranks must get the path as resolved by the writer, even if only
    # its working directory contains the file.
    saved = save_checkpoint(joinpath(dir, ".", "many.h5"), ws)
    MP.all_ranks(ranks, saved == abspath(dir, "many.h5")) || error("rank received the wrong checkpoint path")
    go!(ws, case.steps[2])
    MP.check_finite(ws)
    file = MP.from_first(() -> file_gap(joinpath(dir, "many.h5"), joinpath(dir, "one.h5")), ranks)
    return (field = field_gap(ws, whole.fields), result = relative_gap(results(ws), whole.results), file)
end
function resumed_gaps(case, whole, dir, ranks, split, backend = BACKEND; file = "many.h5")
    ws = go!(resume_from(joinpath(dir, file), case.model, case.settings; backend, ranks, cut_as(case, split)...), case.steps[2])
    return (field = field_gap(ws, whole.fields), result = relative_gap(results(ws), whole.results))
end
worst(gaps) = NamedTuple{keys(first(gaps))}(map(k -> maximum(g -> g[k], gaps), keys(first(gaps))))
