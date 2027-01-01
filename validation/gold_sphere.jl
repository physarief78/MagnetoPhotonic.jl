# Scattering and absorption of a gold sphere (radius 60 nm, Vial & Laroche 2008) in three dimensions, computed with every solver and compared with
# Mie's series. The script is intended for a graphics card: add CUDA to the environment and run
#     julia -t auto --project=<environment with CUDA and Gmsh> validation/gold_sphere.jl
# An argument such as `dg` keeps the runs whose label contains it. Without a card the script runs on the processor in double precision.
using MagnetoPhotonic, Gmsh, Printf
CARD = try
    @eval using CUDA
    Base.invokelatest(CUDA.functional)
catch
    false
end
const BACKEND_, PRECISION = CARD ? (CUDABackend(), MixedPrecision()) : (MagnetoPhotonic.CPU(), Float64Precision())

const c0 = MagnetoPhotonic.c₀
include(joinpath(dirname(@__DIR__), "test", "reference", "sphere.jl"))
const gold = Medium("Au"; eps_inf = 1.1431,
    poles = (Drude(omega_p = 1.3202e16, gamma = 1.0805e14),
             CriticalPoint(amplitude = 0.26698, phase = -1.2371, omega = 3.8711e15, gamma = 4.4642e14),
             CriticalPoint(amplitude = 3.0834, phase = -1.0968, omega = 4.1684e15, gamma = 2.3555e15)))
const L, RADIUS = 1.4e-6, 60e-9
const wavelengths = collect(range(500e-9, 750e-9; length = 11))
const exact = [sphere_cross_sections(permittivity(gold, 2π * c0 / λ), RADIUS, λ) for λ in wavelengths]
cube(half) = (ntuple(_ -> L / 2 - half, 3), ntuple(_ -> L / 2 + half, 3))

const wave = PlaneWave(wavelength = 600e-9, duration = 5e-15, direction = :z, polarization = :x)
const model = MaxwellModel(Scene(s -> add!(s, Sphere(gold; center = (L / 2, L / 2, L / 2), radius = RADIUS)); size = (L, L, L));
    terms = (LinearMaxwell(), DispersivePoles()), boundaries = (CPML(thickness = 0.25e-6),),
    sources = (HuygensSurfaceSource(wave; box = cube(0.32e-6)),),
    monitors = (scattered = FluxSpectrum(; box = cube(0.38e-6), wavelengths, field_domain = :scattered),
                inside = FluxSpectrum(; box = cube(0.12e-6), wavelengths)))

relative_error(found, name) = sqrt(sum(abs2, found .- getfield.(exact, name)) / sum(abs2, getfield.(exact, name)))
mesh(points, h) = GmshMesher(h_max = h, curvature_grading = points)
runs = Tuple{String,String,Any}[("Yee, averaged cells", "5 nm", YeeFDTD(dx = 5e-9)),
        ("Yee, whole cells", "5 nm", YeeFDTD(dx = 5e-9, whole_cell_metals = true)),
        ("DG", "16 elements around", NodalDGTD(mesh = mesh(16, 80e-9), degree = 3)),
        ("DG", "24 elements around", NodalDGTD(mesh = mesh(24, 80e-9), degree = 4)),
        ("Hybrid", "20 nm and 24 elements around", HybridFDTD_DGTD(yee = YeeFDTD(dx = 20e-9, courant = 0.95),
            dg = NodalDGTD(mesh = mesh(24, 80e-9), degree = 4), box = cube(0.22e-6)))]
filter!(r -> isempty(ARGS) || any(a -> occursin(lowercase(a), lowercase(r[1])), ARGS), runs)

incident = incident_spectrum(wave, wavelengths)
rows, spectra = String[], Dict{String,Any}()
for (label, resolution, settings) in runs
    step!(discretize(model, settings; backend = BACKEND_, precision = PRECISION, verbose = false))
    setup = @elapsed ws = discretize(model, settings; backend = BACKEND_, precision = PRECISION)
    seconds = @elapsed r = solve!(ws; tstop = 60e-15)
    scattering, absorption = r.scattered.flux ./ incident, -r.inside.flux ./ incident
    spectra[label] = (scattering, absorption)
    push!(rows, @sprintf("%s,%s,%.0f,%.0f,%.3f,%.3f", replace(label, "," => ""), resolution, setup, seconds, 100relative_error(scattering, :scattering), 100relative_error(absorption, :absorption)))
    println(rows[end]); flush(stdout)
end
suffix = isempty(ARGS) ? "" : "_" * join(ARGS, "_")
open(joinpath(@__DIR__, "data", "gold_sphere$suffix.csv"), "w") do io
    println(io, "solver,resolution,setup_seconds,seconds,scattering_error_percent,absorption_error_percent")
    foreach(row -> println(io, row), rows)
end
open(joinpath(@__DIR__, "data", "gold_sphere_spectra$suffix.csv"), "w") do io
    println(io, "wavelength_nm,solver,scattering_nm2,absorption_nm2")
    row(λ, label, s, a) = @printf(io, "%.1f,%s,%.2f,%.2f\n", 1e9λ, replace(label, "," => ""), 1e18s, 1e18a)
    for λ in range(extrema(wavelengths)...; length = 126)
        w = sphere_cross_sections(permittivity(gold, 2π * c0 / λ), RADIUS, λ)
        row(λ, "exact", w.scattering, w.absorption)
    end
    for label in unique(first.(runs)), (i, λ) in enumerate(wavelengths)
        row(λ, label, spectra[label][1][i], spectra[label][2][i])
    end
end
