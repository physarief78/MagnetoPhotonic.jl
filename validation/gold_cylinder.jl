# Scattering and absorption of a gold cylinder (radius 80 nm, Vial & Laroche 2008), computed with every solver and compared with the
# exact series.
#     julia -t auto --project=examples validation/gold_cylinder.jl
# Writes data/gold_cylinder.csv (the errors) and data/gold_cylinder_spectra.csv (the spectra of the finest runs).
using MagnetoPhotonic, Gmsh, Printf

const c0 = MagnetoPhotonic.c₀
const TEST = joinpath(dirname(@__DIR__), "test")
include(joinpath(TEST, "dg_meshes.jl"))                       # Bessel functions
include(joinpath(TEST, "reference", "cylinder.jl"))

const gold = Medium("Au"; eps_inf = 1.1431,
    poles = (Drude(omega_p = 1.3202e16, gamma = 1.0805e14),
             CriticalPoint(amplitude = 0.26698, phase = -1.2371, omega = 3.8711e15, gamma = 4.4642e14),
             CriticalPoint(amplitude = 3.0834, phase = -1.0968, omega = 4.1684e15, gamma = 2.3555e15)))
const L, RADIUS = 2.4e-6, 80e-9
const wavelengths = collect(range(550e-9, 850e-9; length = 13))
const exact = [cylinder_widths(permittivity(gold, 2π * c0 / λ), RADIUS, λ) for λ in wavelengths]
square(half) = ((L / 2 - half, L / 2 - half), (L / 2 + half, L / 2 + half))

const wave = PlaneWave(wavelength = 680e-9, duration = 5e-15, direction = :x, polarization = :y)
const model = MaxwellModel(Scene(s -> add!(s, Sphere(gold; center = (L / 2, L / 2), radius = RADIUS)); size = (L, L));
    terms = (LinearMaxwell(), DispersivePoles()), boundaries = (CPML(thickness = 0.4e-6),),
    sources = (HuygensSurfaceSource(wave; box = square(0.5e-6)),),
    monitors = (scattered = FluxSpectrum(; box = square(0.6e-6), wavelengths, field_domain = :scattered),
                inside = FluxSpectrum(; box = square(0.4e-6), wavelengths)))

relative_error(found, name) = sqrt(sum(abs2, found .- getfield.(exact, name)) / sum(abs2, getfield.(exact, name)))

mesh(points, h) = GmshMesher(h_max = h, curvature_grading = points)
hybrid(dx, points) = HybridFDTD_DGTD(yee = YeeFDTD(; dx, courant = 0.95), dg = NodalDGTD(mesh = mesh(points, 60e-9), degree = 4), box = square(0.25e-6))
runs = Tuple{String,String,Any}[("Yee, averaged cells", "$(dx) nm", YeeFDTD(dx = dx * 1e-9)) for dx in (10, 5, 2.5)]
append!(runs, [("Yee, whole cells", "$(dx) nm", YeeFDTD(dx = dx * 1e-9, whole_cell_metals = true)) for dx in (10, 5, 2.5)])
append!(runs, [("DG", "$n elements around", NodalDGTD(mesh = mesh(n, 120e-9), degree = 4)) for n in (16, 32, 64)])
append!(runs, [("Hybrid", "$(dx) nm and $n elements around", hybrid(dx * 1e-9, n)) for (dx, n) in ((20, 32), (10, 32), (5, 64))])

incident = incident_spectrum(wave, wavelengths)
spectra = Dict{String,Any}()
open(joinpath(@__DIR__, "data", "gold_cylinder.csv"), "w") do io
    println(io, "solver,resolution,seconds,scattering_error_percent,absorption_error_percent")
    for (label, resolution, settings) in runs
        ws = discretize(model, settings; verbose = false)
        step!(ws)
        ws = discretize(model, settings; verbose = false)      # compiled now
        seconds = @elapsed r = solve!(ws; tstop = 80e-15)
        scattering, absorption = r.scattered.flux ./ incident, -r.inside.flux ./ incident
        spectra[label] = (scattering, absorption)
        line = @sprintf("%s,%s,%.1f,%.3f,%.3f", replace(label, "," => ""), resolution, seconds, 100relative_error(scattering, :scattering), 100relative_error(absorption, :absorption))
        println(io, line); println(line); flush(stdout)
    end
end
open(joinpath(@__DIR__, "data", "gold_cylinder_spectra.csv"), "w") do io
    println(io, "wavelength_nm,solver,scattering_nm,absorption_nm")
    row(λ, label, s, a) = @printf(io, "%.1f,%s,%.4f,%.4f\n", 1e9λ, replace(label, "," => ""), 1e9s, 1e9a)
    for λ in range(extrema(wavelengths)...; length = 121)
        w = cylinder_widths(permittivity(gold, 2π * c0 / λ), RADIUS, λ)
        row(λ, "exact", w.scattering, w.absorption)
    end
    for label in unique(first.(runs)), (i, λ) in enumerate(wavelengths)
        row(λ, label, spectra[label][1][i], spectra[label][2][i])
    end
end
