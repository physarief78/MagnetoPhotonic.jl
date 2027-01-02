# The light reflected by a CPML as a function of the angle of incidence, for both solvers. In the continuum, a layer designed for the
# amplitude reflection R at normal incidence returns the power R^(2 cos θ) at the angle θ: 1e-16 at 0°, and 7e-5 at 75°, for the default R
# = 1e-8.
#     julia -t auto --project=examples validation/absorbing_layers.jl
using MagnetoPhotonic, Printf

const c0 = MagnetoPhotonic.c₀
# A pulse in a periodic cell holds one angle for each wavelength. Near 90° it has to be long, so that all of its light still travels forward.
const λ, LENGTH, CELL = 800e-9, 2.4e-6, 0.1e-6            # the scene without its layers, and its period

"Triangles of the size h on a strip of the length L and the width `CELL`."
function strip(L, h)
    nx, ny = round(Int, L / h), round(Int, CELL / h)
    node(i, j) = 1 + i + (nx + 1) * j
    cells = [(i, j) for j in 0:ny-1 for i in 0:nx-1]
    return TriangleMesh([(i * L / nx, j * CELL / ny) for j in 0:ny for i in 0:nx],
                        reduce(vcat, [[(node(i, j), node(i + 1, j), node(i + 1, j + 1)), (node(i, j), node(i + 1, j + 1), node(i, j + 1))] for (i, j) in cells]))
end

"The reflected part of the power at the angle θ (degrees), from a layer of the given `thickness` (m) designed for the amplitude reflection R."
function reflection(solver, θ, thickness, R)
    wave = PlaneWave(wavelength = λ, duration = max(30e-15, 8e-15 / cosd(θ)^2), direction = (cosd(θ), sind(θ)), polarization = :y)
    L = LENGTH + 2thickness
    model = MaxwellModel(Scene(size = (L, CELL)); terms = (LinearMaxwell(),), sources = (HuygensSurfaceSource(wave; position = thickness + 0.8e-6),),
        boundaries = (CPML(; thickness, axes = (:x,), reflection = R), θ == 0 ? Periodic(:y) : BlochPeriodic(wave, :y)),
        monitors = (back = FluxSpectrum(position = thickness + 0.4e-6, wavelengths = [λ], field_domain = :scattered),
                    ahead = FluxSpectrum(position = thickness + 1.6e-6, wavelengths = [λ])))
    settings = solver === :yee ? YeeFDTD(dx = 20e-9) : NodalDGTD(mesh = strip(L, 0.1e-6), degree = 4)
    r = solve!(discretize(model, settings; verbose = false); tstop = 12wave.duration + 4LENGTH / (c0 * cosd(θ)))
    return -r.back.flux[1] / r.ahead.flux[1]
end

const ROWS = vec([(; solver, thickness, R, θ) for θ in (0, 30, 45, 60, 75, 80), (thickness, R) in ((0.4e-6, 1e-8), (0.8e-6, 1e-8), (1.6e-6, 1e-16)), solver in (:yee, :dg)])
found = Vector{Float64}(undef, length(ROWS))
Threads.@threads :greedy for i in eachindex(ROWS)
    r = ROWS[i]
    found[i] = reflection(r.solver, r.θ, r.thickness, r.R)
end
open(joinpath(@__DIR__, "data", "absorbing_layers.csv"), "w") do io
    println(io, "solver,thickness_um,design_reflection,angle_deg,reflected_power,theory")
    for (r, f) in zip(ROWS, found)
        line = @sprintf("%s,%.1f,%.0e,%d,%.3e,%.3e", r.solver, 1e6r.thickness, r.R, r.θ, f, r.R^(2cosd(r.θ)))
        println(io, line); println(line)
    end
end
