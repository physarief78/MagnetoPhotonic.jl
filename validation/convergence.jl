# Convergence of the error with the size of the cells and elements.
#     julia -t auto --project=examples validation/convergence.jl
using MagnetoPhotonic, Printf, LinearAlgebra

const c0 = MagnetoPhotonic.c₀
include(joinpath(dirname(@__DIR__), "test", "reference", "slab_rt.jl"))

# A film of 20 nm of a Drude metal in one dimension: the largest error of R and T from 700 to 900 nm.
const metal = Medium("Au"; eps_inf = 1.1431, poles = (Drude(omega_p = 1.3202e16, gamma = 1.0805e14),))
function film_error(dx)
    λs = [700e-9, 800e-9, 900e-9]
    run(with_film) = begin
        model = MaxwellModel(Scene(s -> with_film && add!(s, Slab(metal; from = 2e-6, to = 2.02e-6)); size = 4e-6);
            terms = with_film ? (LinearMaxwell(), DispersivePoles()) : (LinearMaxwell(),), boundaries = (MurBoundary(),),
            sources = (PlaneWavePulse(wavelength = 800e-9, duration = 5e-15, position = 1e-6),),
            monitors = (back = FluxSpectrum(position = 0.8e-6, wavelengths = λs, field_domain = :scattered), ahead = FluxSpectrum(position = 3.2e-6, wavelengths = λs)))
        solve!(discretize(model, YeeFDTD(; dx, courant = 1.0); verbose = false); tstop = 100e-15)
    end
    film, empty = run(true), run(false)
    exact = [slab_rt(permittivity(metal, 2π * c0 / λ), 20e-9, λ) for λ in λs]
    return maximum(max.(abs.(-film.back.flux ./ empty.ahead.flux .- first.(exact)), abs.(film.ahead.flux ./ empty.ahead.flux .- last.(exact))))
end

# A standing wave between perfect conductors, Hᶻ = cos(2πx/L) cos(2πy/L) cos(ωt): the relative error after about two periods.
function squares(n, L)
    node(i, j) = 1 + i + (n + 1) * j
    return TriangleMesh([(i * L / n, j * L / n) for j in 0:n for i in 0:n],
                        reduce(vcat, [[(node(i, j), node(i + 1, j), node(i + 1, j + 1)), (node(i, j), node(i + 1, j + 1), node(i, j + 1))] for j in 0:n-1 for i in 0:n-1]))
end
function cavity_error(settings)
    L = 1e-6
    k = 2π / L
    ω = sqrt(2) * k * c0
    ws = discretize(MaxwellModel(Scene(size = (L, L)); terms = (LinearMaxwell(),)), settings; verbose = false)
    set_initial_field!(ws, (x, y) -> (0.0, 0.0, 0.0); H = (x, y) -> (0.0, 0.0, cos(k * x) * cos(k * y)))
    solve!(ws; tstop = 2 * 2π / ω)
    f = fields(ws)
    exact = cos.(k .* f.x) .* cos.(k .* f.y) .* cos(ω * f.t)
    return norm(f.H.z .- exact) / sqrt(length(exact)) * 2
end

open(joinpath(@__DIR__, "data", "convergence.csv"), "w") do io
    println(io, "problem,settings,cells_per_wavelength_or_film,error")
    row(problem, settings, n, e) = (l = @sprintf("%s,%s,%.4g,%.3e", problem, settings, n, e); println(io, l); println(l); flush(stdout))
    for dx in (5, 2.5, 1.25, 0.625)
        row("metal film", "Yee", 20 / dx, film_error(dx * 1e-9))
    end
    for degree in 1:5, n in (4, 8, 16, 32)
        row("cavity", "DG degree $degree", n / sqrt(2), cavity_error(NodalDGTD(mesh = squares(n, 1e-6); degree)))
    end
end
