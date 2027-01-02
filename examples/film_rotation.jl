# Transmission, reflection and polarization rotation of a magnetized GdFeCo film with a
# thickness of 8 nm. The film is treated as a sheet in a laterally periodic 3D cell, and the
# results are compared with the exact solution.
#     julia --project=examples examples/film_rotation.jl
using MagnetoPhotonic, Gmsh, Printf

const c0 = 299792458.0
# A fit to the index of Gd26Fe65Co9 at 800 and 532 nm. The magnetization turns the currents of
# the poles with an omega_c.
gdfeco = Medium("GdFeCo"; eps_inf = 4.545, poles = (
    Drude(omega_p = 1.006e16, gamma = 1e15, omega_c = -5.1e13),
    Lorentz(delta_eps = 8.458, omega_0 = 2.5e15, gamma = 2e15, omega_c = -5.3e13),
    Lorentz(delta_eps = 3.228, omega_0 = 5e15, gamma = 4e15)))
film = Slab(gdfeco; from = 1.1e-6, to = 1.108e-6)
magnetization = (1.0, 0.0, 0.0)                                   # along the normal of the film
cell, wavelengths = 0.1e-6, [800e-9, 650e-9, 532e-9]

"(Eʸ, Eᶻ) of the wave that comes back from the film and of the one behind it, at each wavelength, with or without the film."
function waves(with_film)
    scene = Scene(size = (2.2e-6, cell, cell)) do s
        with_film && add!(s, film)
    end
    trace(x, component) = FieldTrace(; position = (x, 0.3cell, 0.4cell), component)
    model = MaxwellModel(scene;
        terms = with_film ? (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(; magnetization)) : (LinearMaxwell(),),
        sources = (PlaneWavePulse(wavelength = 640e-9, duration = 3.5e-15, position = 0.8e-6),),       # Eʸ, towards +x
        boundaries = (CPML(thickness = 0.5e-6), Periodic(:y, :z)),
        monitors = (y1 = trace(0.65e-6, :Ey), z1 = trace(0.65e-6, :Ez), y2 = trace(1.6e-6, :Ey), z2 = trace(1.6e-6, :Ez)))
    solver = NodalDGTD(mesh = GmshMesher(h_max = 100e-9), degree = 4, film = with_film ? SheetFilmGSTC() : nothing)
    r = solve!(discretize(model, solver); tstop = 60e-15)
    at(trace, λ) = sum(trace.values .* cis.(2π * c0 / λ .* trace.t)) * (trace.t[2] - trace.t[1])
    return [((at(r.y1, λ), at(r.z1, λ)), (at(r.y2, λ), at(r.z2, λ))) for λ in wavelengths]
end

"The same for the exact film: two circular waves, (1, i) and (1, −i), each with its own ε."
function exact(λ)
    ε, k, d = permittivity(gdfeco, 2π * c0 / λ, magnetization), 2π / λ, film.to - film.from
    function slab(ε)
        n = sqrt(ε)
        r₁, pass = (1 - n) / (1 + n), exp(im * n * k * d)
        return r₁ * (1 - pass^2) / (1 - r₁^2 * pass^2), (1 - r₁^2) * pass / (1 - r₁^2 * pass^2)
    end
    (r₊, t₊), (r₋, t₋) = slab(ε[2, 2] + im * ε[2, 3]), slab(ε[2, 2] - im * ε[2, 3])
    return ((r₊ + r₋) / 2, im * (r₊ - r₋) / 2), ((t₊ + t₋) / 2, im * (t₊ - t₋) / 2)
end

turned((E₁, E₂)) = rad2deg(atan(2real(conj(E₁) * E₂), abs2(E₁) - abs2(E₂)) / 2)

measured, free = waves(true), waves(false)
println("\nλ (nm)             T         R       Faraday      Kerr")
for (i, λ) in enumerate(wavelengths)
    incident = free[i][2][1]
    back, behind = measured[i]
    @printf("%4.0f   solver   %.5f   %.5f   %+.4f°   %+.4f°\n", λ * 1e9, sum(abs2, behind) / abs2(incident),
            sum(abs2, back) / abs2(incident), turned(behind), turned(back))
    back, behind = exact(λ)
    @printf("       exact    %.5f   %.5f   %+.4f°   %+.4f°\n", sum(abs2, behind), sum(abs2, back), turned(behind), turned(back))
end
