# Transmission, reflection and polarization rotation of an 8 nm film of GdFeCo, magnetized along its normal, compared
# with the exact solution. The Yee runs are one-dimensional, and the meshes are three-dimensional cells with periodic
# sides.
#     julia -t auto --project=examples validation/thin_film.jl
using MagnetoPhotonic, Gmsh, Printf, Statistics

const c0 = MagnetoPhotonic.c₀
const gdfeco = Medium("GdFeCo"; eps_inf = 4.545, poles = (
    Drude(omega_p = 1.006e16, gamma = 1e15, omega_c = -5.1e13),
    Lorentz(delta_eps = 8.458, omega_0 = 2.5e15, gamma = 2e15, omega_c = -5.3e13),
    Lorentz(delta_eps = 3.228, omega_0 = 5e15, gamma = 4e15)))
const LENGTH, FROM, THICKNESS, CELL = 2.2e-6, 1.1e-6, 8e-9, 0.1e-6
const magnetization, wavelengths = (1.0, 0.0, 0.0), (800e-9, 532e-9)

function exact(λ)
    ε, k = permittivity(gdfeco, 2π * c0 / λ, magnetization), 2π / λ
    function slab(ε)
        n = sqrt(ε)
        r, pass = (1 - n) / (1 + n), exp(im * n * k * THICKNESS)
        return r * (1 - pass^2) / (1 - r^2 * pass^2), (1 - r^2) * pass / (1 - r^2 * pass^2)
    end
    (r₊, t₊), (r₋, t₋) = slab(ε[2, 2] + im * ε[2, 3]), slab(ε[2, 2] - im * ε[2, 3])
    return angles(((r₊ + r₋) / 2, im * (r₊ - r₋) / 2), ((t₊ + t₋) / 2, im * (t₊ - t₋) / 2), 1.0)
end
turned((E₁, E₂)) = rad2deg(atan(2real(conj(E₁) * E₂), abs2(E₁) - abs2(E₂)) / 2)
angles(back, ahead, incident) = (; T = sum(abs2, ahead) / abs2(incident), R = sum(abs2, back) / abs2(incident), faraday = turned(ahead), kerr = turned(back))

# A trace reads one node of one element, and the weak component there can carry the error of this element. So the meshes are read at five points, and the
# median of the five results counts.
function measured(size, settings, boundaries)
    places = length(size) == 1 ? [()] : [(y * CELL, z * CELL) for (y, z) in ((0.3, 0.4), (0.8, 0.1), (0.0, 0.0), (0.5, 0.7), (0.2, 0.9))]
    at(x, component) = Tuple(FieldTrace(; position = (x, place...), component) for place in places)
    names = [Symbol(name, i) for name in (:back_y, :back_z, :ahead_y, :ahead_z) for i in eachindex(places)]
    function waves(with_film)
        scene = Scene(s -> with_film && add!(s, Slab(gdfeco; from = FROM, to = FROM + THICKNESS)); size)
        model = MaxwellModel(scene; terms = with_film ? (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(; magnetization)) : (LinearMaxwell(),), boundaries,
            sources = (PlaneWavePulse(wavelength = 640e-9, duration = 3.5e-15, position = 0.8e-6),),
            monitors = NamedTuple(names .=> (at(0.65e-6, :Ey)..., at(0.65e-6, :Ez)..., at(1.6e-6, :Ey)..., at(1.6e-6, :Ez)...)))
        r = solve!(discretize(model, settings(with_film); verbose = false); tstop = 60e-15)
        spectrum(name, λ) = (trace = getfield(r, name); sum(trace.values .* cis.(2π * c0 / λ .* trace.t)) * (trace.t[2] - trace.t[1]))
        return (name, i, λ) -> spectrum(Symbol(name, i), λ)
    end
    with, without = waves(true), waves(false)
    return map(wavelengths) do λ
        found = [angles((with(:back_y, i, λ), with(:back_z, i, λ)), (with(:ahead_y, i, λ), with(:ahead_z, i, λ)), without(:ahead_y, i, λ)) for i in eachindex(places)]
        return map(name -> median(getfield.(found, name)), (; T = :T, R = :R, faraday = :faraday, kerr = :kerr))
    end
end

line = (; size = LENGTH, boundaries = (MurBoundary(),))
cell = (; size = (LENGTH, CELL, CELL), boundaries = (CPML(thickness = 0.5e-6), Periodic(:y, :z)))
runs = Tuple{String,String,Any,Any}[("Yee", "$dx nm cells", line, _ -> YeeFDTD(dx = dx * 1e-9, courant = 1.0)) for dx in (4, 2, 1)]
append!(runs, [(label, "$h nm elements", cell, with_film -> NodalDGTD(mesh = GmshMesher(h_max = h * 1e-9), degree = 4, film = with_film ? film : nothing))
               for (label, film) in (("DG, sheet", SheetFilmGSTC()), ("DG, flat elements", VolumetricFilm())) for h in (100, 50)])
open(joinpath(@__DIR__, "data", "thin_film.csv"), "w") do io
    println(io, "solver,resolution,wavelength_nm,T,R,faraday_deg,kerr_deg")
    row(label, resolution, λ, a) = (l = @sprintf("%s,%s,%.0f,%.6f,%.6f,%.6f,%.6f", replace(label, "," => ""), resolution, 1e9λ, a.T, a.R, a.faraday, a.kerr); println(io, l); println(l); flush(stdout))
    for λ in wavelengths
        row("exact", "", λ, exact(λ))
    end
    for (label, resolution, scene, settings) in runs
        found = measured(scene.size, settings, scene.boundaries)
        for (λ, a) in zip(wavelengths, found)
            row(label, resolution, λ, a)
        end
    end
end
