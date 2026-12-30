# Scattering and absorption widths of a curved gold cylinder (R = 80 nm) in a 3.6 × 3.6 µm
# open scene: comparing YeeFDTD (VolumeAverage and whole_cell_metals) with HybridFDTD_DGTD,
# which embeds a 0.6 × 0.6 µm curved NodalDGTD box (2.8 % of the area) inside the Yee grid.
#     julia --project=test/gmsh examples/hybrid_gold_cylinder.jl
using MagnetoPhotonic, Gmsh, Printf

const MP = MagnetoPhotonic
const c0 = MP.c₀

# Gold with Drude + two critical-point poles (Vial & Laroche, Appl. Phys. B 93, 139 (2008)).
gold = Medium("Au"; eps_inf = 1.1431,
    poles = (Drude(omega_p = 1.3202e16, gamma = 1.0805e14),
             CriticalPoint(amplitude = 0.26698, phase = -1.2371, omega = 3.8711e15, gamma = 4.4642e14),
             CriticalPoint(amplitude = 3.0834, phase = -1.0968, omega = 4.1684e15, gamma = 2.3555e15)))

L, R = 3.6e-6, 80e-9
center = (L / 2, L / 2)
square(half) = ((center[1] - half, center[2] - half), (center[1] + half, center[2] + half))
wavelengths = collect(range(600e-9, 800e-9; length = 9))

scene = Scene(size = (L, L)) do s
    add!(s, Sphere(gold; center, radius = R))
end
wave = PlaneWave(wavelength = 700e-9, duration = 6e-15, delay = 22e-15, direction = :x, polarization = :y)
model = MaxwellModel(scene;
    terms = (LinearMaxwell(), DispersivePoles()),
    sources = (HuygensSurfaceSource(wave; box = square(0.70e-6)),),
    boundaries = (CPML(thickness = 0.30e-6),),
    monitors = (sca = FluxSpectrum(box = square(0.85e-6); wavelengths, field_domain = :scattered),
                tot = FluxSpectrum(box = square(0.50e-6); wavelengths, field_domain = :total)))

inc = incident_spectrum(wave, wavelengths)
tstop = 95e-15

# Exact Bessel–Hankel Mie widths (Bohren & Huffman, section 8.4) for TE polarization (H along cylinder).
include(joinpath(dirname(@__DIR__), "test", "dg_meshes.jl"))
include(joinpath(dirname(@__DIR__), "test", "reference", "cylinder.jl"))
exact = [cylinder_widths(permittivity(gold, 2π * c0 / λ), R, λ) for λ in wavelengths]

solvers = (
    ("Yee (VolumeAverage)", YeeFDTD(dx = 12.5e-9, courant = 0.95)),
    ("Yee (whole cells)",   YeeFDTD(dx = 12.5e-9, courant = 0.95, whole_cell_metals = true)),
    ("HybridFDTD_DGTD",     HybridFDTD_DGTD(
        yee = YeeFDTD(dx = 12.5e-9, courant = 0.95),
        dg = NodalDGTD(mesh = GmshMesher(h_max = 60e-9, curvature_grading = 36), degree = 4),
        box = square(0.30e-6))),
)

println("\nComparing solvers on one 3.6 × 3.6 µm MaxwellModel (gold cylinder R = 80 nm, dx = 12.5 nm):")
for (label, settings) in solvers
    t0 = time()
    ws = discretize(model, settings; verbose = false)
    res = solve!(ws; tstop)
    dt_wall = time() - t0
    sca = res.sca.flux ./ inc
    abs_w = -res.tot.flux ./ inc
    err_sca = 100 * sqrt(sum(abs2, sca .- getfield.(exact, :scattering))) / sqrt(sum(abs2, getfield.(exact, :scattering)))
    err_abs = 100 * sqrt(sum(abs2, abs_w .- getfield.(exact, :absorption))) / sqrt(sum(abs2, getfield.(exact, :absorption)))
    @printf("\n%-22s  setup and solve (including compilation) = %5.2f s   Relative L2 errors in scattering = %6.2f %%, absorption = %6.2f %%\n",
            label, dt_wall, err_sca, err_abs)
    println("  λ (nm)   sca_sim   sca_exact    abs_sim   abs_exact  (nm)")
    for (i, λ) in enumerate(wavelengths)
        @printf("  %6.0f   %7.2f     %7.2f    %7.2f     %7.2f\n",
                λ * 1e9, sca[i] * 1e9, exact[i].scattering * 1e9, abs_w[i] * 1e9, exact[i].absorption * 1e9)
    end
end
