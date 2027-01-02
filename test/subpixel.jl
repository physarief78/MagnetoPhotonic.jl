# Stop 1.2: anisotropic subpixel smoothing (AnisotropicSubpixel).

const ROD = Medium("rod"; eps_inf = 12.0)

"""
    rod_row(N; subpixel, empty = false, polarization = :y, tstop = 300e-15, ledger = false)

A row of rods of ε = 12 and radius 0.15 µm with a period of 0.5 µm along y, lit by a
plane wave along x, on N cells per period. Returns the workspace and the results.
"""
function rod_row(N; subpixel, empty = false, polarization = :y, tstop = 300e-15, ledger = false, courant = 0.99)
    a = 0.5e-6
    scene = Scene(size = (3.0e-6, a)) do s
        empty || add!(s, Sphere(ROD; center = (1.5e-6, a / 2), radius = 0.3a))
    end
    λ = [1.6e-6, 1.8e-6, 2.0e-6]
    monitors = (t = FluxSpectrum(position = 2.3e-6, wavelengths = λ),
                r = FluxSpectrum(position = 0.65e-6, wavelengths = λ, field_domain = :scattered))
    ledger && (monitors = (; monitors..., ledger = EnergyLedger(box = ((1.0e-6, 0.0), (2.0e-6, a)))))
    model = MaxwellModel(scene; terms = (LinearMaxwell(),),
        sources = (PlaneWavePulse(wavelength = 1.8e-6, duration = 10e-15, position = 0.8e-6; polarization),),
        boundaries = (CPML(thickness = 0.5e-6, axes = (:x,)), Periodic(:y)), monitors)
    ws = discretize(model, YeeFDTD(dx = a / N; courant, subpixel); backend = BACKEND, verbose = false)
    return ws, solve!(ws; tstop)
end

"Transmittance of the rod row on N cells per period, normalized by a run without rods."
rod_transmittance(N; subpixel, polarization = :y) =
    rod_row(N; subpixel, polarization)[2].t.flux ./ rod_row(N; subpixel, polarization, empty = true)[2].t.flux

"""
    dielectric_cell(first, second; subpixel, dipole = true) -> workspace

A periodic 3D cell with two dielectric spheres, a dipole and a ledger of the whole cell.
"""
function dielectric_cell(first, second; subpixel = AnisotropicSubpixel(), dipole = true)
    scene = Scene(size = (0.6e-6, 0.5e-6, 0.5e-6)) do s
        add!(s, first)
        add!(s, second)
    end
    sources = dipole ? (PointDipole(position = (0.3e-6, 0.25e-6, 0.4e-6), wavelength = 700e-9, duration = 2e-15,
                                    moment = 1e-26),) : ()
    model = MaxwellModel(scene; terms = (LinearMaxwell(),), sources,
        boundaries = (Periodic(:x), Periodic(:y), Periodic(:z)), monitors = (ledger = EnergyLedger(every = 20),))
    return discretize(model, YeeFDTD(dx = 25e-9, courant = 0.99; subpixel); backend = BACKEND, verbose = false)
end
const SPHERE_A = Sphere(ROD; center = (0.2e-6, 0.25e-6, 0.2e-6), radius = 0.13e-6)
const SPHERE_B = Sphere(Medium("glass"; eps_inf = 2.25); center = (0.45e-6, 0.3e-6, 0.3e-6), radius = 0.1e-6)

@testset "1.2-A anisotropic subpixel smoothing" begin
    # The fraction of a box cut off by a plane is exact; check it against fine sampling.
    for (n, s, h, M) in (((0.6, 0.8), 0.1, (0.5, 0.25), 400), ((1.0, 0.0), -0.2, (0.5, 0.5), 400),
                         ((0.48, 0.6, 0.64), 0.05, (0.5, 0.4, 0.3), 120), ((0.0, 0.6, 0.8), -0.1, (0.5, 0.5, 0.5), 120))
        sampled = MP.sampled_fraction(p -> sum(n .* p) ≤ s, .-h, h; samples = M)
        @test MP.plane_fraction(n, s, h) ≈ sampled atol = 2 / M
    end
    d, n = MP.surface_normal(Sphere(ROD; center = (0.0, 0.0, 0.0), radius = 1.0), (0.0, 2.0, 0.0))
    @test d ≈ 1 && collect(n) ≈ [0, 1, 0]
    d, n = MP.surface_normal(Box(ROD; from = (0.0, 0.0), to = (1.0, 2.0)), (1.5, 2.5))   # outside a corner
    @test d ≈ sqrt(0.5) && collect(n) ≈ [1, 1] ./ sqrt(2)
    d, n = MP.surface_normal(Box(ROD; from = (0.0, 0.0), to = (1.0, 2.0)), (0.9, 1.0))   # inside, nearest face x = 1
    @test d ≈ -0.1 && collect(n) ≈ [1, 0]

    # A flat interface along the grid: no coupling between components; E across the
    # interface sees the harmonic mean of ε, E along it the arithmetic mean.
    flat = Scene(size = (1.0e-6, 0.2e-6)) do s
        add!(s, Slab(ROD; from = 0.5125e-6, to = 0.8e-6))       # a quarter of a 50 nm cell
    end
    flat_model = MaxwellModel(flat; terms = (LinearMaxwell(),), boundaries = (Periodic(:x), Periodic(:y)))
    ws = discretize(flat_model, YeeFDTD(dx = 50e-9, subpixel = AnisotropicSubpixel()); backend = BACKEND, verbose = false)
    @test ws.material.tensor === nothing
    class, ε = Array(ws.material.class), ws.material.eps_inf
    i = 11                                    # the node at 0.5 µm; Ex at the half node 0.525 µm
    @test ε[class[i, 1, 1, 1]] ≈ 1 / (0.75 / 12 + 0.25)       # Ex: cell [0.5, 0.55] µm, 3/4 rod
    @test ε[class[i, 1, 1, 2]] ≈ 0.25 * 12 + 0.75             # Ey at the node: dual cell [0.475, 0.525] µm, 1/4 rod

    # 1D: E is always along the slabs, so the fields do not change.
    line(subpixel) = solve!(discretize(slab_setup(Scene1D(length = 4e-6) do s
                                           add!(s, Slab(ROD; from = 2.0003e-6, to = 2.1871e-6))
                                       end), YeeFDTD(dx = 1e-9, courant = 1.0; subpixel); backend = BACKEND, verbose = false);
                            tstop = 40e-15)
    @test line(VolumeAverage()) == line(AnisotropicSubpixel())

    # Exact energy with smoothed interfaces: a box around a rod in 2D, a periodic 3D cell
    # with two spheres and a dipole, and a field set by hand inside the spheres.
    @test ledger_drift(rod_row(20; subpixel = AnisotropicSubpixel(), ledger = true)[2].ledger) < 1e-13
    cell = dielectric_cell(SPHERE_A, SPHERE_B)
    @test MP.ntensor(cell.material.tensor) > 1000
    res = solve!(cell; tstop = 30e-15)
    @test ledger_drift(res.ledger) < 1e-12

    # H changes only by the discrete curl of E, so ∇·B stays at its initial zero with the
    # smoothing too (the plan asks for a drift below 1e-12).
    H = Array(cell.H)
    divergence = sum(c -> circshift(H[:, :, :, c], ntuple(a -> a == c ? -1 : 0, 3)) .- H[:, :, :, c], 1:3)
    @test maximum(abs, divergence) < 1e-12 * maximum(abs, H)
    still = dielectric_cell(SPHERE_A, SPHERE_B; dipole = false)
    set_initial_field!(still, (x, y, z) -> (cos(2π * y / 0.5e-6), sin(2π * z / 0.5e-6), cos(2π * x / 0.6e-6)))
    res = solve!(still; tstop = 20e-15)
    @test ledger_drift(res.ledger) < 1e-12
    @test res.ledger.total[1] > 0

    # The order of disjoint shapes does not matter.
    AB, BA = dielectric_cell(SPHERE_A, SPHERE_B), dielectric_cell(SPHERE_B, SPHERE_A)
    foreach(ws -> solve!(ws; tstop = 10e-15), (AB, BA))
    tA, tB = AB.material.tensor, BA.material.tensor
    @test tA.host == tB.host && Array(AB.material.class) == Array(BA.material.class) && AB.material.eps_inf == BA.material.eps_inf
    @test Array(AB.E) == Array(BA.E) && Array(AB.H) == Array(BA.H)

    # Loud errors: a courant number above the limit of the smoothed interfaces, and a
    # balance box whose face cuts the smoothed sites.
    @test_throws ArgumentError rod_row(20; subpixel = AnisotropicSubpixel(), courant = 1.0, tstop = 1e-15)
    a = 0.5e-6
    cut = MaxwellModel(Scene(size = (3.0e-6, a)) do s
                           add!(s, Sphere(ROD; center = (1.5e-6, a / 2), radius = 0.3a))
                       end; terms = (LinearMaxwell(),), boundaries = (CPML(thickness = 0.5e-6, axes = (:x,)), Periodic(:y)),
                       monitors = (ledger = EnergyLedger(box = ((1.0e-6, 0.0), (1.5e-6, a))),))
    @test_throws ArgumentError discretize(cut, YeeFDTD(dx = a / 20, subpixel = AnisotropicSubpixel()); backend = BACKEND, verbose = false)
end

@testset "1.2-B convergence of the smoothed rod row" begin
    # E along the rods (TM): ε̃∞ is the mean of ε over the tangent-plane fractions, and
    # the transmittance converges as dx² (measured orders 1.9 to 2.1 at N = 10, 20, 40).
    T = [rod_transmittance(N; subpixel = AnisotropicSubpixel(), polarization = :z) for N in (10, 20, 40)]
    orders = log2.(abs.(T[1] .- T[2]) ./ abs.(T[2] .- T[3]))
    @test minimum(orders) > 1.7

    # E in the plane (TE): the error at N = 40 against the limit of both methods, from
    # N = 10 to 160 with six sub-cell placements of the rod each (VolumeAverage extrapolated
    # at first order and the smoothing at order 1.5 agree to 1e-5). Measured: 3.9e-4,
    # 2.2e-4, 2e-5 against 3.3e-3, 8.0e-3, 9.7e-3 for VolumeAverage.
    limit = [0.98966, 0.94474, 0.92236]
    smoothed = abs.(rod_transmittance(40; subpixel = AnisotropicSubpixel()) .- limit)
    averaged = abs.(rod_transmittance(40; subpixel = VolumeAverage()) .- limit)
    @test maximum(smoothed) < 5e-4
    @test maximum(smoothed ./ averaged) < 1 / 5
end
