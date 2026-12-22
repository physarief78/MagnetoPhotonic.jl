# Stop 2.4 on DG meshes: periodic axes, flux spectra, point dipoles and energy ledgers.

uniform_mesh(size::NTuple{2}, n) = rectangle_mesh(; size, n)
uniform_mesh(size::NTuple{3}, n) = box_mesh_3d(; size, n)

"""
    periodic_wave(n, degree, size) -> error

An oblique plane wave in a box with all axes periodic and n cells along each, followed for
two periods: the largest error of any field component, in units of the wave's amplitude.
"""
function periodic_wave(n, degree, size::NTuple{D}) where {D}
    k = ntuple(a -> a ≤ D ? 2π * (1, -1, 1)[a] / size[a] : 0.0, 3)
    K = hypot(k...)
    e = MP.cross3(k ./ K, D == 2 ? (0.0, 0.0, 1.0) : (0.3, 0.9, 0.2))
    e = e ./ hypot(e...)
    h = MP.cross3(k ./ K, e)
    wave(r, t) = cos(sum(k[1:D] .* r) - c0 * K * t)
    model = MaxwellModel(Scene(; size); terms = (LinearMaxwell(),), boundaries = (Periodic((:x, :y, :z)[1:D]...),))
    ws = discretize(model, NodalDGTD(; mesh = uniform_mesh(size, ntuple(_ -> n, D)), degree); backend = BACKEND, verbose = false)
    set_initial_field!(ws, (r...) -> e .* wave(r, 0.0); H = (r...) -> h .* wave(r, 0.0) ./ MP.Z₀)
    solve!(ws; tstop = 4π / (c0 * K))
    f = fields(ws)
    u = map((r...) -> wave(r, f.t), (D == 2 ? (f.x, f.y) : (f.x, f.y, f.z))...)
    parts = D == 2 ? ((f.E.x, e[1]), (f.E.y, e[2]), (f.H.z .* MP.Z₀, h[3])) :
            ((f.E.x, e[1]), (f.E.y, e[2]), (f.E.z, e[3]), (f.H.x .* MP.Z₀, h[1]), (f.H.y .* MP.Z₀, h[2]), (f.H.z .* MP.Z₀, h[3]))
    return maximum(maximum(abs, v .- c .* u) for (v, c) in parts)
end

"""
    film_errors(medium, d; across, n, degree) -> (; R, T, empty)

The largest errors of the reflectance and transmittance of a film of thickness d (m) in a
cell of the periodic size `across`, under a plane wave along x, and what the empty cell
reflects. The mesh has n cells along each axis.
"""
function film_errors(medium, d; across, n, degree, wavelengths = [600e-9, 700e-9, 800e-9])
    size = (3.0e-6, across...)
    film = Scene(; size) do s
        add!(s, Slab(medium; from = 1.4e-6, to = 1.4e-6 + d))
    end
    source = PlaneWavePulse(wavelength = 700e-9, duration = 4e-15, position = 0.8e-6)
    monitors = (r = FluxSpectrum(position = 0.7e-6; wavelengths, field_domain = :scattered),
                t = FluxSpectrum(position = 2.2e-6; wavelengths))
    simulate(scene) = solve!(discretize(MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()), sources = (source,), monitors,
            boundaries = (CPML(thickness = 0.5e-6), Periodic((:y, :z)[eachindex(across)]...))),
        NodalDGTD(; mesh = uniform_mesh(size, n), degree); backend = BACKEND, verbose = false); tstop = 80e-15)
    with, without = simulate(film), simulate(Scene(; size))
    exact = [slab_rt(permittivity(medium, 2π * c0 / λ), d, λ) for λ in wavelengths]
    incident = without.t.flux
    return (; R = maximum(abs.(-with.r.flux ./ incident .- first.(exact))), T = maximum(abs.(with.t.flux ./ incident .- last.(exact))),
            empty = maximum(abs, without.r.flux ./ incident))
end

"Drift of the total of an energy ledger, relative to the largest energy in it."
drift(e) = maximum(abs, e.total .- e.total[1]) / max(maximum(abs, e.stored), maximum(abs, e.dissipated), maximum(abs, e.outflow))

"""
    dipole_flux(size, n, degree, position, polarization; half, layer) -> relative errors

The energy spectrum that a point dipole radiates through a box of half width `half` (m)
around the middle of a cubic scene, against the exact μ₀ω³|p̃|²/8 in 2D and
μ₀ω⁴|p̃|²/(6πc) in 3D.
"""
function dipole_flux(size::NTuple{D}, n, degree, position, polarization; half, layer, precision = Float64Precision()) where {D}
    wavelengths = [500e-9, 600e-9, 750e-9]
    source = PointDipole(; position, polarization, wavelength = 600e-9, duration = 3e-15, moment = 1e-24)
    box = (size ./ 2 .- half, size ./ 2 .+ half)
    model = MaxwellModel(Scene(; size); terms = (LinearMaxwell(),), sources = (source,), boundaries = (CPML(thickness = layer),),
                         monitors = (; f = FluxSpectrum(; box, wavelengths)))
    ws = discretize(model, NodalDGTD(; mesh = uniform_mesh(size, ntuple(_ -> n, D)), degree); backend = BACKEND, precision, verbose = false)
    flux = solve!(ws; tstop = 40e-15).f.flux
    σ, ω₀ = source.duration / (2sqrt(log(2))), 2π * c0 / source.wavelength
    exact = map(wavelengths) do λ
        ω = 2π * c0 / λ
        p = source.moment * σ * sqrt(2π) / 2 * (exp(-(σ * (ω - ω₀))^2 / 2) + exp(-(σ * (ω + ω₀))^2 / 2))
        D == 2 ? MP.μ₀ * ω^3 * p^2 / 8 : MP.μ₀ * ω^4 * p^2 / (6π * c0)
    end
    return abs.(flux ./ exact .- 1)
end

@testset "2.4 sources, monitors and periodic axes with NodalDGTD" begin
    @testset "2.4-D plane waves on periodic meshes" begin
        for (size, degree, n, bound) in (((1.0e-6, 0.8e-6), 3, 8, 6e-3), ((1.0e-6, 0.8e-6, 1.2e-6), 2, 4, 0.4))
            coarse, fine = periodic_wave(n, degree, size), periodic_wave(2n, degree, size)
            @test coarse < bound
            @test log2(coarse / fine) > degree + 0.5
        end
    end

    @testset "2.4-E reflectance and transmittance of films in periodic cells" begin
        glass = Medium("glass"; eps_inf = 2.25)
        for (medium, d, across, n, degree, bound) in ((glass, 200e-9, (0.1e-6,), (30, 1), 4, 2e-6), (gold_cp(), 50e-9, (0.05e-6,), (60, 1), 4, 3e-6),
                                                      (gold_cp(), 50e-9, (0.05e-6, 0.05e-6), (60, 1, 1), 3, 5e-5))
            e = film_errors(medium, d; across, n, degree)
            @test max(e.R, e.T) < bound
            @test e.empty < 1e-10
        end
    end

    @testset "2.4-F energy radiated by a point dipole" begin
        @test maximum(dipole_flux((1.6e-6, 1.6e-6), 16, 4, (0.81e-6, 0.83e-6), :x; half = 0.3e-6, layer = 0.4e-6)) < 3e-4
        @test maximum(dipole_flux((1.0e-6, 1.0e-6, 1.0e-6), 10, 2, (0.51e-6, 0.52e-6, 0.49e-6), :z; half = 0.2e-6, layer = 0.3e-6,
                                  precision = MixedPrecision())) < 2e-3
    end

    @testset "2.4-G energy ledgers" begin
        for build in (dg_cell, dg_cavity, dg_cell_3d, dg_ball), precision in (Float64Precision(), MixedPrecision())
            ws, tstop = build(; every = 20, precision)
            e = solve!(ws; tstop).ledger
            @test drift(e) < 1e-5
            # The upwind flux and the poles only ever take energy; the sources give more than they take back.
            loss, poles = (e.dissipated[:, findfirst(==(name), e.terms)] for name in ("LinearMaxwell", "DispersivePoles"))
            @test all(≥(0), diff(loss)) && poles[end] > 0
            @test e.dissipated[end, findfirst(==("PointDipole"), e.terms)] < 0
        end
        # Without a source the ledger starts from the energy of the initial field. An absorbing
        # outer boundary lets it out.
        L = 1e-6
        for boundary in (:auto, :absorbing)
            model = MaxwellModel(Scene(size = (L, L)); terms = (LinearMaxwell(),), monitors = (; ledger = EnergyLedger(every = 5)))
            ws = discretize(model, NodalDGTD(; mesh = rectangle_mesh(size = (L, L), n = (8, 8)), degree = 4, boundary);
                            backend = BACKEND, verbose = false)
            set_initial_field!(ws, (x, y) -> (0.0, 0.0, 0.0); H = (x, y) -> (0.0, 0.0, exp(-((x - 0.45L)^2 + (y - 0.55L)^2) / (0.15L)^2)))
            W₀ = MP.field_energy(ws) * MP.unit_scale(ws.units, MP.energy_dimension(2))
            e = solve!(ws; tstop = 10e-15).ledger
            @test e.total[1] ≈ W₀
            @test drift(e) < 1e-5
            @test boundary == :auto ? all(==(0), e.outflow) : e.outflow[end] > 0.9W₀
        end
    end

    @testset "2.4-H what the sources and monitors refuse" begin
        L = 1e-6
        scene, mesh = Scene(size = (L, L)), rectangle_mesh(size = (L, L), n = (4, 4))
        layer = CPML(thickness = 0.25L)
        build(scene, mesh; terms = (LinearMaxwell(),), kwargs...) =
            discretize(MaxwellModel(scene; terms, kwargs...), NodalDGTD(; mesh, degree = 2); backend = BACKEND, verbose = false)
        flux(; kwargs...) = (; f = FluxSpectrum(; wavelengths = [600e-9], kwargs...))
        pulse(; kwargs...) = PlaneWavePulse(; wavelength = 600e-9, duration = 4e-15, position = L / 2, kwargs...)
        dipole(r, polarization) = PointDipole(position = r; polarization, wavelength = 600e-9, duration = 4e-15, moment = 1e-24)
        # Layers do not report their energy, and what flows inside them is not the flux of the scene.
        @test_throws "keep it clear of the layer" build(scene, mesh; boundaries = (layer,), monitors = (; e = EnergyLedger()))
        @test_throws "absorbing layer" build(scene, mesh; boundaries = (layer,), monitors = flux(box = ((0.1L, 0.1L), (0.9L, 0.9L))))
        @test_throws "absorbing layer" build(scene, mesh; boundaries = (layer,), sources = (dipole((0.1L, L / 2), :x),))
        # Surfaces and corners of the wrong dimension, or without elements on both sides.
        @test_throws ArgumentError build(scene, mesh; monitors = (; e = EnergyLedger(box = ((0.0, 0.0, 0.0), (L, L, L)))))
        @test_throws ArgumentError build(scene, mesh; monitors = (; e = EnergyLedger(sphere = ((L / 2, L / 2, L / 2), 0.3L))))
        @test_throws ArgumentError build(scene, mesh; monitors = (; e = EnergyLedger(sphere = ((L / 2, L / 2), 0.01L))))
        @test_throws ArgumentError build(scene, mesh; monitors = flux(position = L))
        @test_throws ArgumentError EnergyLedger(box = ((0.0, 0.0), (L, L)), sphere = ((L / 2, L / 2), 0.3L))
        # A flux surface follows straight faces only; the cavity of `dg_cavity` has its rod at 0.2 µm.
        c, disk = (0.7e-6, 0.7e-6), disk_mesh(center = (0.7e-6, 0.7e-6), radius = 0.6e-6, rings = 6)
        rod = Scene(size = (1.4e-6, 1.4e-6)) do s
            add!(s, Sphere(Medium("rod"; eps_inf = 4.0); center = c, radius = 0.2e-6))
        end
        @test_throws "curved interface" build(rod, disk; monitors = flux(sphere = (c, 0.2e-6)))
        # Dipoles: only in the plane in 2D, and inside the mesh.
        @test_throws ArgumentError build(scene, mesh; sources = (dipole((L / 2, L / 2), :z),))
        @test_throws ArgumentError build(rod, disk; sources = (dipole((0.02e-6, 0.02e-6), :x),))
        # Periodic axes: the same mesh at both ends, no layer there, and no pulse along them.
        @test_throws "periodic" build(scene, mesh; boundaries = (Periodic(:x), CPML(thickness = 0.25L, axes = (:x,))))
        @test_throws "periodic axis" build(scene, mesh; boundaries = (Periodic(:x, :y),), sources = (pulse(),))
        @test_throws "needs periodic boundaries along :y" build(scene, mesh; sources = (pulse(),))
        lopsided = TriangleMesh([(0.0, 0.0), (L, 0.0), (L, L), (0.0, L), (0.0, L / 2)], [(1, 2, 5), (2, 3, 5), (3, 4, 5)])
        @test_throws "differs at the two ends" build(scene, lopsided; boundaries = (Periodic(:x),))
        # The Yee grid takes boxes only.
        yee(monitors) = discretize(MaxwellModel(scene; terms = (LinearMaxwell(),), monitors), YeeFDTD(dx = 50e-9); backend = BACKEND, verbose = false)
        @test_throws ArgumentError yee(flux(sphere = ((L / 2, L / 2), 0.3L)))
        @test_throws ArgumentError yee((; e = EnergyLedger(sphere = ((L / 2, L / 2), 0.3L))))
    end
end
