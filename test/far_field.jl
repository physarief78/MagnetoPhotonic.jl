# Checks 3.3-J to 3.3-M: the far field and the diffraction orders of a NearToFarMonitor.

using LinearAlgebra: SymTridiagonal, eigen

"The spectrum of a pulse of amplitude 1 that peaks at t₀, at the wavelength λ."
function pulse_amplitude(p, λ, t₀)
    σ, ω, ω₀ = p.duration / (2 * sqrt(log(2))), 2π * c0 / λ, 2π * c0 / p.wavelength
    return σ * sqrt(2π) / 2 * exp(-(σ * (ω - ω₀))^2 / 2) * cis(ω * t₀)
end

"The largest error of a far field at each wavelength, relative to the largest value; `exact(d, λ)` returns three components."
function far_error(far, exact)
    return map(eachindex(far.wavelength)) do w
        F = [exact(d, far.wavelength[w])[a] for a in 1:3, d in far.directions]
        maximum(abs, selectdim(far.E, ndims(far.E), w) .- F) / maximum(abs, F)
    end
end

ring(n) = [(cosd(φ), sind(φ)) for φ in range(0, 360; length = n + 1)[1:end-1]]
"Directions and weights that integrate over the unit sphere: Gauss–Legendre in cos θ, uniform in φ."
function sphere_rule(n)
    E = eigen(SymTridiagonal(zeros(n), [i / sqrt(4i^2 - 1) for i in 1:n-1]))
    directions = [(sqrt(1 - μ^2) * cos(φ), sqrt(1 - μ^2) * sin(φ), μ) for μ in E.values, φ in (0:2n-1) .* (π / n)]
    return directions, repeat(2π / n .* E.vectors[1, :] .^ 2, 1, 2n)
end

"""
    dipole_far(D, settings, region; polarization, background, …) -> (; field, whole, purcell)

A dipole off the centre of a box or a sphere in a uniform medium: the error of its far field, of the integral of the intensity
over all directions, and of the energy it radiates.
"""
function dipole_far(D, settings, region; polarization, L, background = vacuum, layers, tstop = 45e-15, precision = Float64Precision())
    λs, index, at = [600e-9, 750e-9], sqrt(background.eps_inf), ntuple(a -> L / 2 + (40e-9, -20e-9, 0.0)[a], D)
    source = PointDipole(; position = at, polarization, wavelength = 600e-9, duration = 4e-15, moment = 1e-24)
    directions, weights = D == 2 ? (ring(48), fill(2π / 48, 48)) : sphere_rule(8)
    model = MaxwellModel(Scene(; size = ntuple(_ -> L, D), background); terms = (LinearMaxwell(),), sources = (source,), boundaries = (layers,),
                         monitors = (; far = NearToFarMonitor(; region..., wavelengths = λs, directions)))
    ws = discretize(model, settings; backend = BACKEND, precision, verbose = false)
    (; far) = solve!(ws; tstop)
    r₀ = ws isa MP.YeeWorkspace ? MP.site_position(ws.grid, :E, source.polarization, MP.dipole_site(source, ws.grid))[1:D] .* 1e-6 : at
    p = ntuple(a -> Float64(a == source.polarization), 3)
    function exact(d, λ)
        k, ω = 2π * index / λ, 2π * c0 / λ
        N = -im * ω * source.moment * pulse_amplitude(source, λ, 6source.duration) * cis(-k * sum(d[a] * r₀[a] for a in 1:D))
        return (D == 3 ? im * k / 4π : im * k * cispi(1 / 4) / sqrt(8π * k)) * 376.730313412 / index * N .* (p .- sum(d .* p) .* d)
    end
    whole = [sum(weights .* selectdim(far.intensity, ndims(far.intensity), w)) for w in eachindex(λs)]
    return (; field = maximum(far_error(far, exact)), whole = maximum(abs, whole ./ far.flux .- 1),
              purcell = maximum(abs, far.flux ./ dipole_spectrum(source, λs; index) .- 1))
end

@testset "3.3-J the light of a dipole far away" begin
    glass, L = Medium("glass"; eps_inf = 2.25), 2.0e-6
    box, layers = centred(2, 0.4e-6, L), CPML(thickness = 0.4e-6)
    for (polarization, background) in ((:y, vacuum), (:z, glass))
        coarse, fine = (dipole_far(2, YeeFDTD(; dx), box; polarization, background, L, layers) for dx in (20e-9, 10e-9))
        @test fine.field < 1e-2 && fine.whole < 2e-3 && fine.purcell < 5e-3
        @test coarse.field / fine.field > 3.5 && coarse.purcell / fine.purcell > 3.5
    end
    triangles = NodalDGTD(mesh = rectangle_mesh(size = (L, L), n = (20, 20)), degree = 4)
    square = dipole_far(2, triangles, box; polarization = :y, L, layers)
    @test square.field < 1e-4 && square.whole < 1e-4 && square.purcell < 1e-4
    disc = dipole_far(2, triangles, (; sphere = ((L / 2, L / 2), 0.45e-6)); polarization = :x, background = glass, L, layers)
    @test disc.field < 5e-4 && disc.whole < 2e-4 && disc.purcell < 2e-4
    # In 3D, on a coarse grid, and with a sphere in a ball of tetrahedra.
    cube = dipole_far(3, YeeFDTD(dx = 30e-9), centred(3, 0.3e-6, 1.5e-6); polarization = :z, L = 1.5e-6, layers = CPML(thickness = 0.3e-6))
    @test cube.field < 3e-2 && cube.whole < 1e-2 && cube.purcell < 2e-2
    c = (1.1e-6, 1.1e-6, 1.1e-6)
    ball = NodalDGTD(mesh = ball_mesh_3d(center = c, radii = (0.25e-6, 0.50e-6, 0.80e-6, 1.10e-6), subdiv = 1), degree = 4)
    sphere = dipole_far(3, ball, (; sphere = (c, 0.42e-6)); polarization = :z, L = 2.2e-6, layers = SphericalPML(center = c, inner_radius = 0.8e-6, outer_radius = 1.1e-6))
    @test sphere.field < 5e-3 && sphere.whole < 1e-3 && sphere.purcell < 1e-3
end

"The far field of a cylinder on the z axis through `centre`, for light with E in the plane and the amplitude 1 at the origin."
function cylinder_amplitude(ε, radius, λ, direction, centre, d)
    k, s = 2π / λ, cylinder_coefficients(ε, radius, λ)
    φ = atan(direction[1] * d[2] - direction[2] * d[1], direction[1] * d[1] + direction[2] * d[2])
    f = sqrt(2 / (π * k)) * cispi(-1 / 4) * (s[1] + 2sum(s[n+1] * cos(n * φ) for n in 1:length(s)-1))
    return f * cis(k * sum((direction[a] - d[a]) * centre[a] for a in 1:2)) .* (-d[2], d[1], 0.0)
end

@testset "3.3-K scattering into every direction, for light at an angle" begin
    # A cylinder on a Yee grid: the complex amplitude of E in the plane converges to the exact series as dx².
    L, R, λs = 1.6e-6, 0.2e-6, [600e-9, 750e-9]
    wave = lit(at_angle(30), :y)
    errors = map((20e-9, 10e-9)) do dx
        scene = Scene(size = (L, L)) do s
            add!(s, Sphere(Medium("n = 2"; eps_inf = 4.0); center = (L / 2, L / 2), radius = R))
        end
        model = MaxwellModel(scene; terms = (LinearMaxwell(),), sources = (HuygensSurfaceSource(wave; centred(2, 0.3e-6)...),), boundaries = (CPML(thickness = 0.35e-6),),
                             monitors = (; far = NearToFarMonitor(; centred(2, 0.4e-6)..., wavelengths = λs, directions = ring(36), field_domain = :scattered)))
        (; far) = solve!(discretize(model, YeeFDTD(; dx, subpixel = AnisotropicSubpixel()); backend = BACKEND, verbose = false); tstop = 140e-15)
        E₀(λ) = pulse_amplitude(wave, λ, wave.delay) * cis(-2π / λ * sum(wave.direction[1:2] .* (L / 2)))
        widths = [cylinder_widths(4.0, R, λ).scattering for λ in λs]
        @test far.flux ./ incident_spectrum(wave, λs) ≈ widths rtol = 1e-2 * (dx / 10e-9)^2
        far_error(far, (d, λ) -> E₀(λ) .* cylinder_amplitude(4.0, R, λ, wave.direction, (L / 2, L / 2), d))
    end
    @test maximum(errors[2]) < 6e-3
    @test all(errors[1] ./ errors[2] .> 3.5)

    # A sphere in a ball of tetrahedra, under circular light, against Mie's series.
    c, R, λs, d₀ = (1.2e-6, 1.2e-6, 1.2e-6), 0.2e-6, [700e-9, 800e-9], (1, 0.5, -0.7) ./ hypot(1, 0.5, 0.7)
    wave = PlaneWave(wavelength = 750e-9, duration = 5e-15, direction = d₀, polarization = (im, 1, 0), delay = 30e-15, origin = c)
    scene = Scene(size = 2 .* c) do s
        add!(s, Sphere(Medium("n = 2"; eps_inf = 4.0); center = c, radius = R))
    end
    directions, weights = sphere_rule(10)
    model = MaxwellModel(scene; terms = (LinearMaxwell(),), sources = (HuygensSurfaceSource(wave; sphere = (c, 0.4e-6)),),
        boundaries = (SphericalPML(center = c, inner_radius = 0.8e-6, outer_radius = 1.2e-6),),
        monitors = (; far = NearToFarMonitor(; sphere = (c, 0.6e-6), wavelengths = λs, directions, field_domain = :scattered)))
    mesh = ball_mesh_3d(center = c, radii = (0.2e-6, 0.4e-6, 0.6e-6, 0.8e-6, 1.0e-6, 1.2e-6), subdiv = 1)
    (; far) = solve!(discretize(model, NodalDGTD(; mesh, degree = 4); backend = BACKEND, verbose = false); tstop = 75e-15)
    E₀(λ) = pulse_amplitude(wave, λ, wave.delay) * cis(-2π / λ * sum(d₀ .* c))
    exact(d, λ) = E₀(λ) * cis(2π / λ * sum((d₀ .- d) .* c)) .* sphere_amplitude(4.0, R, λ, d₀, wave.polarization, d)
    error = maximum(far_error(far, exact))
    sections = [sphere_cross_sections(4.0, R, λ).scattering for λ in λs]
    @info "far field of a sphere: error $error, cross section $(far.flux ./ incident_spectrum(wave, λs) ./ sections .- 1)"
    @test error < 1e-2
    @test far.flux ./ incident_spectrum(wave, λs) ≈ sections rtol = 5e-3
    @test [sum(weights .* far.intensity[:, :, w]) for w in 1:2] ≈ far.flux rtol = 1e-3
end

@testset "3.3-L diffraction orders of a grating" begin
    # The orders carry the whole flux. Two planes see the same amplitudes, and nothing comes back.
    a, wavelengths = 0.7e-6, [560e-9, 600e-9, 650e-9]
    wave = PlaneWave(wavelength = 600e-9, duration = 8e-15, direction = at_angle(25), polarization = :y)
    metal = Medium("metal"; eps_inf = 2.0, poles = (Drude(omega_p = 6e15, gamma = 5e14),))
    scene = Scene(size = (2.0e-6, a)) do s
        add!(s, Box(metal; from = (0.9e-6, 0.1e-6), to = (1.1e-6, 0.4e-6)))
    end
    orders(position; kw...) = NearToFarMonitor(; position, wavelengths, kw...)
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()), sources = (HuygensSurfaceSource(wave; position = 0.6e-6),),
        boundaries = (CPML(thickness = 0.4e-6, reflection = 1e-6), BlochPeriodic(wave, :y)),
        monitors = (r = orders(0.5e-6; field_domain = :scattered), t = orders(1.3e-6), t2 = orders(1.5e-6; orders = [-1, 0, 1]),
                    whole = FluxSpectrum(; position = 1.3e-6, wavelengths)))
    for (settings, limit) in ((YeeFDTD(dx = 20e-9), 1e-2), (NodalDGTD(mesh = rectangle_mesh(size = (2.0e-6, a), n = (20, 7)), degree = 4), 1e-5))
        r = solve!(discretize(model, settings; backend = BACKEND, verbose = false); tstop = 120e-15)
        @test r.t.orders == [0, -1] && r.t2.orders == [-1, 0, 1]
        @test vec(sum(r.t.forward.flux; dims = 1)) ≈ r.whole.flux rtol = limit
        @test r.whole.flux == r.t.flux
        @test maximum(abs, r.t.backward.E) < limit * maximum(abs, r.t.forward.E)
        @test r.t.forward.E[:, 1, :] ≈ r.t2.forward.E[:, 2, :] rtol = limit
        @test all(isnan, r.t2.forward.directions[:, 3, :]) && all(iszero, r.t2.forward.E[:, 3, :])
        # Order m travels with k_y = k sin 25° + 2πm/a.
        λ, m = wavelengths[1], -1
        @test r.t.forward.directions[:, 2, 1] ≈ [sqrt(1 - (sind(25) * λ / 600e-9 + m * λ / a)^2), sind(25) * λ / 600e-9 + m * λ / a, 0.0]
        @test r.r.backward.directions[1, :, 1] ≈ -r.t.forward.directions[1, :, 1]
    end
end

@testset "3.3-M what a NearToFarMonitor refuses" begin
    L, λ, glass = 1.6e-6, [600e-9], Medium("glass"; eps_inf = 2.25)
    function build(monitor; shapes = (), boundaries = (CPML(thickness = 0.3e-6),), settings = YeeFDTD(dx = 20e-9), D = 2)
        scene = Scene(size = ntuple(_ -> L, D))
        foreach(s -> add!(scene, s), shapes)
        discretize(MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()), boundaries, monitors = (; far = monitor)), settings; backend = BACKEND, verbose = false)
    end
    box = centred(2, 0.4e-6)
    around(; kw...) = NearToFarMonitor(; box..., wavelengths = λ, directions = ring(4), kw...)
    cell = (CPML(thickness = 0.3e-6), Periodic(:y))
    @test build(around()) isa MP.YeeWorkspace
    @test build(NearToFarMonitor(position = 0.8e-6, wavelengths = λ); boundaries = cell) isa MP.YeeWorkspace
    @test NearToFarMonitor(; box..., wavelengths = λ, directions = :x).directions == [(1.0, 0.0, 0.0)]
    @test NearToFarMonitor(; box..., wavelengths = λ, directions = (3, 4)).directions == [(0.6, 0.8, 0.0)]
    @test_throws "directions to look from" NearToFarMonitor(; box..., wavelengths = λ)
    @test_throws "at least one direction" around(directions = NTuple{2,Float64}[])
    @test_throws "take" around(orders = [0])
    @test_throws "leaves in diffraction orders" NearToFarMonitor(position = 0.8e-6, wavelengths = λ, directions = ring(4))
    @test_throws "one surface" NearToFarMonitor(wavelengths = λ, directions = ring(4))
    @test_throws "one medium without poles" build(around(); shapes = (Slab(glass; from = 0.0, to = 0.8e-6),))
    @test_throws "one medium without poles" build(around(); shapes = (Slab(gold_drude(); from = -1.0, to = 1.0),))
    @test_throws "lie in the plane" build(around(directions = [(1, 0, 1)]))
    @test_throws "repeats along :y" build(NearToFarMonitor(box = ((0.4e-6, 0.0), (1.2e-6, L)), wavelengths = λ, directions = ring(4)); boundaries = cell)
    @test_throws "ends along :y" build(NearToFarMonitor(position = 0.8e-6, wavelengths = λ))
    @test_throws "repeats along :x" build(NearToFarMonitor(position = 0.8e-6, wavelengths = λ); boundaries = (Periodic(:x, :y),))
    @test_throws "one integer per diffraction order" build(NearToFarMonitor(position = 0.8e-6, wavelengths = λ, orders = [(0, 1)]); boundaries = cell)
    film = cut_mesh(rectangle_mesh(size = (L, L), n = (8, 8)), 1, 0.8e-6, 8e-9)
    scene = Scene(size = (L + 8e-9, L)) do s
        add!(s, Box(glass; from = (0.8e-6, 0.4e-6), to = (0.8e-6 + 8e-9, 1.2e-6)))
    end
    @test_throws "crosses a film" discretize(MaxwellModel(scene; terms = (LinearMaxwell(),), monitors = (; far = around())),
        NodalDGTD(mesh = film, degree = 2, film = SheetFilmGSTC()); backend = BACKEND, verbose = false)
end
