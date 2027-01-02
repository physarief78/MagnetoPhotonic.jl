# Stop 2.4: a plane wave in a total-field box on the Yee grid, and the flux out of a box.

"""
    empty_box(N; axis, polarization, graded, spans) -> (; leak, trace, ledger, source)

A pulse in a total-field box in empty space, in N dimensions. `leak` is the largest E or
H (as a fraction of the pulse) ever seen at the sites outside the box.
"""
function empty_box(N; axis = :x, polarization = :y, graded = false, spans = false, precision = Float64Precision())
    a, L = MP.axis_index(axis), 1.6e-6
    across(k) = spans && k != a                     # the axes that the box spans
    box(from, to) = (ntuple(k -> across(k) ? 0.0 : from, N), ntuple(k -> across(k) ? L : to, N))
    source = PlaneWavePulse(; wavelength = 0.6e-6, duration = 4e-15, position = 0.8e-6, axis, polarization,
                            box = box(0.52e-6, 1.08e-6))
    layers = (CPML(thickness = 0.3e-6),)
    names = (:x, :y, :z)[1:N]
    model = MaxwellModel(Scene(size = ntuple(_ -> L, N)); terms = (LinearMaxwell(),), sources = (source,),
        boundaries = spans ? (layers..., Periodic(filter(!=(axis), names)...)) : layers,
        monitors = (inside = FieldTrace(position = ntuple(_ -> 0.8e-6, N), component = Symbol(:E, polarization)),
                    ledger = EnergyLedger(every = 20, box = box(0.36e-6, 1.24e-6))))
    x = [0.0; cumsum([fill(20e-9, 25); fill(10e-9, 60); fill(20e-9, 25)])]
    ws = discretize(model, YeeFDTD(dx = graded ? ntuple(_ -> x, N) : 20e-9); backend = BACKEND, precision, verbose = false)
    b = MP.total_field_box(source, ws.grid)
    outside(half) = [any(k -> !b.spans[k] && !(b.lo[k] ≤ I[k] ≤ b.hi[k] - half(I[4], k)), 1:3)
                     for I in CartesianIndices(size(ws.E))]
    E_out, H_out = MP.to_device(BACKEND, outside((c, k) -> c == k)), MP.to_device(BACKEND, outside((c, k) -> c != k))
    leak = 0.0
    while MP.si(ws.units, ws.t, MP.Time()) < 38e-15
        step!(ws)
        ws.n % 10 == 0 && (leak = max(leak, maximum(abs, ws.E .* E_out), maximum(abs, ws.H .* H_out)))
    end
    r = MP.results(ws)
    return (; leak, trace = r.inside, ledger = r.ledger, source)
end

"""
    cylinder_run(medium, radius, dx; subpixel, wavelengths) -> (; scattering, absorption, ledger)

A cylinder under a pulse from a total-field box: its scattering and absorption widths (m)
from the flux out of a box in the scattered field and into one in the total field.
"""
function cylinder_run(medium, radius, dx; subpixel = AnisotropicSubpixel(), whole_cell_metals = false, wavelengths, tstop)
    L = 2 * (radius + 0.3e-6 + 0.3e-6)
    square(b) = ((L / 2 - b, L / 2 - b), (L / 2 + b, L / 2 + b))
    scene = Scene(size = (L, L)) do s
        add!(s, Sphere(medium; center = (L / 2, L / 2), radius))
    end
    source = PlaneWavePulse(wavelength = 0.7e-6, duration = 4e-15, position = L / 2, box = square(radius + 0.16e-6))
    model = MaxwellModel(scene; terms = isempty(medium.poles) ? (LinearMaxwell(),) : (LinearMaxwell(), DispersivePoles()),
        sources = (source,), boundaries = (CPML(thickness = 0.3e-6),),
        monitors = (scattered = FluxSpectrum(; box = square(radius + 0.24e-6), wavelengths, field_domain = :scattered),
                    total = FluxSpectrum(; box = square(radius + 0.08e-6), wavelengths),
                    ledger = EnergyLedger(every = 50, box = square(radius + 0.24e-6))))
    r = solve!(discretize(model, YeeFDTD(; dx, subpixel, whole_cell_metals); backend = BACKEND, verbose = false); tstop)
    incident = pulse_spectrum.(Ref(source), wavelengths)
    return (; scattering = r.scattered.flux ./ incident, absorption = -r.total.flux ./ incident, ledger = r.ledger)
end

@testset "2.4-A plane wave in a total-field box on the Yee grid" begin
    # The box takes its incident field from a plane wave of the grid, so an empty box leaks
    # only rounding errors, on uniform and graded grids and next to periodic boundaries. The
    # source reports exactly the energy that it puts in.
    for (N, options) in ((1, (;)), (2, (;)), (2, (; axis = :y, polarization = :x)), (2, (; polarization = :z)),
                         (2, (; graded = true)), (2, (; spans = true)), (3, (; axis = :z, polarization = :x)))
        r = empty_box(N; options...)
        @test r.leak < 1e-14
        @test ledger_drift(r.ledger) < 1e-12
        # The pulse in the box is the analytic one, up to the grid's own dispersion.
        s, t = r.source, r.trace.t .- 24e-15
        shift = (r.trace.position[MP.axis_index(get(options, :axis, :x))] - s.position) / c0
        exact = @. exp(-(t - shift)^2 / (2 * (4e-15 / (2 * sqrt(log(2))))^2)) * cos(2π * c0 / 0.6e-6 * (t - shift))
        @test maximum(abs, r.trace.values .- exact) < 6e-3
    end
    mixed = empty_box(2; precision = MixedPrecision())
    @test mixed.leak < 2e-6 && ledger_drift(mixed.ledger) < 1e-6
end

@testset "2.4-B flux out of a box: the widths of a cylinder against the exact series" begin
    # A dielectric cylinder with smoothed interfaces converges as dx² and absorbs nothing.
    wavelengths, R = [600e-9, 700e-9, 800e-9], 0.2e-6
    exact = [cylinder_widths(4.0, R, λ).scattering for λ in wavelengths]
    runs = [cylinder_run(Medium("n = 2"; eps_inf = 4.0), R, dx; wavelengths, tstop = 160e-15) for dx in (20e-9, 10e-9)]
    errors = [maximum(abs.(r.scattering ./ exact .- 1)) for r in runs]
    @test errors[1] < 1e-2 && errors[2] < 3e-3
    @test errors[1] / errors[2] > 3
    for r in runs
        @test maximum(abs, r.absorption ./ r.scattering) < 1e-12
        @test ledger_drift(r.ledger) < 1e-13
    end
    @info "scattering width of a dielectric cylinder: errors $errors at dx = 20 and 10 nm"
end

@testset "2.4-C what a total-field box and a flux monitor refuse" begin
    L = 1.6e-6
    square(b; c = L / 2) = ((c - b, c - b), (c + b, c + b))
    function try_box(box; monitors = (;), shapes = (), boundaries = (CPML(thickness = 0.3e-6),), options...)
        source = PlaneWavePulse(; wavelength = 0.6e-6, duration = 4e-15, position = L / 2, box, options...)
        scene = Scene(size = (L, L))
        foreach(s -> add!(scene, s), shapes)
        discretize(MaxwellModel(scene; terms = (LinearMaxwell(),), sources = (source,), boundaries, monitors),
                   YeeFDTD(dx = 20e-9); backend = BACKEND, verbose = false)
    end
    flux(; kwargs...) = (f = FluxSpectrum(; wavelengths = [0.6e-6], kwargs...),)
    glass = Medium("glass"; eps_inf = 2.25)
    @test try_box(square(0.3e-6)) isa MP.YeeWorkspace
    @test_throws "reaches into the CPML along :x" try_box(square(0.5e-6))
    @test_throws "crosses glass" try_box(square(0.3e-6); shapes = (Sphere(glass; center = (0.5e-6, 0.8e-6), radius = 0.1e-6),))
    @test_throws "must end before the scene does" try_box(((0.0, 0.5e-6), (L, 1.1e-6)); boundaries = (Periodic(:x, :y),))
    @test_throws "2 coordinates" try_box(((0.5e-6,), (1.1e-6,)))
    # A flux surface lies wholly in one field domain, and says in which.
    @test try_box(square(0.3e-6); monitors = flux(box = square(0.4e-6), field_domain = :scattered)) isa MP.YeeWorkspace
    @test_throws "sees the scattered field" try_box(square(0.3e-6); monitors = flux(box = square(0.4e-6)))
    @test_throws "sees the total field" try_box(square(0.3e-6); monitors = flux(box = square(0.2e-6), field_domain = :scattered))
    @test_throws "touches the boundary" try_box(square(0.3e-6); monitors = flux(box = square(0.2e-6; c = 1.0e-6)))
    @test_throws "touches the boundary" try_box(square(0.3e-6); monitors = flux(position = 0.8e-6))
    @test_throws "reaches into the CPML" try_box(square(0.3e-6); monitors = flux(box = square(0.6e-6), field_domain = :scattered))
    @test_throws "one surface" FluxSpectrum(wavelengths = [0.6e-6])
    # Yee cells on the curved surface of a metal absorb too much. A flat film is exact.
    function place(shape)
        scene = add!(Scene(size = (L, L)), shape)
        discretize(MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles())), YeeFDTD(dx = 20e-9); backend = BACKEND, verbose = false)
    end
    @test_logs (:warn, r"slanted surface of Au crosses Yee cells") place(Sphere(gold_cp(); center = (L / 2, L / 2), radius = 0.1e-6))
    @test_logs place(Slab(gold_cp(); from = 0.8e-6, to = 0.9e-6))
end
