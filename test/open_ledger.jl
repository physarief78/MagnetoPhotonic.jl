"A 1D line with Mur ends, a pulse entering at 1 µm, a 20 nm film of the medium `film` or none, and a ledger of `box`."
function open_line(box; film = gold_drude(), tstop = 60e-15, boundaries = (MurBoundary(),))
    scene = Scene1D(length = 4e-6) do s
        film === nothing || add!(s, Slab(film; from = 2.0013e-6, to = 2.0213e-6))
    end
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()),
        sources = (PlaneWavePulse(wavelength = 800e-9, duration = 5e-15, position = 1e-6),), boundaries,
        monitors = (ledger = EnergyLedger(every = 20; box),))
    ws = discretize(model, YeeFDTD(dx = 2e-9, courant = boundaries[1] isa MurBoundary ? 1.0 : 0.9);
                    backend = BACKEND, verbose = false)
    return solve!(ws; tstop).ledger
end

"""
    open_cell(box) -> ledger

A periodic 3D cell on a graded z axis with a gold and a silver-like sphere, a 10⁹ V/m
plane wave along z, a dipole, CPML layers along z, and a ledger of `box`.
"""
function open_cell(box)
    z = [0.0; cumsum([fill(40e-9, 20); fill(20e-9, 30); fill(40e-9, 20)])]
    scene = Scene(size = (0.6e-6, 0.5e-6, z[end])) do s
        add!(s, Sphere(gold_drude(); center = (0.20e-6, 0.25e-6, 1.10e-6), radius = 0.14e-6))
        add!(s, Sphere(silver_like(); center = (0.43e-6, 0.22e-6, 1.25e-6), radius = 0.12e-6))
    end
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()),
        sources = (PlaneWavePulse(wavelength = 800e-9, duration = 5e-15, position = 0.6e-6, axis = :z,
                                  polarization = :x, amplitude = 1e9),
                   PointDipole(position = (0.3e-6, 0.25e-6, 1.5e-6), wavelength = 700e-9, duration = 4e-15, moment = 1e-22)),
        boundaries = (CPML(thickness = 0.4e-6), Periodic(:x, :y)),
        monitors = (ledger = EnergyLedger(every = 10; box),))
    ws = discretize(model, YeeFDTD(dx = (25e-9, 25e-9, z), courant = 0.95); backend = BACKEND, verbose = false)
    return solve!(ws; tstop = 40e-15).ledger
end

"Energy put in by the sources listed in a ledger (they report it as negative dissipation)."
injected(ledger) = -sum(ledger.dissipated[end, k] for k in eachindex(ledger.terms)
                        if ledger.terms[k] in ("PlaneWavePulse", "PointDipole"); init = 0.0)

@testset "1.1-F open domains: the ledger of a box closes with the Poynting flux through its faces" begin
    # 1D: the box holds the source plane and the film; Mur ends outside it.
    ledger = open_line((0.3e-6, 3.7e-6))
    @test ledger_drift(ledger) < 1e-13
    @test ledger.outflow[end] > 0.9 * injected(ledger)            # most of the pulse has left again

    # Critical-point poles: the ledger counts their whole work E·J as dissipated.
    critical = open_line((0.3e-6, 3.7e-6); film = gold_cp())
    @test ledger_drift(critical) < 1e-13
    @test 0 < critical.dissipated[end, findfirst(==("DispersivePoles"), critical.terms)] < 0.1 * injected(critical)

    # In vacuum, once the pulse has left the box, it carried out exactly the energy the
    # source put in. That is the energy of the incident pulse, A²σ√π/2Z₀ per unit area for
    # ω₀σ ≫ 1, times 1 − (Δt/2)²⟨ω²⟩ because the Yee energy pairs H at t ± Δt/2.
    vacuum_line = open_line((0.3e-6, 3.7e-6); film = nothing)
    σ, ω₀, Δt = 5e-15 / (2 * sqrt(log(2))), 2π * c0 / 800e-9, 2e-9 / c0
    pulse_energy = σ * sqrt(π) / (2 * 376.730313412) * (1 - (Δt / 2)^2 * (ω₀^2 + 1 / (2σ^2)))
    @test injected(vacuum_line) ≈ pulse_energy rtol = 1e-6
    @test vacuum_line.outflow[end] ≈ injected(vacuum_line) rtol = 1e-10

    # 1D: a box around the film only, with the source outside it and CPML ends.
    around = open_line((1.5e-6, 3.0e-6); boundaries = (CPML(thickness = 0.2e-6),))
    @test ledger_drift(around) < 1e-13
    @test injected(around) == 0 && minimum(around.outflow) < 0         # the pulse came in through a face

    # 2D: a dipole over a silver-like half-space, CPML all round, a box with four faces.
    scene = Scene(size = (2.8e-6, 2.8e-6)) do s
        add!(s, Box(silver_like(); from = (-1.0, -1.0), to = (4.0, 1.1e-6)))
    end
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()),
        sources = (PointDipole(position = (1.4e-6, 1.4e-6), wavelength = 800e-9, duration = 5e-15, moment = 1e-20),),
        boundaries = (CPML(thickness = 0.4e-6),),
        monitors = (ledger = EnergyLedger(every = 20, box = ((0.6e-6, 0.5e-6), (2.3e-6, 2.2e-6))),))
    plane = solve!(discretize(model, YeeFDTD(dx = 20e-9, courant = 0.99); backend = BACKEND, verbose = false);
                   tstop = 40e-15).ledger
    @test ledger_drift(plane) < 1e-13
    @test plane.outflow[end] > 0 && injected(plane) > plane.outflow[end]

    # 3D, graded z: a box that spans the periodic x and y, and one with six faces.
    for box in (((0.0, 0.0, 0.45e-6), (0.6e-6, 0.5e-6, 1.75e-6)), ((0.1e-6, 0.05e-6, 0.85e-6), (0.55e-6, 0.4e-6, 1.6e-6)))
        cell = open_cell(box)
        @test ledger_drift(cell) < 1e-12
        @test cell.terms == ["LinearMaxwell", "PlaneWavePulse", "PointDipole", "DispersivePoles"]
    end
    spanning = open_cell(((0.0, 0.0, 0.45e-6), (0.6e-6, 0.5e-6, 1.75e-6)))
    @test -spanning.dissipated[end, 2] > 0.1 * injected(spanning)        # the plane wave counts

    # Absorbing layers must stay outside the box.
    square = Scene(size = (2.8e-6, 2.8e-6))
    with(boundaries, ledger) = MaxwellModel(square; terms = (LinearMaxwell(),), boundaries, monitors = (l = ledger,))
    @test_throws ArgumentError discretize(with((CPML(thickness = 0.4e-6),), EnergyLedger()),
                                          YeeFDTD(dx = 20e-9); backend = BACKEND, verbose = false)
    @test_throws ArgumentError discretize(with((CPML(thickness = 0.4e-6),), EnergyLedger(box = ((0.2e-6, 0.6e-6), (2.3e-6, 2.2e-6)))),
                                          YeeFDTD(dx = 20e-9); backend = BACKEND, verbose = false)
    @test_throws ArgumentError open_line(nothing)                       # Mur writes at the ends
end
