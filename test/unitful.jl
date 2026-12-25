using Unitful

"A gold slab between a pulse and two flux monitors, from inputs with or without units."
function slab_workspace(L, from, to, ωp, γ, λ, τ, x_src, x_r, x_t, dx)
    gold = Medium("Au, Drude part"; eps_inf = 1.1431, poles = (Drude(omega_p = ωp, gamma = γ),))
    scene = Scene1D(length = L) do s
        add!(s, Slab(gold; from, to))
    end
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()),
        sources = (PlaneWavePulse(wavelength = λ, duration = τ, position = x_src),),
        boundaries = (MurBoundary(),),
        monitors = (r = FluxSpectrum(position = x_r, wavelengths = [λ], field_domain = :scattered),
                    t = FluxSpectrum(position = x_t, wavelengths = [λ])))
    return discretize(model, YeeFDTD(; dx, courant = 1.0); backend = BACKEND, verbose = false)
end

@testset "6. Unitful and SI inputs give identical workspaces" begin
    q = (4u"µm", 2u"µm", 2020u"nm", 1.3202e16u"s^-1", 1.0805e14u"rad/s", 800u"nm", 5u"fs",
         1u"µm", 800u"nm", 3.2u"µm", 2u"nm")
    with_units = slab_workspace(q...)
    plain = slab_workspace(map(x -> ustrip(upreferred(x)), q)...)
    @test same_grid(with_units.grid, plain.grid)
    @test same_raster(with_units.raster, plain.raster)
    @test all(same_arrays(a, b) for (a, b) in zip(with_units.states, plain.states))
    @test all(same_arrays(a, b) for (a, b) in zip(Tuple(with_units.monitors), Tuple(plain.monitors)))

    # The same SI values typed as plain numbers agree to rounding.
    literal = slab_workspace(4e-6, 2e-6, 2.02e-6, 1.3202e16, 1.0805e14, 800e-9, 5e-15, 1e-6, 0.8e-6, 3.2e-6, 2e-9)
    @test MP.ncells(literal.grid) == MP.ncells(plain.grid)
    @test literal.grid.axes[1].widths ≈ plain.grid.axes[1].widths rtol = 1e-15

    # 3D shapes, a graded axis and a dipole moment with units.
    shapes(r, c, h, z, p) = begin
        scene = Scene(size = (1u"µm", 1u"µm", z[end])) do s
            add!(s, Sphere(gold_drude(); center = (c, c, c), radius = r))
            add!(s, Box(silver_like(); from = (0u"nm", 0u"nm", h), to = (1u"µm", 1u"µm", 2h)))
        end
        model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()),
                             sources = (PointDipole(position = (c, c, h / 2), wavelength = 600u"nm", duration = 4u"fs", moment = p),))
        discretize(model, YeeFDTD(dx = (50u"nm", 50u"nm", z)); backend = BACKEND, verbose = false)
    end
    zq = [0u"nm"; cumsum(fill(40u"nm", 10)); 400u"nm" .+ cumsum(fill(60u"nm", 10))]
    a3 = shapes(0.3u"µm", 0.5u"µm", 100u"nm", zq, 1e-25u"C*m")
    b3 = shapes(0.3e-6, 0.5e-6, 100e-9, ustrip.(u"m", zq), 1e-25)
    @test same_grid(a3.grid, b3.grid) && same_raster(a3.raster, b3.raster)
    @test all(same_arrays(a, b) for (a, b) in zip(a3.states, b3.states))
    @test state_of(a3, MP.PointDipoleState).p₀ == state_of(b3, MP.PointDipoleState).p₀

    # A ferromagnet with its energies, and the inverse Faraday effect.
    film = Medium("film"; eps_inf = 2.0)
    magnet(M, B, K, A, w) = DynamicLLG(film; saturation = M, damping = 0.1, cell = (w, w, 2w), energies = (Zeeman((zero(B), zero(B), B)), UniaxialAnisotropy(K; axis = :x), Exchange(A)))
    @test magnet(800u"kA/m", 100u"mT", 40u"kJ/m^3", 13u"pJ/m", 5u"nm") == magnet(800e3, 0.1, 40e3, ustrip(u"J/m", 13u"pJ/m"), ustrip(u"m", 5u"nm"))
    @test InverseFaradayTorque(film; strength = 1e-15, wavelength = 800u"nm") == InverseFaradayTorque(film; strength = 1e-15, wavelength = ustrip(u"m", 800u"nm"))
    s = SpinState(; saturation = 800u"kA/m", damping = 0.1, cell = 5u"nm", energies = Zeeman((0u"T", 0u"T", 1u"T")), initial = (1, 0, 0))
    @test evolve!(s, 1u"ps"; step = 10u"fs").t[end] ≈ 1e-12

    # A quantity of the wrong dimension is refused.
    @test_throws Unitful.DimensionError Zeeman((0u"A/m", 0u"A/m", 1u"A/m"))
    @test_throws Unitful.DimensionError YeeFDTD(dx = 1u"fs")
    @test_throws Unitful.DimensionError Drude(omega_p = 1u"eV", gamma = 1e14u"s^-1")
    @test_throws Unitful.DimensionError Sphere(gold_drude(); center = (0, 0, 0), radius = 1u"s")
end
