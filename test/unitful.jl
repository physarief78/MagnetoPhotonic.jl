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
    return discretize(model, YeeFDTD(; dx, courant = 1.0); verbose = false)
end

@testset "6. Unitful and SI inputs give identical workspaces" begin
    q = (4u"µm", 2u"µm", 2020u"nm", 1.3202e16u"s^-1", 1.0805e14u"rad/s", 800u"nm", 5u"fs",
         1u"µm", 800u"nm", 3.2u"µm", 2u"nm")
    with_units = slab_workspace(q...)
    plain = slab_workspace(map(x -> ustrip(upreferred(x)), q)...)
    @test with_units.grid == plain.grid
    @test with_units.raster.fills == plain.raster.fills
    @test all(same_arrays(a, b) for (a, b) in zip(with_units.states, plain.states))
    @test all(same_arrays(a, b) for (a, b) in zip(Tuple(with_units.monitors), Tuple(plain.monitors)))

    # The same SI values typed as plain numbers agree to rounding.
    literal = slab_workspace(4e-6, 2e-6, 2.02e-6, 1.3202e16, 1.0805e14, 800e-9, 5e-15, 1e-6, 0.8e-6, 3.2e-6, 2e-9)
    @test literal.grid.nx == plain.grid.nx
    @test literal.grid.dx ≈ plain.grid.dx rtol = 1e-15

    # A quantity of the wrong dimension is refused.
    @test_throws Unitful.DimensionError YeeFDTD(dx = 1u"fs")
    @test_throws Unitful.DimensionError Drude(omega_p = 1u"eV", gamma = 1e14u"s^-1")
end
