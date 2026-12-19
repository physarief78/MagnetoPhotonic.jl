@testset "units and media" begin
    u = OpticalUnits()
    T₀ = MP.unit_scale(u, MP.Time())
    @test T₀ ≈ 3.33564095198152e-15 rtol = 1e-14
    @test MP.unit_scale(u, MP.MagneticField()) ≈ 1 / 376.730313412 rtol = 1e-10
    @test MP.unit_scale(u, MP.PowerDensity()) ≈ MP.unit_scale(u, MP.ElectricField()) * MP.unit_scale(u, MP.MagneticField()) / 1e-6 rtol = 1e-14
    @test MP.unit_scale(u, MP.Energy()) ≈ MP.unit_scale(u, MP.EnergyDensity()) * 1e-18 rtol = 1e-14
    @test MP.energy_dimension(2) == MP.EnergyPerLength()
    for d in (MP.Length(), MP.Time(), MP.Rate(), MP.ElectricField(), MP.EnergyPerArea(), MP.EnergyPerLength(),
              MP.Energy(), MP.DipoleMoment())
        @test MP.si(u, MP.internal(u, 0.37, d), d) ≈ 0.37 rtol = 1e-15
    end

    # Gold in internal units is well scaled; in SI, Float32 overflows on ωp² E.
    ωp = 1.3202e16
    @test MP.internal(u, ωp, MP.Rate()) ≈ 44.0371 rtol = 1e-5
    @test isinf(Float32(ωp)^2 * 1.0f9)
    @test isfinite(Float32(MP.internal(u, ωp, MP.Rate()))^2 * 1.0f9)

    # Permittivity in the e^(−iωt) convention: loss gives Im ε > 0.
    gold = gold_drude()
    ε = permittivity(gold, 2π * c0 / 800e-9)
    @test imag(ε) > 0 && real(ε) < 0
    @test MP.susceptibility(Lorentz(delta_eps = 2.0, omega_0 = 1e15, gamma = 1e13), 0.0) ≈ 2.0
end
