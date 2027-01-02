"The reflected field of a 1D pulse hitting a CPML of `cells` cells, seen on the scattered side."
function cpml_reflection_1d(cells)
    dx = 10e-9
    model = MaxwellModel(Scene1D(length = 3e-6 + 2cells * dx); terms = (LinearMaxwell(),),
        sources = (PlaneWavePulse(wavelength = 800e-9, duration = 5e-15, position = cells * dx + 1e-6),),
        boundaries = (CPML(thickness = cells * dx),),
        monitors = (back = FieldTrace(position = cells * dx + 0.5e-6, component = :Ey),))
    res = solve!(discretize(model, YeeFDTD(dx = dx, courant = 0.99); backend = BACKEND, verbose = false); tstop = 80e-15)
    return maximum(abs, res.back.values)
end

"""
    dipole_2d(size, pml; substrate) -> results

A z dipole at the centre of a square of side `size` (m) closed by CPML layers of
thickness `pml`, optionally above a gold half-space that runs into the layers, with Eᶻ
traced at three points.
"""
function dipole_2d(size, pml; substrate = false, tstop = 40e-15)
    c = size / 2
    scene = Scene(size = (size, size)) do s
        substrate && add!(s, Box(gold_drude(); from = (-1.0, -1.0), to = (size + 1.0, c - 0.3e-6)))
    end
    probes = (a = (c + 0.5e-6, c), b = (c + 0.6e-6, c + 0.6e-6), d = (c, c + 0.7e-6))
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()),
        sources = (PointDipole(position = (c, c), wavelength = 800e-9, duration = 5e-15, moment = 1e-20),),
        boundaries = (CPML(thickness = pml),),
        monitors = map(p -> FieldTrace(position = p, component = :Ez), probes))
    return solve!(discretize(model, YeeFDTD(dx = 20e-9, courant = 0.99); backend = BACKEND, verbose = false); tstop)
end

@testset "1.1-E CPML absorbs at every angle, in vacuum and in gold" begin
    # 1D, normal incidence: 10 and 20 cells.
    @test cpml_reflection_1d(10) < 1e-4
    @test cpml_reflection_1d(20) < 1e-5

    # 2D: a dipole's cylindrical wave meets the layers at every angle. Compare with a box
    # five times wider, from which nothing returns in time. The plan's gate is 1e-3.
    for substrate in (false, true)
        small = dipole_2d(2.8e-6, 0.4e-6; substrate)
        reference = dipole_2d(14e-6, 1e-6; substrate)
        for k in keys(small)
            ref = reference[k].values
            @test maximum(abs.(small[k].values .- ref)) / maximum(abs, ref) < 1e-5
        end
    end

    # Gold running into the layers stays stable long after the pulse has gone.
    late = dipole_2d(1.6e-6, 0.4e-6; substrate = true, tstop = 2e-12)
    trace = late.a.values
    @test all(isfinite, trace)
    @test maximum(abs, trace[end-1000:end]) < 1e-6 * maximum(abs, trace)
end
