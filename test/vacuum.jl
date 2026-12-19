@testset "1. a vacuum pulse is exact at courant 1" begin
    for (polarization, c) in ((:y, 2), (:z, 3))
        pulse = PlaneWavePulse(wavelength = 800e-9, duration = 5e-15, position = 1e-6; polarization)
        model = MaxwellModel(Scene1D(length = 6e-6); terms = (LinearMaxwell(),),
                             sources = (pulse,), boundaries = (MurBoundary(),))
        ws = discretize(model, YeeFDTD(dx = 5e-9, courant = 1.0); backend = BACKEND, verbose = false)
        source = state_of(ws, MP.PlaneWavePulseState)

        # At 40 fs the peak is at 4 µm: the total-field side must hold the incident wave and
        # the scattered-field side nothing, to round-off.
        solve!(ws; tstop = 40e-15)
        E = Array(ws.E)[:, 1, 1, c]                         # Eʸ or Eᶻ at the nodes
        x = ws.grid.axes[1].nodes
        total = source.i0:length(E)
        expected = [MP.incident(source, x[i], ws.t) for i in total]
        @test maximum(abs.(E[total] .- expected)) < 1e-12
        @test maximum(abs.(E[1:source.i0-1])) < 1e-12
        @test maximum(abs, expected) > 0.5                  # the pulse is really there

        # By 80 fs the pulse has left through the right end: nothing reflects.
        solve!(ws; tstop = 80e-15)
        @test maximum(abs, Array(ws.E)) < 1e-12
    end
end
