# A ferrimagnet that light heats and that turns the light, in both solvers. The allocation, energy and
# CPU-GPU checks share these models.

"""
    lit_magnet(D, settings, shapes...; …) -> workspace

A pulse along x with E along y meets a magnet of `medium` in a periodic cell of the `size` (m). The box of the ledger
holds the magnet; `magnet` has keywords of its [`FourTemperatureLLB`](@ref).
"""
function lit_magnet(D, settings, shapes...; size, amplitude = 3e9, medium = gdfeco(), backend = BACKEND, precision = Float64Precision(),
                    every = 1, trace = 40, magnet = (;), easy_axis = D == 2 ? :z : :x, duration = 5e-15)
    scene = Scene(s -> foreach(x -> add!(s, x), shapes); size)
    model = MaxwellModel(scene;
        terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(), FourTemperatureLLB(medium; easy_axis, magnet...)),
        sources = (PlaneWavePulse(; wavelength = 800e-9, duration, position = 0.25size[1], axis = :x, polarization = :y, amplitude),),
        boundaries = (CPML(thickness = 0.2size[1], axes = (:x,)), (D == 1 ? () : (Periodic((:y, :z)[1:D-1]...),))...),
        monitors = (ledger = EnergyLedger(; every, box = ((0.3size[1], zeros(D - 1)...), (0.75size[1], size[2:end]...))), trace = MagnetTrace(every = trace)))
    return discretize(model, settings; backend, precision, verbose = false)
end

"""
    noisy_magnet(D, solver, backend; …) -> (workspace, tstop)

A patch of an 8 nm film of GdFeCo under a strong pulse, with the random field of the stochastic LLB equation. `solver` is
`:yee`, `:sheet` or `:volume`, the last two for the kinds of films of a DG mesh.
"""
function noisy_magnet(D, solver, backend = BACKEND; every = 1000, precision = Float64Precision())
    d, L, a = 8e-9, 0.8e-6, 0.2e-6
    size = (L + d, a, a)[1:D]
    settings = if solver === :yee
        YeeFDTD(dx = (4e-9, 20e-9, 20e-9)[1:D], courant = 0.9)
    else
        mesh = cut_mesh(uniform_mesh((L, a, a)[1:D], (16, 2, 2)[1:D]), 1, L / 2, d)
        NodalDGTD(; mesh, degree = 3, film = solver === :sheet ? SheetFilmGSTC() : VolumetricFilm())
    end
    patch = Box(gdfeco(); from = (L / 2, 0.0, 0.0)[1:D], to = (L / 2 + d, a / 2, a)[1:D])
    ws = lit_magnet(D, settings, patch; size, every, trace = every, precision, backend, amplitude = 6e9, magnet = (; cell = 25e-9, noise = true, seed = 3))
    return ws, 25e-15
end
