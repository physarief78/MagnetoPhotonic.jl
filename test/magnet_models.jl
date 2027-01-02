# A ferrimagnet that light heats and that turns the light, in both solvers. The allocation, energy and
# CPU-GPU checks share these models.

"""
    lit_magnet(D, settings, shapes...; …) -> workspace

A pulse along x with E along y meets a magnet of `medium` in a periodic cell of the `size` (m). The box of the ledger
holds the magnet; `magnet` has keywords of its [`FourTemperatureLLB`](@ref).
"""
function lit_magnet(D, settings, shapes...; size, amplitude = 3e9, medium = gdfeco(), backend = BACKEND, precision = Float64Precision(),
                    every = 1, trace = 40, magnet = (;), easy_axis = D == 2 ? :z : :x, duration = 5e-15, terms = ())
    scene = Scene(s -> foreach(x -> add!(s, x), shapes); size)
    model = MaxwellModel(scene;
        terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(), FourTemperatureLLB(medium; easy_axis, magnet...), terms...),
        sources = (PlaneWavePulse(; wavelength = 800e-9, duration, position = 0.25size[1], axis = :x, polarization = :y, amplitude),),
        boundaries = (CPML(thickness = 0.2size[1], axes = (:x,)), (D == 1 ? () : (Periodic((:y, :z)[1:D-1]...),))...),
        monitors = (ledger = EnergyLedger(; every, box = ((0.3size[1], zeros(D - 1)...), (0.75size[1], size[2:end]...))), trace = MagnetTrace(every = trace)))
    return discretize(model, settings; backend, precision, verbose = false)
end

"""
    noisy_magnet(D, solver, backend; …) -> (workspace, tstop)

A patch of an 8 nm film of GdFeCo under a strong pulse, with the heat bath of the stochastic LLB equation and the inverse Faraday effect. `solver`
is `:yee`, `:sheet` or `:volume`, the last two for the kinds of films of a DG mesh. `more` has further keywords of `NodalDGTD`.
"""
function noisy_magnet(D, solver, backend = BACKEND; every = 1000, precision = Float64Precision(), more...)
    d, L, a = 8e-9, 0.8e-6, 0.2e-6
    size = (L + d, a, a)[1:D]
    settings = if solver === :yee
        YeeFDTD(dx = (4e-9, 20e-9, 20e-9)[1:D], courant = 0.9)
    else
        mesh = cut_mesh(uniform_mesh((L, a, a)[1:D], (16, 2, 2)[1:D]), 1, L / 2, d)
        NodalDGTD(; mesh, degree = 3, film = solver === :sheet ? SheetFilmGSTC() : VolumetricFilm(), more...)
    end
    patch = Box(gdfeco(); from = (L / 2, 0.0, 0.0)[1:D], to = (L / 2 + d, a / 2, a)[1:D])
    ws = lit_magnet(D, settings, patch; size, every, trace = every, precision, backend, amplitude = 6e9, magnet = (; cell = 25e-9, noise = true, seed = 3),
                    terms = (InverseFaradayTorque(gdfeco(); strength = 1e-15, wavelength = 800e-9),))
    return ws, 25e-15
end

"The same film of 8 nm without noise on a DG mesh with elements inside it, for 60 fs. `more` has keywords of `NodalDGTD`."
function hot_film(D, backend = BACKEND; every = 2, more...)
    d, L, a = 8e-9, 0.8e-6, 0.2e-6
    size = (L + d, a, a)[1:D]
    mesh = cut_mesh(uniform_mesh((L, a, a)[1:D], (16, 2, 2)[1:D]), 1, L / 2, d)
    patch = Box(gdfeco(); from = (L / 2, 0.0, 0.0)[1:D], to = (L / 2 + d, a / 2, a)[1:D])
    return lit_magnet(D, NodalDGTD(; mesh, degree = 3, film = VolumetricFilm(), more...), patch; size, every, trace = every, amplitude = 6e9, backend,
                      magnet = (; cell = 25e-9), terms = (InverseFaradayTorque(gdfeco(); strength = 1e-15, wavelength = 800e-9),))
end

"""
    lit_ferromagnet(D, solver, backend; …) -> (workspace, tstop)

A circular pulse along x meets a film of a ferromagnet in a periodic cell: the LLG equation with all kinds of energies, exchange between the
cells and a heat bath, the inverse Faraday effect, and the gyrotropy that follows the magnetization. `solver` is `:yee` or `:dg`, the latter in 3D
and with `more` keywords of `NodalDGTD`.
"""
function lit_ferromagnet(D, solver, backend = BACKEND; every = 40, precision = Float64Precision(), temperature = 300, spin_orbit = 2e-13, more...)
    size = (0.8e-6, 80e-9, 80e-9)[1:D]
    film = Box(gdfeco(); from = (0.4e-6, 0.0, 0.0)[1:D], to = (0.44e-6, 80e-9, 40e-9)[1:D])
    settings = solver === :yee ? YeeFDTD(dx = (5e-9, 10e-9, 10e-9)[1:D], courant = 0.9) :
                                 NodalDGTD(; mesh = box_mesh_3d(; size, n = (20, 2, 2)), degree = 2, more...)
    llg = DynamicLLG(gdfeco(); saturation = 8e5, damping = 0.1, cell = 20e-9, initial = (0.3, 0.1, 1.0), demagnetization = (1, 0, 0), temperature, seed = 5,
                     energies = (Zeeman((0.1, 0.2, 1.0)), UniaxialAnisotropy(5e5; axis = :x), Exchange(1.3e-11)))
    wave = PlaneWave(; wavelength = 800e-9, duration = 4e-15, direction = :x, polarization = (0, 1, im), amplitude = 3e9)
    model = MaxwellModel(Scene(s -> add!(s, film); size);
        terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(), llg, InverseFaradayTorque(gdfeco(); strength = spin_orbit, wavelength = 800e-9)),
        sources = (HuygensSurfaceSource(wave; position = 0.2e-6),),
        boundaries = (CPML(thickness = 0.16e-6, axes = (:x,)), (D == 1 ? () : (Periodic((:y, :z)[1:D-1]...),))...),
        monitors = (ledger = EnergyLedger(; every, box = ((0.28e-6, zeros(D - 1)...), (0.52e-6, size[2:end]...))), trace = MagnetTrace(; every)))
    return discretize(model, settings; backend, precision, verbose = false), 40e-15
end
