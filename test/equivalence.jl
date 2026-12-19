# One Yee scheme for every dimension: a film that is uniform across the beam must give
# the 1D fields in 2D and in 3D. The 3D run propagates along z with E along x, a cyclic
# relabelling of the 1D x and y. The transverse cells are 2³⁰ times wider than the
# longitudinal ones, so that Δt is bitwise the same as in 1D (Σ 1/Δ² rounds to 1/Δx²).

"A gold film between a pulse and two flux planes, in `dim` dimensions, and its cross-section."
function film_workspace(dim)
    gold = gold_drude()
    L, from, to, dx = 4e-6, 2.0013e-6, 2.0213e-6, 2e-9
    W = 2.0^30 * dx
    wl = [650e-9, 800e-9, 950e-9]
    a, p = dim == 3 ? (:z, :x) : (:x, :y)
    scene = dim == 1 ? Scene(size = (L,)) : dim == 2 ? Scene(size = (L, 4W)) : Scene(size = (2W, 3W, L))
    add!(scene, Slab(gold; from, to, axis = a))
    boundaries = dim == 1 ? (CPML(thickness = 0.1e-6),) :
                 dim == 2 ? (CPML(thickness = 0.1e-6), Periodic(:y)) : (CPML(thickness = 0.1e-6), Periodic(:x, :y))
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()),
        sources = (PlaneWavePulse(wavelength = 800e-9, duration = 5e-15, position = 1e-6, axis = a, polarization = p),),
        boundaries,
        monitors = (r = FluxSpectrum(position = 0.8e-6, wavelengths = wl, axis = a, field_domain = :scattered),
                    t = FluxSpectrum(position = 3.2e-6, wavelengths = wl, axis = a)))
    spacing = dim == 1 ? dx : dim == 2 ? (dx, W) : (W, W, dx)
    ws = discretize(model, YeeFDTD(dx = spacing, courant = 0.9); backend = BACKEND, verbose = false)
    return ws, dim == 1 ? 1.0 : dim == 2 ? 4W : 6W^2
end

@testset "1.1-B a film uniform across the beam gives the 1D fields in 2D and 3D" begin
    (w1, _), (w2, area2), (w3, area3) = film_workspace(1), film_workspace(2), film_workspace(3)
    @test w1.grid.dt == w2.grid.dt == w3.grid.dt
    for ws in (w1, w2, w3)
        solve!(ws; tstop = 36e-15)                  # the pulse has just crossed the film
    end
    E1, H1 = Array(w1.E)[:, 1, 1, 2], Array(w1.H)[:, 1, 1, 3]       # Eʸ(x), Hᶻ(x)
    E2, H2 = Array(w2.E)[:, :, 1, 2], Array(w2.H)[:, :, 1, 3]
    E3, H3 = Array(w3.E)[:, :, :, 1], Array(w3.H)[:, :, :, 2]       # Eˣ(z), Hʸ(z)
    @test all(E2[:, j] == E1 && H2[:, j] == H1 for j in axes(E2, 2))
    @test all(E3[i, j, :] == E1 && H3[i, j, :] == H1 for i in axes(E3, 1), j in axes(E3, 2))
    @test maximum(abs, E1) > 0.1
    r1, r2, r3 = (solve!(ws; tstop = 60e-15) for ws in (w1, w2, w3))
    for name in (:r, :t)
        f1 = getfield(r1, name).flux
        @test getfield(r2, name).flux ./ area2 ≈ f1 rtol = 1e-14
        @test getfield(r3, name).flux ./ area3 ≈ f1 rtol = 1e-14
    end
end
