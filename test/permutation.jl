"Two slabs added in the given order, after 12 000 steps (the pulse is at the slabs)."
function two_slabs(first::Slab, second::Slab)
    scene = Scene1D(length = 4e-6) do s
        add!(s, first)
        add!(s, second)
    end
    ws = discretize(slab_setup(scene), YeeFDTD(dx = 1e-9, courant = 1.0); backend = BACKEND, verbose = false)
    for _ in 1:12_000
        step!(ws)
    end
    return ws
end

"""
    two_shapes(first, second; size, dx, steps, courant) -> workspace

Two shapes added in the given order to a scene of `size` (m) with a z dipole at its
centre, after `steps` steps.
"""
function two_shapes(first, second; size, dx, steps, courant)
    scene = Scene(; size) do s
        add!(s, first)
        add!(s, second)
    end
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()),
        sources = (PointDipole(position = size ./ 2, wavelength = 600e-9, duration = 1e-15, delay = 3e-15, moment = 1e-20),))
    ws = discretize(model, YeeFDTD(; dx, courant); backend = BACKEND, verbose = false)
    for _ in 1:steps
        step!(ws)
    end
    return ws
end

"The rasters, pole tables and fields of two workspaces are identical."
function identical(a, b)
    return a.raster.pure == b.raster.pure && a.raster.mixed_site == b.raster.mixed_site &&
           a.raster.mixed_id == b.raster.mixed_id && a.raster.mixed_fill == b.raster.mixed_fill &&
           same_arrays(state_of(a, MP.DispersivePolesState), state_of(b, MP.DispersivePolesState)) &&
           Array(a.E) == Array(b.E) && Array(a.H) == Array(b.H)
end

@testset "3 and 1.1-D. the order of disjoint shapes does not matter" begin
    a = Slab(gold_drude(); from = 2.0013e-6, to = 2.0331e-6)
    b = Slab(silver_like(); from = 2.1107e-6, to = 2.1449e-6)
    ab, ba = two_slabs(a, b), two_slabs(b, a)
    @test identical(ab, ba)
    @test maximum(abs, Array(ab.E)) > 0.01

    # The plan's diagnostic: two boxes with the same ε∞ and Drude strengths ωp² of 10³⁰
    # and 4 × 10³⁰ s⁻², a pulsed Ez dipole, 50 nm cells, 130 steps. v0.3.0 kept only the
    # first pole set and changed the fields by 45 %, 7.9 % and 1.3 % in 1D, 2D and 3D.
    A = Medium("A"; eps_inf = 2.0, poles = (Drude(omega_p = 1e15, gamma = 1e14),))
    B = Medium("B"; eps_inf = 2.0, poles = (Drude(omega_p = 2e15, gamma = 1e14),))
    for N in 1:3
        size = ntuple(_ -> 1.5e-6, N)
        boxA = Box(A; from = ntuple(_ -> 0.30e-6, N), to = ntuple(a -> a == 1 ? 0.65e-6 : 1.2e-6, N))
        boxB = Box(B; from = ntuple(a -> a == 1 ? 0.85e-6 : 0.30e-6, N), to = ntuple(_ -> 1.2e-6, N))
        run(first, second) = two_shapes(first, second; size, dx = 50e-9, steps = 130, courant = 0.4)
        AB, BA = run(boxA, boxB), run(boxB, boxA)
        @test identical(AB, BA)
        poles = state_of(AB, MP.DispersivePolesState)
        @test maximum(abs, Array(poles.J)) > 0                 # both media really respond
        @test length(unique(Array(poles.entry_medium))) == 2
    end

    # Curved shapes, whose fractions are sampled: two different spheres in 3D.
    s1 = Sphere(gold_drude(); center = (0.35e-6, 0.4e-6, 0.4e-6), radius = 0.2e-6)
    s2 = Sphere(silver_like(); center = (0.8e-6, 0.45e-6, 0.4e-6), radius = 0.17e-6)
    run3(first, second) = two_shapes(first, second; size = (1.2e-6, 0.8e-6, 0.8e-6), dx = 25e-9, steps = 200, courant = 0.9)
    S12, S21 = run3(s1, s2), run3(s2, s1)
    @test identical(S12, S21)
    @test length(S12.raster.mixed_site) > 1000
end
