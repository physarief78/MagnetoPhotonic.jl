# Stop 4.1: curved metals from whole cells of a Yee grid, `YeeFDTD(whole_cell_metals = true)`.

@testset "4.1-Q curved metals from whole cells" begin
    grid_of(size, dx; periodic = map(_ -> false, size)) = MP.yee_grid(Scene(; size), YeeFDTD(; dx), OpticalUnits(), periodic)
    same(a, b) = a.pure == b.pure && a.mixed_site == b.mixed_site && a.mixed_id == b.mixed_id && a.mixed_fill ≈ b.mixed_fill

    # The raster is that of one box for each cell whose centre lies in the shape, on uniform and graded axes and
    # across periodic ends, with a slab below the shape.
    @testset "the raster of the cells" begin
        z = [range(0, 0.2e-6, 11); range(0.21e-6, 0.4e-6, 20)]
        for (size, dx, periodic, shape) in
            (((0.4e-6, 0.4e-6), 10e-9, (false, false), Sphere(gold_cp(); center = (0.21e-6, 0.18e-6), radius = 83e-9)),
             ((0.4e-6, 0.4e-6), 10e-9, (true, true), Sphere(gold_cp(); center = (0.01e-6, 0.37e-6), radius = 83e-9)),
             ((0.2e-6, 0.2e-6, 0.4e-6), (20e-9, 20e-9, z), (true, false, false), Cylinder(gold_cp(); center = (0.03e-6, 0.1e-6, 0.2e-6), radius = 61e-9, axis = :z, height = 0.15e-6)),
             ((0.2e-6, 0.2e-6, 0.4e-6), (20e-9, 20e-9, z), (true, true, true), Cylinder(gold_cp(); center = (0.1e-6, 0.1e-6, 0.2e-6), radius = 61e-9, axis = :x)))
            N, grid = length(size), grid_of(size, dx; periodic)
            glass = Slab(silica(); from = 0.0, to = 0.153e-6, axis = :y)
            whole = MP.whole_cell_scene(add!(add!(Scene(; size), glass), shape), grid)
            @test whole.shapes[1] === glass && whole.shapes[2] isa MP.WholeCells
            boxes = add!(Scene(; size), glass)
            x = [grid.axes[a].nodes_si for a in 1:N]
            near(p, a) = periodic[a] ? (p - size[a], p, p + size[a]) : (p,)
            for I in CartesianIndices(MP.ncells(grid)[1:N])
                lo, hi = ntuple(a -> x[a][I[a]], N), ntuple(a -> x[a][I[a]+1], N)
                centre = (lo .+ hi) ./ 2
                any(p -> MP.is_inside(shape, p), Iterators.product(ntuple(a -> near(centre[a], a), N)...)) && add!(boxes, Box(gold_cp(); from = lo, to = hi))
            end
            @test same(MP.rasterize(whole, grid), MP.rasterize(boxes, grid))
        end
    end

    @testset "which shapes become cells" begin
        size, L = (0.6e-6, 0.6e-6, 0.3e-6), 0.6e-6
        film = Slab(gold_drude(); from = 0.1e-6, to = 0.2e-6, axis = :z)
        bead(medium, z; radius = 60e-9) = Sphere(medium; center = (0.3e-6, 0.3e-6, z), radius)
        hole = Cylinder(vacuum; center = (0.3e-6, 0.3e-6, 0.15e-6), radius = 0.1e-6)
        build(shapes...; whole = true, kwargs...) = discretize(MaxwellModel(Scene(s -> foreach(x -> add!(s, x), shapes); size); terms = (LinearMaxwell(), DispersivePoles())),
                                                               YeeFDTD(; dx = 20e-9, whole_cell_metals = whole, kwargs...); backend = BACKEND, verbose = false)
        kinds(ws) = [s isa MP.WholeCells for s in ws.model.scene.shapes]
        # A hole in a metal has a curved metal surface as much as a bead of the metal has. Glass on top of it does not.
        @test kinds(@test_logs build(film, hole)) == [false, true]
        @test_logs (:warn, r"slanted surface of Au, Drude part crosses Yee cells") build(film, hole; whole = false)
        @test kinds(build(film, bead(silica(), 0.26e-6; radius = 30e-9), bead(gold_drude(), 0.05e-6; radius = 30e-9))) == [false, false, true]
        @test_logs build(film, bead(silica(), 0.26e-6; radius = 30e-9); whole = false)
        @test_throws "no cell has its centre in the Sphere of Au, Drude part" build(bead(gold_drude(), 0.1e-6; radius = 5e-9))
        # Smoothed glass keeps its smoothing, and the preflight says what was built.
        ws = build(bead(gold_drude(), 0.09e-6), bead(silica(), 0.24e-6; radius = 45e-9); subpixel = AnisotropicSubpixel())
        @test MP.ntensor(ws.material.tensor) > 0
        @test occursin("1 curved shape built from whole cells", sprint(MP.preflight, ws, YeeFDTD(dx = 20e-9, subpixel = AnisotropicSubpixel(), whole_cell_metals = true)))
    end

    # A gold rod against the exact series. Averaged cells absorb up to 5 times too much.
    @testset "a gold rod" begin
        wavelengths, R = [600e-9, 700e-9, 800e-9], 0.1e-6
        exact = [cylinder_widths(permittivity(gold_cp(), 2π * c0 / λ)[1], R, λ) for λ in wavelengths]
        error(dx, whole) = (r = cylinder_run(gold_cp(), R, dx; subpixel = VolumeAverage(), whole_cell_metals = whole, wavelengths, tstop = 100e-15);
                            @test ledger_drift(r.ledger) < 1e-12;
                            (maximum(abs.(r.absorption ./ getfield.(exact, :absorption) .- 1)), maximum(abs.(r.scattering ./ getfield.(exact, :scattering) .- 1))))
        averaged, coarse, fine = error(10e-9, false), error(10e-9, true), error(5e-9, true)
        @test averaged[1] > 3
        @test coarse[1] < 0.25 && fine[1] < 0.13
        @test coarse[2] < 0.13 && fine[2] < 0.07
    end

    # A magnet of whole cells: the volume that turns the light and takes up the heat is that of its cells.
    @testset "a round magnet" begin
        shape = Sphere(gdfeco(); center = (0.4e-6, 0.1e-6), radius = 50e-9)
        ws = lit_magnet(2, YeeFDTD(dx = 10e-9, courant = 0.9, whole_cell_metals = true), shape; size = (0.8e-6, 0.2e-6), duration = 2e-15, amplitude = 1.5e10, every = 20)
        cells = count(only(s for s in ws.model.scene.shapes if s isa MP.WholeCells).filled)
        @test cells == count(p -> hypot(p[1] - 0.4e-6, p[2] - 0.1e-6) ≤ 50e-9, Iterators.product(5e-9:10e-9:0.8e-6, 5e-9:10e-9:0.2e-6))
        ratio, f = heat_ratio(ws, "DispersivePoles"; across = 10e-9)
        @test ratio ≈ 1 atol = 1e-12
        @test sum(f.volume) ≈ cells * 1e-24 rtol = 1e-10
    end
end
