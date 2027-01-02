# Stop 4.1: polygons, and the guides along a path that they make.

"The volume (µm³, or µm² in 2D) of a medium at the sites of the component c."
function painted_volume(r, grid, name, c)
    id, linear = findfirst(m -> m.name == name, r.media), LinearIndices(r.pure)
    return sum(I -> MP.fraction_of(id, MP.site_fills(r, linear[I, c])) * MP.site_volume(grid, :E, c, Tuple(I)), CartesianIndices(MP.array_size(grid)))
end

"The corners of a polygon around `centre`, at distances between 0.35 R and R that follow no pattern."
star(n, centre, R) = [centre .+ R * (0.35 + 0.65 * mod(0.618034i, 1)) .* (cos(θ), sin(θ)) for (i, θ) in enumerate(range(0, 2π, n + 1)[1:end-1])]

"""
    tilted_mode(settings; polarization, periods) -> error

The relative error of the frequency of a Bloch mode in a crystal of tilted stripes of ε = 6.25. The one polygon in the cell
goes on in its periodic images. The run starts from the exact mode of the stack.
"""
function tilted_mode(settings; polarization = :p, periods = 5.3, size = (0.3e-6, 0.2e-6), K = 5e6, k = 4e6)
    n = (size[2], size[1]) ./ hypot(size...)                                    # across the stripes
    Λ = size[1] * n[1]
    d₁, d₂, ε₂ = 0.6Λ, 0.4Λ, 6.25
    (; ω, field) = stack_mode(1.0, d₁, ε₂, d₂, K, (k, 0.0); polarization)
    turned(F) = (F[1] * n[1] - F[2] * n[2], F[1] * n[2] + F[2] * n[1], F[3])
    exact(i) = (x, y) -> turned(field(x * n[1] + y * n[2], y * n[1] - x * n[2])[i])
    # The stripe d₁ < x n₁ + y n₂ < Λ from one end of the cell to the other.
    low, high = d₁ / n[2], Λ / n[2]
    scene = Scene(; size)
    add!(scene, Polygon(Medium("dense"; eps_inf = ε₂); points = [(0.0, low), (0.0, high), (size[1], high - size[2]), (size[1], low - size[2])]))
    q = (K * n[1] - k * n[2], K * n[2] + k * n[1])
    model = MaxwellModel(scene; terms = (LinearMaxwell(),), boundaries = (BlochPeriodic(x = q[1], y = q[2]),))
    ws = discretize(model, settings; backend = BACKEND, verbose = false)
    half = MP.si(ws.units, ws.grid.dt, MP.Time()) / 2                            # H starts half a step before E
    set_initial_field!(ws, exact(1); H = (x, y) -> exact(2)(x, y) .* cis(ω * half))
    solve!(ws; tstop = periods * 2π / ω)
    f = fields(ws)
    c = polarization == :p ? 3 : 1                                               # H is continuous everywhere
    x, y = c == 3 ? f.half_nodes[1] : f.nodes[1][1:end-1], f.half_nodes[2]
    overlap = sum(conj(exact(2)(a, b)[c]) * f.H[c][i, j] for (i, a) in enumerate(x), (j, b) in enumerate(y))
    return abs(angle(overlap * cis(ω * (f.t - half)))) / (ω * (f.t - half))
end

@testset "4.1-R polygons" begin
    grid_of(size, dx; periodic = map(_ -> false, size)) = MP.yee_grid(Scene(; size), YeeFDTD(; dx), OpticalUnits(), periodic)
    a, b = Medium("a"; eps_inf = 2.0), Medium("b"; eps_inf = 3.0)
    area(p) = MP.enclosed_area(p.points) * 1e12                                  # µm²

    @testset "guides along a path" begin
        # A corner of 90° between two straight pieces, and a taper, whose sides are known.
        corner = Strip(a; path = [(0, 0), (4, 0), (4, 3)], width = 1)
        @test all(p -> any(q -> hypot((p .- q)...) < 1e-12, corner.points), [(0, 0.5), (3.5, 0.5), (3.5, 3), (4.5, 3), (4.5, -0.5), (0, -0.5)])
        @test length(corner.points) == 6
        taper = Strip(a; path = [(0, 0), (2, 0), (5, 0)], width = (2, 1, 1))
        @test MP.enclosed_area(taper.points) ≈ 1.5 * 2 + 3
        # Bends go on from straight guides without a kink, and approach their curve at second order.
        for (path, curve, length_of) in ((n -> cosine_bend((5, 0.75), (25, 0.2); segments = n), (x, y) -> y - 0.2 - 0.275 * (1 + cos(π * (x - 5) / 20)), 20 + (0.275π)^2 / 80),
                                         (n -> circular_bend((1, 2), 3, 0.2, 1.7; segments = n), (x, y) -> hypot(x - 1, y - 2) - 3, 4.5))
            errors = map((20, 40)) do n
                p = path(n)
                long = sum(hypot((p[i+1] .- p[i])...) for i in 1:length(p)-1)
                [maximum(q -> abs(curve(q...)), p), abs(long - length_of)]
            end
            @test errors[1][1] / errors[2][1] ≈ 4 rtol = 0.05
            @test errors[2][1] < 2e-3 && errors[2][2] < 1e-3
        end
        bend = cosine_bend((5e-6, 0.75e-6), (25e-6, 0.2e-6))
        @test bend[1] == (5e-6, 0.75e-6) && bend[end] == (25e-6, 0.2e-6)
        @test bend[1][2] == bend[2][2] && isapprox(bend[end-1][2], bend[end][2]; rtol = 1e-14)
        arc = circular_bend((0, 0), 2, 0, π / 2)
        @test arc[2][1] ≈ 2 && arc[end-1][2] ≈ 2
        # Upright edges may lean by rounding.
        for place in (0.0, 3.3565986956759e-7), lean in Iterators.product(-1:1, -1:1, -1:1, -1:1)
            square = [(0.0, 0.0), (1e-7, 0.0), (1e-7, 1e-7), (0.0, 1e-7)]
            p = Polygon(a; points = map((p, n) -> (nextfloat(place + p[1], n), p[2]), square, collect(lean)))
            @test MP.outline_coverage(p, (place - 1e-7, -1e-7), (place + 2e-7, 2e-7)) ≈ 1 / 9
        end
        # Pieces of a path may share a point up to rounding.
        whole = Strip(a; path = [(0, 0.75e-6); bend; (25e-6 + 1e-21, 0.2e-6); (30e-6, 0.2e-6)], width = 0.4e-6)
        @test length(whole.points) == 2 * (length(bend) + 2)
        for (message, make) in ("one width, or one for each of the 3" => () -> Strip(a; path = [(0, 0), (1, 0), (2, 0)], width = [1, 2]),
                                "positive width" => () -> Strip(a; path = [(0, 0), (1, 0)], width = 0),
                                "at least two points" => () -> Strip(a; path = [(1, 1), (1, 1)], width = 1),
                                "turns back" => () -> Strip(a; path = [(0, 0), (1, 0), (0, 0.1)], width = 0.1),
                                "crosses itself" => () -> Strip(a; path = circular_bend((0, 0), 1, 0, 6.4), width = 0.5),
                                "crosses itself" => () -> Polygon(a; points = [(0, 0), (3, 2), (3, 0), (0, 1)]),
                                "crosses itself" => () -> Polygon(a; points = [(0, 0), (2, 0), (2, 2), (1, 2), (1, -1), (0, -1)]),
                                "enclose an area" => () -> Polygon(a; points = [(0, 0), (1, 1), (2, 2)]),
                                "two coordinates" => () -> Polygon(a; points = [(0, 0, 0), (1, 1, 0), (2, 0, 0)]),
                                "from < to" => () -> Polygon(a; points = [(0, 0), (1, 0), (0, 1)], from = 1, to = 1))
            @test_throws message make()
        end
        @test_throws "lies in its plane" add!(Scene(size = (1, 1)), Polygon(a; points = [(0, 0), (1, 0), (0, 1)], from = 0))
        @test_throws "1D scene" add!(Scene(size = 1), Polygon(a; points = [(0, 0), (1, 0), (0, 1)]))
    end

    # Every point inside, every distance and normal as those of a box, in any direction of the prism and on its surface.
    @testset "a polygon with the corners of a box" begin
        lo, hi = (0.1, 0.2, 0.3), (0.7, 0.5, 0.45)
        box = Box(a; from = lo, to = hi)
        for axis in 1:3
            i, j = MP.across(axis)
            prism = Polygon(a; points = [(lo[i], lo[j]), (lo[i], hi[j]), (hi[i], hi[j]), (hi[i], lo[j]), (lo[i], lo[j])], axis = (:x, :y, :z)[axis], from = lo[axis], to = hi[axis])
            @test MP.is_boxlike(prism) && all(MP.bounds(prism, Val(3)) .== MP.bounds(box, Val(3)))
            points = vec([p for p in Iterators.product(0.05:0.05:0.8, 0.1:0.05:0.6, 0.25:0.05:0.5)])
            @test all(p -> MP.is_inside(prism, p) == MP.is_inside(box, p), points)
            off = [p .+ (0.0123, 0.0171, 0.0067) for p in points]
            @test all(p -> all(isapprox.(collect.(MP.surface_normal(prism, p)), collect.(MP.surface_normal(box, p)); atol = 1e-12)), off)
        end
    end

    @testset "the raster" begin
        # The volume is exact on every axis, for every component.
        for n in (3, 8, 33)
            flat = Polygon(a; points = star(n, (0.5e-6, 0.45e-6), 0.4e-6))
            grid = grid_of((1e-6, 0.9e-6), 25e-9)
            r = MP.rasterize(add!(Scene(size = (1e-6, 0.9e-6)), flat), grid)
            @test all(c -> isapprox(painted_volume(r, grid, "a", c), area(flat); rtol = 1e-10), 1:3)
            for (axis, size) in ((:x, (0.8e-6, 1e-6, 0.9e-6)), (:y, (1e-6, 0.8e-6, 0.9e-6)), (:z, (1e-6, 0.9e-6, 0.8e-6)))
                prism = Polygon(a; points = flat.points, axis, from = 0.123e-6, to = 0.5e-6)
                grid = grid_of(size, 50e-9)
                r = MP.rasterize(add!(Scene(; size), prism), grid)
                @test all(c -> isapprox(painted_volume(r, grid, "a", c), area(flat) * 0.377; rtol = 1e-10), 1:3)
            end
        end
        # Two guides that cross at 60°, the second on top.
        way = 0.4e-6 .* (cosd(60), sind(60))
        crossing = Scene(size = (1e-6, 1e-6)) do s
            add!(s, Strip(a; path = [(0.1e-6, 0.5e-6), (0.9e-6, 0.5e-6)], width = 0.11e-6))
            add!(s, Strip(b; path = [(0.5e-6, 0.5e-6) .- way, (0.5e-6, 0.5e-6) .+ way], width = 0.13e-6))
        end
        grid = grid_of((1e-6, 1e-6), 20e-9)
        r = MP.rasterize(crossing, grid)
        @test all(c -> isapprox(painted_volume(r, grid, "b", c), 0.8 * 0.13; rtol = 1e-10), 1:3)
        @test all(c -> isapprox(painted_volume(r, grid, "a", c), 0.8 * 0.11 - 0.11 * 0.13 / sind(60); rtol = 1e-10), 1:3)
        # Slabs, boxes and polygons that share a site, against dense sampling.
        size = (0.3e-6, 0.3e-6, 0.3e-6)
        crowd = Scene(; size) do s
            add!(s, Slab(a; from = 0, to = 0.147e-6, axis = :z))
            add!(s, Polygon(b; points = star(9, (0.15e-6, 0.15e-6), 0.14e-6), from = 0.1e-6, to = 0.2e-6))
            add!(s, Box(silica(); from = (0.1e-6, 0.12e-6, 0.13e-6), to = (0.2e-6, 0.17e-6, 0.17e-6)))
            add!(s, Polygon(a; points = star(5, (0.12e-6, 0.17e-6), 0.07e-6), from = 0.15e-6, to = 0.25e-6))
        end
        grid = grid_of(size, 30e-9)
        r = MP.rasterize(crowd, grid)
        places, worst, crowded = CartesianIndices(r.pure), 0.0, 0
        for site in r.mixed_site[1:9:end]
            I = Tuple(places[site])
            ends = [MP.site_intervals(grid.axes[q], q == I[4]) for q in 1:3]
            fills = MP.site_fills(r, site)
            crowded += length(fills) > 2
            for (id, f) in fills
                seen = MP.sampled_fraction(p -> MP.medium_at(crowd, p) == r.media[id], ntuple(q -> ends[q][1][I[q]], 3), ntuple(q -> ends[q][2][I[q]], 3); samples = 30)
                worst = max(worst, abs(seen - f))
            end
        end
        @test crowded > 10 && worst < 5e-3
        # Straight walls along the axes give what boxes give.
        ell = Polygon(a; points = [(0.05e-6, 0.05e-6), (0.27e-6, 0.05e-6), (0.27e-6, 0.11e-6), (0.13e-6, 0.11e-6), (0.13e-6, 0.26e-6), (0.05e-6, 0.26e-6)], from = 0.07e-6, to = 0.2e-6)
        two = (Box(a; from = (0.05e-6, 0.05e-6, 0.07e-6), to = (0.27e-6, 0.11e-6, 0.2e-6)), Box(a; from = (0.05e-6, 0.11e-6, 0.07e-6), to = (0.13e-6, 0.26e-6, 0.2e-6)))
        one, other = (MP.rasterize(Scene(s -> foreach(x -> add!(s, x), shapes); size), grid; normals = true) for shapes in ((ell,), two))
        @test one.pure == other.pure && one.mixed_id == other.mixed_id && isapprox(one.mixed_fill, other.mixed_fill; atol = 1e-11)
    end

    # Light in a crystal of tilted stripes against the exact bands. With E along the stripes the error falls as dx².
    # With E across them it falls as dx, from a tenth of that of the volume average.
    @testset "tilted stripes" begin
        smoothed(dx, polarization) = tilted_mode(YeeFDTD(; dx, subpixel = AnisotropicSubpixel()); polarization)
        fine = smoothed(5e-9, :s)
        @test fine < 3e-5 && smoothed(10e-9, :s) / fine > 3.7
        fine = smoothed(5e-9, :p)
        @test fine < 8e-4 && fine < tilted_mode(YeeFDTD(dx = 5e-9)) / 7
    end

    @testset "other questions to the shapes" begin
        size = (6e-6, 3e-6)
        bend = Strip(b; path = [(0, 0.75e-6); cosine_bend((1e-6, 0.75e-6), (5e-6, 2.25e-6)); (6e-6, 2.25e-6)], width = 0.4e-6)
        scene = add!(Scene(; size), bend)
        @test MP.media_in(scene, (0.0, 1.5e-6), (1e-6, 2.5e-6)) == [vacuum]             # inside the box around the bend
        @test MP.media_in(scene, (0.1e-6, 0.6e-6), (0.9e-6, 0.9e-6)) == [b]
        @test Set(MP.media_in(scene, (2.5e-6, 1e-6), (3.5e-6, 2e-6))) == Set([vacuum, b])
        # A slanted metal gets whole cells or a warning, a straight one neither.
        build(shape; kwargs...) = discretize(MaxwellModel(add!(Scene(; size), shape); terms = (LinearMaxwell(), DispersivePoles())), YeeFDTD(; dx = 50e-9, kwargs...);
                                             backend = BACKEND, verbose = false)
        metal(path) = Strip(gold_drude(); path, width = 0.3e-6)
        slanted, straight = metal([(1e-6, 1e-6), (4e-6, 2e-6)]), metal([(1e-6, 1e-6), (4e-6, 1e-6), (4e-6, 2e-6)])
        @test_logs (:warn, r"slanted surface of Au") build(slanted)
        @test only((@test_logs build(slanted; whole_cell_metals = true)).model.scene.shapes) isa MP.WholeCells
        @test only((@test_logs build(straight; whole_cell_metals = true)).model.scene.shapes) === straight
    end
end
