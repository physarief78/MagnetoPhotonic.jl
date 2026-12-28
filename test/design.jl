# Stop 6.1: design regions, the reciprocity of the discrete equations for −m, and the derivatives of a result by a pattern from one more run.

"The permittivity at the E sites of a scene, painted on cells of the width dx."
function painted(scene::Scene{N}, dx; periodic = ntuple(_ -> false, N), subpixel = VolumeAverage()) where {N}
    grid = MP.yee_grid(scene, YeeFDTD(; dx, subpixel), OpticalUnits(), periodic)
    raster = MP.rasterize(scene, grid; normals = subpixel isa AnisotropicSubpixel)
    material = MP.YeeMaterial(raster, grid, MP.KernelAbstractions.CPU(), Float64, subpixel)
    return (; grid, raster, material, ε = material.eps_inf[Int.(material.class)])
end

@testset "6.1-A. a design region on the grid" begin
    dx, size = 50e-9, (1e-6, 1e-6)
    below(s) = add!(s, Box(glass(); from = (0.0, 0.0), to = (0.52e-6, 1e-6)))
    region(density; kw...) = DesignRegion(silicon(); from = (0.2e-6, 0.31e-6), to = (0.8e-6, 0.69e-6), density, kw...)
    scene(shapes...) = Scene(; size) do s
        below(s)
        foreach(x -> add!(s, x), shapes)
    end
    # A full region is a box, an empty one leaves what is below it, and one with the density 0.3 mixes them.
    box = Box(silicon(); from = (0.2e-6, 0.31e-6), to = (0.8e-6, 0.69e-6))
    full, none = painted(scene(box), dx).ε, painted(scene(), dx).ε
    @test painted(scene(region(ones(3, 4))), dx).ε ≈ full && painted(scene(region(zeros(3, 4))), dx).ε ≈ none
    @test painted(scene(region(fill(0.3, 1, 1))), dx).ε ≈ 0.3 .* full .+ 0.7 .* none
    # Two regions one above the other, and a shape on top of them.
    top = Sphere(sin3n4(); center = (0.5e-6, 0.5e-6), radius = 0.12e-6)
    both = painted(scene(region(fill(0.3, 1, 1)), region(fill(0.5, 2, 1))), dx).ε
    @test both ≈ 0.65 .* full .+ 0.35 .* none
    covered = painted(scene(region(fill(0.3, 1, 1)), top), dx)
    @test covered.ε[11, 11, 1, 3] == 4.0 && covered.ε[7, 8, 1, 3] ≈ 0.3 * 12 + 0.7 * 2.1

    # ρ is interpolated between the centres of the cells and takes the outer values beyond them.
    x₀, x₁, n = 0.2e-6, 0.8e-6, 6
    line = painted(Scene(size = (1e-6,)) do s
        add!(s, DesignRegion(silicon(); from = (x₀,), to = (x₁,), density = range(0.1, 0.9, n)))
    end, 20e-9)
    ρ(x) = clamp(0.1 + 0.8 * ((x - x₀) / (x₁ - x₀) * n - 0.5) / (n - 1), 0.1, 0.9)
    inside = [i for i in 1:50 if x₀ + 11e-9 < (i - 1) * 20e-9 < x₁ - 11e-9]
    @test line.ε[inside, 1, 1, 3] ≈ [1 + 11 * ρ((i - 1) * 20e-9) for i in inside]
    # Across the end of a periodic axis the region goes on at the other end.
    pattern = 0.5 .+ scattered(5, 3)
    shifted(by) = painted(Scene(; size) do s
        add!(s, DesignRegion(silicon(); from = (0.2e-6 + by, 0.3e-6), to = (0.7e-6 + by, 0.6e-6), density = pattern))
    end, dx; periodic = (true, false)).ε
    @test circshift(shifted(0.0)[1:20, :, :, :], 8) ≈ shifted(0.4e-6)[1:20, :, :, :]

    # With smoothed interfaces the sites of the region stay out of the tensor, and those of a disc stay in it.
    smooth = painted(scene(region(pattern), Sphere(silicon(); center = (0.8e-6, 0.85e-6), radius = 0.1e-6)), dx; subpixel = AnisotropicSubpixel())
    @test !isempty(smooth.raster.design_site) && !isempty(smooth.material.tensor.host.site)
    @test isdisjoint(smooth.raster.design_site, smooth.material.tensor.host.site)
    @test smooth.ε[smooth.raster.design_site] ≈ painted(scene(region(pattern), Sphere(silicon(); center = (0.8e-6, 0.85e-6), radius = 0.1e-6)), dx).ε[smooth.raster.design_site]

    # The changes of the media with the fraction, and the derivatives by the density behind them.
    for (radius, steepness) in ((0.0, 0.0), (0.17e-6, 0.0), (0.17e-6, 5.0))
        density, change, weight = 0.5 .+ 0.9 .* scattered(6, 5), circshift(scattered(6, 5), (1, 2)), circshift(scattered(6, 5), (3, 1))
        d(h) = region(density .+ h .* change; radius, steepness)
        slope(f) = (f(1e-5) - f(-1e-5)) / 2e-5
        @test sum(MP.density_slopes(d(0), weight) .* change) ≈ slope(h -> sum(weight .* d(h).fraction)) rtol = 1e-8
        two(h) = scene(d(h), top, DesignRegion(glass(); from = (0.6e-6, 0.2e-6), to = (0.9e-6, 0.5e-6), density = fill(0.4, 2, 2)))
        now = painted(two(0), dx)
        mixture = MP.DesignMixture(two(0), now.grid, now.raster; plane = false)
        found, sites = zeros(length(now.ε)), MP.region_sites(now.raster, now.grid)
        by_fraction = slope(h -> d(h).fraction)
        for (e, j) in enumerate(mixture.site)
            mixture.region[e] == 1 || continue
            δρ = sum(share * by_fraction[cell] for (cell, share) in MP.cells_around(mixture.shape[e], mixture.centre[e]))
            found[sites[j]] += δρ * sum(mixture.change[i] * now.raster.media[mixture.medium[i]].eps_inf for i in mixture.first[e]:mixture.first[e+1]-1; init = 0.0)
        end
        change_of_ε = vec(slope(h -> painted(two(h), dx).ε))
        @test maximum(abs, found[sites] .- change_of_ε[sites]) < 1e-7
        @test maximum(change_of_ε) > 1
    end

    @test repr(region(pattern)) == "DesignRegion of 5 × 3 densities of silicon"
    @test_throws "between 0 and 1" region([0.2 1.2])
    @test_throws "needs 2 dimensions" region([0.2, 0.3])
    @test_throws "not negative" region(pattern; radius = -1e-9)
    model = MaxwellModel(scene(region(pattern)); terms = (LinearMaxwell(),), sources = (dg_dipole((0.93e-6, 0.91e-6), :x),))
    @test_throws "use YeeFDTD" discretize(model, NodalDGTD(mesh = rectangle_mesh(; size, n = (10, 10)), degree = 2); verbose = false)
end

@testset "6.1-B. the spectrum of the field at a point" begin
    λ = [650e-9, 800e-9]
    transform(r) = [sum(r.values .* cis.(2π * c0 / l .* r.t)) * (r.t[2] - r.t[1]) for l in λ]
    trace(position) = FieldTrace(; position, component = :Ey)
    point(position) = FieldSpectrum(; position, wavelengths = λ)
    simulate(scene, solver, monitors; sources, boundaries) = solve!(discretize(MaxwellModel(scene; terms = (LinearMaxwell(),), sources, boundaries, monitors), solver;
                                                                               backend = BACKEND, verbose = false); tstop = 60e-15)
    scene = Scene(size = (1.2e-6, 1.0e-6)) do s
        add!(s, Sphere(silicon(); center = (0.6e-6, 0.5e-6), radius = 0.1e-6))
    end
    layers, dipole, yee = CPML(thickness = 0.2e-6), dg_dipole((0.42e-6, 0.41e-6), :y), YeeFDTD(dx = 20e-9, courant = 0.7)

    # At a site of Eʸ and halfway between two of them.
    r = simulate(scene, yee, (a = trace((0.76e-6, 0.55e-6)), b = trace((0.78e-6, 0.55e-6)), at = point((0.76e-6, 0.55e-6)), between = point((0.77e-6, 0.55e-6)));
                 sources = (dipole,), boundaries = (layers,))
    @test r.at.wavelength ≈ λ && size(r.at.E) == (3, 2) && all(iszero, r.at.E[3, :])
    @test r.at.E[2, :] ≈ transform(r.a) rtol = 1e-9
    @test r.between.E[2, :] ≈ (transform(r.a) .+ transform(r.b)) ./ 2 rtol = 1e-9
    # With a Bloch phase the fields are complex, and their spectra are twice those of the physical field. Across the end of the axis the phase counts.
    wave = PlaneWave(wavelength = 700e-9, duration = 7e-15, direction = (sind(25), -cosd(25), 0), polarization = (cosd(25), sind(25), 0))
    r = simulate(scene, yee, (a = trace((0.0, 0.33e-6)), b = trace((1.18e-6, 0.33e-6)), at = point((1.18e-6, 0.33e-6)), between = point((1.19e-6, 0.33e-6)));
                 sources = (HuygensSurfaceSource(wave; position = 0.75e-6, axis = :y),), boundaries = (layers, BlochPeriodic(wave, :x)))
    @test 2 .* r.at.E[2, :] ≈ transform(r.b) rtol = 1e-9
    @test 2 .* r.between.E[2, :] ≈ (transform(r.b) .+ cis(2π / 700e-9 * sind(25) * 1.2e-6) .* transform(r.a)) ./ 2 rtol = 1e-9
    # At a node of a mesh. There the spectrum takes fewer samples.
    solver = NodalDGTD(mesh = rectangle_mesh(; scene.size, n = (12, 10)), degree = 4)
    empty_scene, near = Scene(; scene.size), (0.77e-6, 0.53e-6)
    node = simulate(empty_scene, solver, (; a = trace(near)); sources = (dipole,), boundaries = (layers,)).a.position
    r = simulate(empty_scene, solver, (a = trace(near), at = point(node)); sources = (dipole,), boundaries = (layers,))
    @test r.at.E[2, :] ≈ transform(r.a) rtol = 1e-6

    @test_throws "at least one wavelength" FieldSpectrum(position = (0.1e-6,), wavelengths = Float64[])
    @test_throws "inside a CPML" simulate(scene, yee, (; at = point((0.1e-6, 0.5e-6))); sources = (dipole,), boundaries = (layers,))
end

"Currents during the first step of a Yee grid, for the tests: they add `x` to ε E and `y` to H."
struct Kicks{A} <: MP.AbstractTerm
    x::A
    y::A
end
MP.acts_on(::Kicks) = (MP.HStep(), MP.EStep())
MP.instantiate_term(k::Kicks, grid::MP.YeeGrid, ctx) =
    Kicks(map(a -> MP.to_device(ctx.backend, a), (k.x ./ ctx.material.eps_inf[Int.(Array(ctx.material.class))], k.y))...)
MP.apply_term!(k::Kicks, ws, ::MP.HStep, info) = (info.n == 0 && (ws.H .+= k.y); nothing)
MP.apply_term!(k::Kicks, ws, ::MP.EStep, info) = (info.n == 0 && (ws.E .+= k.x); nothing)

"The volumes of the sites of a field on a grid that lie off the walls and at least a cell away from absorbing ends, and 0 for the others."
function free_volumes(ws, field)
    (; grid, model) = ws
    n, periodic, N = MP.ncells(grid), MP.periodic_axes(grid), length(model.scene.size)
    margin = 1.01 * maximum(maximum(diff(ax.nodes_si)) for ax in grid.axes[1:N])
    absorbing(a, x) = MP.inside_cpml(model, grid, a, x) || any(b -> b isa MurBoundary, model.boundaries) && !(0 < x < model.scene.size[a])
    return map(CartesianIndices(ws.E)) do I
        c, J = I[4], Tuple(I)[1:3]
        (field === :E ? MP.is_active_E(c, J, n, periodic) : MP.is_active_H(c, J, n)) || return 0.0
        r = MP.site_position(grid, field, c, J) .* MP.unit_scale(ws.units, MP.Length())
        near_end = any(a -> any(x -> absorbing(a, x), (r[a] - margin, r[a] + margin)), 1:N)
        near_end ? 0.0 : MP.site_volume(grid, field, c, J)
    end
end

"""
    reciprocity_errors(build, steps) -> errors

`build(kicks, 1)` and `build(kicks, -1)` are the workspaces of a scene with m and with −m, and with k and −k. In the first step, currents add x or x′ to ε E, or y or y′
to H, which is half a step ahead of E. The fields after N steps are reciprocal:

    Σ V x′·E[x] = Σ V x·E′[x′],    Σ V x′·E[y] = −Σ V y·H′[x′] one step later,    Σ V y′·H[y] = Σ V y·H′[y′] .

The errors are relative to the products of the root mean squares.
"""
function reciprocity_errors(build, steps)
    ws = build((), 1)
    V_E, V_H = free_volumes(ws, :E), free_volumes(ws, :H)
    numbers(shift) = (v = circshift(scattered(length(ws.E)), shift); eltype(ws.E) <: Complex ? complex.(v, circshift(v, 1)) : v)
    kick(V, shift) = reshape(numbers(shift), size(ws.E)) .* (V .> 0)
    x, x′, y, y′ = kick(V_E, 0), kick(V_E, 7), kick(V_H, 0), kick(V_H, 7)
    function response(sign; E = zero(x), H = zero(x), steps = steps)
        ws = build((Kicks(E, H),), sign)
        foreach(_ -> step!(ws), 1:steps)
        return (; E = Array(ws.E), H = Array(ws.H))
    end
    from_x, from_y, from_x′, from_y′ = response(1; E = x), response(1; H = y), response(-1; E = x′), response(-1; H = y′)
    later = response(-1; E = x′, steps = steps + 1)
    error((V, a, A), (W, b, B), sign) = abs(sum(V .* a .* A) - sign * sum(W .* b .* B)) / sqrt(sum(V .* abs2.(a)) * sum(V .* abs2.(A)))
    return (error((V_E, x′, from_x.E), (V_E, x, from_x′.E), 1), error((V_E, x′, from_y.E), (V_H, y, later.H), -1),
            error((V_H, y′, from_y.H), (V_H, y, from_y′.H), 1))
end

@testset "6.1-C. the reciprocity of the Yee grid" begin
    dx = 40e-9
    function build(N, shapes...; terms = _ -> (), boundaries = _ -> (), subpixel = VolumeAverage(), background = vacuum)
        cells = N == 1 ? (30,) : N == 2 ? (22, 19) : (12, 11, 10)
        scene = Scene(; size = cells .* dx, background) do s
            foreach(x -> add!(s, x), shapes)
        end
        return (kicks, sign) -> discretize(MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), terms(sign)...), sources = kicks, boundaries = boundaries(sign)),
                                           YeeFDTD(; dx, courant = 0.6, subpixel); backend = BACKEND, verbose = false)
    end
    ball(medium) = Sphere(medium; center = (0.23e-6, 0.21e-6, 0.2e-6), radius = 0.12e-6)
    block(medium, d = 0.11e-6) = Box(medium; from = (0.23e-6, 0.21e-6, 0.2e-6) .- d, to = (0.23e-6, 0.21e-6, 0.2e-6) .+ d)
    square(medium) = Box(medium; from = (0.29e-6, 0.27e-6), to = (0.59e-6, 0.55e-6))
    turned(m) = sign -> (VoigtGyrotropy(magnetization = m isa Tuple ? sign .* m : (r...) -> sign .* m(r...)),)
    layers = CPML(thickness = 3dx)
    wide(medium) = Box(medium; from = (0.1e-6, -1.0, 0.13e-6), to = (0.3e-6, 1.0, 0.3e-6))
    twisted(x, y, z) = (sin(1e7 * x), 0.5 * cos(1e7 * y), 0.6)
    cases = [
        "a dielectric between conductors" => build(3, ball(silicon())),
        "poles" => build(3, block(gold_cp()), block(silver_like(), 0.05e-6)),
        "absorbing layers" => build(2, square(silver_like()); boundaries = _ -> (layers,)),
        "Mur's boundary" => build(1, Slab(gold_drude(); from = 0.5e-6, to = 0.7e-6); boundaries = _ -> (MurBoundary(),)),
        "smoothed interfaces" => build(3, ball(silicon()); subpixel = AnisotropicSubpixel(), background = glass()),
        "a design region" => build(3, DesignRegion(gold_drude(); from = (0.1e-6, 0.1e-6, 0.1e-6), to = (0.3e-6, 0.35e-6, 0.3e-6), density = 0.5 .+ scattered(4, 5, 3))),
        "a periodic scene" => build(3, wide(gold_cp()); boundaries = _ -> (Periodic(:x, :y),)),
        "a Bloch-periodic scene" => build(3, wide(silver_like()), block(silicon(), 0.05e-6); boundaries = sign -> (BlochPeriodic(x = sign * 3e6, z = -sign * 1e6),), subpixel = AnisotropicSubpixel()),
    ]
    magnets = [
        "a uniform magnetization" => build(3, block(strong_gyrotropy()); terms = turned((0.4, -0.5, 0.77))),
        "a twisted magnetization" => build(3, block(strong_gyrotropy()), block(silicon(), 0.05e-6); terms = turned(twisted)),
        "a magnet in a Bloch-periodic scene" => build(3, wide(strong_gyrotropy()); terms = turned(twisted), boundaries = sign -> (BlochPeriodic(y = sign * 4e6), Periodic(:x))),
        "a magnet beside absorbing layers" => build(2, square(strong_gyrotropy());
                                                    terms = turned((0.0, 0.3, 0.9)), boundaries = _ -> (layers,)),
    ]
    for (name, make) in [cases; magnets]
        @testset "$name" begin
            @test maximum(reciprocity_errors(make, 40)) < 1e-13
        end
    end
    # With m kept as it is the magnets break it, and so does a k that stays.
    for (_, make) in magnets
        @test maximum(reciprocity_errors((kicks, _) -> make(kicks, 1), 40)) > 1e-4
    end
    @test maximum(reciprocity_errors((kicks, _) -> last(cases[end])(kicks, 1), 40)) > 1e-3
end

"Σ ∫ ε E·E′ ∓ H·H′ over the elements of a mesh: the reaction of two fields, or with the sign + twice the energy that they share."
function reaction(m, q, q′; sign = -1)
    D = size(q, 2) ÷ 3 + 1
    return sum(1:MP.nelements(m)) do k
        M, ε = MP.mass_matrix(m, k), m.media[m.medium[k]].eps_inf
        sum((c ≤ D ? ε : sign) * MP.dot(view(q, :, c, k), M, view(q′, :, c, k)) for c in axes(q, 2))
    end
end

"""
    reaction_error(build, steps; everywhere = false) -> error

`build(1)` and `build(-1)` are workspaces on a mesh with m and with −m. Fields a and b outside the absorbing layers, or `everywhere`, grow into A with m and into B with −m.
In a reciprocal scene the reaction of b with A is that of a with B. The error is relative to the energies.
"""
function reaction_error(build, steps; everywhere = false)
    ws = build(1)
    m = ws.mesh
    n, K = MP.nnodes(m), MP.nelements(m)
    middle(k) = Tuple(MP.si(ws.units, sum(view(x, :, k)) / n, MP.Length()) for x in MP.coordinates(m))
    free = reshape([everywhere || !MP.inside_layer(ws.model, m, middle(k)) for k in 1:K], 1, 1, K)
    a, b = (circshift(scattered(n, size(ws.q, 2), K), shift) .* free for shift in (0, 3))
    function grown(sign, start)
        ws = build(sign)
        q = zeros(size(ws.q))
        q[1:n, :, 1:K] .= start
        copyto!(ws.q, q)
        foreach(s -> MP.refresh_term!(s, ws), ws.states)
        foreach(_ -> step!(ws), 1:steps)
        return Array(ws.q)[1:n, :, 1:K] .* free
    end
    A, B = grown(1, a), grown(-1, b)
    return abs(reaction(m, b, A) - reaction(m, a, B)) / sqrt(reaction(m, b, b; sign = 1) * reaction(m, A, A; sign = 1))
end

@testset "6.1-D. the reciprocity of a mesh" begin
    build(scene, mesh; terms = _ -> (), boundaries = (), settings...) =
        sign -> discretize(MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), terms(sign)...), boundaries), NodalDGTD(; mesh, settings...);
                           backend = BACKEND, verbose = false)
    turned(m) = sign -> (VoigtGyrotropy(magnetization = (r...) -> sign .* m(r...)),)
    R, c = 0.6e-6, (0.7e-6, 0.7e-6)
    cavity = Scene(size = (1.4e-6, 1.4e-6)) do s
        add!(s, Sphere(vacuum; center = c, radius = R))
        add!(s, Sphere(gold_cp(); center = c, radius = R / 3))
    end
    plate = Scene(size = (1.2e-6, 1.0e-6)) do s
        add!(s, Box(strong_gyrotropy(); from = (0.4e-6, 0.4e-6), to = (0.7e-6, 0.6e-6)))
    end
    cell = Scene(size = (0.4e-6, 0.4e-6, 0.5e-6)) do s
        add!(s, Box(strong_gyrotropy(); from = (0.1e-6, 0.0, 0.1e-6), to = (0.3e-6, 0.2e-6, 0.3e-6)))
    end
    squares, along_z = rectangle_mesh(; plate.size, n = (12, 10)), turned((x, y) -> (0.0, 0.0, sin(1e7 * y)))
    curved = build(cavity, moved(circle_to(c, R / 2, R / 2), disk_mesh(center = c, radius = R, rings = 6)); degree = 3)
    magnet = build(plate, squares; degree = 3, terms = along_z)
    cubes = build(cell, box_mesh_3d(; cell.size, n = (4, 4, 5)); degree = 2, terms = turned((x, y, z) -> (0.2, 0.3 * cos(1e7 * x), sin(1e7 * y))),
                  boundaries = (Periodic(:x, :y),))
    for make in (curved, magnet, cubes)
        @test reaction_error(make, 30) < 1e-13
    end
    @test reaction_error(_ -> magnet(1), 30) > 1e-4 && reaction_error(_ -> cubes(1), 30) > 1e-4
    # The stretching of an absorbing layer varies inside its elements: there the reciprocity holds as well as the solution does.
    @test reaction_error(build(plate, squares; degree = 3, terms = along_z, boundaries = (CPML(thickness = 0.2e-6),)), 30) < 1e-4
end

"The value of an objective in runs without gradients."
objective(f, models, settings; tstop, kw...) = f(map(m -> solve!(discretize(m, settings; backend = BACKEND, verbose = false, kw...); tstop), models)...)

"""
    slope_error(f, models, density, settings; tstop, h = 1e-4) -> error

The largest error of `design_gradient` for `models(density)` along three directions, against centred differences and relative to |gradient| |direction|.
"""
function slope_error(f, models, density, settings; tstop, h = 1e-4, kw...)
    (; value, gradient) = design_gradient(f, models(density), settings; backend = BACKEND, tstop, kw...)
    kw = Base.structdiff(values(kw), NamedTuple{(:tolerance,)})
    value_at(ρ) = objective(f, models(ρ), settings; tstop, kw...)
    @test value ≈ value_at(density) rtol = 1e-10
    @test size(gradient) == size(density)
    return maximum((0, 2, 5)) do shift
        d = circshift(scattered(size(density)...), shift)
        slope = (value_at(density .+ h .* d) - value_at(density .- h .* d)) / 2h
        abs(sum(gradient .* d) - slope) / sqrt(sum(abs2, gradient) * sum(abs2, d))
    end
end

@testset "6.1-E. the gradient of a one-way guide" begin
    density, settings, tstop = 0.5 .+ 0.8 .* scattered(4, 3), YeeFDTD(dx = 50e-9), 400e-15
    both(ρ; m = 1.0) = map(port -> one_way_guide(ρ, port; m), (:left, :right))
    (; value, gradient, unsettled, results) = design_gradient(isolation, both(density), settings; backend = BACKEND, tstop)
    @test unsettled < 1e-6
    # The guide lets different amounts of light through from the two sides.
    @test abs(abs2(results[1].S.S.right[2, 2]) - abs2(results[2].S.S.left[2, 2])) > 0.01
    value_at(ρ) = objective(isolation, both(ρ), settings; tstop)
    @test value ≈ value_at(density) rtol = 1e-10
    d, h = circshift(scattered(4, 3), 1), 1e-4
    slope = (value_at(density .+ h .* d) - value_at(density .- h .* d)) / 2h
    @test sum(gradient .* d) ≈ slope rtol = 1e-6
    # The remainder of the first-order Taylor series falls with h².
    remainders = [abs(value_at(density .+ h .* d) - value - h * sum(gradient .* d)) for h in (0.1, 0.01, 0.001)]
    @test all(r -> 70 < r < 140, remainders[1:2] ./ remainders[2:3])
    # Without the reversal of m the second run gives another gradient, which is wrong.
    options = (; backend = BACKEND, precision = Float64Precision(), units = OpticalUnits(), verbose = false)
    kept = MP.gradient_by_two_runs(isolation, both(density), settings; tstop, tolerance = 1e-6, options, reverse = false).gradient
    @test abs(sum(kept .* d) - slope) > 0.1 * abs(slope)
    @test sqrt(sum(abs2, kept .- gradient)) > 0.1 * sqrt(sum(abs2, gradient))
    # A few steps along the gradient make the guide more one-way.
    ρ, found = density, [value]
    for _ in 1:3
        ρ = clamp.(ρ .+ 0.1 .* gradient ./ maximum(abs, gradient), 0, 1)
        (; value, gradient) = design_gradient(isolation, both(ρ), settings; backend = BACKEND, tstop)
        push!(found, value)
    end
    @test issorted(found) && found[end] > found[1] + 0.01
end

@testset "6.1-F. the gradients of far fields, absorption and local fields" begin
    @testset "a gold pattern beside a magnet" begin
        density = 0.6 .+ 0.7 .* scattered(5, 4)
        @test slope_error(heat_and_light, ρ -> (lit_metal(ρ),), density, YeeFDTD(dx = 20e-9); tstop = 120e-15) < 1e-4
    end
    grating = 0.5 .+ 0.8 .* scattered(5, 2)
    orders(r) = 1e26 * (sum(abs2, r.through.backward.E[1, 2, :]) - 0.5 * abs2(r.back.forward.E[3, 1, 2])) + 1e4 * r.through.flux[1] +
                real(r.back.forward.E[3, 1, 1] / r.back.forward.E[1, 1, 1])
    for angle in (0, 20)
        @testset "a grating under $angle degrees" begin
            @test slope_error(orders, ρ -> (tilted_grating(2, ρ; angle),), grating, YeeFDTD(dx = 25e-9); tstop = 300e-15) < 1e-3
        end
    end
    @testset "the magnetization that a run left behind" begin
        pattern, settings = 0.5 .+ 0.8 .* scattered(4, 2), YeeFDTD(dx = 25e-9)
        probed(magnetization, angle = 20; magnet = ()) = ρ -> (m = tilted_grating(2, ρ; angle);
            MaxwellModel(m.scene; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(; magnetization), magnet...), m.sources, m.boundaries, m.monitors))
        magnet = DynamicLLG(strong_gyrotropy(); saturation = 1e6, damping = 0.1, cell = 45e-9, initial = (x...) -> (sin(1e7 * x[1]), 0.3, 1.0))
        state = magnetic_state(discretize(probed(nothing, 0; magnet = (magnet,))(pattern), settings; verbose = false))
        back = MP.reversed_magnetization(state)
        @test back.m == map(v -> .-v, state.m) && state.m[1][3] > 0 && length(unique(state.m)) > 5
        kerr(r) = 1e26 * abs2(r.back.forward.E[3, 1, 1]) + real(r.through.backward.E[3, 1, 2] / r.through.backward.E[1, 1, 2])
        @test slope_error(kerr, ρ -> (probed(state)(ρ),), pattern, settings; tstop = 600e-15) < 2e-4
        hot = MagneticState(cells = 3, initial = :up)
        @test MP.optical_columns(MP.reversed_magnetization(hot)) == -MP.optical_columns(hot) && any(!iszero, MP.optical_columns(hot))
    end
end

@testset "6.1-G. the gradient in 3D, with smoothed interfaces, several regions and fewer digits" begin
    density = 0.5 .+ 0.8 .* scattered(4, 3, 1)
    light(r) = 1e30 * (sum(abs2, r.through.backward.E[1, 2, :]) + abs2(r.back.forward.E[2, 1, 1])) + 1e13 * r.through.flux[2]
    settings, tstop = YeeFDTD(dx = 50e-9), 150e-15
    @test slope_error(light, ρ -> (tilted_grating(3, ρ),), density, settings; tstop) < 1e-3
    exact = design_gradient(light, tilted_grating(3, density), settings; backend = BACKEND, tstop)
    mixed = design_gradient(light, tilted_grating(3, density), settings; backend = BACKEND, tstop, precision = MixedPrecision())
    @test mixed.gradient ≈ exact.gradient rtol = 2e-3
    @test mixed.value ≈ exact.value rtol = 1e-4

    # A disc with a smoothed surface, two regions of which one covers a part of the other, and a pattern that is the same in both models.
    function patches(first, second, polarization = (0, 1, 0))
        scene = Scene(size = (1.6e-6, 1.4e-6)) do s
            add!(s, Sphere(sin3n4(); center = (0.6e-6, 0.7e-6), radius = 0.13e-6))
            add!(s, DesignRegion(silicon(); from = (0.8e-6, 0.55e-6), to = (1.0e-6, 0.85e-6), density = first))
            add!(s, DesignRegion(glass(); from = (0.9e-6, 0.65e-6), to = (1.1e-6, 0.75e-6), density = second))
        end
        wave = PlaneWave(; wavelength = 700e-9, duration = 5e-15, direction = (1, 0, 0), polarization)
        return MaxwellModel(scene; terms = (LinearMaxwell(),), sources = (HuygensSurfaceSource(wave; box = ((0.35e-6, 0.35e-6), (1.25e-6, 1.05e-6))),),
                            boundaries = (CPML(thickness = 0.24e-6),),
                            monitors = (FieldSpectrum(position = (1.16e-6, 0.71e-6), wavelengths = [650e-9, 700e-9]),
                                        FluxSpectrum(position = 1.3e-6, wavelengths = [700e-9], field_domain = :scattered)))
    end
    settings, tstop = YeeFDTD(dx = 20e-9, subpixel = AnisotropicSubpixel()), 150e-15
    focus(a, b) = 1e28 * (abs2(a[1].E[2, 1]) + 2 * abs2(b[1].E[3, 2])) + 1e13 * a[2].flux[1]
    designs = (0.5 .+ 0.8 .* scattered(3, 4), 0.5 .+ 0.8 .* scattered(2, 1))
    models(a, b) = (patches(a, b), patches(a, b, (0, 0, 1)))
    (; value, gradient) = design_gradient(focus, models(designs...), settings; backend = BACKEND, tstop)
    @test value ≈ objective(focus, models(designs...), settings; tstop) rtol = 1e-10
    @test size.(gradient) == [(3, 4), (2, 1)]
    steps = map(d -> 1e-4 .* circshift(d .- 0.5, 1), designs)
    slope = (objective(focus, models(map(+, designs, steps)...), settings; tstop) - objective(focus, models(map(-, designs, steps)...), settings; tstop)) / 2
    @test sum(sum(g .* s) for (g, s) in zip(gradient, steps)) ≈ slope rtol = 1e-4
end

@testset "6.1-H. what the second run reverses, and what it does not take" begin
    @test MP.reversed_term(VoigtGyrotropy(magnetization = (0.1, -0.2, 0.3))).magnetization == (-0.1, 0.2, -0.3)
    @test MP.reversed_term(VoigtGyrotropy(magnetization = (x, y) -> (x, y, 0.5))).magnetization(0.2, 0.3) == (-0.2, -0.3, -0.5)
    @test MP.reversed_term(BlochPeriodic(x = 3e6)).wavevector == -BlochPeriodic(x = 3e6).wavevector
    layer = CPML(thickness = 1e-7)
    @test MP.reversed_term(layer) === layer

    settings, tstop = YeeFDTD(dx = 25e-9), 20e-15
    pattern = 0.5 .+ scattered(5, 2)
    grating(; terms = nothing, monitors = nothing, sources = nothing) = (m = tilted_grating(2, pattern; angle = 0);
        MaxwellModel(m.scene; terms = something(terms, m.terms), sources = something(sources, m.sources), m.boundaries, monitors = something(monitors, m.monitors)))
    through(r) = 1e4 * r.through.flux[1]
    refused(model; f = through, settings = settings) = design_gradient(f, model, settings; backend = BACKEND, tstop)
    @test_throws "with YeeFDTD" refused(grating(); settings = NodalDGTD(mesh = rectangle_mesh(size = (0.9e-6, 1.6e-6), n = (9, 16))))
    @test_throws "must return a real number" refused(grating(); f = r -> r.through.backward.E[1, 2, 1])
    @test_throws "no finite derivatives" refused(grating(); f = r -> sqrt(r.through.flux[1] - r.through.flux[1]))
    @test_throws "needs a FluxSpectrum" refused(grating(monitors = (;)))
    @test_throws "needs a DesignRegion" refused(lit_metal(zeros(1, 1)) |> m -> MaxwellModel(Scene(size = m.scene.size); terms = (LinearMaxwell(),), m.sources, m.boundaries, monitors = (; m.monitors.absorbed)))
    @test_throws "hold different designs" design_gradient((a, b) -> through(a), (tilted_grating(2, pattern), tilted_grating(2, 0.9 .* pattern)), settings; tstop)
    # A monitor named like the internal recording must not be replaced.
    named = grating(monitors = (; design_light = grating().monitors.through))
    options = (; backend = BACKEND, precision = Float64Precision(), units = OpticalUnits(), verbose = false)
    seen = MP.first_run(named, settings, tstop, options)
    @test keys(seen.results) == (:design_light,)
    @test seen.results.design_light.flux == solve!(discretize(named, settings; options...); tstop).design_light.flux
    # A run that stops too early is noticed.
    early = @test_logs (:warn, r"light left at tstop") match_mode = :any design_gradient(through, grating(), settings; backend = BACKEND, tstop = 40e-15)
    @test early.unsettled > 0.01
    moving = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(), DynamicLLG(strong_gyrotropy(); saturation = 1e6, damping = 0.1, cell = 25e-9))
    @test_throws "stays the same during the run" refused(grating(terms = moving))
end

@testset "Large objectives and convergence diagnostics" begin
    # A single directional probe in the direction (a, b, …) cannot see this nonzero gradient.
    a, b = 1 + cos(1) / 2, 1 + cos(2) / 2
    function snapshot(n)
        fields = NamedTuple{MP.SNAPSHOT_NAMES}(ntuple(_ -> collect(1.0:n), length(MP.SNAPSHOT_NAMES)))
        return (; monitors = (; final = MP.MagnetSnapshotState(0.0, 1e-15)), results = (; final = fields))
    end
    f(r) = b * r.final.Te[1] - a * r.final.Te[2] + r.final.Tl[1]
    for n in (10, 40)     # either side of the 300-number threshold
        value, (s,) = MP.objective_slopes(f, (snapshot(n),))
        @test value == f(snapshot(n).results)
        @test s.final.Te == [b; -a; zeros(n - 2)]
        @test s.final.Tl == [1.0; zeros(n - 1)]
        @test iszero(s.final.lost)
    end
    for bad in (Inf, NaN)
        @test_throws ArgumentError MP.objective_slopes(_ -> bad, (snapshot(40),))
    end
    # Complex spectra have separate real and imaginary derivatives.
    parts = (; E = fill(1.0 + 2.0im, 160), unused = ones(20))
    @test keys(MP.used_arrays(x -> b * real(x.E[1]) - a * real(x.E[2]), parts)) == (:E,)
    @test keys(MP.used_arrays(x -> sum(abs2, x.E) + x.unused[3], parts)) == (:E, :unused)
    @test isempty(MP.used_arrays(x -> 1.0, parts))

    # A vanishing gradient can still be changing at the end of the run.
    @test MP.unsettled_part(([0.0],), ([0.0],)) == 0.0
    @test_logs (:warn, r"fell to zero") @test isinf(MP.unsettled_part(([0.0],), ([1.0],)))
    @test MP.unsettled_part(([1e-200],), ([0.999e-200],)) ≈ 0.001
    @test_throws ArgumentError MP.unsettled_part(([NaN],), ([1.0],))
    for bad in (-1.0, NaN, Inf)
        @test_throws ArgumentError MP.check_spectral_options(1e-15, bad)
    end
end
