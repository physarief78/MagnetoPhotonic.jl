# Stop 6.2: meshes that follow the shapes of a scene, and the derivatives of a result by the shapes from one more run.

"The volume (m² or m³) of each medium on the mesh of a model."
function media_volumes(model, mesh; degree = 2)
    m = MP.design_mesh(model, NodalDGTD(; mesh, degree), OpticalUnits())
    volume(k) = sum(MP.mass_matrix(m, k)) * MP.unit_scale(OpticalUnits(), MP.Length())^length(model.scene.size)
    return Dict(medium.name => sum(volume(k) for k in 1:MP.nelements(m) if m.media[m.medium[k]].name == medium.name) for medium in m.media)
end

"The largest distance along an axis between the vertices of two meshes with the same elements."
apart(a, b) = maximum(((p, q),) -> maximum(abs, p .- q), zip(a.points, b.points))

@testset "6.2-A. meshes that follow the shapes" begin
    # Straight shapes keep their exact volumes, the other vertices follow, and those at the ends of the scene stay on them.
    corners = triangle_corners()
    wider = corners .+ 1e-9 .* [-20 30 -25; -30 10 40]
    mesh, model = triangle_mesh(), lit_triangle(corners)
    follower = moved_mesh(mesh, model, lit_triangle(wider))
    area(c) = abs((c[1, 2] - c[1, 1]) * (c[2, 3] - c[2, 1]) - (c[1, 3] - c[1, 1]) * (c[2, 2] - c[2, 1])) / 2
    volumes = media_volumes(lit_triangle(wider), follower)
    @test volumes[strong_gyrotropy().name] ≈ area(wider) rtol = 1e-12
    @test sum(values(volumes)) ≈ 1.6e-6 * 1.4e-6 rtol = 1e-12
    @test follower.triangles == mesh.triangles
    shifts = [hypot((p .- q)...) for (p, q) in zip(follower.points, mesh.points)]
    @test 0 < count(>(0), shifts) < length(shifts) ÷ 2 && maximum(shifts) < 50e-9
    @test all(i -> shifts[i] == 0, findall(p -> !(0.45e-6 < p[1] < 1.15e-6 && 0.35e-6 < p[2] < 0.95e-6), mesh.points))
    # The way back leads to where it began.
    back = moved_mesh(follower, lit_triangle(wider), model)
    @test apart(back, mesh) < 5e-9
    @test moved_mesh(mesh, model, model) === mesh

    # A disk: its vertices stay on the circle, at the same angles, also when it moves inside another one.
    θ, c = disk_sizes(), (0.8e-6, 0.8e-6)
    θ′ = (radius = 0.22e-6, at = (0.02e-6, -0.01e-6), shell = 0.33e-6)
    disks = moved_mesh(disks_mesh(), lit_disks(θ), lit_disks(θ′))
    for (R, from, to, at) in ((θ′.radius, θ.radius, θ′.radius, θ′.at), (θ′.shell, θ.shell, θ′.shell, (0.0, 0.0)))
        on_circle = findall(p -> hypot((p .- c)...) ≈ from, disks_mesh().points)
        @test length(on_circle) ≥ 6
        @test all(i -> maximum(abs, disks.points[i] .- (c .+ at .+ (disks_mesh().points[i] .- c) .* (to / from))) < 1e-19, on_circle)
    end

    # A rod that goes on across the end of a periodic cell, on a plate: the vertices on both ends move alike.
    rods(at) = tilted_rods((at = at, width = 0.4e-6, height = 0.1e-6))
    cells = moved_mesh(rods_mesh(), rods(0.1e-6), rods(0.12e-6))
    left, right = [sort([p[2] for p in cells.points if p[1] == x]) for x in (0.0, 0.5e-6)]
    @test left == right && length(left) == 17
    @test media_volumes(rods(0.12e-6), cells)[strong_gyrotropy().name] ≈ 0.4e-6 * 0.1e-6 rtol = 1e-12

    # In 3D: a prism on a plate, a box with its cell, a cylinder that stands on a plate of a new height, and a ball.
    θ = prism_sizes()
    θ′ = (x = θ.x .+ 1e-9 .* [10, -20, 15], y = θ.y .+ 1e-9 .* [5, 10, -12], top = 0.57e-6)
    prism = moved_mesh(prism_mesh(), prism_on_plate(θ), prism_on_plate(θ′))
    volumes = media_volumes(prism_on_plate(θ′), prism)
    @test volumes[strong_gyrotropy().name] ≈ area(permutedims([θ′.x θ′.y])) * 0.17e-6 rtol = 1e-12
    @test volumes["glass"] ≈ 1.2e-6 * 1.2e-6 * 0.4e-6 rtol = 1e-12
    R, d = 0.8e-6, disk_mesh(center = (0.8e-6, 0.8e-6), radius = 0.8e-6, rings = 4)
    on_plate(θ) = MaxwellModel(Scene(size = (2R, 2R, 1.1e-6)) do s
        add!(s, Cylinder(vacuum; center = (R, R, 0.55e-6), radius = R))
        add!(s, Slab(glass(); axis = :z, from = 0.0, to = θ.plate))
        add!(s, Cylinder(silicon(); center = (R, R, θ.plate + θ.height / 2), radius = θ.radius, height = θ.height))
    end; terms = (LinearMaxwell(),))
    θ, θ′ = (radius = 0.2e-6, height = 0.15e-6, plate = 0.4e-6), (radius = 0.23e-6, height = 0.19e-6, plate = 0.37e-6)
    layers = drawn_mesh(d, 1e-6 .* [0.0, 0.2, 0.4, 0.55, 0.8, 1.1])
    column = moved_mesh(layers, on_plate(θ), on_plate(θ′); degree = 2)
    expected = drawn_mesh(moved(circle_to((R, R), θ.radius, θ′.radius), d), [0.37e-6, 0.56e-6])
    for p in expected.points
        hypot((p[1:2] .- R)...) ≤ 1.001θ′.radius || continue
        @test minimum(q -> maximum(abs, p .- q), column.points) < 1e-18
    end
    ball = moved_mesh(lit_ball_mesh(), lit_ball(ball_sizes()), lit_ball((radius = 0.22e-6, shift = 0.03e-6)); degree = 2)
    onto = [hypot((p .- (0.9e-6, 0.9e-6, 0.93e-6))...) for p in ball.points]
    @test count(r -> abs(r - 0.22e-6) < 1e-18, onto) == 42

    # With the function of a model the mesh moves around all shapes that depend on θ, here also around the plate, which does not change.
    grown = moved_mesh(layers, on_plate, θ, (; θ..., radius = 0.21e-6); degree = 2)
    alone = moved_mesh(layers, on_plate(θ), on_plate((; θ..., radius = 0.21e-6)); degree = 2)
    on_wall = findall(p -> hypot((p[1:2] .- R)...) ≈ 0.21e-6, grown.points)
    @test length(on_wall) == 12 && on_wall == findall(p -> hypot((p[1:2] .- R)...) ≈ 0.21e-6, alone.points)
    @test 1e-10 < apart(grown, alone) < 1e-8
    pair = moved_mesh(mesh, c -> (lit_triangle(c), lit_triangle(c; direction = (-1, 0, 0))), corners, wider)
    @test pair isa Tuple && apart(pair[1], follower) < 1e-20
    @test apart(moved_mesh(mesh, x -> lit_triangle(corners .+ x .* (wider .- corners)), 0.0, 1.0), follower) < 1e-20          # one number
    @test all(θ -> MP.with_parameters(θ, MP.parameters(θ)) == θ, (0.3, [0.1 0.2; 0.3 0.4], (1.0, [2.0, 3.0]), (a = 1.0, b = (2.0, 3.0))))

    @testset "what a mesh cannot follow" begin
        other(medium = strong_gyrotropy(); shapes = 1, kw...) = (m = lit_triangle(corners; kw...);
            scene = Scene(size = m.scene.size) do s
                foreach(_ -> add!(s, Polygon(medium; points = [Tuple(corners[:, i]) for i in 1:3])), 1:shapes)
            end;
            MaxwellModel(scene; m.terms, m.sources, m.boundaries, m.monitors))
        @test_throws "shape 1 is another one" moved_mesh(mesh, model, other(gold_drude()))
        @test_throws "there are 1 shapes in one and 2 in the other" moved_mesh(mesh, model, other(; shapes = 2))
        @test_throws "the terms do too" moved_mesh(mesh, model, lit_triangle(wider; m = 0.5))
        @test_throws "the sources do too" moved_mesh(mesh, model, lit_triangle(wider; direction = (-1, 0, 0)))
        @test_throws "the monitors do too" moved_mesh(mesh, model, lit_triangle(wider; wavelengths = [700e-9]))
        @test_throws "would collapse" moved_mesh(mesh, model, lit_triangle(1e-6 .* [0.6 0.9 0.6; 0.5 0.5 0.505]))
        far = 1e-6 .* [0.4 0.7 0.4; 0.5 0.5 0.8]                 # one side lies where the light comes in
        @test_throws "moves at the HuygensSurfaceSource" moved_mesh(mesh, lit_triangle(far), lit_triangle(far .+ 1e-9))
        high = 1e-6 .* [0.5 0.8 0.5; 1.0 1.0 1.3]
        @test_throws "moves in an absorbing layer" moved_mesh(mesh, lit_triangle(high), lit_triangle(high .+ 1e-9))
        # A cylinder leaves the plate on which it stood.
        above(gap) = MaxwellModel(Scene(size = (2R, 2R, 1.1e-6)) do s
            add!(s, Cylinder(vacuum; center = (R, R, 0.55e-6), radius = R))
            add!(s, Slab(glass(); axis = :z, from = 0.0, to = 0.4e-6))
            add!(s, Cylinder(silicon(); center = (R, R, 0.475e-6 + gap), radius = 0.2e-6, height = 0.15e-6))
        end; terms = (LinearMaxwell(),))
        @test_throws "make a new mesh" moved_mesh(layers, above(0.0), above(5e-9); degree = 2)
        @test_throws "changes no shape" moved_mesh(mesh, θ -> lit_triangle(θ.corners), (; corners, more = 1.0), (; corners, more = 2.0))
    end
end

"The workspace that a gradient uses for its second run: `model` has m reversed already."
function returning(model, settings; precision = Float64Precision())
    ws = discretize(model, settings; backend = BACKEND, verbose = false, precision)
    options = (; backend = BACKEND, precision, ws.units, verbose = false)
    return MP.return_discretize(model, (; grid = ws.mesh, settings, model), options; reverse = true)
end

@testset "6.2-B. absorbing layers of the second run" begin
    # The layers of the second run are the transposes of the others, so the reciprocity holds up to rounding, with fields in the layers too.
    absorbing(scene, mesh, boundaries, m; settings...) = map((sign, assemble) -> assemble(
        MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = sign .* m)), boundaries), NodalDGTD(; mesh, settings...)),
        (1, -1), ((model, settings) -> discretize(model, settings; backend = BACKEND, verbose = false), returning))
    plate = Scene(size = (1.2e-6, 1.0e-6)) do s
        add!(s, Box(strong_gyrotropy(); from = (0.4e-6, 0.4e-6), to = (0.7e-6, 0.6e-6)))
    end
    cell = Scene(size = (0.8e-6, 0.4e-6, 0.8e-6)) do s
        add!(s, Box(strong_gyrotropy(); from = (0.3e-6, 0.1e-6, 0.3e-6), to = (0.5e-6, 0.3e-6, 0.5e-6)))
    end
    squares, cubes = rectangle_mesh(; plate.size, n = (12, 10)), box_mesh_3d(; cell.size, n = (8, 4, 8))
    ball(alpha) = (m = lit_ball(ball_sizes(); alpha); (m.scene, lit_ball_mesh(), m.boundaries))
    for alpha in (0.0, 2e14)
        flat = CPML(; thickness = 0.2e-6, reflection = 1e-2, alpha)
        cases = (absorbing(plate, squares, (flat,), (0.0, 0.0, 0.9); degree = 3),
                 absorbing(cell, cubes, (CPML(; thickness = 0.2e-6, reflection = 1e-2, alpha, axes = (:x, :z)), Periodic(:y)), (0.3, -0.4, 0.8); degree = 2),
                 absorbing(ball(alpha)..., (0.3, -0.4, 0.8); degree = 2))
        for (there, back) in cases
            @test reaction_error(sign -> sign == 1 ? there : back, 30; everywhere = true) < 1e-13
        end
    end
    there, _ = absorbing(plate, squares, (CPML(thickness = 0.2e-6),), (0.0, 0.0, 0.9); degree = 3)
    _, other = absorbing(plate, squares, (CPML(thickness = 0.2e-6),), (0.0, 0.0, -0.9); degree = 3)
    @test reaction_error(sign -> sign == 1 ? there : other, 30; everywhere = true) > 1e-4          # with m kept

    # SheetFilmGSTC: exact reciprocity holds to machine precision in W_eff (including the d/12 tangential-slope inertia
    # block) and in volume W_q for off-film excitations, including when a dielectric sheet film enters a CPML.
    function film_reaction_error(there, back, steps; off_film = false)
        m = there.mesh; f = m.film; N, K, C, D = MP.nnodes(m), MP.nelements(m), MP.ncomponents(m), MP.dimension(m)
        a0, b0 = (circshift(scattered(N, C, K), shift) for shift in (0, 3))
        if off_film
            for k in unique(vec(f.element)); a0[:, :, k] .= 0; b0[:, :, k] .= 0; end
        end
        function run(ws, start)
            q = zeros(size(ws.q)); q[1:N, :, 1:K] .= start; copyto!(ws.q, q)
            foreach(s -> MP.refresh_term!(s, ws), ws.states)
            foreach(_ -> step!(ws), 1:steps)
            return Array(ws.q)[1:N, :, 1:K]
        end
        function react(x, y; sgn = -1)
            val = reaction(m, x, y; sign = sgn)
            off_film && return val
            Mf, tcols = f.ref.mass, D == 2 ? ((2, true), (3, false)) : ((2, true), (3, true), (5, false), (6, false))
            for e in 1:length(f)
                k1, k2, f1, f2 = f.element[1, e], f.element[2, e], f.face[1, e], f.face[2, e]
                n1, n2 = m.ref.face_nodes[f.node[:, 1, e], f1], m.ref.face_nodes[f.node[:, 2, e], f2]
                εf, df, Af = f.media[f.medium[e]].eps_inf, f.thickness[e], f.area[e]
                for (c, isE) in tcols
                    val += (df / 12) * Af * (isE ? εf : sgn) * MP.dot(x[n2, c, k2] .- x[n1, c, k1], Mf, y[n2, c, k2] .- y[n1, c, k1])
                end
            end
            return val
        end
        A, B = run(there, a0), run(back, b0)
        return abs(react(b0, A) - react(a0, B)) / sqrt(react(b0, b0; sgn = 1) * react(A, A; sgn = 1))
    end
    d_film, Lf, af = 8e-9, 0.6e-6, 0.4e-6
    film_mesh2 = cut_mesh(rectangle_mesh(size = (Lf, af), n = (6, 4)), 1, Lf / 2, d_film)
    film_sc2 = Scene(s -> add!(s, Box(glass(); from = (Lf / 2, 0.0), to = (Lf / 2 + d_film, af))); size = (Lf + d_film, af))
    for alpha in (0.0, 2e14)
        bdy_f = (CPML(; thickness = 0.1e-6, axes = (:y,), alpha),)
        m_f = MaxwellModel(film_sc2; terms = (LinearMaxwell(),), boundaries = bdy_f)
        set_f = NodalDGTD(mesh = film_mesh2, degree = 3, film = SheetFilmGSTC())
        f_there = discretize(m_f, set_f; backend = BACKEND, verbose = false)
        f_back = returning(m_f, set_f)
        @test film_reaction_error(f_there, f_back, 10) < 1e-13
    end
    film_mesh3 = cut_mesh(box_mesh_3d(size = (Lf, af, af), n = (6, 2, 2)), 1, Lf / 2, d_film)
    # Place the layer along the film so the triangular face mass and the
    # spatially varying damping both contribute to the transpose.
    dielectric = Scene(size = (Lf + d_film, af, af)) do scene
        add!(scene, Box(glass(); from = (Lf / 2, 0.0, 0.0), to = (Lf / 2 + d_film, af, af)))
    end
    for alpha in (0.0, 2e14)
        boundaries = (CPML(; thickness = 0.1e-6, axes = (:y,), alpha), Periodic(:z))
        model = MaxwellModel(dielectric; terms = (LinearMaxwell(),), boundaries)
        settings = NodalDGTD(mesh = film_mesh3, degree = 2, film = SheetFilmGSTC())
        there3 = discretize(model, settings; backend = BACKEND, verbose = false)
        back3 = returning(model, settings)
        sheet = only(s for s in back3.states if s isa MP.SheetFilmState)
        @test sheet.film.layer isa MP.TransposedFilmLayer
        @test film_reaction_error(there3, back3, 10) < 1e-13
    end
    film_sc3 = Scene(s -> add!(s, Box(gdfeco(); from = (Lf / 2, 0.0, 0.0), to = (Lf / 2 + d_film, af, af))); size = (Lf + d_film, af, af))
    f3_there, f3_back = absorbing(film_sc3, film_mesh3, (CPML(thickness = 0.1e-6, axes = (:x,)), Periodic(:y, :z)), (0.3, -0.4, 0.8);
                                  degree = 2, film = SheetFilmGSTC())
    @test film_reaction_error(f3_there, f3_back, 10) < 1e-13
    f3_there_off, f3_back_off = absorbing(film_sc3, film_mesh3, (CPML(thickness = 0.1e-6, axes = (:x,)), Periodic(:y, :z)), (0.3, -0.4, 0.8);
                                          degree = 2, film = SheetFilmGSTC())
    @test film_reaction_error(f3_there_off, f3_back_off, 10; off_film = true) < 1e-13
end

"""
    shape_errors(f, model, θ, mesh; tstop, directions = 2, h = 2e-11, settings...) -> (; error, value, gradient, unsettled)

The largest error of the gradient of an objective by the shapes of `model(θ)` along some directions, against centred differences on moved meshes and relative
to |gradient| |direction|.
"""
function shape_errors(f, model, θ, mesh; tstop, directions = 2, h = 2e-11, precision = Float64Precision(), settings...)
    solver(mesh) = NodalDGTD(; mesh, settings...)
    list(x) = x isa Tuple ? x : (x,)
    function value_at(x)
        θ′ = MP.with_parameters(θ, x)
        meshes = list(moved_mesh(mesh, model, θ, θ′; solver(mesh).degree))
        return f(map((m, moved) -> solve!(discretize(m, solver(moved); backend = BACKEND, precision, verbose = false); tstop), list(model(θ′)), meshes)...)
    end
    (; value, gradient, unsettled) = design_gradient(f, model, θ, solver(mesh); tstop, backend = BACKEND, precision)
    x, g = MP.parameters(θ), MP.parameters(gradient)
    @test value ≈ value_at(x) rtol = 1e-11
    error = maximum(1:directions) do i
        d = 2 .* circshift(scattered(length(x) + 3), i)[eachindex(x)]
        slope = (value_at(x .+ h .* d) - value_at(x .- h .* d)) / 2h
        abs(sum(g .* d) - slope) / sqrt(sum(abs2, g) * sum(abs2, d))
    end
    return (; error, value, gradient, unsettled, value_at)
end

@testset "6.2-C. the gradient by the corners of a magnet" begin
    θ, mesh, tstop = triangle_corners(), triangle_mesh(), 90e-15
    (; error, value, gradient, unsettled, value_at) = shape_errors(light_around, lit_triangle, θ, mesh; tstop)
    @test error < 1e-6 && unsettled < 1e-6 && size(gradient) == (2, 3)
    # Normalizing against a fixed reference must not differentiate the reference itself.
    reference = lit_triangle(θ)
    pair = design_gradient((r, ref) -> light_around(r) - light_around(ref), x -> (lit_triangle(x), reference),
                           θ, NodalDGTD(; mesh); tstop, backend = BACKEND)
    @test pair.value ≈ 0 atol = 1e-10
    @test pair.gradient ≈ gradient rtol = 1e-8
    @test length(pair.results) == 2
    # The remainder of the first-order Taylor series falls with h² over three decades.
    x, d = MP.parameters(θ), 2 .* scattered(6)
    remainders = [abs(value_at(x .+ h .* d) - value - h * sum(vec(gradient) .* d)) for h in (5e-9, 5e-10, 5e-11, 5e-12)]
    @test all(r -> 70 < r < 140, remainders[1:3] ./ remainders[2:4])
    # Without the reversal of m the gradient is wrong.
    options = (; backend = BACKEND, precision = Float64Precision(), units = OpticalUnits(), verbose = false)
    kept = MP.shape_gradient(light_around, lit_triangle, θ, NodalDGTD(; mesh); tstop, tolerance = 1e-6, options, reverse = false).gradient
    @test sqrt(sum(abs2, kept .- gradient)) > 0.1 * sqrt(sum(abs2, gradient))
    # Fields with fewer digits, and a first run with local steps: its own steps are less exact than those of the second run.
    fewer = design_gradient(light_around, lit_triangle, θ, NodalDGTD(; mesh); tstop, backend = BACKEND, precision = MixedPrecision()).gradient
    @test fewer ≈ gradient rtol = 1e-4
    @test shape_errors(light_around, lit_triangle, θ, mesh; tstop, directions = 1, stepper = ADER_LTS()).error < 1e-3
end

@testset "6.2-D. the gradient by curved surfaces and in a guide" begin
    (; error, gradient) = shape_errors(light_of_disks, lit_disks, disk_sizes(), disks_mesh(); tstop = 100e-15, directions = 1, degree = 3, boundary = :absorbing)
    @test error < 1e-5 && keys(gradient) == (:radius, :at, :shell) && gradient.at isa Tuple{Float64,Float64}
    both(θ) = map(port -> slotted_guide(θ, port), (:left, :right))
    (; error, unsettled) = shape_errors(one_way, both, slot_sizes(), slotted_mesh(); tstop = 250e-15, directions = 1, degree = 3)
    @test error < 1e-4 && unsettled < 1e-3
end

@testset "6.2-E. the gradient in a periodic cell under a tilted wave" begin
    for (at, width) in ((0.3e-6, 0.2e-6), (0.1e-6, 0.4e-6))                    # the wider rod goes on at the other end of the cell
        (; error, unsettled) = shape_errors(light_of_rods, tilted_rods, (; at, width, height = 0.1e-6), rods_mesh(); tstop = 300e-15, directions = 1)
        @test error < 1e-5 && unsettled < 1e-4
    end
end

@testset "6.2-F. the gradient in 3D" begin
    near(r) = log(abs2(r.beside.E[1, 1])) + abs2(r.beside.E[2, 2] / r.beside.E[3, 1])
    @test shape_errors(near, prism_on_plate, prism_sizes(), prism_mesh(); tstop = 60e-15, degree = 2, boundary = :absorbing, directions = 1).error < 1e-5
    @test shape_errors(light_of_ball, lit_ball, ball_sizes(), lit_ball_mesh(); tstop = 60e-15, degree = 2, directions = 1).error < 1e-5
    # The spectrum at a point, here at the node in the middle of an element: on a 3D mesh the time step is measured after the monitors are made.
    size, λ = (1.2e-6, 1.2e-6, 1.2e-6), 700e-9
    mesh = box_mesh_3d(; size, n = (3, 3, 3))
    position = reduce((p, q) -> p .+ q, mesh.points[collect(mesh.tetrahedra[100])]) ./ 4
    model = MaxwellModel(Scene(; size); terms = (LinearMaxwell(),), sources = (shape_dipole((0.31e-6, 0.42e-6, 0.55e-6)),),
                         monitors = (trace = FieldTrace(; position, component = :Ex), at = FieldSpectrum(; position, wavelengths = [λ])))
    for stepper in (RungeKutta(), ADER_LTS())
        (; trace, at) = solve!(discretize(model, NodalDGTD(; mesh, degree = 4, boundary = :absorbing, stepper); backend = BACKEND, verbose = false); tstop = 100e-15)
        @test at.E[1, 1] ≈ sum(trace.values .* cis.(2π * c0 / λ .* trace.t)) * (trace.t[2] - trace.t[1]) rtol = 1e-3
    end
end

@testset "6.2-G. what the gradient by shapes does not take" begin
    θ, mesh, tstop = triangle_corners(), triangle_mesh(), 20e-15
    refused(model; f = r -> r.beside.E[1, 1] |> abs2, θ = θ, settings = NodalDGTD(; mesh, degree = 2)) = design_gradient(f, model, θ, settings; tstop, backend = BACKEND)
    with(model; terms = model.terms, monitors = model.monitors) = MaxwellModel(model.scene; terms, model.sources, model.boundaries, monitors)
    @test_throws "use NodalDGTD" refused(lit_triangle; settings = YeeFDTD(dx = 20e-9))
    @test_throws "changes no shape" refused(_ -> lit_triangle(θ); θ = (; a = 1.0))
    @test_throws "needs a parameter" refused(_ -> lit_triangle(θ); θ = ())
    @test_throws "finite parameters" refused(_ -> lit_triangle(θ); θ = NaN)
    @test_throws "number of models" refused(x -> x > 1 ? (lit_triangle(θ),) : (lit_triangle(θ), lit_triangle(θ)); θ = 1.0)
    @test_throws "the sources do too" refused(x -> lit_triangle(θ .+ x; direction = (x < 0 ? -1 : 1, 0, 0)); θ = 0.0)
    @test_throws "form of the parameters" moved_mesh(mesh, lit_triangle, θ, vec(θ))
    @test MP.probing_step(δ -> iszero(δ) ? error("zero probing step") : abs(δ), 1e-320, 1e-6) > 0
    @test_throws "a number, an array of numbers" refused(lit_triangle; θ = "wide")
    @test_throws "must return a MaxwellModel" refused(θ -> lit_triangle(θ).scene)
    @test_throws "only the places and sizes of the shapes may differ" refused(θ -> lit_triangle(θ; m = 1e6 * θ[1, 1]))
    @test_throws "RefinementPolicy" refused(lit_triangle; settings = NodalDGTD(; mesh, degree = 2, refinement = RefinementPolicy(amplitude = 1.0)))
    @test_throws "must return a real number" refused(lit_triangle; f = r -> r.beside.E[1, 1])
    wavy = VoigtGyrotropy(magnetization = (x, y) -> (0.0, 0.0, sin(1e7 * y)))
    @test_throws "needs the same magnetization everywhere" refused(θ -> with(lit_triangle(θ); terms = (LinearMaxwell(), DispersivePoles(), wavy)))
    @test_throws "needs a FluxSpectrum" refused(θ -> with(lit_triangle(θ); monitors = (;)))
end
