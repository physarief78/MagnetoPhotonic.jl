# Checks 5.1-A to 5.1-J: local time steps on DG meshes (ADER_LTS). The meshes have thin elements, so that steps of
# several lengths meet in every check.

using LinearAlgebra: eigvals

"The number of elements on each level, those with the longest step first."
level_counts(ws) = [count(==(l), ws.steps.levels.level) for l in 0:maximum(ws.steps.levels.level)]

"A mesh of the boxes between the `lines` of each axis (m), cut into triangles or tetrahedra."
function lined_mesh(lines...)
    n = length.(lines) .- 1
    return moved(p -> map((line, x) -> line[round(Int, x) + 1], lines, p), uniform_mesh(Float64.(n), n))
end
"The lines with another one in the middle between any two."
halved(line) = sort([line; (line[1:end-1] .+ line[2:end]) ./ 2])

"""
    box_mode(D, r, t) -> (Ex, Ey, Hz) or (Ex, Ey, Ez, Hx, Hy, Hz)

A mode of the box 0 < x_a < 1 with conducting walls in D dimensions, in vacuum with c = 1 and Z = 1; H = 0 at t = 0.
"""
function box_mode(D, r, t)
    ω = π * sqrt(D)
    (sx, cx), (sy, cy) = sincospi(r[1]), sincospi(r[2])
    ct, st = cos(ω * t), sin(ω * t) * π / ω
    D == 2 && return cx * sy * ct, -sx * cy * ct, 2cx * cy * st
    sz, cz = sincospi(r[3])
    return cx * sy * sz * ct, -sx * cy * sz * ct, 0.0, sx * cy * cz * -st, cx * sy * cz * -st, 2cx * cy * sz * st
end

"The error of a mode of a box of 1 µm on a mesh after half a period."
function box_mode_error(mesh::MP.DGGeometryMesh, D; degree, stepper)
    L = 1e-6
    ws = discretize(MaxwellModel(Scene(size = ntuple(_ -> L, D)); terms = (LinearMaxwell(),)), NodalDGTD(; mesh, degree, stepper);
                    backend = BACKEND, verbose = false)
    exact(x...) = box_mode(D, x[1:D] ./ L, MP.c₀ * x[D+1] / L)
    D == 2 ? set_fields!(ws, (x, y) -> exact(x, y, 0.0)) : set_fields_3d!(ws, (x, y, z) -> exact(x, y, z, 0.0))
    solve!(ws; tstop = L / MP.c₀ / sqrt(D))
    return (D == 2 ? dg_error : dg3d_error)(ws, exact), ws
end

"Puts numbers without any order between -1 and 1 at the nodes of a workspace."
function set_noise!(ws)
    q = zeros(size(ws.q))
    for k in 1:MP.nelements(ws.mesh), c in axes(q, 2), i in 1:MP.nnodes(ws.mesh)
        q[i, c, k] = 2mod(sin(12.9898i + 78.233c + 37.719k) * 43758.5453, 1) - 1
    end
    copyto!(ws.q, eltype(ws.q).(q))
    MP.fill_halo!(ws)
    return ws
end

"The integrals of the components of H over a mesh, in internal units."
function magnetic_flux(ws)
    m, Np = ws.mesh, MP.nnodes(ws.mesh)
    q = Float64.(Array(ws.q))
    return [sum(sum(MP.mass_matrix(m, k) * q[1:Np, c, k]) for k in 1:MP.nelements(m)) for c in (MP.ncomponents(m) == 3 ? (3,) : (4, 5, 6))]
end

"""
    round_cavity_error(D, stepper; degree) -> (error, workspace)

The error of a mode of a conducting circle or sphere of 1 µm, whose elements are curved and thin along the wall.
"""
function round_cavity_error(D, stepper; degree)
    R, c = 1e-6, ntuple(_ -> 1.1e-6, D)
    scene = Scene(s -> add!(s, Sphere(vacuum; center = c, radius = R)); size = ntuple(_ -> 2.2e-6, D))
    k = besselj_prime_zero(1, 1.8)
    place(x...) = ((x[1:D] .- c) ./ R..., MP.c₀ * x[D+1] / R)
    exact(x...) = D == 2 ? cavity_mode(1, k, place(x...)...) : spherical_cavity_te101(place(x...)...)
    mesh = D == 2 ? moved(circle_to(c, 5R / 6, 0.93R), disk_mesh(center = c, radius = R, rings = 6)) :
                    ball_mesh_3d(center = c, radii = R .* (0.35, 0.6, 0.85, 1.0), subdiv = 2)
    ws = dg_workspace(scene, mesh; degree, stepper)
    D == 2 ? set_fields!(ws, (x, y) -> exact(x, y, 0.0)) : set_fields_3d!(ws, (x, y, z) -> exact(x, y, z, 0.0))
    solve!(ws; tstop = (D == 2 ? 1.0 : 0.5) * R / MP.c₀)
    return (D == 2 ? dg_error : dg3d_error)(ws, exact), ws
end

"Fields without any order in a box, or in a conducting cavity with a curved rod or sphere of ε = 12 inside, on meshes with thin elements."
function noise_in(shape, D; degree)
    u = 1e-6
    if shape === :box
        lines, half = [0.0, 0.5, 0.8, 0.9, 1.0] .* u, [0.0, 0.5, 1.0] .* u
        scene, mesh = Scene(size = ntuple(_ -> u, D)), D == 2 ? lined_mesh(lines, lines) : lined_mesh(lines, half, half)
    else
        c = ntuple(_ -> 1.1u, D)
        scene = Scene(size = ntuple(_ -> 2.2u, D)) do s
            add!(s, Sphere(vacuum; center = c, radius = u))
            add!(s, Sphere(Medium("core"; eps_inf = 12.0); center = c, radius = u / 2))
        end
        mesh = D == 2 ? moved(circle_to(c, 0.75u, 0.87u), disk_mesh(center = c, radius = u, rings = 4)) :
                        ball_mesh_3d(center = c, radii = (0.5u, 0.85u, u), subdiv = 1)
    end
    return set_noise!(dg_workspace(scene, mesh; degree, stepper = LOCAL_STEPS.stepper))
end

"A disk of glass in a round cavity of 1 µm, where one triangle next to the glass is almost folded: an edge leaves the arc at only `angle` degrees."
function squeezed_cavity(angle; degree, stepper)
    u, c = 1e-6, (1.1e-6, 1.1e-6)
    scene = Scene(size = (2.2u, 2.2u)) do s
        add!(s, Sphere(vacuum; center = c, radius = u))
        add!(s, Sphere(Medium("glass"; eps_inf = 2.0); center = c, radius = u / 2))
    end
    mesh = disk_mesh(center = c, radius = u, rings = 4)
    r(v) = round(hypot((mesh.points[v] .- c)...) / u; digits = 6)
    element = mesh.triangles[findfirst(t -> sort(r.([t...])) == [0.5, 0.5, 0.75], mesh.triangles)]
    a, b = (v for v in element if r(v) == 0.5)
    pa, chord = mesh.points[a], mesh.points[b] .- mesh.points[a]
    out = (mesh.points[a] .+ mesh.points[b]) ./ 2 .- c
    along, height = 0.75, tan(π / 12 + deg2rad(angle))                       # each of the twelve arcs leaves its chord at 15 degrees
    top = only(v for v in element if r(v) == 0.75)
    mesh.points[top] = pa .+ along .* chord .+ along * height * hypot(chord...) / hypot(out...) .* out
    return dg_workspace(scene, mesh; degree, stepper)
end

"The matrix that takes the fields of a small curved cavity through one longest step."
function step_matrix(D, degree)
    R, c = 1e-6, ntuple(_ -> 1.1e-6, D)
    scene = Scene(s -> add!(s, Sphere(vacuum; center = c, radius = R)); size = ntuple(_ -> 2.2e-6, D))
    mesh = D == 2 ? moved(circle_to(c, R / 2, 0.8R), disk_mesh(center = c, radius = R, rings = 2)) : ball_mesh_3d(center = c, radii = (0.8R, R), subdiv = 0)
    ws = dg_workspace(scene, mesh; degree, stepper = LOCAL_STEPS.stepper)
    Np, K = MP.nnodes(ws.mesh), MP.nelements(ws.mesh)
    unit = zeros(size(ws.q))
    places = vec(CartesianIndices(unit)[1:Np, :, 1:K])
    matrix = zeros(length(places), length(places))
    for (j, place) in enumerate(places)
        unit[place] = 1
        copyto!(ws.q, unit)
        MP.advance!(ws, ws.steps)
        matrix[:, j] .= Array(ws.q)[places]
        unit[place] = 0
    end
    return matrix, ws
end

"The energy fluxes and scattering parameters in the results of a run."
light(r) = (; (name => (name === :S ? reduce(vcat, map(vec, r.S.S)) : hasproperty(r[name], :flux) ? vec(r[name].flux) : vec(r[name].backward.flux))
               for name in keys(r) if !(name in (:ledger, :probe, :trace)))...)

"The largest difference of two traces of magnets on the same mesh, relative to the change of each quantity in the second one."
function trace_difference(a, b)
    new(t) = [1; findall(>(0), diff(t)) .+ 1]                    # a magnet rests during a few steps of the light
    i, j = new(a.t), new(b.t)
    times = range(0.0, min(a.t[end], b.t[end]), 40)
    largest = 0.0
    for name in keys(b)
        y = getfield(b, name)
        (name === :t || !(y isa AbstractVector{<:Number}) || y == fill(y[1], length(y))) && continue
        difference = interp_trace(a.t[i], getfield(a, name)[i], times) .- interp_trace(b.t[j], y[j], times)
        largest = max(largest, maximum(abs, difference) / maximum(abs, y .- y[1]))
    end
    return largest
end

@testset "5.1 local time steps on DG meshes" begin
    (; stepper) = LOCAL_STEPS
    u = 1e-6

    @testset "5.1-A steps of three lengths keep the order of accuracy" begin
        lines = ([0.0, 0.3, 0.55, 0.75, 0.85, 0.9, 0.95, 1.0] .* u, [0.0, 0.25, 0.5, 0.7, 0.8, 1.0] .* u)
        boxes = ([0.0, 0.5, 0.8, 0.9, 1.0] .* u, [0.0, 0.5, 0.8, 0.9, 1.0] .* u, [0.0, 0.5, 1.0] .* u)
        for (D, degrees, coarse) in ((2, 1:5, lines), (3, 1:3, boxes)), degree in degrees
            errors = map((coarse, halved.(coarse))) do lines
                error, ws = box_mode_error(lined_mesh(lines...), D; degree, stepper)
                @test length(level_counts(ws)) == 3
                @test error < 1.05 * first(box_mode_error(lined_mesh(lines...), D; degree, stepper = RungeKutta()))
                error
            end
            @test log2(errors[1] / errors[2]) > degree + 0.7
        end
    end

    @testset "5.1-B curved elements are as accurate as with Runge–Kutta" begin
        for (D, degrees) in ((2, 1:5), (3, 1:3)), degree in degrees
            error, ws = round_cavity_error(D, stepper; degree)
            @test length(level_counts(ws)) ≥ 2
            @test error < 1.05 * first(round_cavity_error(D, RungeKutta(); degree))
        end
    end

    @testset "5.1-C the energy falls and ∫H stays" begin
        # At the highest degrees a kernel of the CPU once ran twice for every element.
        for (D, degrees, shapes) in ((2, 1:5, (:box, :cavity)), (3, 1:3, (:box, :cavity)), (2, 6:7, (:box,)), (3, 4:5, (:box,))),
            shape in shapes, degree in degrees

            ws = noise_in(shape, D; degree)
            W, Φ = [MP.field_energy(ws)], magnetic_flux(ws)
            for _ in 1:10
                foreach(_ -> step!(ws), 1:40)
                push!(W, MP.field_energy(ws))
            end
            @test all(<(0), diff(W))
            @test maximum(abs, magnetic_flux(ws) .- Φ) < 1e-11           # what leaves an element enters its neighbour
        end
        # The largest factor per step of any field in a small cavity, a field at rest included.
        for (D, degree) in ((2, 1), (2, 2), (2, 3), (3, 1), (2, 4), (2, 5))
            matrix, ws = step_matrix(D, degree)
            @test length(level_counts(ws)) ≥ 2
            @test maximum(abs, eigvals(matrix)) < 1 + 1e-9
        end
    end

    @testset "5.1-D light on gold: films against the exact solution, particles and cells against Runge–Kutta" begin
        gold, glass, cell = gold_cp(), Medium("glass"; eps_inf = 2.25), 0.05e-6
        for (medium, d, across, n, degree, move, bound) in ((glass, 200e-9, (2cell,), (30, 1), 4, plane_to(1, 1.7e-6, 1.63e-6), 1e-5),
                                                            (gold, 50e-9, (cell,), (60, 1), 4, plane_to(1, 1.35e-6, 1.385e-6), 2e-5),
                                                            (gold, 50e-9, (cell, cell), (60, 1, 1), 3, plane_to(1, 1.35e-6, 1.385e-6), 2e-5))
            e = film_errors(medium, d; across, n, degree, stepper, move)
            @test max(e.R, e.T) < bound
            @test e.empty < 1e-10
        end
        # The bounds are for the largest difference of a flux and for the drift of the ledger. The meshes are coarse: Runge–Kutta
        # itself is off by 1 to 40 per cent there.
        guided(D) = (; kwargs...) -> (first(lit_guide(D, :dg; kwargs...)), 200e-15)             # until the pulse has left
        lit(build, D) = (; kwargs...) -> build(D, :dg; kwargs...)
        for (build, bound, energy) in ((dg_cell, 3e-3, 5e-4), (dg_cavity, 1e-2, 1e-4), (dg_cell_3d, 1e-2, 3e-3), (dg_ball, 3e-2, 1e-2),
                                       (lit(lit_cell, 2), 1e-3, 5e-4), (lit(lit_particle, 2), 5e-3, 5e-4), (guided(2), 5e-3, 1e-2))
            ws, tstop = build(; every = 20, LOCAL_STEPS...)
            @test length(level_counts(ws)) ≥ 3
            here, there = solve!(ws; tstop), solve!(first(build(; every = 20, thin = true)); tstop)
            for (name, x) in pairs(light(here))
                name === :behind && continue                 # next to nothing goes there
                y = light(there)[name]
                @test maximum(abs, x .- y) < bound * maximum(abs, y)
            end
            @test drift(here.ledger) < energy
        end
        # Float32 fields.
        single, double = (light(solve!(first(dg_cell(; precision, LOCAL_STEPS...)); tstop = 45e-15)) for precision in (MixedPrecision(), Float64Precision()))
        @test all(maximum(abs, single[name] .- double[name]) < 1e-3 * maximum(abs, double[name]) for name in keys(double))
    end

    @testset "5.1-E energy radiated by a point dipole" begin
        for (size, n, degree, place, axis, half, layer, bound) in (((1.6e-6, 1.6e-6), 16, 4, (0.81e-6, 0.83e-6), :x, 0.3e-6, 0.4e-6, 1e-4),
                                                                   ((1.0e-6, 1.0e-6, 1.0e-6), 10, 2, (0.51e-6, 0.52e-6, 0.49e-6), :z, 0.2e-6, 0.3e-6, 2.5e-3))
            precision = length(size) == 3 ? MixedPrecision() : Float64Precision()
            @test maximum(dipole_flux(size, n, degree, place, axis; half, layer, precision, stepper)) < bound
        end
    end

    @testset "5.1-F magnets that light heats and turns, against Runge–Kutta" begin
        for D in (2, 3)
            heated(; more...) = hot_film(D; more...)
            here, there = (solve!(ws; tstop = 60e-15) for ws in (heated(; stepper), heated()))
            @test trace_difference(here.trace, there.trace) < 5e-3
            @test ledger_drift(here.ledger) < 2e-3
        end
        ws, tstop = lit_ferromagnet(3, :dg; every = 1, temperature = 0, stepper)
        here, there = solve!(ws; tstop), solve!(first(lit_ferromagnet(3, :dg; every = 1, temperature = 0)); tstop)
        @test length(level_counts(ws)) ≥ 2
        @test trace_difference(here.trace, there.trace) < 5e-3
        @test ledger_drift(here.ledger) < 3e-3
    end

    @testset "5.1-G after any step the fields and the memories are the whole state" begin
        for build in (dg_cell, dg_ball, (; kwargs...) -> lit_cell(2, :dg; kwargs...), (; thin, kwargs...) -> noisy_magnet(2, :volume; kwargs...))
            a, b, c = (first(build(; every, LOCAL_STEPS...)) for every in (1, 1, 7))
            own = 1:MP.nelements(a.mesh)+MP.nghosts(a.mesh)       # behind them stand fields for neighbours with other steps
            for _ in 1:15
                foreach(step!, (a, b, c))
                # Nothing that a step leaves in its work arrays may count in the next one.
                fill!(b.res, NaN)
                fill!(view(b.q, :, :, last(own)+1:size(b.q, 3)), NaN)
                fill!(b.steps.sample, NaN)
                b.steps.fresh[], b.steps.reached[] = false, NaN
            end
            @test Array(a.q)[:, :, own] == Array(b.q)[:, :, own] == Array(c.q)[:, :, own]       # and monitors only look
            @test all(same_arrays(x, y) for (x, y) in zip(a.states, b.states))
            @test a.t == b.t == c.t && a.t ≈ 15 * a.mesh.dt
        end
    end

    @testset "5.1-H which steps the elements take" begin
        for (build, D) in ((dg_cell, 2), (dg_ball, 3), ((; kwargs...) -> lit_cell(2, :dg; kwargs...), 2), ((; kwargs...) -> lit_cell(3, :dg; kwargs...), 3))
            ws, _ = build(; LOCAL_STEPS...)
            m, (; level, steps, dt) = ws.mesh, ws.steps.levels
            @test all(dt / 2^l ≤ step * (1 + 1e-9) for (l, step) in zip(level, steps))
            pairs = [(k, f, MP.neighbour(m, k, f)) for k in 1:MP.nelements(m) for f in 1:D+1 if MP.neighbour(m, k, f) > 0]
            @test all(abs(level[k] - level[n]) ≤ 1 for (k, f, n) in pairs)
            m.bloch === nothing || @test all(level[k] == level[n] for (k, f, n) in pairs if MP.is_bloch_face(m, k, f))
            @test MP.time_step(ws) == m.dt == dt
        end
        # Equal elements take equal steps, `levels` limits the number of levels, and an overhead leaves out those that save little.
        scene = Scene(size = (u, u))
        steps_of(mesh, stepper) = level_counts(dg_workspace(scene, mesh; stepper))
        thin = lined_mesh([0.0, 0.5, 0.75, 0.9, 0.95, 0.98, 1.0] .* u, [0.0, 0.5, 1.0] .* u)
        @test steps_of(rectangle_mesh(size = (u, u), n = (4, 4)), stepper) == [32]
        @test length(steps_of(thin, stepper)) ≥ 4
        @test length(steps_of(thin, ADER_LTS(levels = 2, overhead = 0))) == 2
        @test steps_of(thin, ADER_LTS(levels = 1)) == [24]
        @test length(steps_of(thin, ADER_LTS(overhead = 1e6))) == 1
    end

    @testset "5.1-I what ADER_LTS refuses" begin
        @test_throws ArgumentError ADER_LTS(levels = 0)
        @test_throws ArgumentError ADER_LTS(overhead = -1)
        @test_throws ArgumentError noisy_magnet(2, :sheet; stepper)
        gold = Scene(size = (u, u), background = gold_cp())
        @test_throws ArgumentError dg_workspace(gold, rectangle_mesh(size = (u, u), n = (4, 4)); terms = (LinearMaxwell(), DispersivePoles()),
                                                sources = (dg_dipole((0.4u, 0.4u), :x),), stepper)
    end

    @testset "5.1-J triangles that a curved edge almost folds" begin
        # The series divides by the Jacobian at the nodes, which nearly vanishes at such a corner.
        for degree in 3:6, angle in (1.0, 0.2)
            ws = set_noise!(squeezed_cavity(angle; degree, stepper))
            W = [MP.field_energy(ws)]
            for _ in 1:4
                foreach(_ -> step!(ws), 1:200)
                push!(W, MP.field_energy(ws))
            end
            @test all(<(0), diff(W))
        end
    end
end
