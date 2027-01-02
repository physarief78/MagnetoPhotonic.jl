# Checks 5.2-A to 5.2-H: meshes that follow the fields (RefinementPolicy). Some of them change the mesh by hand, at random and more
# than any field would.

"A policy that never changes the mesh itself."
const BY_HAND = RefinementPolicy(every = 10^9, amplitude = 1.0)
"A tenth of the elements, others in each round, to be halved one to three times."
some_of_them(round) = k -> mod(1e4 * sin(7.77k + round), 1) < 0.1 ? 1 + k % 3 : 0

"Halve element k of the present mesh `times(k)` times, with those beside it that have to follow."
function split!(ws, times)
    r = ws.refinement
    MP.split_leaves!(r.tree, r.leaves, times.(eachindex(r.leaves)))
    MP.change_mesh!(ws, r, MP.present_leaves(r.tree))
    return ws
end

"Go back to the first mesh, as far as monitors allow it."
function join_all!(ws)
    r = ws.refinement
    MP.join_leaves!(r.tree, r.leaves, zero(r.leaves), 1, 1, e -> MP.merges_recorded(r, e))
    MP.change_mesh!(ws, r, MP.present_leaves(r.tree))
    return ws
end

"The largest distance between two nodes that face each other, in units of the period along a periodic axis."
function largest_gap(m, size)
    x, stride, Nfp = MP.coordinates(m), MP.ncomponents(m) * m.npad, MP.nface_nodes(m.ref)
    apart(a, d) = m.periodic[a] ? min(abs(d), abs(abs(d) - size[a])) : abs(d)
    return maximum(CartesianIndices(m.exterior)) do I
        e, k = m.exterior[I], I[2]
        e > 0 || return 0.0
        i, f = mod1(I[1], Nfp), cld(I[1], Nfp)
        maximum(a -> apart(a, x[a][m.ref.face_nodes[i, f], k] - x[a][mod1(e, stride), cld(e, stride)]), eachindex(x))
    end
end

"The volume of each medium."
volumes(m) = [sum(k -> m.medium[k] == i ? sum(MP.mass_matrix(m, k)) : 0.0, 1:MP.nelements(m)) for i in eachindex(m.media)]

"The present mesh of a workspace, made anew from the corners of its elements."
function made_anew(ws, periodic)
    r = ws.refinement
    points, number = empty(r.first_mesh.mesh.points), Dict{Any,Int}()
    corner(p) = get!(() -> length(push!(points, p)), number, round.(p .* 1e15))
    cells = [map(corner, r.tree.nodes[e].places) for e in r.leaves]
    settings = NodalDGTD(; mesh = typeof(r.first_mesh.mesh)(points, cells), degree = r.mesh.ref.N)
    return MP.first_dg_mesh(ws.model.scene, settings, ws.units, BACKEND, periodic)
end

"All fields at two points in each element of the first mesh."
function fields_at_points(ws)
    r, q, D, K = ws.refinement, Float64.(Array(ws.q)), MP.dimension(ws), MP.nelements(ws.refinement.mesh)
    number, Np = Dict(e => k for (k, e) in enumerate(r.leaves)), MP.nnodes(ws.mesh)
    places = D == 2 ? ((0.2, 0.3, 0.5), (0.1, 0.85, 0.05)) : ((0.1, 0.2, 0.3, 0.4), (0.7, 0.05, 0.15, 0.1))
    return [begin
                e, λ = MP.leaf_at(r.tree, root, place)
                φ = vec(MP.basis_at(ws.mesh.ref, reduce(hcat, λ)))
                [φ' * q[1:Np, c, number[e] + copy * K] for c in axes(q, 2), copy in 0:MP.ncopies(ws.mesh)-1]
            end for root in 1:r.tree.roots, place in places]
end
far_apart(a, b) = maximum(maximum.(x -> abs(x), a .- b)) / maximum(maximum.(abs, a))

"What the ledger of a workspace finds now: the stored energy of each term, and the sum with all that was dissipated, both over the stored energy at the time `before`."
function energies(ws, before = nothing)
    ws.steps.reached[] = NaN                                      # the plain fields, as after a change of the mesh
    MP.forget_sample!(ws)
    found = [MP.energetics(m, ws) for m in ws.monitors.ledger.meters]
    scale = something(before, sum(e -> e.stored, found))
    return [e.stored for e in found] ./ scale, sum(e -> e.stored + e.dissipated, found) / scale, scale
end

"The spectra of the surfaces in the results of a run, by name."
spectra(r) = Dict(name => vec(hasproperty(x, :flux) ? x.flux : hasproperty(x, :backward) ? x.backward.flux : x.intensity)
                  for (name, x) in pairs(r) if !(name in (:ledger, :probe)))
spectrum_error(a, b) = maximum(name -> maximum(abs, a[name] .- b[name]) / maximum(abs, b[name]), keys(b))

"The error of a pulse at the end of a strip of length L that is periodic across it, and the workspace. The first mesh has squares or cubes with sides h."
function strip_error(D, h, L, tolerance; degree, kwargs...)
    u, w, c = 1e-6, 3h, MP.c₀
    pulse(x, t) = (s = (x - 2.5u - c * t); exp(-(s / 0.6u)^2) * cos(2π * s / 0.8u))
    scene = Scene(size = (L, ntuple(_ -> w, D - 1)...))
    mesh = uniform_mesh(scene.size, (round(Int, L / h), ntuple(_ -> 3, D - 1)...))
    ws = dg_workspace(scene, mesh; degree, boundaries = (Periodic((:y, :z)[1:D-1]...),), stepper = ADER_LTS(),
                      refinement = tolerance === nothing ? nothing : RefinementPolicy(; tolerance, kwargs...))
    along_z(r...) = (0.0, 0.0, pulse(r[1], 0.0) / MP.Z₀)
    set_initial_field!(ws, (r...) -> (0.0, pulse(r[1], 0.0), 0.0); H = along_z)
    solve!(ws; tstop = (L - 5u) / c)
    exact(x...) = D == 2 ? (0.0, pulse(x[1], x[3]) / MP.Z₀, pulse(x[1], x[3]) / MP.Z₀) :
                           (0.0, pulse(x[1], x[4]) / MP.Z₀, 0.0, 0.0, 0.0, pulse(x[1], x[4]) / MP.Z₀)
    return (D == 2 ? dg_error : dg3d_error)(ws, exact), ws
end
sizes_of(ws) = [x.elements for x in ws.refinement.history]

"A term without any effect that fails when it is put on the mesh the second time."
struct FailsLater <: MP.AbstractTerm
    calls::Base.RefValue{Int}
end
struct FailsLaterState end
MP.validate_term(::FailsLater, model, ::MP.AbstractDGMesh) = nothing
MP.supports_dg(::FailsLater) = true
MP.supports_refinement(::FailsLater) = true
MP.acts_on(::FailsLater) = ()
function MP.instantiate_term(t::FailsLater, ::MP.AbstractDGMesh, ctx)
    (t.calls[] += 1) == 2 && error("no memory left")
    return FailsLaterState()
end
MP.runs_at(::FailsLaterState, phase) = false

@testset "5.2 meshes that follow the fields" begin
    u, stepper = 1e-6, ADER_LTS(overhead = 0)

    @testset "5.2-A the halves of the elements fit together" begin
        core = Medium("core"; eps_inf = 12.0)
        for D in (2, 3)
            # Straight elements between periodic walls: the same mesh as from the corners of its elements.
            size = (1.0u, 0.75u, 0.75u)[1:D]
            box = Scene(s -> add!(s, Box(core; from = (0.25u, -u, -u)[1:D], to = (0.5u, 2u, 2u)[1:D])); size)
            ws = dg_workspace(box, uniform_mesh(size, (4, 3, 3)[1:D]); degree = 2, boundaries = (Periodic((:y, :z)[1:D-1]...),), stepper, refinement = BY_HAND)
            first_mesh, periodic = ws.mesh, (false, true, true)[1:D]
            for round in 1:3
                split!(ws, some_of_them(round))
                anew = made_anew(ws, periodic)
                @test ws.mesh.exterior == anew.exterior && ws.mesh.medium == anew.medium
                @test all(x ≈ y for (x, y) in zip(MP.element_arrays(ws.mesh), MP.element_arrays(anew)))
            end
            join_all!(ws)
            @test ws.mesh.exterior == first_mesh.exterior && all(x ≈ y for (x, y) in zip(MP.coordinates(ws.mesh), MP.coordinates(first_mesh)))

            # Curved elements at a wall and between two media keep the shape of the first mesh.
            c = ntuple(_ -> 1.1u, D)
            scene = Scene(s -> (add!(s, Sphere(vacuum; center = c, radius = u)); add!(s, Sphere(core; center = c, radius = u / 2))); size = 2 .* c)
            mesh = D == 2 ? disk_mesh(center = c, radius = u, rings = 4) : ball_mesh_3d(center = c, radii = (0.5u, 0.8u, u), subdiv = 1)
            ws = dg_workspace(scene, mesh; degree = 3, stepper, refinement = BY_HAND)
            first_mesh = ws.mesh
            for round in 1:3
                split!(ws, some_of_them(round))
                @test largest_gap(ws.mesh, scene.size) < 1e-12
                @test volumes(ws.mesh) ≈ volumes(first_mesh) rtol = 1e-6             # the solver integrates 1/J of curved elements nearly
            end
            @test length(ws.mesh.curved) > length(first_mesh.curved)
            join_all!(ws)
            @test ws.mesh.exterior == first_mesh.exterior && all(x ≈ y for (x, y) in zip(MP.coordinates(ws.mesh), MP.coordinates(first_mesh)))
        end
        # Two elements along a periodic axis would share two edges.
        @test_throws ArgumentError dg_workspace(Scene(size = (u, u)), rectangle_mesh(size = (u, u), n = (4, 2)); boundaries = (Periodic(:y),), stepper, refinement = BY_HAND)
    end

    @testset "5.2-B splitting changes no field, and joining adds no energy" begin
        for (build, steps) in ((dg_cell, 260), (dg_ball, 60), ((; more...) -> lit_cell(2, :dg; more...), 150), ((; more...) -> lit_particle(2, :dg; more...), 160))
            ws, _ = build(; stepper, refinement = BY_HAND)
            foreach(_ -> step!(ws), 1:steps)
            fields, (stored, total, scale) = fields_at_points(ws), energies(ws)
            surfaces = spectra(solve!(ws; tstop = 0.0))
            foreach(round -> split!(ws, some_of_them(round)), 1:2)
            @test far_apart(fields, fields_at_points(ws)) < 1e-11
            parts, sum_of_all = energies(ws, scale)
            @test parts ≈ stored rtol = isempty(ws.mesh.curved) ? 1e-10 : 1e-6       # the solver integrates over curved elements only nearly
            @test sum_of_all ≈ total atol = 1e-10
            @test spectrum_error(spectra(solve!(ws; tstop = 0.0)), surfaces) < 1e-11
            join_all!(ws)
            @test far_apart(fields, fields_at_points(ws)) < 1e-11
            @test energies(ws, scale)[2] ≈ total atol = 1e-10

            # Fields without any order lose energy, the ledger finds it, and ∫H keeps its value.
            split!(ws, some_of_them(3))
            set_noise!(ws)
            (stored, total, scale), flux = energies(ws), magnetic_flux(ws)
            join_all!(ws)
            parts, sum_of_all = energies(ws, scale)
            @test parts[1] < 0.99 * stored[1]
            @test sum_of_all ≈ total atol = 1e-10
            @test maximum(abs, magnetic_flux(ws) .- flux) < 1e-10 * maximum(abs, volumes(ws.mesh))
        end
    end

    @testset "5.2-C the small elements travel with a pulse, whose error is about the tolerance" begin
        @test first(strip_error(2, u, 15u, nothing; degree = 4)) > 0.5                 # the first mesh cannot carry the pulse
        for tolerance in (1e-2, 2e-3)
            error, ws = strip_error(2, u, 15u, tolerance; degree = 4, halvings = 4)
            sizes = sizes_of(ws)
            @test error < 2tolerance
            @test length(sizes) > 10 && maximum(sizes[end÷2:end]) < 1.5 * maximum(sizes[1:end÷2]) # and leaves nothing behind
        end
        error, ws = strip_error(3, u, 6.5u, 5e-2; degree = 4, halvings = 3)
        @test error < 0.1 && maximum(sizes_of(ws)) > 5 * ws.refinement.tree.roots
    end

    @testset "5.2-D light on metals, against converged results" begin
        # Those come from tolerances of 1e-3 at degree 5 and 6 with up to seven halvings, in 3D from 2e-2 at degree 4 with two.
        lit(build) = (; more...) -> build(2, :dg; more...)
        for (build, tolerance, halvings, bound, exact) in (
                (dg_cell, 3e-2, 3, 6e-3, (r = [-1.19482e-38, -1.34324e-39], t = [4.10946e-38, 2.81755e-38])),
                (lit(lit_cell), 3e-2, 3, 5e-3, (r = [-2.01617e-39, -3.30038e-39], t = [1.40152e-38, 3.11529e-38])),
                (lit(lit_particle), 1e-2, 4, 1.2e-2, (far = [7.84246e-39, 6.97589e-39], absorbed = [-4.62910e-40, -2.22915e-40])),
                (dg_ball, 2e-1, 2, 0.12, (f = [2.812e-45, 1.686e-45],)))
            (fixed, _), (changing, tstop) = (build(; every = 5, stepper, refinement) for refinement in (nothing, RefinementPolicy(; tolerance, halvings, amplitude = 1.0)))
            there, here = solve!(fixed; tstop), solve!(changing; tstop)
            error(r) = maximum(name -> maximum(abs, spectra(r)[name] .- exact[name]) / maximum(abs, exact[name]), keys(exact))
            @test error(here) < bound < error(there) / 2
            @test drift(here.ledger) < drift(there.ledger) / 5
        end
    end

    @testset "5.2-E after any step and any change the fields and the memories are the whole state" begin
        policy(tolerance, halvings) = RefinementPolicy(; tolerance, halvings, every = 3, amplitude = 1.0)
        for (build, refinement, start, steps) in ((dg_cell, policy(3e-2, 3), 20e-15, 160), (dg_ball, policy(3e-1, 2), 17.5e-15, 40))
            a, b, c = (first(build(; every, stepper, refinement)) for every in (1, 1, 7))
            foreach(ws -> solve!(ws; tstop = start), (a, b, c))
            for _ in 1:steps
                foreach(step!, (a, b, c))
                fill!(b.res, NaN)                                 # nothing that a step leaves in its work arrays may count in the next one
                fill!(view(b.q, :, :, MP.nelements(b.mesh)+MP.nghosts(b.mesh)+1:size(b.q, 3)), NaN)
                b.steps.fresh[], b.steps.reached[] = false, NaN
            end
            own = 1:MP.nelements(a.mesh)+MP.nghosts(a.mesh)
            @test count(x -> x.n > a.n - steps, a.refinement.history) ≥ 3
            @test a.refinement.leaves == b.refinement.leaves == c.refinement.leaves
            @test Array(a.q)[:, :, own] == Array(b.q)[:, :, own] == Array(c.q)[:, :, own]        # and monitors only look
            @test all(same_arrays(x, y) for (x, y) in zip(a.states, b.states))
            @test a.t == b.t == c.t && a.n == b.n == c.n
        end
        # A run in parts, between changes and at odd steps, gives the bits of a run in one go.
        whole, parts = (first(dg_cell(; stepper, refinement = policy(3e-2, 3))) for _ in 1:2)
        solve!(whole; tstop = 23e-15)
        foreach(tstop -> solve!(parts; tstop), (3.21e-15, 18e-15, 18.02e-15, 21.7e-15, 23e-15))
        @test Array(whole.q) == Array(parts.q) && length(whole.refinement.history) > 10
    end

    @testset "5.2-F the mesh stays within its limits, and an error leaves it as it was" begin
        # No more elements than allowed, with one warning, and more tolerance while there is no room.
        few = RefinementPolicy(tolerance = 1e-3, amplitude = 1.0, max_elements = 400)
        ws, tstop = dg_cell(; stepper, refinement = few)
        @test_logs (:warn, r"cannot have as many elements") match_mode = :any solve!(ws; tstop = tstop / 2)
        @test 240 < maximum(sizes_of(ws)) ≤ 400 && ws.refinement.slack > 1
        # The memory of two meshes at once: what an element is said to take is near the truth.
        r = ws.refinement
        taken = MP.held_bytes((ws.q, ws.res, ws.steps, ws.states, Tuple(ws.monitors)))
        @test 0.6 < sum(e -> r.bytes[r.tree.nodes[e].root], r.leaves) / taken < 1.6
        ws, tstop = dg_cell(; stepper, refinement = RefinementPolicy(tolerance = 1e-2, amplitude = 1.0))
        ws.refinement.memory = 2.2 * sum(ws.refinement.bytes)
        solve!(ws; tstop = tstop / 2)
        r = ws.refinement
        weight(leaves) = sum(e -> r.bytes[r.tree.nodes[e].root], leaves)
        @test length(r.history) ≥ 1 && 2weight(r.leaves) < 1.3 * r.memory

        # A term that cannot be made on the next mesh stops the run, but not the workspace.
        failing = FailsLater(Ref(0))
        scene, mesh = Scene(size = (4u, u)), rectangle_mesh(size = (4u, u), n = (8, 2))
        ws = dg_workspace(scene, mesh; terms = (LinearMaxwell(), failing), stepper, refinement = BY_HAND)
        set_initial_field!(ws, (x, y) -> (0.0, exp(-((x - 2u) / 0.4u)^2), 0.0))
        step!(ws)
        q, leaves = copy(Array(ws.q)), copy(ws.refinement.leaves)
        r = ws.refinement
        eager = MP.Refinement((name === :policy ? RefinementPolicy(tolerance = 1e-5, every = 1, amplitude = 1.0) : getfield(r, name) for name in fieldnames(typeof(r)))...)
        state(r) = (r.looks, copy(r.own), copy(r.peaks), r.slack, r.amplitude, ws.steps.fresh[], ws.steps.reached[])
        tree_state(t) = (copy(t.nodes), copy(t.child), copy(t.leaf), copy(t.middle), copy(t.uses), copy(t.cut))
        previous, topology = state(eager), tree_state(eager.tree)
        @test_throws ErrorException MP.refine!(ws, eager)
        @test Array(ws.q) == q && MP.present_leaves(r.tree) == leaves && isempty(r.history)
        @test isequal(state(eager), previous)
        @test tree_state(eager.tree) == topology
        step!(ws)
        @test all(isfinite, Array(ws.q))
        @test MP.refine!(ws, eager) && MP.nelements(ws.mesh) > 32
        @test eager.looks == previous[1] + 1

        # The requested 8 × 2^10 descendants cannot fit. Do not retain even a single rejected branch.
        small = rectangle_mesh(size = (u, u), n = (2, 2))
        policy = RefinementPolicy(tolerance = 1e-5, halvings = 5, max_elements = 8)
        ws = dg_workspace(Scene(size = (u, u)), small; degree = 2, stepper, refinement = policy)
        r = ws.refinement
        topology = tree_state(r.tree)
        @test isnothing(MP.next_leaves!(r, ones(8), ones(8), 2, 2, false))
        @test tree_state(r.tree) == topology && r.slack > 1
        @test_throws ArgumentError MP.next_leaves!(r, fill(NaN, 8), ones(8), 2, 2, true)

        # Cap the requested depth before converting an overflowing estimate to Int.
        tiny = RefinementPolicy(tolerance = 1e-320, max_elements = 8)
        ws = dg_workspace(Scene(size = (u, u)), small; degree = 2, stepper, refinement = tiny)
        @test isnothing(MP.next_leaves!(ws.refinement, ones(8), ones(8), 2, 2, false))
        @test isfinite(ws.refinement.slack)

        # At degree 4 one bisection fits the cap of 9 but forces another one across the common edge.
        ws = dg_workspace(Scene(size = (u, u)), small; degree = 4, stepper, refinement = RefinementPolicy(max_elements = 9))
        r = ws.refinement
        estimate = [0.011; zeros(7)]
        @test isnothing(MP.next_leaves!(r, estimate, estimate, 2, 4, false))
        @test tree_state(r.tree) == topology

        # Even a smaller mesh has to coexist with the current one during the transfer.
        ws = dg_workspace(Scene(size = (u, u)), small; degree = 2, stepper, refinement = BY_HAND)
        split!(ws, _ -> 2)
        r = ws.refinement
        topology = tree_state(r.tree)
        r.memory = 0
        quiet = zeros(length(r.leaves))
        @test_logs (:warn, r"both meshes") @test isnothing(MP.next_leaves!(r, quiet, quiet, 2, 2, true))
        @test tree_state(r.tree) == topology
        r.memory = Inf
        @test length(MP.next_leaves!(r, quiet, quiet, 2, 2, true)) == 8
    end

    @testset "5.2-G when the mesh changes" begin
        # Not while nothing happens, for an initial field at once but only around it, and back when the light is gone.
        scene = Scene(size = (4u, 4u))
        build(boundaries, refinement; more...) = dg_workspace(scene, rectangle_mesh(size = (4u, 4u), n = (8, 8)); boundaries, stepper = ADER_LTS(), refinement, more...)
        policy = RefinementPolicy(tolerance = 3e-3)
        dark = build((), policy)
        foreach(_ -> step!(dark), 1:50)
        @test isempty(dark.refinement.history)
        ws = build((CPML(thickness = u),), policy)
        flash(x, y) = exp(-((x - 2u)^2 + (y - 2u)^2) / (0.15u)^2)
        set_initial_field!(ws, (x, y) -> (0.0, 0.0, 0.0); H = (x, y) -> (0.0, 0.0, flash(x, y)))
        (; tree, leaves, history) = ws.refinement
        away(e) = hypot((reduce(.+, tree.nodes[e].places) ./ 3 .- 2u)...)
        @test ws.refinement.amplitude ≈ MP.internal(ws.units, 1.0, MP.MagneticField())
        @test first(history).n == 0 && MP.nelements(ws.mesh) > 200
        @test all(e -> tree.nodes[e].splits == 0 || away(e) < 1.1u, leaves)
        exact, field = [flash(MP.si(ws.units, a, MP.Length()), MP.si(ws.units, b, MP.Length())) for (a, b) in zip(ws.mesh.x, ws.mesh.y)], MP.fields(ws)
        @test maximum(abs, field.H.z .- exact) < 1e-9                 # the initial field itself, on the small elements
        solve!(ws; tstop = 60e-15)
        @test MP.nelements(ws.mesh) == 128
        # A trace stays at its place.
        r = solve!(build((), policy; monitors = (a = FieldTrace(position = (1.234u, 0.777u), component = :Ey), b = FieldTrace(position = (u, u), component = :Hz))); tstop = 1e-15)
        @test all(isapprox.(r.a.position, (1.234u, 0.777u))) && all(isapprox.(r.b.position, (u, u)))
    end

    @testset "FieldTrace placement on fixed and changing meshes" begin
        scene = Scene(size = (2u, 2u))
        small = rectangle_mesh(size = (u, u), n = (2, 2))
        probe(x) = (; trace = FieldTrace(position = (x, 0.5u), component = :Ey, capacity = 2))
        for x in (NaN, Inf, -0.1u, 2.1u)
            monitors = probe(x)
            @test_throws ArgumentError dg_workspace(scene, small; degree = 2, monitors)
            @test_throws ArgumentError dg_workspace(scene, small; degree = 2, monitors, stepper, refinement = BY_HAND)
            @test_throws ArgumentError discretize(MaxwellModel(scene; terms = (LinearMaxwell(),), monitors), YeeFDTD(dx = u / 4); backend = BACKEND, verbose = false)
        end
        # Inside the scene but outside the actual mesh.
        @test_throws ArgumentError dg_workspace(scene, small; degree = 2, monitors = probe(1.5u), stepper, refinement = BY_HAND)
        for x in (0.0, 0.5u + 1e-8u, u)
            ws = dg_workspace(scene, small; degree = 2, monitors = probe(x), stepper, refinement = BY_HAND)
            @test first(results(ws).trace.position) ≈ x rtol = 1e-12
        end
        # A position computed on the edge of the scene may miss it by rounding.
        for x in (-1e-22, nextfloat(u, 3)),
            solver in (NodalDGTD(mesh = small, degree = 2), NodalDGTD(; mesh = small, degree = 2, stepper, refinement = BY_HAND), YeeFDTD(dx = u / 4))
            ws = discretize(MaxwellModel(Scene(size = (u, u)); terms = (LinearMaxwell(),), monitors = probe(x)), solver; backend = BACKEND, verbose = false)
            @test first(results(ws).trace.position) ≈ x atol = 1e-12u
        end

        # A point in the large triangle has more than 200 other centroids closer to it.
        patch = rectangle_mesh(size = (0.1u, 0.1u), n = (11, 10))
        points = [patch.points; [(0.2u, 0.0), (2u, 0.0), (0.2u, 2u)]]
        mesh = TriangleMesh(points, [patch.triangles; Tuple(length(points)-2:length(points))])
        monitors = (; trace = FieldTrace(position = (0.21u, 0.02u), component = :Ey, capacity = 2))
        ws = dg_workspace(scene, mesh; degree = 2, monitors, stepper, refinement = BY_HAND)
        @test results(ws).trace.element == length(mesh.triangles)
    end

    @testset "5.2-H what a RefinementPolicy refuses" begin
        for bad in ((; tolerance = 0), (; tolerance = 1.0), (; halvings = 0), (; halvings = 9), (; every = 0), (; amplitude = -1.0), (; max_elements = 0))
            @test_throws ArgumentError RefinementPolicy(; bad...)
        end
        scene, mesh = Scene(size = (2u, 2u)), rectangle_mesh(size = (2u, 2u), n = (4, 4))
        build(; stepper = ADER_LTS(), refinement = RefinementPolicy(), more...) = dg_workspace(scene, mesh; stepper, refinement, more...)
        @test build() isa MP.DGWorkspace
        @test_throws ArgumentError build(stepper = RungeKutta())
        @test_throws ArgumentError build(refinement = 1e-3)
        @test_throws ArgumentError build(refinement = RefinementPolicy(max_elements = 31))
        @test_throws ArgumentError build(film = VolumetricFilm())
        @test_throws ArgumentError build(sources = (dg_dipole((0.7u, 0.6u), :x),))              # needs an amplitude
        @test build(sources = (dg_dipole((0.7u, 0.6u), :x),), refinement = RefinementPolicy(amplitude = 1.0)) isa MP.DGWorkspace
        @test_throws ArgumentError noisy_magnet(2, :volume; stepper = ADER_LTS(), refinement = RefinementPolicy(amplitude = 1.0))
        guide = lit_guide(2, :dg; stepper = ADER_LTS(), thin = true)
        @test_throws ArgumentError discretize(first(guide).model, MP.with_mesh(NodalDGTD(; mesh, stepper = ADER_LTS(), refinement = RefinementPolicy()), first(guide).mesh.mesh);
                                              backend = BACKEND, verbose = false)
    end
end
