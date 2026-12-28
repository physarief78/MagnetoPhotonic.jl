# Stop 4.1: the heat and the magnetization of a ferrimagnet under light (`FourTemperatureLLB`), on
# the Yee grid and on DG meshes.

"No external field and no heat bath."
const ALONE = ((0.0, 0.0, 0.0), (nothing, nothing))

"A pulse of the energy density U (J/m³) with a FWHM of 67 fs, as the absorbed power at the time t (s)."
heating(U; fwhm = 67e-15, t₀ = 334e-15) = (σ = fwhm / sqrt(8log(2)); t -> U / (σ * sqrt(2π)) * exp(-((t - t₀) / σ)^2 / 2))

"A cell of the magnet `g` with the equilibrium of its table at 300 K, along `sign_` times the easy axis."
function cell_at_rest(g, table, sign_)
    m = ntuple(i -> (sign_ * MP.equilibrium(table, i, 300.0), 0.0, 1e-4), 2)
    return MP.MagnetCell(300.0, 300.0, (300.0, 300.0), m, 0.0, 0.0, 0.0)
end

"""
    heat_ratio(ws, name; across) -> (ratio, fields of the magnet)

Follow a pulse for 10 fs: the energy (J) that the cells of the magnet have taken, over that which the ledger has seen
the term `name` dissipate in a scene of the width `across` (m) along the axes it lacks.
"""
function heat_ratio(ws, name; across)
    foreach(_ -> step!(ws), 1:20ceil(Int, 0.5e-15 / MP.si(ws.units, MP.time_step(ws), MP.Time())))
    r = results(ws).ledger
    f = fields(magnetic_state(ws))
    return sum(f.volume .* f.absorbed) / (r.dissipated[end, findfirst(==(name), string.(r.terms))] * across), f
end

"A scene with a box of `medium` between the corners `from` and `to` (m), and a state of random cells of the `width` (m) along the axis `easy_axis`."
function random_magnet(medium, size, from, to, width, easy_axis)
    scene = Scene(s -> add!(s, Box(medium; from, to)); size)
    grid = MP.MagneticCells(scene, medium, width, (false, false, false))
    value(n) = 2MP.philox(UInt32.((n, 0, 0, 0)), UInt32.((5, 0)))[1] / 2.0^32 - 1
    cells = [MP.MagnetCell(300.0, 300.0, (300.0, 300.0), ((value(n), 0.0, 0.0), (0.0, 0.0, 0.0)), 0.0, 0.0, 0.0) for n in 1:length(grid)]
    return scene, MP.MagneticState(medium, Ferrimagnet(), easy_axis, grid, collect(1:length(grid)), fill(1.0, length(grid)), cells, UInt64(1), 0.0, 0)
end

"""
    turning_elements(scene, magnetization, settings) -> (; turn, mass, x)

The elements or film elements of a mesh that turn their currents: `turn(i, J)` is the N × 3 matrix G of element i for the
currents J(n) at its nodes n, `mass(i)` its mass matrix (internal units) and `x(i, n)` the position (m) of a node.
"""
function turning_elements(scene, magnetization, settings)
    model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(; magnetization)))
    ws = discretize(model, settings; backend = BACKEND, verbose = false)
    m, film = ws.mesh, MP.film_part(ws.states)
    if film === nothing
        s = only(s for s in ws.states if s isa Union{MP.DispersivePolesDGState,MP.DispersivePolesDG3DState})
        gyration, items, medium, x = s.gyration, Int.(Array(s.elements)), Int.(Array(s.medium)), MP.coordinates(m)
        mass, shift, Np = i -> MP.mass_matrix(m, items[i]), 0, MP.nnodes(m)
    else
        gyration, items, medium, x = film.gyration, 1:length(m.film), m.film.medium, MP.film_positions(m)
        mass, shift, Np = i -> m.film.area[i] * m.film.thickness[i] * m.film.ref.mass, m.film.axis - 1, size(x[1], 1)
    end
    g = MP.Adapt.adapt(Array, gyration isa MP.TurnedCurrents ? gyration.gyration : gyration)
    function turn(i, J)                                                       # in the frame of the film and back
        padded(n) = n ≤ Np ? ntuple(c -> J(n)[mod1(c + shift, 3)], 3) : (0.0, 0.0, 0.0)
        G = MP.turning(g, 1, medium[i], i, padded, Val(size(g.to_points, 1)))
        return [G[n, mod1(c - shift, 3)] for n in 1:Np, c in 1:3] ./ maximum(g.rate)
    end
    return (; turn, mass, x = (i, n) -> map(x -> x[n, items[i]] * 1e-6, x), nodes = Np, count = length(items))
end

@testset "4.1 heat and magnetization of a ferrimagnet" begin
    g = Ferrimagnet()
    table = MP.equilibrium_table(g)
    @testset "4.1-D the magnet against version 0.3.0" begin
        # Temperatures and magnetizations of the code of version 0.3.0 after a pulse of 67 fs in steps
        # of 0.05 fs and 2 ps of cooling in steps of 0.1 fs, without the anisotropy energy.
        reference = ((4e8, 1.0, true, (459.5682879, 454.501637, -0.9899711626, 0.9518101288, -1.0)),
                     (1.5e8, -1.0, true, (359.4472514, 358.2510582, -0.9899999982, 0.9679762224, 1.0)),
                     (4e8, 1.0, false, (459.5682879, 454.501637, 0.9850195626, -0.8621294382, 0.0)),
                     (1.2e9, -1.0, true, (801.5758146, 752.2449045, 0.4661360705, -0.02828487841, 1.0)))
        for (U, sign_, switching, old) in reference
            h = Ferrimagnet(; anisotropy = (0.0, 0.0), switching)
            c, p = cell_at_rest(h, table, sign_), heating(U)
            for window in 1:2005, _ in 1:8
                c = MP.next_cell(h, table, c, p((window - 0.5) * 0.4e-15), ALONE..., 0.05e-15)
            end
            for _ in 1:20000
                c = MP.next_cell(h, table, c, 0.0, ALONE..., 1e-16)
            end
            # That version turned m in explicit steps, and close to full order it slowed the turning together with the growth. The difference is
            # 3e-7 at most, a fortieth of the error of these steps, and falls with them.
            new = (c.Te, c.Tl, c.m[1][1], c.m[2][1], c.sense)
            @test all(abs.(new .- old) .≤ (5e-8, 5e-8, 5e-7, 5e-7, 0.0) .* max.(1.0, abs.(old)))
        end
    end

    @testset "4.1-E heat is conserved, and the steps converge" begin
        for h in (g, Ferrimagnet(switching = false), Ferrimagnet(anisotropy = (2e5, 1e5)))
            c = c₀ = MP.first_cell(h, table, :up, 1, UInt64(1))
            p = heating(1.2e9; t₀ = 150e-15)
            for s in 1:5000
                c = MP.next_cell(h, table, c, p((s - 0.5) * 1e-16), ALONE..., 1e-16)
            end
            @test abs(MP.heat_balance(h, c) - MP.heat_balance(h, c₀)) < 1e-11 * c.absorbed
            @test c.absorbed ≈ 1.2e9 rtol = 1e-6
        end
        # First order in the step: 0.1 fs, the default, is within 0.02 % in m and 0.1 K.
        ends = map((2e-16, 1e-16, 0.5e-16, 0.25e-16)) do step
            s = MagneticState()
            evolve!(s, 0.8e-12; power = heating(4e8), step)
            s.cells[1]
        end
        value(c) = [c.Te, c.Tl, c.m[1][1], c.m[2][1]]
        @test all(abs.(value(ends[2]) .- value(ends[4])) .< [0.1, 0.1, 2e-4, 2e-4])
        # In the dark a magnet stays at rest, and it cools down to the ambient temperature.
        s = MagneticState(initial = :down)
        r = evolve!(s, 1e-12; every = 0.1e-12)
        @test length(r.t) == 11 && r.t[end] ≈ 1e-12
        @test all(≈(300.0), r.Te)
        @test r.m_TM[end] ≈ -0.99 atol = 1e-6
        evolve!(s, 1e-12; power = t -> 1e20 * (t < 1e-13), step = 1e-15)
        @test s.cells[1].absorbed ≈ 1e7 rtol = 1e-9
        evolve!(s, 400e-12; step = 5e-15)
        @test s.cells[1].Te ≈ 300 atol = 0.01
        @test s.cells[1].lost ≈ s.cells[1].absorbed rtol = 1e-2
        # The pulse of 4e8 J/m³ switches the magnet, unless the rule is off.
        for (switching, sign_) in ((true, -1), (false, 1))
            s = MagneticState(Ferrimagnet(; switching))
            evolve!(s, 8e-12; power = heating(4e8))
            f = fields(s)
            @test sign_ * f.m_TM[1] > 0.98 && sign_ * f.m_RE[1] < -0.95 && sign_ * f.m[1] > 0.98
        end
    end

    @testset "4.1-F random numbers and the thermal field" begin
        word(s) = Tuple(parse.(UInt32, split(s); base = 16))
        # The known answers of Philox4x32-10 (Salmon et al., SC11).
        for (counter, key, answer) in (("0 0 0 0", "0 0", "6627e8d5 e169c58d bc57ac4c 9b00dbd8"),
                                       ("ffffffff ffffffff ffffffff ffffffff", "ffffffff ffffffff", "408f276d 41c83b0e a20bc7c6 6d5451fd"),
                                       ("243f6a88 85a308d3 13198a2e 03707344", "a4093822 299f31d0", "d16cfe09 94fdcceb 5001e420 24126ea1"))
            @test MP.philox(word(counter), word(key)) == word(answer)
        end
        x = [MP.normals(UInt64(7), c, s)[i] for i in 1:6, c in 1:100, s in 1:500]
        moment(n) = sum(x .^ n) / length(x)
        @test abs(moment(1)) < 0.01
        @test moment(2) ≈ 1 atol = 0.01
        @test moment(4) ≈ 3 atol = 0.05
        @test maximum(abs, [sum(x[i, :, :] .* x[j, :, :]) / 50_000 for i in 1:6 for j in 1:i-1]) < 0.02
        # The kick of the heat bath has the variance 2 α_∥ D dt along m and 2 α_⊥ D dt across it, with D = γ k_B T/(M_s V), and
        # the mean 2 (α_∥ − α_⊥) D dt/|m| along m.
        V, Ts, dt, m = 1.6e-24, (300.0, 450.0), 1e-16, (0.48, 0.0, 0.64)
        bath = MP.heat_bath(g, Ts, V, Tuple(1.0:6.0))
        @test all(i -> bath[i][1] ≈ MP.γ_e * MP.k_B * Ts[i] / (g.saturation[i] * V), 1:2)
        @test bath[1][2] == (1.0, 2.0, 3.0) && bath[2][2] == (4.0, 5.0, 6.0)
        D = bath[1][1]
        kicks = [MP.thermal_kick(m, 0.01, 0.03, (D, Tuple(x[a:a+2, c, s])), dt) .- m for a in (1, 4), c in 1:100, s in 1:500]
        along, across = [dot(k, m) / 0.8 for k in kicks], [k[2] for k in kicks]
        spread(v) = sum(abs2, v .- sum(v) / length(v)) / length(v)
        @test spread(along) ≈ 2 * 0.01 * D * dt rtol = 0.02
        @test spread(across) ≈ 2 * 0.03 * D * dt rtol = 0.02
        @test sum(MP.thermal_kick(m, 0.01, 0.03, (D, (0.0, 0.0, 0.0)), dt) .- m) ≈ -2 * 0.02 * D * dt / 0.64 * sum(m) rtol = 1e-6
        # So the parts across the easy axis reach equipartition: their covariance is k_B T/V times the inverse of the second derivatives of the
        # energy. The exchange fields of both sublattices belong to one energy if the moments have the ratio of the saturations.
        h = Ferrimagnet(; switching = false, moment = (1.92, 0.96), saturation = (1.1e6, 0.55e6), anisotropy = (2e6, 2e6), damping = (0.3, 0.3),
                        exchange = (3.46e-21, 1.389e-21, -1e-22))
        s = MagneticState(h; cells = 1000, volume = 1e-23)
        evolve!(s, 20e-12; step = 1e-15, noise = true)
        parts = map(1:4) do _
            evolve!(s, 6e-12; step = 1e-15, noise = true)
            f = fields(s)
            hcat([f.m_TM[2, :]; f.m_TM[3, :]], [f.m_RE[2, :]; f.m_RE[3, :]])
        end
        y, f = reduce(vcat, parts), fields(s)
        a, b = sum(abs, f.m_TM[1, :]) / 1000, sum(abs, f.m_RE[1, :]) / 1000
        G = -12 * MP.softened_exchange(h, 300.0, 0.35) * (1 - MP.smooth_step(300.0, 0.92 * h.curie_temperature, 40.0)) * h.saturation[1] / (h.moment[1] * MP.μ_B)
        exact = MP.k_B * 300 / 1e-23 * inv([2h.anisotropy[1]+G*b/a G; G 2h.anisotropy[2]+G*a/b])
        @test all(abs.(y' * y / size(y, 1) ./ exact .- 1) .< 0.05)
        # The numbers belong to the seed, the cell and the step: a run in two parts is the run in one.
        states = [MagneticState(; cells = 20, initial = :demagnetized, seed) for seed in (5, 5, 6)]
        evolve!(states[1], 4e-13; power = heating(3e8; t₀ = 1e-13), noise = true)
        evolve!(states[2], 1e-13; power = heating(3e8; t₀ = 1e-13), noise = true, backend = BACKEND)
        evolve!(states[2], 3e-13; power = heating(3e8; t₀ = 0.0), noise = true, backend = BACKEND)
        evolve!(states[3], 4e-13; power = heating(3e8; t₀ = 1e-13), noise = true)
        a, b, c = fields.(states)
        @test maximum(abs, a.m_TM .- b.m_TM) < 1e-12 && maximum(abs, a.Te .- b.Te) < 1e-9
        @test maximum(abs, a.m_TM .- c.m_TM) > 1e-4
        @test maximum(a.m_TM[1, :]) - minimum(a.m_TM[1, :]) > 1e-4
    end

    @testset "4.2-N the two sublattices turn one another" begin
        # One sublattice in a fixed field: second order in the step, with |m| as it was, and at rest where m or H has no direction.
        m, H = (0.3, -0.5, 0.4), (40.0, 10.0, -25.0)
        rate(m) = (t = MP.cross3(m, H); .-MP.γ_e .* (t .+ 0.04 / MP.dot3(m, m) .* MP.cross3(m, t)))
        small = foldl((x, _) -> x .+ 1e-18 .* rate(x .+ 0.5e-18 .* rate(x)), 1:100_000; init = m)
        errors = [norm(small .- foldl((x, _) -> MP.turn_about(x, H, 0.04, 1e-13 / n), 1:n; init = m)) for n in (4, 8)]
        @test errors[2] < 1e-3
        @test 3.9 < errors[1] / errors[2] < 4.1
        @test norm(MP.turn_about(m, H, 0.04, 1e-10)) ≈ norm(m) rtol = 1e-14
        for (m, H) in (((0.0, 0.0, 0.0), (3000.0, 0.0, 0.0)), ((0.1, 0.2, 0.0), (0.0, 0.0, 0.0)), ((0.7, 0.0, 0.0), (3000.0, 0.0, 0.0)),
                       ((0.7, 0.0, 0.0), (-3000.0, 0.0, 0.0)), ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
            @test all(MP.turn_about(m, H, 0.05, 1e-15) .≈ m)
        end
        # Their exchange turns the sublattices of GdFeCo by 1.7 rad in 4 fs. From m = 0 they still become antiparallel, and the slow turning of the pair to the
        # easy axis is the same in all steps.
        cosine(f) = [dot(a, b) / (norm(a) * norm(b)) for (a, b) in zip(eachcol(f.m_TM), eachcol(f.m_RE))]
        s = MagneticState(; cells = 40, initial = :demagnetized, seed = 5)
        evolve!(s, 2e-12; power = heating(3e8))
        ends = map((2.5e-16, 1e-15, 4e-15)) do step
            r = deepcopy(s)
            evolve!(r, 40e-12; step)
            fields(r)
        end
        before = fields(s).m_TM[1, :] ./ norm.(eachcol(fields(s).m_TM))
        @test sum(abs2, ends[1].m_TM[1, :] ./ 0.99) > 1.02 * sum(abs2, before)
        @test all(f -> maximum(cosine(f)) < -1 + 1e-8, ends)
        @test all(f -> minimum(norm, eachcol(f.m_TM)) > 0.989, ends)
        @test maximum(abs, ends[2].m_TM .- ends[1].m_TM) < 1e-4
        @test maximum(abs, ends[3].m_TM .- ends[1].m_TM) < 5e-4
        # The heat bath gives the angle between them its share of the exchange energy, here with moments in the ratio of the saturations.
        h = Ferrimagnet(; switching = false, moment = (1.92, 0.96), saturation = (1.1e6, 0.55e6))
        s = MagneticState(h; cells = 2000, volume = 1e-24)
        evolve!(s, 1e-12; step = 2e-16, noise = true)
        exchange = -12 * MP.softened_exchange(h, 300.0, 0.35) * (1 - MP.smooth_step(300.0, 0.92 * h.curie_temperature, 40.0)) * h.saturation[1] / (h.moment[1] * MP.μ_B)
        share = sum(1:4) do _
            evolve!(s, 0.2e-12; step = 2e-16, noise = true)
            f = fields(s)
            exchange * sum(norm.(eachcol(f.m_TM)) .* norm.(eachcol(f.m_RE)) .* (1 .+ cosine(f))) / 2000 * 1e-24 / (MP.k_B * 300) / 4
        end
        @test share ≈ 1 atol = 0.05
    end

    # The gate of stop 4.1 for the heat: |Σ V U − E| < 1e-6 E, with E what the poles have taken.
    @testset "4.1-G the cells take what the poles absorb" begin
        glass = Medium("glass"; eps_inf = 2.25)
        size₂, size₃ = (0.8e-6, 60e-9), (0.4e-6, 40e-9, 40e-9)
        short = (; duration = 2e-15, amplitude = 1.5e10, every = 20)
        cut = Box(gdfeco(); from = (0.4e-6, 7e-9), to = (0.409e-6, 47e-9))
        # A Yee grid whose cells cut the magnet, a curved magnet, and one on glass in 3D.
        for (D, size, dx, shapes, volume) in ((2, size₂, 4e-9, (cut,), 9e-9 * 40e-9 * 10e-9),
                                              (2, size₂, 4e-9, (Sphere(gdfeco(); center = (0.42e-6, 30e-9), radius = 17e-9),), π * (17e-9)^2 * 10e-9),
                                              (3, size₃, 5e-9, (Box(glass; from = (0.2e-6, 0.0, 0.0), to = (0.4e-6, 40e-9, 40e-9)),
                                                                Box(gdfeco(); from = (0.2e-6, 7e-9, 0.0), to = (0.209e-6, 27e-9, 40e-9))), 9e-9 * 20e-9 * 40e-9)),
            precision in (Float64Precision(), MixedPrecision())
            ws = lit_magnet(D, YeeFDTD(; dx, courant = 0.9), shapes...; size, precision, short...)
            ratio, f = heat_ratio(ws, "DispersivePoles"; across = D == 2 ? 10e-9 : 1.0)
            @test ratio ≈ 1 atol = 1e-12
            @test sum(f.volume) ≈ volume rtol = shapes[1] isa Sphere ? 5e-3 : 1e-7
            @test maximum(f.Te) > 310
        end
        # The elements of a DG mesh, which hold several cells each, and a film as a sheet. The power of a critical point has
        # no sign, so there |E|² shares out the heat.
        d = 8e-9
        interband = Medium("interband"; eps_inf = 3.0, poles = (Drude(omega_p = 1e16, gamma = 1e15, omega_c = -5e13),
                                                                CriticalPoint(amplitude = 0.27, phase = -1.24, omega = 3.87e15, gamma = 4.46e14)))
        plane, block = rectangle_mesh(size = (0.8e-6, 0.2e-6), n = (8, 2)), box_mesh_3d(size = (0.8e-6, 0.2e-6, 0.2e-6), n = (8, 2, 2))
        for (D, base, medium) in ((2, plane, gdfeco()), (2, plane, interband), (3, block, gdfeco())),
            (film, name) in ((VolumetricFilm(), "DispersivePoles"), (SheetFilmGSTC(), "SheetFilmGSTC")),
            precision in (D == 2 ? (Float64Precision(), MixedPrecision()) : (Float64Precision(),))

            settings = NodalDGTD(; mesh = cut_mesh(base, 1, 0.4e-6, d), degree = 3, film)
            ws = lit_magnet(D, settings, Slab(medium; from = 0.4e-6, to = 0.4e-6 + d); size = (0.8e-6 + d, 0.2e-6, 0.2e-6)[1:D], precision,
                            medium, magnet = (; cell = 30e-9), short...)
            ratio, f = heat_ratio(ws, name; across = D == 2 ? 30e-9 : 1.0)
            # The row of the sheet film also counts the numerical loss at the edges between its elements.
            @test ratio ≈ 1 atol = precision == Float64Precision() && film isa VolumetricFilm ? 1e-12 : 1e-7
            @test sum(f.volume) ≈ d * 0.2e-6 * (D == 2 ? 30e-9 : 0.2e-6) rtol = 1e-10
            @test length(f.Te) == 7^(D - 1)
            @test all(≈(f.volume[1]; rtol = 1e-9), f.volume)
            # A film under a plane wave heats alike everywhere, whatever the elements.
            @test maximum(f.absorbed) - minimum(f.absorbed) < 2e-2 * maximum(f.absorbed)
        end
    end

    @testset "4.1-G elements cut along the faces of the cells" begin
        grid(count, width) = MP.MagneticCells((0.0, 0.0, 0.0), width, count, (Inf, Inf, Inf))
        function shares(corners, cells)
            K, s = length(corners[1]), Dict{NTuple{length(corners[1]),Int},Float64}()
            foreach(((I, x),) -> s[I] = get(s, I, 0.0) + x, MP.cut_simplex(corners, ntuple(identity, K), cells))
            return s
        end
        halves = grid((2, 2, 2), (0.5, 0.5, 0.5))
        corners(K) = ntuple(i -> ntuple(j -> Float64(j == i - 1), K), K + 1)
        @test shares(corners(2), halves) == Dict((1, 1) => 0.5, (2, 1) => 0.25, (1, 2) => 0.25)
        @test shares(corners(3), halves) == Dict((1, 1, 1) => 0.625, (2, 1, 1) => 0.125, (1, 2, 1) => 0.125, (1, 1, 2) => 0.125)
        # The part of a simplex with the corners x below the plane X: Σ (X − xᵢ)ᴷ / Π (xⱼ − xᵢ) over the corners below it.
        below(x, X) = sum(i -> max(X - x[i], 0.0)^(length(x) - 1) / prod(j -> j == i ? 1.0 : x[j] - x[i], eachindex(x)), eachindex(x))
        cells, n = grid((7, 5, 4), (0.15, 0.2, 0.25)), 0
        uniform() = (n += 1; MP.philox(UInt32.((n, 0, 0, 0)), UInt32.((3, 0)))[1] / 2.0^32)
        for K in (1, 2, 3), _ in 1:15
            c = ntuple(_ -> ntuple(_ -> uniform(), K), K + 1)
            s = shares(c, cells)
            @test sum(values(s)) ≈ 1 rtol = 1e-12
            @test all(a -> all(n -> isapprox(sum(x for (I, x) in s if I[a] ≤ n; init = 0.0), below([p[a] for p in c], n * cells.width[a]); atol = 1e-9),
                               1:cells.count[a]-1), 1:K)
            # points spread evenly over the simplex
            seen = Dict{NTuple{K,Int},Float64}()
            for _ in 1:10_000
                w = ntuple(_ -> -log(1 - uniform()), K + 1)
                r = reduce(.+, (w[i] / sum(w)) .* c[i] for i in 1:K+1)
                I = ntuple(a -> MP.cell_index(cells, a, r[a]), K)
                seen[I] = get(seen, I, 0.0) + 1 / 10_000
            end
            @test maximum(I -> abs(get(s, I, 0.0) - get(seen, I, 0.0)), union(keys(s), keys(seen))) < 0.03
        end
        # A disk with curved elements, and a bar that crosses the end of a periodic cell.
        disk = Sphere(gdfeco(); center = (0.25e-6, 0.25e-6), radius = 0.1e-6)
        s = Scene(x -> add!(x, disk); size = (0.5e-6, 0.5e-6))
        m = MP.dg_mesh(s, NodalDGTD(mesh = disk_mesh(center = (0.25e-6, 0.25e-6), radius = 0.2e-6, rings = 6), degree = 4), OpticalUnits())
        function volumes(m, s, width, periodic)
            c = MP.MagneticCells(s, gdfeco(), width, periodic)
            items = findall(k -> m.media[m.medium[k]] == gdfeco(), 1:MP.nelements(m))
            _, cell, _, volume = MP.cell_pairs(MP.VolumePoints(m, items, c.width, OpticalUnits()), c)
            V = zeros(length(c))
            foreach((c, v) -> V[c] += v, cell, volume)
            return V
        end
        V = volumes(m, s, (20e-9, 20e-9, 1.0), (false, false, false))
        @test sum(V) ≈ π * 0.1^2 rtol = 1e-6
        @test V[55] ≈ 0.02^2 rtol = 0.15                 # a cell in the middle, counted from points
        bar = Scene(x -> add!(x, Box(gdfeco(); from = (0.4e-6, 0.1e-6), to = (0.7e-6, 0.3e-6))); size = (0.5e-6, 0.5e-6))
        images = MP.with_images(bar, (true, false))
        m = MP.dg_mesh(images, NodalDGTD(mesh = rectangle_mesh(size = (0.5e-6, 0.5e-6), n = (5, 5)), degree = 2), OpticalUnits(); periodic = (true, false))
        @test all(≈(0.03 * 0.04; rtol = 1e-9), volumes(m, bar, (30e-9, 40e-9, 1.0), (true, false, false)))
    end

    @testset "4.1-G the magnetization inside the elements" begin
        magnet = Medium("magnet"; eps_inf = 3.0, poles = (Drude(omega_p = 5e15, gamma = 1e14, omega_c = 4e14),))
        L, d = 0.6e-6, 8e-9
        plane, block = NodalDGTD(mesh = rectangle_mesh(size = (L, L), n = (6, 6)), degree = 4), NodalDGTD(mesh = box_mesh_3d(size = (L, L, L), n = (6, 6, 6)), degree = 3)
        sheet = NodalDGTD(; mesh = cut_mesh(box_mesh_3d(size = (L, L, L), n = (6, 6, 6)), 1, L / 2, d), degree = 4, film = SheetFilmGSTC())
        # ∫ a · (m × b) for waves a and b along the axes `along`, from the elements and from the cells of 20 to 50 nm. A
        # magnetization that is constant in each element, the mean, would be off by about a tenth.
        k = 2π / 0.7e-6
        for (size, from, to, width, axis, along, settings) in (
                ((L, L), (0.2e-6, 0.1e-6), (0.5e-6, 0.4e-6), (30e-9, 30e-9, 1.0), 3, (1, 2), plane),
                ((L, L, L), (0.2e-6, 0.1e-6, 0.2e-6), (0.5e-6, 0.4e-6, 0.4e-6), (30e-9, 50e-9, 40e-9), 2, (3, 1), block),
                ((L + d, L, L), (L / 2, 0.1e-6, 0.2e-6), (L / 2 + d, 0.4e-6, 0.5e-6), (d, 30e-9, 20e-9), 1, (2, 3), sheet),
                ((L + d, L, L), (L / 2, 0.1e-6, 0.2e-6), (L / 2 + d, 0.4e-6, 0.5e-6), (d, 30e-9, 20e-9), 3, (3, 2), sheet))
            scene, state = random_magnet(magnet, size, from, to, width, axis)
            e, D = turning_elements(scene, state, settings), length(size)
            b, a = mod1(axis + 1, 3), mod1(axis + 2, 3)                                  # ê_axis × ê_b = ê_a
            f, h = r -> cos(k * r[along[1]] + 0.3), r -> cos(k * r[along[2]] - 0.5)
            total = sum(1:e.count) do i
                G = e.turn(i, n -> ntuple(c -> c == b ? h(e.x(i, n)) : 0.0, 3))
                dot([f(e.x(i, n)) for n in 1:e.nodes], e.mass(i), G[:, a])
            end
            wave(φ, x, w) = 2cos(k * x + φ) * sin(k * w / 2) / k
            exact, values = 0.0, fields(state).m[axis, :]
            for (n, value) in zip(state.number, values)
                r, w = MP.cell_centre(state.grid, n), state.grid.width
                exact += value * prod(q -> q == along[1] ? wave(0.3, r[q], w[q]) : q == along[2] ? wave(-0.5, r[q], w[q]) : w[q], 1:D)
            end
            @test abs(total / 1e6^D - exact) < 4e-3 * norm(values) * prod(state.grid.width[1:D])
        end
        # The turned currents do no work, in curved elements as well; a constant m turns the current at each node alone.
        numbers = 0
        number() = (numbers += 1; 2MP.philox(UInt32.((numbers, 0, 0, 0)), UInt32.((7, 0)))[1] / 2.0^32 - 1)
        disk = Scene(x -> add!(x, Sphere(magnet; center = (L / 2, L / 2), radius = 0.1e-6)); size = (L, L))
        round_mesh = NodalDGTD(mesh = disk_mesh(center = (L / 2, L / 2), radius = 0.2e-6, rings = 6), degree = 4)
        film = Scene(x -> add!(x, Slab(magnet; from = L / 2, to = L / 2 + d)); size = (L + d, L, L))
        cube = Scene(x -> add!(x, Box(magnet; from = (0.2e-6, 0.2e-6, 0.2e-6), to = (0.4e-6, 0.4e-6, 0.4e-6))); size = (L, L, L))
        wall(x, y, z = 0.0) = x + 0.3y > 0.41e-6 ? 1.0 : -1.0
        for (scene, settings, m) in ((disk, round_mesh, (x, y) -> (0.0, 0.0, wall(x, y))), (cube, block, (x, y, z) -> (0.6wall(x, y), 0.8wall(y, z), 0.1)),
                                     (film, sheet, (x, y, z) -> (wall(y, z), 0.3, -0.4)))
            e = turning_elements(scene, m, settings)
            for i in 1:7:e.count
                J = [number() * (c < 3 || length(scene.size) == 3) for _ in 1:e.nodes, c in 1:3]
                G, M = e.turn(i, n -> Tuple(J[n, :])), e.mass(i)
                @test abs(sum(c -> dot(J[:, c], M, G[:, c]), 1:3)) < 1e-14 * sum(c -> sqrt(dot(J[:, c], M, J[:, c]) * dot(G[:, c], M, G[:, c])), 1:3)
            end
        end
        e = turning_elements(film, (x, y, z) -> (0.3, -0.5, 0.8), sheet)
        J = [number() for _ in 1:e.nodes, _ in 1:3]
        @test e.turn(3, n -> Tuple(J[n, :])) ≈ reduce(vcat, (cross([0.3, -0.5, 0.8], J[n, :])' for n in 1:e.nodes)) rtol = 1e-12
    end

    # The light turns with the magnet while it heats it.
    @testset "4.1-H pump, relaxation and probe in both solvers" begin
        # The scenes are those of `layer_on_line` and `passing_light`, which then probe the magnet.
        d, h = 8e-9, 0.1e-6
        pumped(D, settings, size, at) = lit_magnet(D, settings, Slab(gdfeco(); from = at, to = at + d); size, amplitude = 1.3e9, magnet = (; cell = h), every = 10^6)
        mesh = cut_mesh(box_mesh_3d(size = (2.2e-6, h, h), n = (22, 1, 1)), 1, 1.1e-6, d)
        runs = (pumped(1, YeeFDTD(dx = 2e-9, courant = 1.0), (2.4e-6,), 1.2e-6),
                pumped(3, NodalDGTD(; mesh, degree = 3, film = SheetFilmGSTC()), (2.2e-6 + d, h, h), 1.1e-6))
        states = map(ws -> (solve!(ws; tstop = 70e-15); magnetic_state(ws)), runs)
        a, b = fields.(states)
        @test a.absorbed[1] ≈ b.absorbed[1] rtol = 2e-3
        @test a.Te[1] ≈ b.Te[1] rtol = 1e-3
        @test a.m_TM[1] ≈ b.m_TM[1] atol = 3e-3
        @test a.m_TM[1] < 0.95                                       # demagnetizing
        foreach(s -> evolve!(s, 10e-12), states)
        a, b = fields.(states)
        @test a.m_TM[1] ≈ b.m_TM[1] atol = 1e-5
        @test a.m_TM[1] < -0.98                                      # switched
        # The probe turns the other way than before the pulse, by the angles of the exact layer.
        λ = 532e-9
        up = polarimetry(exact_waves(3, gdfeco(), d, λ; m = (1.0, 0.0, 0.0)))
        for (state, solver) in zip(states, (:yee, :dg))
            waves = if solver == :yee
                run, free = layer_on_line(gdfeco(), d, 2e-9; m = state, wavelengths = [λ])[1], layer_on_line(nothing, d, 2e-9; wavelengths = [λ])[1]
                (run[1] ./ free[2][1], run[2] ./ free[2][1])
            else
                only(relative_waves(passing_light(3, gdfeco(), d; m = state, h, wavelengths = [λ]), passing_light(3; h, wavelengths = [λ])))
            end
            seen = polarimetry(waves)
            @test maximum(abs, seen[1:2] .- up[1:2]) < 1e-3
            @test maximum(abs, seen[3:4] .- fields(state).m[1] .* up[3:4]) < 1e-3
        end
    end

    @testset "4.1-I the state of a magnet" begin
        L, d = 0.408e-6, 8e-9
        shape = Box(gdfeco(); from = (0.2e-6, 0.0), to = (0.208e-6, 60e-9))
        start(x, y) = y < 30e-9 ? :up : :down
        build(settings; kwargs...) = lit_magnet(2, settings, shape; size = (L, 60e-9), amplitude = 1e9, every = 10^6, magnet = (; cell = 10e-9, kwargs...))
        ws = build(YeeFDTD(dx = 4e-9, courant = 0.9); initial = start)
        f = fields(magnetic_state(ws))
        @test f.t == 0 && length(f.Te) == 6 && sign.(f.m_TM[3, :]) == [1, 1, 1, -1, -1, -1] && f.y ≈ (5:10:55) .* 1e-9
        @test all(≈(0.204e-6), f.x) && f.m[3, 1] ≈ 1
        # Reading the state leaves the run as it is, also between two windows of the magnet.
        other = build(YeeFDTD(dx = 4e-9, courant = 0.9); initial = start)
        for n in 1:1501
            step!(ws)
            step!(other)
            n % 7 == 0 && magnetic_state(other)
        end
        a, b = magnetic_state(ws), magnetic_state(other)
        @test a.cells == b.cells && a.t > 0 && ws.n % 8 != 0
        @test sum(c -> c.absorbed, a.cells) > 0
        # A state starts a run on another grid or mesh, and evolves on its own.
        evolve!(a, 1e-13)
        base = cut_mesh(rectangle_mesh(size = (L - d, 60e-9), n = (8, 2)), 1, 0.2e-6, d)
        for settings in (YeeFDTD(dx = 2e-9, courant = 0.9), NodalDGTD(mesh = base, degree = 2, film = SheetFilmGSTC()))
            next = magnetic_state(build(settings; initial = a))
            x, y = fields(a), fields(next)
            @test x.m_TM == y.m_TM && x.Te == y.Te && y.absorbed == zero(y.absorbed)
        end
        # The sense of the switching is forgotten once the magnet has cooled.
        hot = MagneticState()
        evolve!(hot, 0.8e-12; power = heating(4e8))
        @test hot.cells[1].sense != 0
        # What does not fit together says so.
        @test_throws "another magnet" build(YeeFDTD(dx = 4e-9, courant = 0.9); initial = a, cell = 20e-9)
        @test_throws "another Ferrimagnet" build(YeeFDTD(dx = 4e-9, courant = 0.9); initial = a, magnet = Ferrimagnet(damping = (0.1, 0.1)))
        @test_throws "cells of its own" layer_on_line(gdfeco(), 8e-9, 2e-9; m = hot)
        @test_throws "starts :up" FourTemperatureLLB(gdfeco(); easy_axis = :z, initial = :left)
        @test_throws "must be positive" FourTemperatureLLB(gdfeco(); easy_axis = :z, magnet = Ferrimagnet(damping = (0.0, 0.05)))
        @test_throws "no shape of the magnet" lit_magnet(2, YeeFDTD(dx = 4e-9), Box(gdfeco(); from = (0.2e-6, 0.0), to = (0.208e-6, 60e-9)); size = (L, 60e-9), medium = strong_gyrotropy())
        @test_throws "no magnet" magnetic_state(magnetized_cube())
        @test_throws "needs a FourTemperatureLLB" discretize(MaxwellModel(Scene1D(length = L); terms = (LinearMaxwell(),), monitors = (; m = MagnetTrace())),
                                                              YeeFDTD(dx = 4e-9); backend = BACKEND, verbose = false)
        # The summary and the trace of one cell.
        r = results(ws).trace
        @test length(r.t) == 1 + 1501 ÷ 40 && r.t[2] ≈ 40 * MP.si(ws.units, ws.grid.dt, MP.Time())
        @test occursin("FourTemperatureLLB (6 cells of 8 nm × 10 nm × 10 nm, every 8 steps)", sprint(io -> MP.preflight(io, ws, YeeFDTD(dx = 4e-9, courant = 0.9))))
        @test MP.array_bytes(state_of(ws, MP.FourTemperatureLLBState)) > 6 * sizeof(MP.MagnetCell{Float64})
    end
end
