# Checks 2.1-A to 2.1-G: nodal DGTD on triangles in 2D.

using LinearAlgebra: I, Symmetric, eigvals

"A workspace of the model on a mesh of `scene`, on the test backend."
dg_workspace(scene, mesh; degree = 4, terms = (LinearMaxwell(),), kwargs...) =
    discretize(MaxwellModel(scene; terms, kwargs...), NodalDGTD(; mesh, degree); backend = BACKEND, verbose = false)

"""
    dg_error(ws, exact) -> e

The relative error of the fields in the norm of the element mass matrices, against
`exact(x, y, t) -> (Eˣ/Z₀, Eʸ/Z₀, Hᶻ)` (all in A/m).
"""
function dg_error(ws, exact)
    f, m = MP.fields(ws), ws.mesh
    num = den = 0.0
    for k in axes(f.x, 2)
        M = MP.mass_matrix(m, k)
        for (c, u) in enumerate((f.E.x ./ MP.Z₀, f.E.y ./ MP.Z₀, f.H.z))
            ex = [exact(f.x[n, k], f.y[n, k], f.t)[c] for n in axes(f.x, 1)]
            e = u[:, k] .- ex
            num += e' * M * e
            den += ex' * M * ex
        end
    end
    return sqrt(num / den)
end

"Set E = Z₀ (u₁, u₂) and Hᶻ = u₃ from `u(x, y) -> (u₁, u₂, u₃)` in A/m."
set_fields!(ws, u) = MP.set_initial_field!(ws, (x, y) -> (MP.Z₀ * u(x, y)[1], MP.Z₀ * u(x, y)[2], 0.0);
                                           H = (x, y) -> (0.0, 0.0, u(x, y)[3]))

"""
    mode_amplitudes(medium, k, t) -> (h, e)

A dispersive medium filling a perfectly conducting box, in the mode Hᶻ = h(t) cos(kx),
Eʸ = e(t) sin(kx), from h = 1 A/m and no field or polarization: the exact solution of the
mode's equations, ε∞ ė = k h/ε₀ − Σ ṗ, μ₀ ḣ = −k e, and for each pole ṗ = j + S₁e,
j̇ = (S − γS₁) e − ω₀² p − γ j.
"""
function mode_amplitudes(medium, k, t)
    poles = [MP.pole_parameters(p) for p in medium.poles]
    n = 2 + 2length(poles)
    A = zeros(n, n)
    A[1, 2] = -k / MP.μ₀
    A[2, 1] = k / (MP.ε₀ * medium.eps_inf)
    for (i, p) in enumerate(poles)
        P, J = 2i + 1, 2i + 2
        A[P, J], A[P, 2] = 1, p.S₁
        A[J, 2], A[J, P], A[J, J] = p.S - p.γ * p.S₁, -p.ω₀², -p.γ
        A[2, J] -= 1 / medium.eps_inf
        A[2, 2] -= p.S₁ / medium.eps_inf
    end
    v = exp(A * t) * [1.0; zeros(n - 1)]
    return v[1], v[2]
end

"The largest |value| of a trace."
peak(v) = maximum(abs, v)

@testset "2.1 nodal DGTD in 2D" begin
    @testset "2.1-A reference triangle" begin
        for N in 1:5
            ref = MP.ReferenceTriangle(N)
            r, s, M, Nfp = ref.r, ref.s, ref.mass, MP.nface_nodes(ref)
            @test ref.Dr * (r .^ N .+ s) ≈ N .* r .^ (N - 1) atol = 1e-10
            @test ref.Ds * (r .* s .^ (N - 1)) ≈ (N - 1) .* r .* s .^ (N - 2) atol = 1e-10
            @test sum(ref.wq) ≈ 2
            @test sum(ref.wq .* ref.rq .^ 2N) ≈ 2 / (2N + 1)          # ∫ r²ᴺ over the triangle
            @test ref.Pq * ref.Vq ≈ I atol = 1e-11
            @test M ≈ M' && minimum(eigvals(Symmetric(M))) > 0
            # Integration by parts: M Dr + (M Dr)ᵀ is the boundary integral of nᵣ that lift carries.
            R = zeros(3Nfp, length(r))
            for f in 1:3, i in 1:Nfp
                R[(f-1)*Nfp+i, ref.face_nodes[i, f]] = 1
            end
            nr, ns = repeat([0.0, 1.0, -1.0], inner = Nfp), repeat([-1.0, 1.0, 0.0], inner = Nfp)
            @test M * ref.Dr + (M * ref.Dr)' ≈ M * ref.lift * (nr .* R) atol = 1e-10
            @test M * ref.Ds + (M * ref.Ds)' ≈ M * ref.lift * (ns .* R) atol = 1e-10
        end
    end

    @testset "2.1-B circular cavity: O(h^(N+1)) on curved elements, energy never grows" begin
        R, c = 1e-6, (1.1e-6, 1.1e-6)
        k = besselj_prime_zero(1, 1.8)
        exact(x, y, t) = cavity_mode(1, k, (x - c[1]) / R, (y - c[2]) / R, MP.c₀ * t / R)
        scene = Scene(size = (2.2e-6, 2.2e-6)) do s
            add!(s, Sphere(vacuum; center = c, radius = R))
        end
        # Errors of the finest mesh at stop 2.1: later changes must not make them worse.
        finest = (4.11e-3, 1.70e-5, 2.84e-7, 1.37e-9)
        for N in 1:4
            errs = Float64[]
            for rings in (3, 6, 12)
                ws = dg_workspace(scene, disk_mesh(center = c, radius = R, rings = rings); degree = N)
                set_fields!(ws, (x, y) -> exact(x, y, 0.0))
                W0 = MP.field_energy(ws)
                solve!(ws; tstop = R / MP.c₀)
                @test MP.field_energy(ws) ≤ W0
                push!(errs, dg_error(ws, exact))
            end
            @test log2(errs[2] / errs[3]) > N + 0.5
            @test errs[3] < 1.02 * finest[N]
        end
    end

    @testset "2.1-C energy of a curved dielectric rod never grows over 10,000 steps" begin
        R, c = 1e-6, (1.1e-6, 1.1e-6)
        scene = Scene(size = (2.2e-6, 2.2e-6)) do s
            add!(s, Sphere(vacuum; center = c, radius = R))
            add!(s, Sphere(Medium("rod"; eps_inf = 12.0); center = c, radius = R / 2))
        end
        ws = dg_workspace(scene, disk_mesh(center = c, radius = R, rings = 4); degree = 3)
        m = ws.mesh
        @test count(k -> m.media[m.medium[k]].eps_inf == 12, 1:MP.nelements(m)) == 24
        @test count(k -> m.curved_id[k] > 0, 1:MP.nelements(m)) > 0
        set_fields!(ws, (x, y) -> (0.0, 0.0, exp(-((x - c[1] - 0.3R)^2 + (y - c[2])^2) / (0.2R)^2)))
        W = [MP.field_energy(ws)]
        for _ in 1:100
            for _ in 1:100
                step!(ws)
            end
            push!(W, MP.field_energy(ws))
        end
        @test all(diff(W) .≤ 1e-13 * W[1])
        @test 0 < W[end] < W[1]
    end

    @testset "2.1-D dispersive medium: Drude and critical-point poles against the exact mode" begin
        # χ of a critical point, from its two complex poles.
        p = CriticalPoint(amplitude = 3.0834, phase = -1.0968, omega = 4.1684e15, gamma = 2.3555e15)
        for ω in (1e15, 3e15, 5e15)
            χ = p.amplitude * p.omega * (cis(p.phase) / (p.omega - ω - im * p.gamma) +
                                        cis(-p.phase) / (p.omega + ω + im * p.gamma))
            @test MP.susceptibility(p, ω) ≈ χ rtol = 1e-12
        end
        a, b = 0.4e-6, 0.2e-6
        gold = gold_cp()
        scene = Scene(size = (a, b), background = gold)
        ws = dg_workspace(scene, rectangle_mesh(size = (a, b), n = (8, 4)); terms = (LinearMaxwell(), DispersivePoles()))
        k = π / a
        set_fields!(ws, (x, y) -> (0.0, 0.0, cos(k * x)))
        solve!(ws; tstop = 5e-15)
        exact(x, y, t) = ((h, e) = mode_amplitudes(gold, k, t); (0.0, e * sin(k * x) / MP.Z₀, h * cos(k * x)))
        @test dg_error(ws, exact) < 1e-6
    end

    @testset "2.1-E total-field box: no field leaks out without a scatterer" begin
        scene = Scene(size = (2.0e-6, 1.6e-6))
        box = ((0.6e-6, 0.5e-6), (1.4e-6, 1.1e-6))
        source = PlaneWavePulse(wavelength = 0.7e-6, duration = 4e-15, position = 1.0e-6, axis = :x, polarization = :y,
                                delay = 3e-6 / MP.c₀, box = box)
        ws = dg_workspace(scene, rectangle_mesh(size = (2.0e-6, 1.6e-6), n = (20, 16)); degree = 3,
                          sources = (source,), boundaries = (CPML(thickness = 0.3e-6),),
                          monitors = (inside = FieldTrace(position = (1.0e-6, 0.8e-6), component = :Ey),
                                      above = FieldTrace(position = (1.0e-6, 1.25e-6), component = :Ey),
                                      left = FieldTrace(position = (0.45e-6, 0.8e-6), component = :Ey),
                                      right = FieldTrace(position = (1.55e-6, 0.8e-6), component = :Hz)))
        r = solve!(ws; tstop = 6.4e-6 / MP.c₀)
        @test peak(r.inside.values) > 0.9
        for name in (:above, :left)
            @test peak(r[name].values) < 1e-3 * peak(r.inside.values)
        end
        @test peak(r.right.values) * MP.Z₀ < 1e-3 * peak(r.inside.values)
        @test length(r.inside.values) == ws.n + 1
    end

    @testset "2.1-F absorbing layers against a larger domain" begin
        function run_layer(L, n, d; alpha = 0.0)
            c = L / 2
            scene = Scene(size = (L, L))
            ws = dg_workspace(scene, rectangle_mesh(size = (L, L), n = (n, n)); degree = 3,
                              boundaries = d === nothing ? () : (CPML(; thickness = d, reflection = 1e-6, alpha),),
                              monitors = (probe = FieldTrace(position = (c + 0.35e-6, c), component = :Hz),))
            set_fields!(ws, (x, y) -> (0.0, 0.0, exp(-((x - c)^2 + (y - c)^2) / (0.1e-6)^2)))
            solve!(ws; tstop = 3e-6 / MP.c₀).probe
        end
        b = run_layer(4.0e-6, 40, nothing)
        for alpha in (0.0, 0.1 * MP.c₀ / 1e-6)
            a = run_layer(1.6e-6, 16, 0.4e-6; alpha)
            @test a.t[end] ≥ 3e-6 / MP.c₀ && b.t[end] ≥ 3e-6 / MP.c₀
            @test peak(a.values .- interp_trace(b.t, b.values, a.t)) < 3e-3 * peak(b.values)
        end
    end

    @testset "2.1-G what NodalDGTD refuses" begin
        L = 1e-6
        scene = Scene(size = (L, L))
        mesh = rectangle_mesh(size = (L, L), n = (2, 2))
        @test_throws ArgumentError dg_workspace(Scene(size = (L, L, L)), mesh)
        @test_throws ArgumentError dg_workspace(scene, mesh; boundaries = (MurBoundary(),))
        @test_throws ArgumentError dg_workspace(scene, mesh; monitors = (e = EnergyLedger(),))
        @test_throws ArgumentError dg_workspace(scene, mesh; monitors = (p = FieldTrace(position = (L / 2, L / 2), component = :Ez),))
        @test_throws ArgumentError dg_workspace(scene, mesh; boundaries = (CPML(thickness = 0.2e-6, kappa_max = 2.0),))
        @test_throws ArgumentError dg_workspace(scene, mesh; sources = (PlaneWavePulse(wavelength = 0.7e-6, duration = 4e-15,
                                                position = 0.5e-6, axis = :x, polarization = :y),))
        @test_throws ArgumentError dg_workspace(Scene(size = (L / 2, L)), mesh)            # points outside the scene
        # A hanging node: point 5 lies inside the edge from 2 to 3 of the first triangle.
        hanging = TriangleMesh([(0.0, 0.0), (L, 0.0), (0.0, L), (L, L), (L / 2, L / 2)], [(1, 2, 3), (2, 4, 5), (5, 4, 3)])
        @test_throws ArgumentError dg_workspace(Scene(size = (L, L)), hanging)
        ws = dg_workspace(scene, mesh)
        @test_throws ArgumentError MP.set_initial_field!(ws, (x, y) -> (0.0, 0.0, 1.0))
        # The Yee solver refuses what only NodalDGTD supports.
        cp_scene = Scene(size = (L, L)) do s
            add!(s, Sphere(gold_cp(); center = (L / 2, L / 2), radius = L / 4))
        end
        @test_throws ArgumentError discretize(MaxwellModel(cp_scene; terms = (LinearMaxwell(), DispersivePoles())),
                                              YeeFDTD(dx = 20e-9); backend = BACKEND, verbose = false)
        @test_throws ArgumentError discretize(MaxwellModel(scene; terms = (LinearMaxwell(),), sources = (PlaneWavePulse(wavelength = 0.7e-6,
                                              duration = 4e-15, position = 0.5e-6, axis = :x, polarization = :y,
                                              box = ((0.2e-6, 0.2e-6), (0.8e-6, 0.8e-6))),)),
                                              YeeFDTD(dx = 20e-9); backend = BACKEND, verbose = false)
    end
end
