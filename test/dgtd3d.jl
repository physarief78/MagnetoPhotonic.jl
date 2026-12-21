# Checks 2.2-A to 2.2-G: nodal DGTD on tetrahedra in 3D.

using LinearAlgebra: I, Symmetric, eigvals, dot

"""
    dg3d_error(ws, exact) -> e

Relative error of all six 3D fields in the norm of the element mass matrices, against
`exact(x, y, z, t) -> (Eˣ/Z₀, Eʸ/Z₀, Eᶻ/Z₀, Hˣ, Hʸ, Hᶻ)` (all in A/m).
"""
function dg3d_error(ws, exact)
    f, m = MP.fields(ws), ws.mesh
    num = den = 0.0
    comps = (f.E.x ./ MP.Z₀, f.E.y ./ MP.Z₀, f.E.z ./ MP.Z₀, f.H.x, f.H.y, f.H.z)
    for k in axes(f.x, 2)
        M = MP.mass_matrix(m, k)
        for c in 1:6
            u = comps[c]
            ex = [exact(f.x[n, k], f.y[n, k], f.z[n, k], f.t)[c] for n in axes(f.x, 1)]
            e = u[:, k] .- ex
            num += e' * M * e
            den += ex' * M * ex
        end
    end
    return sqrt(num / den)
end

"Set 3D fields E = Z₀ u[1:3] and H = u[4:6] from `u(x, y, z)` in A/m."
set_fields_3d!(ws, u) = MP.set_initial_field!(ws,
    (x, y, z) -> (v = u(x, y, z); (MP.Z₀ * v[1], MP.Z₀ * v[2], MP.Z₀ * v[3]));
    H = (x, y, z) -> (v = u(x, y, z); (v[4], v[5], v[6])))

@testset "2.2 nodal DGTD in 3D" begin
    @testset "2.2-A reference tetrahedron and skew-symmetric curved algebra" begin
        for N in 1:5
            ref = MP.ReferenceTetrahedron(N)
            r, s, t = ref.L[:, 2], ref.L[:, 3], ref.L[:, 4]
            M, Nfp = ref.mass, MP.nface_nodes(ref)
            @test ref.Dr * (r .^ N .+ s .- 2t) ≈ N .* r .^ (N - 1) atol = 1e-10
            @test ref.Ds * (s .^ N .+ r .- t) ≈ N .* s .^ (N - 1) atol = 1e-10
            @test ref.Dt * (t .^ N .+ r .* (N > 1 ? s : 1.0)) ≈ N .* t .^ (N - 1) atol = 1e-10
            @test sum(ref.wq) ≈ 1 / 6 atol = 1e-13
            @test sum(ref.wfq) ≈ 1 / 2 atol = 1e-13
            # ∫ r^(2N) over unit tet = (2N)! / (2N + 3)!
            @test sum(ref.wq .* ref.Lq[:, 2] .^ (2N)) ≈ 1 / ((2N + 1) * (2N + 2) * (2N + 3)) atol = 1e-13
            # Free-stream quadrature degrees: face ≥ max(2N, 3N − 2), skew volume ≥ max(2N, 3N − 3).
            df = max(2N, 3N - 2)
            @test sum(ref.wfq .* ref.Lfq[:, 1] .^ df) ≈ 1 / ((df + 1) * (df + 2)) atol = 1e-13
            dv = max(2N, 3N - 3)
            Lv_t, wv = MP.skew_volume_tet_rule(N)
            @test sum(wv[q] * Lv_t[q][2]^dv for q in eachindex(wv)) ≈ 1 / ((dv + 1) * (dv + 2) * (dv + 3)) atol = 1e-13
            @test ref.Pq * ref.Vq ≈ I atol = 1e-11
            @test M ≈ M' && minimum(eigvals(Symmetric(M))) > 0

            # 3D integration by parts: M Dr + (M Dr)ᵀ equals boundary integral of nᵣ sJ.
            # Face 1 (L₁=0): n sJ = (+1,+1,+1); Face 2: (-1,0,0); Face 3: (0,-1,0); Face 4: (0,0,-1).
            R = zeros(4Nfp, length(r))
            for f in 1:4, i in 1:Nfp
                R[(f - 1) * Nfp + i, ref.face_nodes[i, f]] = 1
            end
            nr = repeat([1.0, -1.0, 0.0, 0.0], inner = Nfp)
            ns = repeat([1.0, 0.0, -1.0, 0.0], inner = Nfp)
            nt = repeat([1.0, 0.0, 0.0, -1.0], inner = Nfp)
            @test M * ref.Dr + (M * ref.Dr)' ≈ M * ref.lift * (nr .* R) atol = 1e-10
            @test M * ref.Ds + (M * ref.Ds)' ≈ M * ref.lift * (ns .* R) atol = 1e-10
            @test M * ref.Dt + (M * ref.Dt)' ≈ M * ref.lift * (nt .* R) atol = 1e-10

            # Same IBP via the S₃-symmetric face quadrature liftq.
            Nfq = length(ref.wfq)
            Rf = zeros(4Nfq, length(r))
            for f in 1:4
                Rf[(f - 1) * Nfq + 1:f * Nfq, ref.face_nodes[:, f]] .= ref.Vf
            end
            nrq = repeat([1.0, -1.0, 0.0, 0.0], inner = Nfq)
            nsq = repeat([1.0, 0.0, -1.0, 0.0], inner = Nfq)
            ntq = repeat([1.0, 0.0, 0.0, -1.0], inner = Nfq)
            @test M * ref.Dr + (M * ref.Dr)' ≈ M * ref.liftq * (nrq .* Rf) atol = 1e-10
            @test M * ref.Ds + (M * ref.Ds)' ≈ M * ref.liftq * (nsq .* Rf) atol = 1e-10
            @test M * ref.Dt + (M * ref.Dt)' ≈ M * ref.liftq * (ntq .* Rf) atol = 1e-10
        end

        # Algebraic skew-symmetry and free-stream preservation on a strongly curved 3D PEC sphere.
        R, c = 1e-6, (1.1e-6, 1.1e-6, 1.1e-6)
        scene = Scene(size = (2.2e-6, 2.2e-6, 2.2e-6)) do s
            add!(s, Sphere(vacuum; center = c, radius = R))
            add!(s, Sphere(Medium("core"; eps_inf = 6.0); center = c, radius = R / 2))
        end
        sphere_m = ball_mesh_3d(center = c, radii = (R / 2, R), subdiv = 1)
        for N in 1:5
            dm = MP.dg_mesh(scene, NodalDGTD(; mesh = sphere_m, degree = N), MP.OpticalUnits())
            D_c = MP.build_curved_wadg_operators(Float64, dm)
            Np = MP.nnodes(dm)
            o = ones(Np)
            fs = maximum(maximum(abs, D_c[1:Np, α, 1:Np, ci] * o) / maximum(abs, D_c[1:Np, α, 1:Np, ci])
                         for α in 1:3, ci in 1:length(dm.curved))
            @test fs < 1e-11
        end
        for deg in (3, 4)
            ws = dg_workspace(scene, sphere_m; degree = deg)
            set_fields_3d!(ws, (x, y, z) -> (sin(3e6 * x), cos(4e6 * y), sin(2e6 * z),
                                             cos(2e6 * x), sin(5e6 * y), cos(3e6 * z)))
            # Evaluate the semi-discrete RHS once (a = 0, dt = 1) and test dW/dt = Σ (ε Eᵀ Mₖ f_E + Hᵀ Mₖ f_H) ≤ 0.
            MP.apply_term!(ws.states[1], ws, MP.RKStage(), MP.StageInfo(0, 0.0, 1.0, 0.0, 0.0))
            MP.KernelAbstractions.synchronize(ws.backend)
            m = ws.mesh
            q = Float64.(Array(ws.q))[1:MP.nnodes(m), :, :]
            rhs = Float64.(Array(ws.res))[1:MP.nnodes(m), :, :]
            dW = 0.0
            for k in 1:MP.nelements(m)
                Mk = MP.mass_matrix(m, k)
                ε = m.media[m.medium[k]].eps_inf
                for comp in 1:3
                    dW += ε * dot(view(q, :, comp, k), Mk, view(rhs, :, comp, k))
                end
                for comp in 4:6
                    dW += dot(view(q, :, comp, k), Mk, view(rhs, :, comp, k))
                end
            end
            @test dW < 0.0
            fill!(ws.res, 0)
        end
    end

    @testset "2.2-B spherical PEC cavity TE101: O(h^(N+1)) on curved 3D elements, energy never grows" begin
        R, c = 1e-6, (1.1e-6, 1.1e-6, 1.1e-6)
        exact(x, y, z, t) = spherical_cavity_te101((x - c[1]) / R, (y - c[2]) / R, (z - c[3]) / R, MP.c₀ * t / R)
        scene = Scene(size = (2.2e-6, 2.2e-6, 2.2e-6)) do s
            add!(s, Sphere(vacuum; center = c, radius = R))
        end
        # Concentric spherical meshes with subdiv = 0 (1 shell, 20 tets), subdiv = 1 (2 shells, 320 tets),
        # subdiv = 2 (4 shells, 3,200 tets) halve element edge length h at each refinement.
        meshes = [
            ball_mesh_3d(center = c, radii = (R,), subdiv = 0),
            ball_mesh_3d(center = c, radii = (0.5R, R), subdiv = 1),
            ball_mesh_3d(center = c, radii = (0.25R, 0.5R, 0.75R, R), subdiv = 2),
        ]
        # Verify N = 1, 2, 3 across 3 levels (and N = 4 on coarse + medium to keep CPU test time quick).
        for N in 1:3
            errs = Float64[]
            for msh in meshes
                ws = dg_workspace(scene, msh; degree = N)
                set_fields_3d!(ws, (x, y, z) -> exact(x, y, z, 0.0))
                W0 = MP.field_energy(ws)
                solve!(ws; tstop = 0.5R / MP.c₀)
                @test MP.field_energy(ws) ≤ W0 * (1 + 1e-13)
                push!(errs, dg3d_error(ws, exact))
            end
            order = log2(errs[2] / errs[3])
            @test order > N + 0.5
        end
        # Also verify N = 4 accuracy and energy stability on the curved sphere (2 shells -> ~1.2e-3).
        ws4 = dg_workspace(scene, meshes[2]; degree = 4)
        set_fields_3d!(ws4, (x, y, z) -> exact(x, y, z, 0.0))
        W0 = MP.field_energy(ws4)
        solve!(ws4; tstop = 0.5R / MP.c₀)
        @test MP.field_energy(ws4) ≤ W0 * (1 + 1e-13)
        @test dg3d_error(ws4, exact) < 2e-3
    end

    @testset "2.2-C energy of a curved 3D dielectric sphere never grows over 10,000 steps" begin
        R, c = 1e-6, (1.1e-6, 1.1e-6, 1.1e-6)
        scene = Scene(size = (2.2e-6, 2.2e-6, 2.2e-6)) do s
            add!(s, Sphere(vacuum; center = c, radius = R))
            add!(s, Sphere(Medium("dielectric"; eps_inf = 12.0); center = c, radius = R / 2))
        end
        # Curved icosahedral shell (320 tets, all curved on r = R/2 or r = R) stresses curved WADG stability.
        ws = dg_workspace(scene, ball_mesh_3d(center = c, radii = (R / 2, R), subdiv = 1); degree = 3)
        m = ws.mesh
        @test count(k -> m.media[m.medium[k]].eps_inf == 12, 1:MP.nelements(m)) == 80
        @test length(m.curved) == MP.nelements(m)
        set_fields_3d!(ws, (x, y, z) -> begin
            g = exp(-((x - c[1] - 0.3R)^2 + (y - c[2])^2 + (z - c[3])^2) / (0.25R)^2)
            (0.0, 0.5g, 0.0, 0.0, 0.0, g)
        end)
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

    @testset "2.2-D 3D dispersive gold: Drude + 2 critical points against exact box mode" begin
        a, b, d = 0.4e-6, 0.2e-6, 0.4e-6
        gold = gold_cp()
        scene = Scene(size = (a, b, d), background = gold)
        ws = dg_workspace(scene, box_mesh_3d(size = (a, b, d), n = (10, 1, 10)); degree = 4,
                          terms = (LinearMaxwell(), DispersivePoles()))
        kx, kz = π / a, π / d
        k = hypot(kx, kz)
        # Exact 3D PEC TE101 box mode: Ey vanishes on x = 0, a and z = 0, d; Ex = Ez = 0 everywhere.
        set_fields_3d!(ws, (x, y, z) -> (0.0, 0.0, 0.0,
                                         -(kz / k) * sin(kx * x) * cos(kz * z), 0.0,
                                          (kx / k) * cos(kx * x) * sin(kz * z)))
        solve!(ws; tstop = 5e-15)
        exact(x, y, z, t) = begin
            h, e = mode_amplitudes(gold, k, t)
            (0.0, e * sin(kx * x) * sin(kz * z) / MP.Z₀, 0.0,
             -(kz / k) * h * sin(kx * x) * cos(kz * z), 0.0,
              (kx / k) * h * cos(kx * x) * sin(kz * z))
        end
        @test dg3d_error(ws, exact) < 1e-6
    end

    @testset "2.2-E 3D total-field box and total-field sphere: no field leaks out" begin
        # 1. Total-field box along +z polarized along :x, surrounded by 3D CPML.
        L = 2.0e-6
        scene = Scene(size = (L, L, L))
        source = PlaneWavePulse(wavelength = 0.9e-6, duration = 4e-15, position = 1.0e-6,
                                axis = :z, polarization = :x, delay = 4.2e-6 / MP.c₀,
                                box = ((0.6e-6, 0.6e-6, 0.6e-6), (1.4e-6, 1.4e-6, 1.4e-6)))
        ws = dg_workspace(scene, box_mesh_3d(size = (L, L, L), n = (10, 10, 10)); degree = 3,
                          sources = (source,), boundaries = (CPML(thickness = 0.35e-6, reflection = 1e-6),),
                          monitors = (inside = FieldTrace(position = (1.0e-6, 1.0e-6, 1.0e-6), component = :Ex),
                                      insideH = FieldTrace(position = (1.0e-6, 1.0e-6, 1.0e-6), component = :Hy),
                                      side = FieldTrace(position = (1.5e-6, 1.0e-6, 1.0e-6), component = :Ex),
                                      front = FieldTrace(position = (1.0e-6, 1.0e-6, 1.5e-6), component = :Hy)))
        r = solve!(ws; tstop = 6.6e-6 / MP.c₀)
        @test peak(r.inside.values) > 0.9
        @test peak(r.insideH.values) * MP.Z₀ > 0.9
        @test peak(r.side.values) < 1e-3 * peak(r.inside.values)
        @test peak(r.front.values) * MP.Z₀ < 1e-3 * peak(r.inside.values)

        # 2. Total-field sphere inside a SphericalPML ball.
        c = (1.1e-6, 1.1e-6, 1.1e-6)
        scene_s = Scene(size = (2.2e-6, 2.2e-6, 2.2e-6))
        mesh_s = ball_mesh_3d(center = c, radii = (0.3e-6, 0.5e-6, 0.75e-6, 1.0e-6), subdiv = 1)
        src_s = PlaneWavePulse(wavelength = 0.9e-6, duration = 4e-15, position = c[3],
                               axis = :z, polarization = :x, delay = 4.2e-6 / MP.c₀,
                               sphere = (c, 0.5e-6))
        ws_s = dg_workspace(scene_s, mesh_s; degree = 4,
                            sources = (src_s,),
                            boundaries = (SphericalPML(center = c, inner_radius = 0.75e-6, outer_radius = 1.0e-6),),
                            monitors = (inside = FieldTrace(position = c, component = :Ex),
                                        outside = FieldTrace(position = (c[1] + 0.62e-6, c[2], c[3]), component = :Ex),
                                        outsideH = FieldTrace(position = (c[1], c[2], c[3] + 0.62e-6), component = :Hy)))
        rs = solve!(ws_s; tstop = 6.6e-6 / MP.c₀)
        @test peak(rs.inside.values) > 0.9
        @test peak(rs.outside.values) < 1e-3 * peak(rs.inside.values)
        @test peak(rs.outsideH.values) * MP.Z₀ < 1e-3 * peak(rs.inside.values)
    end

    @testset "2.2-F 3D absorbing layers: Cartesian CPML (vacuum + dielectric waveguide) and SphericalPML" begin
        # 1. Cartesian CPML in vacuum (PEC-compatible sin(π z / Lz) mode along x) vs long waveguide.
        function run_cpml_channel(Lx, nx, pml_d; dielectric = false, split = false)
            Ly = Lz = 0.4e-6
            scene = Scene(size = (Lx, Ly, Lz)) do s
                if dielectric || split
                    add!(s, Box(Medium("core"; eps_inf = 4.0); from = (0.0, 0.0, 0.0),
                                to = (Lx, Ly, split ? Lz / 2 : Lz)))
                end
            end
            c = Lx / 2
            factor = split ? 2 : 1
            probe_x = c + (split ? 0.2e-6 : 0.25e-6)
            mesh = box_mesh_3d(size = (Lx, Ly, Lz), n = (nx, 2, 2) .* factor)
            # The 0.12 µm pulse is narrow for this mesh: at the full 3D step its top frequencies
            # take about 1 rad per step. A quarter step keeps the time error below the layer's.
            model = MaxwellModel(scene; terms = (LinearMaxwell(),),
                                 boundaries = pml_d === nothing ? () : (CPML(thickness = pml_d, axes = (:x,), reflection = 1e-6),),
                                 monitors = (probe = FieldTrace(position = (probe_x, Ly / 2, Lz / 2), component = :Ey),))
            ws = discretize(model, NodalDGTD(; mesh, degree = 3, courant = 0.225); backend = BACKEND, verbose = false)
            if split && pml_d !== nothing
                ids = ws.mesh.medium[ws.states[2].elements_host]
                @test length(unique(ids)) == 2
            end
            set_fields_3d!(ws, (x, y, z) -> (0.0, exp(-((x - c) / 0.12e-6)^2) * sin(π * z / Lz), 0.0, 0.0, 0.0, 0.0))
            return solve!(ws; tstop = 2.6e-6 / MP.c₀).probe
        end
        v_pml = run_cpml_channel(1.6e-6, 8, 0.4e-6; dielectric = false)
        v_ref = run_cpml_channel(4.0e-6, 20, nothing; dielectric = false)
        @test peak(v_pml.values .- interp_trace(v_ref.t, v_ref.values, v_pml.t)) < 5e-3 * peak(v_ref.values)

        # Uniform dielectric (ε∞ = 4).
        d_pml = run_cpml_channel(1.6e-6, 8, 0.4e-6; dielectric = true)
        d_ref = run_cpml_channel(4.0e-6, 20, nothing; dielectric = true)
        @test peak(d_pml.values .- interp_trace(d_ref.t, d_ref.values, d_pml.t)) < 5e-3 * peak(d_ref.values)

        # Same physical vertex and core-side trace in the short and extended domains.
        a = run_cpml_channel(1.6e-6, 8, 0.4e-6; split = true)
        b = run_cpml_channel(4.0e-6, 20, nothing; split = true)
        @test a.medium == b.medium == "core"
        @test a.position[1] ≈ 1.0e-6 && b.position[1] ≈ 2.2e-6
        @test peak(a.values .- interp_trace(b.t, b.values, a.t)) < 5e-3 * peak(b.values)

        # 2. SphericalPML against a larger ball without PML.
        function run_spml(radii, pml_r0)
            Rmax = radii[end]
            c = (Rmax + 0.1e-6, Rmax + 0.1e-6, Rmax + 0.1e-6)
            L = 2 * (Rmax + 0.1e-6)
            scene = Scene(size = (L, L, L))
            model = MaxwellModel(scene; terms = (LinearMaxwell(),),
                                 boundaries = pml_r0 === nothing ? () :
                                     (SphericalPML(center = c, inner_radius = pml_r0, outer_radius = Rmax, reflection = 1e-6),),
                                 monitors = (probe = FieldTrace(position = (c[1] + 0.3e-6, c[2], c[3]), component = :Ey),))
            ws = discretize(model, NodalDGTD(; mesh = ball_mesh_3d(center = c, radii = radii, subdiv = 1), degree = 3,
                                             courant = 0.225); backend = BACKEND, verbose = false)  # as above
            set_fields_3d!(ws, (x, y, z) -> begin
                g = exp(-((x - c[1])^2 + (y - c[2])^2 + (z - c[3])^2) / (0.14e-6)^2)
                (0.0, g, 0.0, 0.0, 0.0, 0.0)
            end)
            return solve!(ws; tstop = 2.4e-6 / MP.c₀).probe
        end
        s_pml = run_spml((0.25e-6, 0.50e-6, 0.75e-6, 1.00e-6, 1.25e-6), 0.75e-6)
        s_ref = run_spml((0.25e-6, 0.50e-6, 0.75e-6, 1.00e-6, 1.25e-6, 1.50e-6, 1.75e-6, 2.00e-6), nothing)
        @test peak(s_pml.values .- interp_trace(s_ref.t, s_ref.values, s_pml.t)) < 1e-2 * peak(s_ref.values)
    end

    @testset "2.2-G what 3D NodalDGTD refuses" begin
        L = 1e-6
        scene3 = Scene(size = (L, L, L))
        mesh3 = box_mesh_3d(size = (L, L, L), n = (2, 2, 2))
        # Dimension mismatch
        @test_throws ArgumentError dg_workspace(Scene(size = (L, L)), mesh3)
        @test_throws ArgumentError dg_workspace(scene3, rectangle_mesh(size = (L, L), n = (2, 2)))
        # Unsupported terms/monitors
        @test_throws ArgumentError dg_workspace(scene3, mesh3; boundaries = (MurBoundary(),))
        @test_throws ArgumentError dg_workspace(scene3, mesh3; monitors = (e = EnergyLedger(),))
        # SphericalPML refused on YeeFDTD and 2D DGTD
        spml = SphericalPML(center = (L / 2, L / 2, L / 2), inner_radius = 0.3L, outer_radius = 0.45L)
        @test_throws ArgumentError discretize(MaxwellModel(scene3; terms = (LinearMaxwell(),), boundaries = (spml,)),
                                              YeeFDTD(dx = 100e-9); backend = BACKEND, verbose = false)
        @test_throws ArgumentError dg_workspace(Scene(size = (L, L)), rectangle_mesh(size = (L, L), n = (2, 2));
                                                boundaries = (spml,))
        # PlaneWavePulse sphere refused on YeeFDTD and 2D DGTD
        psph = PlaneWavePulse(wavelength = 0.7e-6, duration = 4e-15, position = L / 2,
                              axis = :z, polarization = :x, sphere = ((L / 2, L / 2, L / 2), 0.3L))
        @test_throws ArgumentError discretize(MaxwellModel(scene3; terms = (LinearMaxwell(),), sources = (psph,)),
                                              YeeFDTD(dx = 100e-9); backend = BACKEND, verbose = false)
        @test_throws ArgumentError dg_workspace(Scene(size = (L, L)), rectangle_mesh(size = (L, L), n = (2, 2));
                                                sources = (psph,))
        # Points outside the scene
        @test_throws ArgumentError dg_workspace(Scene(size = (L / 2, L, L)), mesh3)
        # Straddling element (sphere interface not followed by box mesh)
        straddle = Scene(size = (L, L, L)) do s
            add!(s, Sphere(Medium("glass"; eps_inf = 2.25); center = (L / 2, L / 2, L / 2), radius = 0.3L))
        end
        @test_throws ArgumentError dg_workspace(straddle, mesh3)
        # Hanging 3D vertex on a boundary face: vertex 5 lies inside face (1, 2, 3) of tet 1.
        pts_hang = [(0.0, 0.0, 0.5L), (L, 0.0, 0.5L), (0.0, L, 0.5L), (0.0, 0.0, L),
                    (L / 3, L / 3, 0.5L), (0.0, 0.0, 0.0)]
        hanging3d = TetrahedronMesh(pts_hang, [(1, 2, 3, 4), (1, 2, 5, 6)])
        @test_throws ArgumentError dg_workspace(scene3, hanging3d)
        # The same on a slanted face of a nanometre mesh far from the origin, where rounding
        # leaves the hanging point slightly off the face's plane.
        P(p) = ntuple(i -> 0.4e-6 + 2e-9 * p[i], 3)
        fa, fb, fc = P((1.0, 1.0, 1.0)), P((2.0, 1.1, 1.3)), P((1.2, 2.0, 1.7))
        fh = ntuple(i -> 0.3fa[i] + 0.3fb[i] + 0.4fc[i], 3)
        hanging_nm = TetrahedronMesh([fa, fb, fc, P((1.3, 1.3, 2.5)), fh, P((1.4, 1.5, 0.2))],
                                     [(1, 2, 3, 4), (1, 2, 5, 6)])
        @test_throws ArgumentError dg_workspace(Scene(size = (1e-6, 1e-6, 1e-6)), hanging_nm)
        # Dispersive medium inside CPML or SphericalPML refused
        disp_scene = Scene(size = (L, L, L), background = gold_cp())
        @test_throws ArgumentError dg_workspace(disp_scene, mesh3; terms = (LinearMaxwell(), DispersivePoles()),
                                                boundaries = (CPML(thickness = 0.2L),))
        @test_throws ArgumentError dg_workspace(disp_scene, mesh3; terms = (LinearMaxwell(), DispersivePoles()),
                                                boundaries = (spml,))
    end

    @testset "2.2-H the time step is measured on the mesh" begin
        # The region where u′ = λu stays bounded: the 3D Float64 method (LSRK14) reaches 18.5
        # along −1 and 6.08 along i; the one for 2D and Float32 fields (LSRK5) 4.66 and 3.34.
        @test 18.4 < MP.lsrk_reach(complex(-1.0)) < 18.6
        @test 6.0 < MP.lsrk_reach(complex(0.0, 1.0)) < 6.2
        @test 4.6 < MP.lsrk_reach(complex(-1.0), MP.LSRK5) < 4.7
        @test 3.3 < MP.lsrk_reach(complex(0.0, 1.0), MP.LSRK5) < 3.4
        # A box of straight tetrahedra and a ball of curved ones have very different limits per
        # inscribed radius r. Stepping random fields put the true edges (N = 3) at 1.776–1.793 r
        # (box) and 3.038–3.066 r (ball).
        R, c = 1e-6, (1.1e-6, 1.1e-6, 1.1e-6)
        box = Scene(size = (1e-6, 1e-6, 1e-6))
        boxm = box_mesh_3d(size = (1e-6, 1e-6, 1e-6), n = (3, 3, 3))
        ball = Scene(size = (2.2e-6, 2.2e-6, 2.2e-6)) do s
            add!(s, Sphere(vacuum; center = c, radius = R))
            add!(s, Sphere(Medium("core"; eps_inf = 2.0); center = c, radius = R / 2))
        end
        ballm = ball_mesh_3d(center = c, radii = (R / 2, R), subdiv = 1)
        for (scene, msh, lo, hi) in ((box, boxm, 1.75, 1.793), (ball, ballm, 3.0, 3.066))
            ws = dg_workspace(scene, msh; degree = 3)
            r = minimum(ws.mesh.size)
            @test lo < ws.mesh.dt_limit / r < hi
            @test ws.mesh.dt ≈ 0.9 * ws.mesh.dt_limit
            @test MP.rk_method(ws) === MP.LSRK14
            # Float32 fields keep the five-stage method and its 4 times shorter step.
            ws32 = discretize(MaxwellModel(scene; terms = (LinearMaxwell(),)), NodalDGTD(; mesh = msh, degree = 3);
                              backend = BACKEND, precision = MixedPrecision(), verbose = false)
            @test MP.rk_method(ws32) === MP.LSRK5
            @test 3.9 < ws.mesh.dt_limit / ws32.mesh.dt_limit < 4.05
        end
        # Rough fields on the box: the energy falls at courant 0.95 and blows up at 1.1, so the
        # measured limit is neither far too small nor too large.
        function grows(courant)
            ws = discretize(MaxwellModel(box; terms = (LinearMaxwell(),)), NodalDGTD(; mesh = boxm, degree = 3, courant);
                            backend = BACKEND, verbose = false)
            q = Array(ws.q)
            for k in axes(q, 3), comp in 1:6, n in 1:MP.nnodes(ws.mesh)
                q[n, comp, k] = sin(12.9898 * (n + 7comp + 50k))
            end
            copyto!(ws.q, q)
            W0 = MP.field_energy(ws)
            for _ in 1:3000
                step!(ws)
            end
            W1 = MP.field_energy(ws)
            return !isfinite(W1) || W1 > W0
        end
        @test !grows(0.95)
        @test grows(1.1)
    end

    @testset "2.2-I outer boundary: conductor or absorbing" begin
        L = 1e-6
        box = Scene(size = (L, L, L))
        boxm = box_mesh_3d(size = (L, L, L), n = (3, 3, 3))
        @test_throws ArgumentError NodalDGTD(mesh = boxm, boundary = :open)
        settings(b) = NodalDGTD(; mesh = boxm, degree = 3, boundary = b)
        # :auto is absorbing exactly when the model has an absorbing layer.
        plain = MaxwellModel(box; terms = (LinearMaxwell(),))
        layered = MaxwellModel(box; terms = (LinearMaxwell(),),
                               boundaries = (SphericalPML(center = (L / 2, L / 2, L / 2), inner_radius = 0.3L, outer_radius = 0.45L),))
        outer(model, b) = extrema(discretize(model, settings(b); backend = BACKEND, verbose = false).mesh.exterior)[1]
        @test outer(plain, :auto) == 0
        @test outer(layered, :auto) == -1
        @test outer(plain, :absorbing) == -1
        @test outer(layered, :conductor) == 0
        # A pulse in the middle leaves through an absorbing boundary and stays inside a conductor.
        # The Gaussian Eʸ has a divergence, whose static field (about a quarter of the energy)
        # cannot leave; the propagating rest is gone after two crossings.
        function energy_left(b)
            ws = discretize(plain, settings(b); backend = BACKEND, verbose = false)
            g(x, y, z) = exp(-((x - L / 2)^2 + (y - L / 2)^2 + (z - L / 2)^2) / (0.25L)^2)
            set_initial_field!(ws, (x, y, z) -> (0.0, g(x, y, z), 0.0); H = (x, y, z) -> (0.0, 0.0, g(x, y, z) / 376.730313))
            W0 = MP.field_energy(ws)
            solve!(ws; tstop = 2L / 299792458)
            W2 = MP.field_energy(ws) / W0
            solve!(ws; tstop = 3L / 299792458)
            return W2, MP.field_energy(ws) / W0
        end
        a2, a3 = energy_left(:absorbing)
        @test a3 < 0.3
        @test abs(a3 - a2) < 1e-3
        @test energy_left(:conductor)[2] > 0.95
    end
end
