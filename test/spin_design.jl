# Stop 6.3: adjoint gradients for coupled Maxwell–DynamicLLG ferromagnet runs on Yee grids and 3D DG meshes.

"Deterministic pseudo-random numbers of shape `dims` from an integer `seed`, without depending on `Random`."
spin_noise(seed, dims...) = [cos(1.7320508 * (seed * 97 + k)) + 0.5 * sin(2.2360679 * (seed * 31 + k)) for k in reshape(1:prod(dims), dims...)]
spin_vec3(seed, n) = [ntuple(a -> cos(1.7320508 * (seed * 97 + 3c + a)) + 0.5 * sin(2.2360679 * (seed * 31 + 3c + a)), 3) for c in 1:n]
spin_unit3(seed, n) = [v ./ sqrt(MP.dot3(v, v)) for v in spin_vec3(seed, n)]

"Weighted light inner product supporting workspaces with or without DispersivePoles and AnisotropicSubpixel."
function spin_light_product(back, fwd::MP.YeeWorkspace)
    grid, place = fwd.grid, CartesianIndices(size(fwd.E))
    vol(field) = [MP.site_volume(grid, field, I[4], Tuple(I)[1:3]) for I in place]
    D = fwd.material.eps_inf[Int.(Array(fwd.material.class))] .* Array(fwd.E)
    tensor = fwd.material.tensor
    tensor === nothing || (D[tensor.host.site] .= Array(only(s for s in fwd.states if s isa MP.LinearMaxwellState).D))
    val = sum(vol(:E) .* Array(back.E) .* D) - sum(vol(:H) .* Array(back.H) .* Array(fwd.H))
    p = MP.maybe_pole_state(fwd)
    if p !== nothing
        μ = MP.maybe_pole_state(back)
        fill_, first, med, coeff = Array(p.entry_fill), Array(p.entry_first), Array(p.entry_medium), Array(p.coeff)
        J, P = zeros(size(p.J)), zeros(size(p.J))
        for site in eachindex(p.site_volume), e in first[site]:first[site + 1]-1, q in axes(J, 1)
            c = coeff[q, med[e]]
            c.S == 0 && continue
            J[q, e] = -fill_[e] * p.site_volume[site] / c.S
            P[q, e] = -J[q, e] * c.ω₀²
        end
        val += sum(J .* Array(μ.J) .* Array(p.J)) + sum(P .* Array(μ.P) .* Array(p.P))
    end
    return val
end

function spin_light_product(back, fwd::MP.DGWorkspace)
    (; mesh) = fwd
    D, N = Val(MP.dimension(fwd)), MP.nnodes(mesh)
    q, p = Array(fwd.q), Array(back.q)
    val = sum((c ≤ MP.dimension(fwd) ? mesh.media[mesh.medium[k]].eps_inf : -1) * MP.dot(p[1:N, c, k], MP.mass_matrix(mesh, k), q[1:N, c, k])
              for c in axes(q, 2), k in 1:MP.nelements(mesh))
    po = MP.maybe_pole_state(fwd)
    if po !== nothing
        μ = MP.maybe_pole_state(back)
        coeff, med, np = Array(po.coeff), Array(po.medium), Array(po.npoles)
        at(A, d, c, i) = [MP.pole_value(A, j, d, c, i, D) for j in 1:N]
        J, P, μJ, μP = map(Array, (po.J, po.P, μ.J, μ.P))
        for (d, k) in enumerate(Int.(Array(po.elements))), i in 1:np[med[d]], c in 1:MP.dimension(fwd)
            (; S, ω₀²) = coeff[i, med[d]]
            val += -MP.dot(at(μJ, d, c, i), MP.mass_matrix(mesh, k), at(J, d, c, i)) / S +
                   ω₀² / S * MP.dot(at(μP, d, c, i), MP.mass_matrix(mesh, k), at(P, d, c, i))
        end
    end
    return val
end

"Exact 3-step coupled Maxwell–LLG transpose dot-product check for initial light + spin perturbations."
function spin_dot_error(scene, settings, boundaries, medium; has_poles = false, has_voigt = false, has_ife = false, reverse = true, nsteps = 3, perturb_m = true)
    energies = (Zeeman((0.1, -0.2, 0.5)), UniaxialAnisotropy(1e5; axis = (0.2, 0.3, 1.0)), Exchange(1.3e-11), SpinCubic(3e4), SpinDMI(2e-3))
    terms = Any[LinearMaxwell()]
    has_poles && push!(terms, DispersivePoles())
    has_voigt && push!(terms, VoigtGyrotropy())
    has_ife && push!(terms, InverseFaradayTorque(medium; strength = 2e-15, wavelength = 800e-9))
    push!(terms, DynamicLLG(medium; saturation = 8e5, damping = 0.08, demagnetization = (0.1, 0.2, 0.7), temperature = 200.0,
                            energies, cell = settings isa YeeFDTD ? 20e-9 : 0.1e-6, seed = 5))
    model = MaxwellModel(scene; terms = Tuple(terms), boundaries, monitors = (; final = MagnetSnapshot()))
    options = (; backend = BACKEND, precision = Float64Precision(), units = OpticalUnits(), verbose = false)
    ws0 = discretize(model, settings; options...)
    n, is_yee = length(MP.magnet_of(ws0.states).spins.m), ws0 isa MP.YeeWorkspace

    function rand_fields(ws, seed, scale)
        if is_yee
            place, nc, per = CartesianIndices(size(ws.E)), MP.ncells(ws.grid), MP.periodic_axes(ws.grid)
            aE = [MP.is_active_E(I[4], Tuple(I)[1:3], nc, per) for I in place]
            aH = [MP.is_active_H(I[4], Tuple(I)[1:3], nc) for I in place]
            p = MP.maybe_pole_state(ws)
            return (; E = scale .* spin_noise(seed, size(ws.E)...) .* aE, H = scale .* spin_noise(seed + 1, size(ws.H)...) .* aH,
                    J = p === nothing ? nothing : scale .* spin_noise(seed + 2, size(p.J)...), P = p === nothing ? nothing : scale .* spin_noise(seed + 3, size(p.P)...))
        else
            (; mesh) = ws; N, K = MP.nnodes(mesh), MP.nelements(mesh)
            q = zeros(size(ws.q)); q[1:N, :, 1:K] .= scale .* spin_noise(seed, N, size(q, 2), K)
            p = MP.maybe_pole_state(ws)
            J = p === nothing ? nothing : scale .* spin_noise(seed + 2, size(p.J)...)
            P = if p === nothing
                nothing
            else
                arr = zeros(size(p.P))
                coeff, med, np = Array(p.coeff), Array(p.medium), Array(p.npoles)
                for d in eachindex(med), i in 1:np[med[d]]
                    coeff[i, med[d]].ω₀² == 0 && continue
                    r = scale .* spin_noise(seed + 3 + 7i + d, N, 3)
                    foreach(I -> arr[MP.pole_place(I[1], d, I[2], i, Val(3))...] = r[I], CartesianIndices(r))
                end
                arr
            end
            return (; q, J, P)
        end
    end
    base_f, δf = rand_fields(ws0, 11, 1e8), rand_fields(ws0, 22, 1e8)
    base_m = spin_unit3(33, n)
    δm = spin_vec3(44, n)

    function load(sf, sm)
        ws = discretize(model, settings; options...)
        if is_yee
            copyto!(ws.E, base_f.E .+ sf .* δf.E); copyto!(ws.H, base_f.H .+ sf .* δf.H)
            p = MP.maybe_pole_state(ws); p === nothing || (copyto!(p.J, base_f.J .+ sf .* δf.J); copyto!(p.P, base_f.P .+ sf .* δf.P))
        else
            copyto!(ws.q, base_f.q .+ sf .* δf.q); MP.fill_halo!(ws)
            p = MP.maybe_pole_state(ws); p === nothing || (copyto!(p.J, base_f.J .+ sf .* δf.J); copyto!(p.P, base_f.P .+ sf .* δf.P))
        end
        ms = MP.magnet_of(ws.states)
        copyto!(ms.spins.m, [base_m[c] .+ sm .* δm[c] for c in 1:n])
        MP.spin_optical_columns!(BACKEND)(ms.spins.shown, ms.spins.m, 1.0; ndrange = n)
        MP.carried_magnetization!(BACKEND)(ms.carried, ms.spins.m, ms.coupling.axis, ms.coupling.spread, ms.M_s; ndrange = length(ms.carried))
        foreach(st -> MP.refresh_term!(st, ws), ws.states)
        g = findfirst(st -> st isa Union{MP.VoigtGyrotropyYeeState,MP.VoigtGyrotropyDGState}, ws.states)
        g === nothing || MP.set_values!(ws.states[g])
        return ws
    end

    ws = load(0.0, 0.0)
    ms = MP.magnet_of(ws.states)
    rec = MP.LightRecord(ws, medium, nsteps + 1; need_currents = MP.needs_currents(ws, ms))
    m_rec = [similar(ms.spins.m) for _ in 1:nsteps+1]
    app_rec = [similar(ms.spins.m) for _ in 1:nsteps]
    opt_rec = [ms.optical === nothing ? nothing : similar(ms.optical) for _ in 1:nsteps]
    has_react, rec_app! = !isempty(ms.stray.reaction.col), MP.record_applied!(BACKEND)
    MP.record_spin_level!(rec, ws, 1); copyto!(m_rec[1], ms.spins.m)
    for k in 1:nsteps
        is_yee && opt_rec[k] !== nothing && copyto!(opt_rec[k], ms.optical)
        MP.recorded_spin_step!(MP.repeated_step!, ws, k, rec, k)
        copyto!(m_rec[k + 1], ms.spins.m)
        !is_yee && opt_rec[k] !== nothing && copyto!(opt_rec[k], ms.optical)
        has_react ? rec_app!(app_rec[k], ms.spins.field, m_rec[k], ms.spins.middle, ms.stray.reaction, ms.spins.law.saturation; ndrange = n) :
                    copyto!(app_rec[k], ms.spins.field)
    end

    lb = MP.light_back(model, ws, nsteps, settings, options; reverse)
    out_f = rand_fields(lb.ws, 77, is_yee ? 1e-4 : 1e-2)
    if is_yee
        copyto!(lb.ws.E, out_f.E); copyto!(lb.ws.H, out_f.H)
        p = MP.maybe_pole_state(lb.ws); p === nothing || (copyto!(p.J, out_f.J); copyto!(p.P, out_f.P))
        foreach(st -> MP.refresh_term!(st, lb.ws), lb.ws.states)
    else
        copyto!(lb.ws.q, out_f.q); MP.fill_halo!(lb.ws)
        p = MP.maybe_pole_state(lb.ws); p === nothing || (copyto!(p.J, out_f.J); copyto!(p.P, out_f.P))
    end
    lb_out = deepcopy(lb.ws)
    λm_out = spin_vec3(88, n)
    λl_out = 1e-4 .* spin_noise(99, n)

    way = MP.LLGBack(ws, ms, ())
    copyto!(way.λ_m, λm_out); copyto!(way.λ_lost, λl_out)
    dt, dt_si = MP.time_step(ws), MP.si(ws.units, MP.time_step(ws), MP.Time())
    for step_n in nsteps-1:-1:0
        k = step_n + 1
        if is_yee
            MP.set_spin_step!(lb, m_rec[k], reverse)
            on_H(w) = begin
                MP.spin_step_back!(way, w.H, m_rec[k], app_rec[k], opt_rec[k], step_n + 1, dt_si)
                MP.add_turn!(way, MP.magnetization_slopes(lb), m_rec[k])
            end
            MP.step_back!(lb, rec, k, MP.StepInfo(step_n, step_n * dt, dt), (w, ph, info) -> nothing; on_H)
            MP.set_spin_field!(lb, way.by_field)
        else
            MP.spin_step_back!(way, lb.ws.q, m_rec[k], app_rec[k], opt_rec[k], step_n + 1, dt_si)
            MP.take_spin_light_back!(lb, rec, 0, step_n, m_rec[k], way.by_field, (w, ph, info) -> nothing; reverse)
            MP.add_turn!(way, MP.magnetization_slopes(lb), m_rec[k])
        end
    end
    way.μ_last === nothing || way.kernels.flush_last!(lb.ws.H, way.μ_last, ms.coupling.site; ndrange = length(way.μ_last))

    # Build δ workspace to evaluate ⟨μ_in, δy⟩.
    ws_δ = discretize(model, settings; options...)
    if is_yee
        copyto!(ws_δ.E, δf.E); copyto!(ws_δ.H, δf.H)
        p = MP.maybe_pole_state(ws_δ); p === nothing || (copyto!(p.J, δf.J); copyto!(p.P, δf.P))
        foreach(st -> MP.refresh_term!(st, ws_δ), ws_δ.states)
    else
        copyto!(ws_δ.q, δf.q); MP.fill_halo!(ws_δ)
        p = MP.maybe_pole_state(ws_δ); p === nothing || (copyto!(p.J, δf.J); copyto!(p.P, δf.P))
    end
    h = 1e-3                      # for smaller steps, rounding outweighs the error of the transpose
    sm_scale = perturb_m ? 1.0 : 0.0
    J_s(s) = begin
        w = load(s, sm_scale * s)
        foreach(_ -> MP.step_unwatched!(w), 1:nsteps)
        m2 = MP.magnet_of(w.states)
        spin_light_product(lb_out, w) + sum(MP.dot3(λm_out[c], Array(m2.spins.m)[c]) for c in 1:n) + MP.dot(λl_out, Array(m2.spins.lost))
    end
    lhs = (8 * (J_s(h) - J_s(-h)) - (J_s(2h) - J_s(-2h))) / (12h)
    rhs = spin_light_product(lb.ws, ws_δ) + sm_scale * sum(MP.dot3(Array(way.λ_m)[c], δm[c]) for c in 1:n)
    return abs(lhs - rhs) / max(abs(lhs), abs(rhs))
end

@testset "6.3-A. exact transpose of DynamicLLG and coupled Maxwell–LLG steps" begin
    # 1. Analytic llg_step_vjp against ForwardDiff to machine precision.
    m0 = only(spin_unit3(42, 1))
    B0, λ0 = 0.5 .* only(spin_vec3(43, 1)), only(spin_vec3(44, 1))
    α0, γdt = 0.15, 0.08
    m⁺, lm, lB, dα, dγdt = MP.llg_step_vjp(λ0, m0, B0, α0, γdt)
    @test all(isapprox.(m⁺, MP.llg_step(m0, B0, α0, γdt); atol = 1e-15))
    dm, dB, da, dg = only(spin_vec3(45, 1)), only(spin_vec3(46, 1)), 0.3, -0.2
    exact_llg = MP.ForwardDiff.derivative(s -> MP.dot3(λ0, MP.llg_step(m0 .+ s .* dm, B0 .+ s .* dB, α0 + s * da, γdt + s * dg)), 0.0)
    an_llg = MP.dot3(lm, dm) + MP.dot3(lB, dB) + dα * da + dγdt * dg
    @test abs(an_llg - exact_llg) < 1e-14 * abs(exact_llg)

    # 2. Nested-dual energy_field_vjp across all 5 energies (built-in + custom Cubic & asymmetric DMI) on non-uniform periodic 2×2×2 cells.
    law = MP.SpinLaw(saturation = 8e5, damping = 0.08, temperature = 300.0, demagnetization = (0.1, 0.2, 0.7),
                     energies = (Zeeman((0.1, -0.2, 0.4)), UniaxialAnisotropy(2e5; axis = (1.0, 2.0, 3.0)),
                                 Exchange(1.3e-11), SpinCubic(5e4), SpinDMI(3e-3)))
    grid = MP.MagneticCells((0.0, 0.0, 0.0), (10e-9, 10e-9, 10e-9), (2, 2, 2), (20e-9, Inf, Inf))
    links = MP.cell_links(grid, collect(1:8), [1e-24 * (0.7 + 0.1 * c) for c in 1:8], MP.CPU())
    ms = spin_unit3(50, 8)
    δms = spin_vec3(51, 8)
    λBs = spin_vec3(52, 8)
    exact_en = MP.ForwardDiff.derivative(s -> sum(MP.dot3(λBs[c], MP.energy_field(law, links, [ms[i] .+ s .* δms[i] for i in 1:8], c)) for c in 1:8), 0.0)
    an_en = sum(MP.dot3(MP.energy_field_vjp(law, links, ms, λBs, c), δms[c]) for c in 1:8)
    @test abs(an_en - exact_en) < 1e-14 * abs(exact_en)

    # 3. Exact 3D DG coupling duality ⟨μ_H, M P m⟩ == ⟨G μ_H, V_int m⟩ on straight box and curved sphere.
    diel = yig()
    c_sph = (0.6e-6, 0.6e-6, 0.6e-6)
    for (scene, mesh, cell_w) in (
            (Scene(s -> add!(s, Box(diel; from = (0.0, 0.0, 0.0), to = (0.2e-6, 0.1e-6, 0.2e-6))); size = (0.2e-6, 0.2e-6, 0.2e-6)),
             box_mesh_3d(size = (0.2e-6, 0.2e-6, 0.2e-6), n = (2, 2, 2)), 0.1e-6),
            (Scene(s -> add!(s, Sphere(diel; center = c_sph, radius = 0.12e-6)); size = (1.2e-6, 1.2e-6, 1.2e-6)),
             ball_mesh_3d(center = c_sph, radii = (0.12e-6, 0.28e-6, 0.45e-6), subdiv = 1), 0.12e-6))
        ws = discretize(MaxwellModel(scene; terms = (LinearMaxwell(), DynamicLLG(diel; saturation = 8e5, damping = 0.08, cell = cell_w))),
                        NodalDGTD(; mesh, degree = 2); backend = MP.CPU(), verbose = false)
        ms_s = MP.magnet_of(ws.states); cp = ms_s.coupling
        N, K = MP.nnodes(ws.mesh), MP.nelements(ws.mesh)
        μq = zeros(size(ws.q)); μq[1:N, :, 1:K] .= spin_noise(1, N, 6, K)
        mv = spin_vec3(10, length(ms_s.spins.m))
        Pm = zeros(size(ws.q)); sp = MP.host_rows(cp.spread); site = Int.(Array(cp.site)); ax = Int.(Array(cp.axis))
        for s in eachindex(site)
            Pm[site[s]] = sum(sp.weight[k] * mv[sp.col[k]][ax[s]] for k in sp.first[s]:sp.first[s+1]-1; init = 0.0)
        end
        lhs_d = sum(MP.dot(μq[1:N, a, k], MP.mass_matrix(ws.mesh, k), Pm[1:N, a, k]) for a in 4:6, k in 1:K)
        ga = MP.host_rows(cp.gather)
        rhs_d = sum(cp.volume[ci] * mv[ci][a] * sum(ga.weight[k] * μq[site[ga.col[k]]] for k in ga.first[a + 3*(ci-1)]:ga.first[a + 3*(ci-1) + 1]-1; init = 0.0)
                    for ci in eachindex(mv), a in 1:3)
        @test abs(lhs_d - rhs_d) < 1e-14 * abs(lhs_d)
    end

    # 4. 3-step coupled Maxwell–LLG dot-product tests on Yee (1D, 3D AnisotropicSubpixel) and 3D DG (straight & curved), failing without -m reversal.
    mag = turning()
    sc1d = Scene(s -> add!(s, Box(diel; from = (0.04e-6,), to = (0.08e-6,))); size = (0.12e-6,))
    sc1m = Scene(s -> add!(s, Box(mag; from = (0.04e-6,), to = (0.08e-6,))); size = (0.12e-6,))
    sc3s = Scene(s -> add!(s, Sphere(diel; center = (40e-9, 40e-9, 40e-9), radius = 25e-9)); size = (80e-9, 80e-9, 80e-9))
    mesh3 = box_mesh_3d(size = (0.2e-6, 0.2e-6, 0.2e-6), n = (2, 2, 2))
    sc3d = Scene(s -> add!(s, Box(diel; from = (0.0, 0.0, 0.0), to = (0.2e-6, 0.1e-6, 0.2e-6))); size = (0.2e-6, 0.2e-6, 0.2e-6))
    sc3m = Scene(s -> add!(s, Box(mag; from = (0.0, 0.0, 0.0), to = (0.2e-6, 0.1e-6, 0.2e-6))); size = (0.2e-6, 0.2e-6, 0.2e-6))
    @test spin_dot_error(sc1d, YeeFDTD(dx = 10e-9), (), diel) < 1e-9
    @test spin_dot_error(sc1d, YeeFDTD(dx = 10e-9), (), diel; has_ife = true) < 1e-9
    @test spin_dot_error(sc1m, YeeFDTD(dx = 10e-9), (), mag; has_poles = true, has_voigt = true, has_ife = true) < 1e-7
    @test spin_dot_error(sc1m, YeeFDTD(dx = 10e-9), (), mag; has_poles = true, has_voigt = true, has_ife = true, reverse = false) > 1e-4
    @test spin_dot_error(sc3s, YeeFDTD(dx = 10e-9, subpixel = AnisotropicSubpixel()), (), diel; has_ife = true) < 1e-9
    @test spin_dot_error(sc3d, NodalDGTD(mesh = mesh3, degree = 2), (), diel; has_ife = true) < 1e-9
    @test spin_dot_error(sc3m, NodalDGTD(mesh = mesh3, degree = 2), (), mag; has_poles = true, has_voigt = true, has_ife = true, perturb_m = false) < 1e-9
    @test spin_dot_error(sc3m, NodalDGTD(mesh = mesh3, degree = 2), (), mag; has_poles = true, has_voigt = true, has_ife = true, perturb_m = false, reverse = false) > 1e-3
    @test spin_dot_error(sc3m, NodalDGTD(mesh = mesh3, degree = 2), (), mag; has_poles = true, has_voigt = true, has_ife = true) < 1e-9
end

@testset "6.3-B. derivatives of coupled DynamicLLG runs on Yee grids" begin
    for (kind, kw, reversal) in (
            (:film, (;), 0.0),
            (:circular, (; D = 1, temperature = 200.0, after = 2e-14), 1e-3),
            (:circular, (; D = 3, after = 1e-14), 1e-3),
            (:sphere, (; after = 1e-14), 0.0),
            (:particle, (;), 5e-5),
            (:dipole, (;), 0.0),
            (:guide, (;), 0.0))
        run = spin_run(kind; kw...)
        check = switching_check(run; together = true, step = 1e-6)
        size_ = abs(only(check.differences))
        @test check.value == check.plain
        @test abs(only(check.gradient) - only(check.differences)) < 1e-6 * size_
        if reversal > 0
            wrong = switching_check(run; differences = false, together = true, reverse = false)
            @test abs(only(wrong.gradient) - only(check.gradient)) ≥ reversal * size_
        end
        # Checkpointed short stretches must match the full-record gradient bit for bit.
        kind in (:film, :sphere) && @test switching_check(run; differences = false, together = true, stretch = 40).gradient == check.gradient
    end
end

@testset "6.3-C. every DynamicLLG parameter and custom MagneticEnergy" begin
    options = (; backend = BACKEND, verbose = false)
    mag = turning()
    scene = Scene(s -> add!(s, Box(mag; from = (0.16e-6,), to = (0.24e-6,))); size = (0.4e-6,))
    function full_model(θ)
        u = (sin(θ.u_ang), 0.3, cos(θ.u_ang))
        return MaxwellModel(scene;
            terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(),
                     InverseFaradayTorque(mag; strength = θ.ife, wavelength = 800e-9),
                     DynamicLLG(mag; saturation = θ.Ms, damping = θ.alpha, gyromagnetic_ratio = θ.gamma,
                                demagnetization = (0.0, 0.0, θ.Nz), temperature = θ.T,
                                energies = (Zeeman((0.0, θ.By, 2.0)), UniaxialAnisotropy(θ.Ku; axis = u),
                                            Exchange(θ.Aex), SpinCubic(θ.Kc), SpinDMI(θ.Dmi)),
                                cell = 20e-9, initial = x -> (sin(θ.tilt + 2e6 * x), 0.15, cos(θ.tilt + 2e6 * x)), seed = 7)),
            sources = (HuygensSurfaceSource(PlaneWave(wavelength = 800e-9, duration = 4e-15, delay = 14e-15, amplitude = θ.amp,
                                                      direction = :x, polarization = (0, 1, im)); position = 0.08e-6),),
            boundaries = (CPML(thickness = 40e-9, alpha_max = 1e13),),
            monitors = spin_monitors(2e-14))
    end
    θ0 = (amp = 2e9, ife = 5e-15, Ms = 8e5, alpha = 0.08, gamma = 1.76e11, Nz = 0.6, T = 200.0,
          By = 0.4, Ku = 1.5e5, u_ang = 0.3, Aex = 1.3e-11, Kc = 4e4, Dmi = 2e-3, tilt = 0.4)
    settings, tstop = YeeFDTD(dx = 10e-9, courant = 0.9), 26e-15
    res = design_gradient(spin_objective, full_model, θ0, settings; tstop, options...)
    scaled = collect(res.gradient) .* collect(θ0)
    differences(h) = map(keys(θ0)) do k
        at(s) = spin_objective(solve!(discretize(full_model(merge(θ0, NamedTuple{(k,)}((θ0[k] * (1 + s),)))), settings; options...); tstop))
        (8 * (at(h) - at(-h)) - (at(2h) - at(-2h))) / (12h)
    end
    @test length(scaled) == 14
    @test all(abs.(scaled .- differences(2e-6)) .< 1e-6 * maximum(abs, scaled))

    # Small terms like exchange are sensitive to rounding in the subtraction of two full solves.
    # Use a wider fourth-order stencil to check each slope against its own scale.
    by_parameter = differences(1e-3)
    @testset "$(keys(θ0)[i])" for i in eachindex(scaled)
        @test scaled[i] ≈ by_parameter[i] rtol = 1e-5
    end

    # Also verify constant-tuple initial magnetization as a parameter.
    const_init(tilt) = MaxwellModel(scene;
        terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(),
                 DynamicLLG(mag; saturation = 8e5, damping = 0.08, energies = (Zeeman((0.0, 0.4, 2.0)),),
                            cell = 20e-9, initial = (sin(tilt), 0.1, cos(tilt)))),
        sources = (PlaneWavePulse(wavelength = 800e-9, duration = 4e-15, delay = 14e-15, amplitude = 2e9, position = 0.08e-6),),
        boundaries = (CPML(thickness = 40e-9, alpha_max = 1e13),), monitors = spin_monitors(0.0))
    gc = design_gradient(spin_objective, const_init, 0.4, settings; tstop = 22e-15, options...)
    h = 1e-6
    fdc = (spin_objective(solve!(discretize(const_init(0.4 + h), settings; options...); tstop = 22e-15)) -
           spin_objective(solve!(discretize(const_init(0.4 - h), settings; options...); tstop = 22e-15))) / (2h)
    @test isapprox(gc.gradient, fdc; rtol = 1e-7)
end

@testset "6.3-D. Taylor remainder, parameter forms, two models and MixedPrecision" begin
    options = (; backend = BACKEND, verbose = false)
    run = spin_run(:film)
    (; model, θ, settings, tstop, objective) = run
    grad(f, m, x; kw...) = design_gradient(f, m, x, settings; tstop, options..., kw...)

    # O(h²) Taylor remainder over three decades.
    back = grad(objective, model, θ)
    d = NamedTuple{keys(θ)}(map(*, values(θ), (-0.4, 0.3, -0.5, 0.2, 0.6, -0.45, 0.35)))
    rem(h) = objective(solve!(discretize(model(map((x, y) -> x + h * y, θ, d)), settings; options...); tstop)) - back.value - h * sum(map(*, back.gradient, d))
    parts = [rem(h) / h^2 for h in (1e-2, 1e-3, 1e-4, 1e-5)]
    @test all(x -> 0.8 < x / parts[end] < 1.2, parts) && abs(parts[end]) > 0.01

    # Parameter forms (Vector, Tuple, NamedTuple), zero param with steps, unused param, two-model objective.
    @test back.unsettled == 0 && back.results[1].final.m == solve!(discretize(model(θ), settings; options...); tstop).final.m
    @test grad(objective, x -> model(NamedTuple{keys(θ)}(x)), collect(θ)).gradient == collect(back.gradient)
    @test grad(objective, x -> model(NamedTuple{keys(θ)}(x)), Tuple(θ)).gradient == Tuple(back.gradient)
    shifted = grad(objective, x -> model(merge(θ, (; delay = θ.delay + x.later))), (later = 0.0, unused = 1.0); steps = (later = 1e-21, unused = 1.0))
    @test isapprox(shifted.gradient.later, back.gradient.delay; rtol = 1e-6)
    @test shifted.gradient.unused == 0
    late(x) = merge(x, (; delay = x.delay + 1e-15))
    both = grad((r, s) -> objective(r) - 2 * objective(s), x -> (model(x), model(late(x))), θ)
    one = grad(objective, model, late(θ))
    @test all(isapprox.(values(both.gradient), values(back.gradient) .- 2 .* values(one.gradient); rtol = 1e-6))

    # MixedPrecision (Float32 fields) agrees closely with Float64 on both Yee and 3D DG.
    single = switching_check(run; precision = MixedPrecision(), differences = false).gradient
    @test all(abs.(single .- collect(back.gradient) .* collect(θ)) .< 1e-4 * maximum(abs, single))
    dg_run = spin_mesh_run(:circular; after = 1e-14)
    dg_double = design_gradient(dg_run.objective, dg_run.model, dg_run.θ, dg_run.settings; dg_run.tstop, options...)
    dg_single = switching_check(dg_run; precision = MixedPrecision(), differences = false).gradient
    @test all(abs.(dg_single .- collect(dg_double.gradient) .* collect(dg_run.θ)) .< 1e-4 * maximum(abs, dg_single))
end

@testset "6.3-E. derivatives of coupled DynamicLLG runs on 3D NodalDGTD meshes" begin
    for (kind, kw, reversal) in (
            (:circular, (; temperature = 200.0, after = 1e-14), 1e-3),
            (:sphere, (; after = 1e-14), 0.0),
            (:dipole, (;), 0.0))
        run = spin_mesh_run(kind; kw...)
        check = switching_check(run; together = true, step = 1e-6)
        size_ = abs(only(check.differences))
        @test check.value == check.plain
        @test abs(only(check.gradient) - only(check.differences)) < 5e-6 * size_
        if reversal > 0
            wrong = switching_check(run; differences = false, together = true, reverse = false)
            @test abs(only(wrong.gradient) - only(check.gradient)) ≥ reversal * size_
        end
        kind === :circular && @test switching_check(run; differences = false, together = true, stretch = 40).gradient == check.gradient
    end
end

@testset "6.3-F. MagnetSnapshot with DynamicLLG, memory release and clean refusals" begin
    # MagnetSnapshot(after > 0) matches evolve!(magnetic_state(ws), after; step).
    (; model, θ, settings, tstop, objective) = spin_run(:film; after = 2e-13)
    ws = discretize(model(θ), settings; backend = BACKEND, verbose = false)
    (; final) = solve!(ws; tstop)
    state = magnetic_state(ws)
    @test final.m != fields(state).m
    evolve!(state, 2e-13; step = 1e-15, backend = BACKEND)
    @test isapprox(final.m, fields(state).m; rtol = 1e-10)
    @test isapprox(final.energy, fields(state).energy; rtol = 1e-10)

    # give_back!(::SpinRun) frees device record arrays.
    run_obj = MP.magnet_run(model(θ), settings, tstop, (; backend = BACKEND, precision = Float64Precision(), units = OpticalUnits(), verbose = false), 40)
    @test all(v -> all(isfinite, v), Array(run_obj.m[1]))
    MP.give_back!(run_obj)
    ON_CUDA && @test_throws "freed" Array(run_obj.m[1])

    # Clean refusals for unsupported parameters / combinations.
    refuses(msg, m; f = objective, x = θ, s = settings, kw...) = @test_throws msg design_gradient(f, m, x, s; tstop, backend = BACKEND, kw...)
    base = model(θ)
    changed(; scene = base.scene, terms = base.terms, sources = base.sources, boundaries = base.boundaries, monitors = base.monitors) =
        MaxwellModel(scene; terms, sources, boundaries, monitors)
    diel = yig()
    llg(; kw...) = (LinearMaxwell(), DispersivePoles(), DynamicLLG(diel; saturation = 8e5, damping = 0.08, cell = 20e-9, kw...))
    refuses("must not be negative", T -> changed(terms = llg(temperature = T)); x = 0.0, steps = 1.0)
    refuses("at zero", β -> changed(terms = (llg()..., InverseFaradayTorque(diel; strength = β, wavelength = 800e-9))); x = 0.0, steps = 1e-16)
    refuses("changes a DynamicLLG", c -> changed(terms = llg(cell = c)); x = 20e-9)
    refuses("changes a DynamicLLG", s -> changed(terms = llg(seed = s > 1 ? 2 : 1)); x = 1.0)
    function restart(x)
        initial = deepcopy(state)
        initial.steps += x > 1
        return changed(terms = llg(; initial, temperature = 300.0))
    end
    refuses("restart step", restart; x = 1.0)
    refuses("thermal field scales", x -> changed(terms = llg(temperature = x^2)); x = 0.0, steps = 1e-6)
    refuses("kind of a term", k -> changed(terms = llg(energies = k > 1 ? (Zeeman((0, 0, 1)),) : (UniaxialAnisotropy(1e5; axis = :z),))); x = 1.0)
    cp_mag = gold_cp()
    sc_cp = Scene(s -> add!(s, Box(cp_mag; from = (0.16e-6,), to = (0.24e-6,))); size = (0.4e-6,))
    refuses("CriticalPoint", a -> MaxwellModel(sc_cp; terms = (LinearMaxwell(), DispersivePoles(), DynamicLLG(cp_mag; saturation = 8e5, damping = 0.08, cell = 20e-9)),
                                               sources = base.sources, boundaries = base.boundaries, monitors = base.monitors); x = 1.0)
    refuses("MagnetTrace or a MagnetSnapshot", _ -> changed(monitors = (; light = FluxSpectrum(position = 0.35e-6, wavelengths = [800e-9]))))
    light_m = (; final = MagnetSnapshot(), light = FluxSpectrum(position = 0.35e-6, wavelengths = [800e-9]))
    refuses("cannot differentiate by", a -> changed(monitors = light_m, sources = (PlaneWavePulse(wavelength = 800e-9, duration = 4e-15, delay = 14e-15, amplitude = a, position = 0.08e-6),));
            f = r -> sum(r.light.flux), x = 2e9)
    refuses("tstop later than 0", model; tstop = 0.0)

    # 3D DG solver refusals.
    dg = spin_mesh_run(:circular)
    on_dg(msg; extra = (;)) = @test_throws msg design_gradient(dg.objective, dg.model, dg.θ, NodalDGTD(; dg.settings.mesh, degree = 2, extra...); dg.tstop, backend = BACKEND)
    on_dg("ADER_LTS"; extra = (; stepper = ADER_LTS()))
    on_dg("RefinementPolicy"; extra = (; refinement = RefinementPolicy(amplitude = 1e10)))
    on_dg("SheetFilmGSTC"; extra = (; film = SheetFilmGSTC()))
end

@testset "6.3-G. Weak energies and the time grid of a perturbed pulse" begin
    # With m parallel to B and perpendicular to the anisotropy axis, E/V = K - M_s B.
    # The change in K is smaller than one ulp of the total. Its derivative is still one.
    mag = yig()
    scene = Scene1D(length = 0.4e-6) do s
        add!(s, Slab(mag; from = 0.16e-6, to = 0.24e-6))
    end
    function weak(K)
        spin = DynamicLLG(mag; saturation = 8e5, damping = 0.02, cell = 20e-9,
                          energies = (Zeeman((0.0, 0.0, 2.0)), UniaxialAnisotropy(K; axis = :x)))
        return MaxwellModel(scene; terms = (LinearMaxwell(), spin), monitors = (; final = MagnetSnapshot()))
    end
    density(r) = r.final.energy / sum(r.final.volume)
    ans = design_gradient(density, weak, 1e-6, YeeFDTD(dx = 10e-9); tstop = 1e-15, backend = BACKEND)
    @test ans.gradient ≈ 1.0 rtol = 1e-9

    # A source can set the LSRK14 time step on a coarse mesh. A fixed-step derivative is then invalid.
    dg = spin_mesh_run(:dipole; degree = 1)
    base = dg.model(dg.θ)
    function short_wave(λ)
        sources = map(s -> MP.remade(s; wavelength = λ), base.sources)
        return MaxwellModel(base.scene; base.terms, sources, base.monitors)
    end
    @test_throws "changes the DG time step" design_gradient(dg.objective, short_wave, 70e-9, dg.settings; tstop = 1e-15, backend = BACKEND)
end

@testset "6.3-H. DG source and gyrotropy products at the Runge–Kutta stages" begin
    # A scalar forced equation separates the source transpose from the homogeneous step.
    for method in (MP.LSRK5, MP.LSRK14)
        q, res = 0.413, 0.0
        for (a, b, t) in zip(method.A, method.B, method.C)
            res = a * res - 1.4 * q + sin(5t)
            q += b * res
        end
        z, res, source = 1.0, 0.0, 0.0
        for s in MP.adjoint_stages(method)
            source += s.weight * z * sin(5 * s.time)
            res = s.a * res - 1.4 * s.weight * z
            z += s.b * res
        end
        @test 0.413 * z + source ≈ q atol = 5e-14
    end

    # With no thermal noise the delay sensitivity is weak. Endpoint trapezoids lose half of it.
    run = spin_mesh_run(:circular; temperature = 0.0, after = 1e-14)
    (; model, θ, settings, tstop, objective) = run
    for precision in (Float64Precision(), MixedPrecision())
        ws = discretize(model(θ), settings; backend = BACKEND, precision, verbose = false)
        medium = MP.magnet_of(ws.states).term.medium
        record = MP.LightRecord(ws, medium, 3)
        @test size(record.currents, 5) == 2 * length(MP.rk_method(ws).A)
        # Three E levels and the stage currents for two steps.
        @test MP.level_size(ws, medium) == sizeof(eltype(ws.q)) * (length(record.currents) ÷ 2 + length(record.field) ÷ 3)
    end
    grad = design_gradient(objective, model, θ, settings; tstop, backend = BACKEND).gradient
    function delayed(x)
        pulse = merge(θ, (; delay = θ.delay * (1 + x)))
        return objective(solve!(discretize(model(pulse), settings; backend = BACKEND, verbose = false); tstop))
    end
    h = 2e-4
    slope = (8 * (delayed(h) - delayed(-h)) - (delayed(2h) - delayed(-2h))) / (12h)
    @test grad.delay * θ.delay ≈ slope rtol = 0.01
end
