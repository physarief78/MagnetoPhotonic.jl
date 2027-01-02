# Stop 4.2: the magnetization of a ferromagnet and its waves (`DynamicLLG`, `SpinState`), on Yee grids and on 3D meshes of
# `NodalDGTD`, against exact solutions.
using LinearAlgebra: Diagonal, eigvals, svd

"The cubic anisotropy of the docstring of `MagneticEnergy`, as a user would write it."
struct CubicAnisotropy <: MP.MagneticEnergy
    K::Float64
end
MP.energy_density(e::CubicAnisotropy, m, M_s) = e.K * (m[1]^2 * m[2]^2 + m[2]^2 * m[3]^2 + m[3]^2 * m[1]^2)

"An energy that does not depend on m."
struct ConstantEnergy <: MP.MagneticEnergy
    F::Float64
end
MP.energy_density(e::ConstantEnergy, m, M_s) = e.F

unit_vector(v) = Tuple(v) ./ sqrt(sum(abs2, v))
langevin(x) = coth(x) - 1 / x
magnetic(ε = 1.0) = Medium("ferromagnet"; eps_inf = ε)

"A zero of the function f near the complex number w, by Newton's method."
function zero_near(f, w)
    for _ in 1:60
        h = 1e-6 * abs(w)
        δ = f(w) / ((f(w + h) - f(w - h)) / 2h)
        w -= δ
        abs(δ) < 1e-13 * abs(w) && break
    end
    return w
end

"The complex frequency ω of the strongest of `rank` oscillations exp(−iωt) in the samples x, a time τ apart (matrix pencil)."
function strongest_frequency(x, τ; rank)
    x, L = complex.(x), length(x) ÷ 2
    hankel(o) = [x[i + j + o - 1] for i in 1:length(x)-L, j in 1:L]
    U, S, V = svd(hankel(0))
    z = eigvals(Diagonal(1 ./ S[1:rank]) * U[:, 1:rank]' * hankel(1) * V[:, 1:rank])
    a = [zz^(n - 1) for n in eachindex(x), zz in z] \ x
    w = im * log(z[argmax(abs.(a))]) / τ
    return real(w) > 0 ? w : -conj(w)
end

"The transmission of a slab with ε and μ and the thickness d (m) at the frequency ω, over that of vacuum."
function slab_transmission(ω, ε, μ, d)
    n, Z, k₀ = sqrt(complex(ε * μ)), sqrt(complex(μ / ε)), ω / MP.c₀
    return cis(-k₀ * d) / (cos(n * k₀ * d) - im / 2 * (Z + 1 / Z) * sin(n * k₀ * d))
end

"""
    terahertz_slab(settings, axis; …) -> (along, across)

The fields behind a magnetized slab, 60 µm thick, that a pulse around 300 GHz meets: along its polarization and across it, for a magnetization
along the wave (`axis = :x`) or across it (`:z`). `D` is the dimension of the scene and `magnet = false` leaves the slab out.
"""
function terahertz_slab(settings, axis; D = 1, from = 0.6e-3, cell, magnet = true, tstop = 120e-12)
    size, m₀, a = (1.2e-3, 30e-6, 30e-6)[1:D], axis === :x ? (1, 0, 0) : (0, 0, 1), axis === :x ? :y : :z
    scene = Scene(s -> magnet && add!(s, Slab(magnetic(10.0); from, to = from + 60e-6)); size)
    llg = DynamicLLG(magnetic(10.0); saturation = 1 / MP.μ₀, damping = 0.05, cell, energies = Zeeman(10 .* m₀), initial = m₀,
                     demagnetization = axis === :x ? (1, 0, 0) : (0, 0, 0))
    trace(component) = FieldTrace(; position = (0.9e-3, 10e-6, 10e-6)[1:D], component)
    model = MaxwellModel(scene; terms = magnet ? (LinearMaxwell(), llg) : (LinearMaxwell(),),
        sources = (PlaneWavePulse(; wavelength = 1.0e-3, duration = 1.5e-12, position = 0.3e-3, axis = :x, polarization = a, amplitude = 1e5),),
        boundaries = (CPML(thickness = 0.2e-3, axes = (:x,)), (D == 1 ? () : (Periodic(:y, :z),))...), monitors = (y = trace(:Ey), z = trace(:Ez)))
    r = solve!(discretize(model, settings; backend = BACKEND, verbose = false); tstop)
    return axis === :x ? (r.y, r.z) : (r.z, r.y)
end

"The largest error of the transmission of that slab from 200 to 400 GHz, for a magnetization along the wave and across it."
function slab_error(settings; kwargs...)
    at(trace, ω) = sum(trace.values .* cis.(ω .* trace.t)) * (trace.t[2] - trace.t[1])
    γ, d = MP.γ_e, 60e-6
    χ(ω, H, s) = γ / (γ * H + s * ω - 0.05im * ω)                  # of M/H for the two circular parts across m, with μ₀M_s = 1 T
    free = terahertz_slab(settings, :x; magnet = false, tstop = 30e-12, kwargs...)[1]
    x, z = terahertz_slab(settings, :x; kwargs...), terahertz_slab(settings, :z; kwargs...)
    return maximum(2π .* (200:10:400) .* 1e9) do ω
        E, t₊, t₋ = at(free, ω), slab_transmission(ω, 10.0, 1 + χ(ω, 9.0, 1), d), slab_transmission(ω, 10.0, 1 + χ(ω, 9.0, -1), d)
        μ, κ = 1 + (χ(ω, 10.0, 1) + χ(ω, 10.0, -1)) / 2, (χ(ω, 10.0, 1) - χ(ω, 10.0, -1)) / 2
        max(abs(at(x[1], ω) / E - (t₊ + t₋) / 2), abs(at(x[2], ω) / E - (t₊ - t₋) / 2im),
            abs(at(z[1], ω) / E - slab_transmission(ω, 10.0, (μ^2 - κ^2) / μ, d)), abs(at(z[2], ω) / E))
    end
end

"""
    magnet_in_box(D, settings, shape; …) -> (workspace, ledger)

A magnet with a tilted, wavy magnetization in a box with conducting walls, or in a periodic cell: it rings, radiates and loses energy to its
damping. `shape = nothing` fills the box with it.
"""
function magnet_in_box(D, settings, shape; steps = 1500, walls = true, precision = Float64Precision())
    size, medium = (400e-9, 300e-9, 200e-9)[1:D], magnetic(3.0)
    scene = shape === nothing ? Scene(; size, background = medium) : Scene(s -> add!(s, shape); size)
    llg = DynamicLLG(medium; saturation = 1e6, damping = 0.1, cell = 40e-9, initial = (x...) -> (0.4 + 0.3sin(2e7 * x[1]), 0.2cos(3e7 * x[end]), 1.0),
                     energies = (Zeeman((0.5, 0.0, 2.0)), UniaxialAnisotropy(3e5; axis = (1, 1, 0)), Exchange(2e-11)))
    model = MaxwellModel(scene; terms = (LinearMaxwell(), llg), boundaries = walls ? () : (Periodic((:x, :y, :z)[1:D]...),),
                         monitors = (ledger = EnergyLedger(every = steps ÷ 10),))
    ws = discretize(model, settings; precision, backend = BACKEND, verbose = false)
    r = solve!(ws; tstop = steps * MP.si(ws.units, MP.time_step(ws), MP.Time()))
    return ws, r.ledger
end

"The largest change of the total energy over the energy that the damping has taken."
lost_balance(l) = maximum(abs, l.total .- l.total[1]) / sum(l.dissipated[end, :])

"The strongest frequency of a film with its magnetization in the plane, 1 µm thick and in vacuum, that rings after a small tilt."
function ringing_film(dx)
    scene = Scene1D(s -> add!(s, Slab(magnetic(); from = 12e-6, to = 13e-6)); length = 24e-6)
    llg = DynamicLLG(magnetic(); saturation = 1 / MP.μ₀, damping = 0.01, cell = dx, energies = Zeeman((0, 0, 10)), initial = (0, 1e-3, 1))
    model = MaxwellModel(scene; terms = (LinearMaxwell(), llg), boundaries = (CPML(thickness = 5e-6, axes = (:x,)),), monitors = (m = MagnetTrace(every = 200),))
    r = solve!(discretize(model, YeeFDTD(; dx, courant = 0.9); backend = BACKEND, verbose = false); tstop = 20e-12).m
    return strongest_frequency(r.my, r.t[2] - r.t[1]; rank = 2)
end

"""
    surface_wave(D, settings; cell) -> ω

The frequency of the wave of 16 µm that runs along a film, 4 µm thick, across its magnetization in the plane (Damon and Eshbach): from a small tilt
of that shape, in a closed 2D cell of 36 µm, or in a 3D one that repeats along the magnetization.
"""
function surface_wave(D, settings; cell, periods = 4)
    Λ, W, d = 16e-6, 36e-6, 4e-6
    k, size = 2π / Λ, (Λ, W, 1e-6)[1:D]
    film = Box(magnetic(); from = (0.0, (W - d) / 2, 0.0)[1:D], to = (Λ, (W + d) / 2, 1e-6)[1:D])
    llg = DynamicLLG(magnetic(); saturation = 20 / MP.μ₀, damping = 0.01, cell, energies = Zeeman((0, 0, 20)), initial = (x...) -> (1e-3cos(k * x[1]), 1e-3sin(k * x[1]), 1.0))
    model = MaxwellModel(Scene(s -> add!(s, film); size); terms = (LinearMaxwell(), llg), boundaries = (D == 2 ? Periodic(:x) : Periodic(:x, :z),))
    ws = discretize(model, settings; backend = BACKEND, verbose = false)
    dt = MP.si(ws.units, MP.time_step(ws), MP.Time())
    every = round(Int, 2π / (30MP.γ_e) / 16 / dt)
    x = map(1:16periods) do _
        foreach(_ -> step!(ws), 1:every)
        f = fields(magnetic_state(ws))
        sum(complex.(f.m[1, :], -f.m[2, :]) .* cis.(k .* f.x) .* f.volume)
    end
    return strongest_frequency(x[5:end], every * dt; rank = 6)
end

"The exact frequency of that wave: a zero of the condition for the fields outside and inside the film, with damping and retardation."
function exact_surface_wave()
    γ, k, d = MP.γ_e, 2π / 16e-6, 4e-6
    function mismatch(w)
        ω₀ = 20γ - 0.01im * w
        D = ω₀^2 - w^2
        μ, κ = 1 + 20γ * ω₀ / D, 20γ * w / D
        ν = (μ^2 - κ^2) / μ
        p, q, s = sqrt(k^2 - (w / MP.c₀)^2), sqrt(k^2 - ν * (w / MP.c₀)^2), κ / μ * k
        return (tanh(q * d) * (q^2 + p^2 * ν^2 - s^2) + 2q * p * ν) * μ^2 * D^2 / q
    end
    return zero_near(mismatch, γ * sqrt(800 + 100 * (1 - exp(-2k * d))) * (1 - 0.01im))
end

"""
    sphere_resonance(settings, cell, axis, side) -> (ω, exact)

The frequency at which a sphere, 10 µm wide, precesses in a cubic cell of 22 µm that repeats: μ₀M_s = 10 T in a field of 10 T along `axis`, after a small
tilt towards `side`. In a cubic lattice of spheres that fill the share f of space, the part of M that moves has the demagnetizing factor (1 + 2f)/3,
because the mean of B stays as it was. The initial M has the factor 1/3, so the resonance is at γ (B₀ + ⅔ f μ₀M_s).
"""
function sphere_resonance(settings, cell, axis, side; L = 22e-6)
    scene = Scene(s -> add!(s, Sphere(magnetic(); center = (L / 2, L / 2, L / 2), radius = 5e-6)); size = (L, L, L))
    llg = DynamicLLG(magnetic(); saturation = 10 / MP.μ₀, damping = 0.0, cell, energies = Zeeman(10 .* axis), initial = axis .+ 1e-3 .* side,
                     demagnetization = (1 / 3, 1 / 3, 1 / 3))
    model = MaxwellModel(scene; terms = (LinearMaxwell(), llg), boundaries = (Periodic(:x, :y, :z),), monitors = (m = MagnetTrace(every = 20),))
    ws = discretize(model, settings; backend = BACKEND, verbose = false)
    r = solve!(ws; tstop = 16e-12).m
    stride = round(Int, 2π / (10MP.γ_e) / 12 / (r.t[3] - r.t[2]))
    x = side[1] .* r.mx .+ side[2] .* r.my .+ side[3] .* r.mz
    f = sum(fields(magnetic_state(ws)).volume) / L^3
    return strongest_frequency(x[2:stride:end], stride * (r.t[3] - r.t[2]); rank = 8), MP.γ_e * (10 + 10 * 2 / 3 * f)
end

@testset "4.2 the magnetization of a ferromagnet" begin
    M_s, m = 8e5, unit_vector((0.3, -0.5, 0.7))

    @testset "4.2-A the fields of the energies, by automatic differentiation" begin
        field(energies...) = MP.local_field(energies, m, M_s)
        same(a, b) = maximum(abs, a .- b) < 1e-14 * maximum(abs, b)
        u, K = unit_vector((1, 2, -1)), 4e4
        @test same(field(Zeeman((0.1, 0.2, 0.3))), (0.1, 0.2, 0.3))
        @test same(field(UniaxialAnisotropy(K; axis = (1, 2, -1))), 2K / M_s * sum(m .* u) .* u)
        @test same(field(CubicAnisotropy(K)), -2K / M_s .* m .* (1 .- m .^ 2))
        @test same(field(Zeeman((0.1, 0.2, 0.3)), UniaxialAnisotropy(K; axis = :z)), (0.1, 0.2, 0.3 + 2K / M_s * m[3]))
        @test field() == field(ConstantEnergy(3.0)) == (0, 0, 0)
        near, r = unit_vector((0.2, 0.1, 0.9)), (0.0, 5e-9, 0.0)
        @test same(MP.joint_field((Zeeman((0, 0, 1)), Exchange(1.3e-11)), m, near, r, M_s), 2 * 1.3e-11 / (M_s * 25e-18) .* (near .- m))
        @test MP.local_energy((Zeeman((0, 0, 1)), Exchange(1.0)), m, M_s) ≈ -M_s * m[3]
    end

    @testset "4.2-B a step of the LLG equation" begin
        for (B, α, γΔt) in (((0.2, -0.4, 0.9), 0.1, 0.3), ((5.0, 1.0, -2.0), 0.0, 0.4), ((0.1, 0.0, 0.0), 2.0, 1e-3))
            n = MP.llg_step(m, B, α, γΔt)
            @test maximum(abs, (n .- m) .+ MP.cross3((m .+ n) ./ 2, γΔt .* B) .- α .* MP.cross3(m, n)) < 1e-15
            @test sum(abs2, n) ≈ 1 rtol = 1e-15
            @test γΔt * sum(B .* (n .- m)) ≈ α * sum(abs2, n .- m) atol = 1e-15
        end
        # The precession and its damping, to second order in the step. The Zeeman energy falls by what the damping takes.
        α, θ₀, T = 0.05, 2.5, 1e-10
        θ, φ = 2atan(tan(θ₀ / 2) * exp(-α * MP.γ_e * T / (1 + α^2))), MP.γ_e * T / (1 + α^2)
        errors = map((2e-13, 1e-13, 5e-14)) do step
            s = SpinState(; saturation = 1e6, damping = α, cell = 5e-9, energies = Zeeman((0, 0, 1.0)), initial = (sin(θ₀), 0, cos(θ₀)))
            r = evolve!(s, T; step)
            @test r.lost[end] ≈ 1e6 * (r.mz[end] - r.mz[1]) rtol = 1e-12
            sqrt(sum(abs2, s.m[1] .- (sin(θ) * cos(φ), sin(θ) * sin(φ), cos(θ))))
        end
        @test errors[3] < 2e-4 && 3.9 < errors[1] / errors[2] < 4.1 && 3.9 < errors[2] / errors[3] < 4.1
        # |m| = 1 after 200,000 steps, and a step that turns m too far says so.
        s = SpinState(; saturation = 1e6, damping = 0.0, cell = 5e-9, energies = Zeeman((0, 0, 1.0)), initial = (1, 0, 0))
        evolve!(s, 2e-8; step = 1e-13)
        @test sum(abs2, s.m[1]) ≈ 1 atol = 1e-11
        @test_throws "take a smaller step" evolve!(s, 1e-10; step = 5e-12)
        @test_throws "larger cells" evolve!(SpinState(; saturation = 1e6, damping = 0.1, cell = 1e-9, count = (5, 1, 1), energies = Exchange(1e-11)), 1e-12; step = 1e-13)
    end

    @testset "4.2-C exchange waves and thermal equilibrium" begin
        A, w, N = 1.3e-11, 2e-9, 32
        for n in (1, 16)                                             # after one period every wave is back
            k = 2π * n / (N * w)
            s = SpinState(; saturation = M_s, damping = 0.0, cell = w, count = (N, 1, 1), periodic = (true, false, false), energies = (Zeeman((0, 0, 1.0)), Exchange(A)),
                          initial = (x, y, z) -> (1e-4cos(k * x), 1e-4sin(k * x), 1.0))
            before = fields(s).m
            evolve!(s, 2π / (MP.γ_e * (1 + 4A / M_s * (1 - cos(k * w)) / w^2)); step = 5e-15, backend = BACKEND)
            @test maximum(abs, fields(s).m .- before) < 1e-3 * 1e-4
        end
        # The heat bath leads to exp(−VF/k_BT): cells in a field, with ⟨m_z⟩ = coth ξ − 1/ξ at ξ = M_s V B/k_BT, and cells that exchange joins, for
        # which this is the mean of m · m′ at ξ = 2AV/(w² k_BT).
        T, w = 300.0, 3e-9
        V, kT = w^3, MP.k_B * 300.0
        bath(energies, initial) = SpinState(; saturation = M_s, damping = 1.0, cell = w, count = (4000, 1, 1), temperature = T, energies, initial)
        s = bath(Zeeman((0, 0, 2kT / (M_s * V))), (0, 0, 1))
        evolve!(s, 1.5e-10; step = 5e-14, backend = BACKEND)
        r = evolve!(s, 3e-10; step = 5e-14, every = 5e-11, backend = BACKEND)
        @test sum(r.mz) / length(r.mz) ≈ langevin(2.0) atol = 0.01
        s = bath(Exchange(w^2 * kT / V), (x, y, z) -> (cos(x * 1e9), sin(x * 1e9), 0.0))
        evolve!(s, 1e-10; step = 2.5e-14, backend = BACKEND)
        pairs = map(1:4) do _
            evolve!(s, 5e-11; step = 2.5e-14, backend = BACKEND)
            f = fields(s).m
            sum(sum(f[:, i] .* f[:, i+1]) for i in 1:3999) / 3999
        end
        @test sum(pairs) / 4 ≈ langevin(2.0) atol = 0.01
        # The numbers belong to the seed, the cell and the step: a run in two parts is the run in one, on every backend.
        a, b, c = (SpinState(; saturation = M_s, damping = 0.1, cell = w, count = (4, 3, 2), temperature = T, energies = Exchange(A), seed) for seed in (1, 1, 2))
        evolve!(a, 2e-13; step = 1e-15)
        evolve!(b, 5e-14; step = 1e-15, backend = BACKEND)
        evolve!(b, 1.5e-13; step = 1e-15, backend = BACKEND)
        evolve!(c, 2e-13; step = 1e-15)
        @test a.steps == b.steps == 200 && a.t ≈ b.t
        @test maximum(abs, fields(a).m .- fields(b).m) < 1e-12
        @test maximum(abs, fields(a).m .- fields(c).m) > 1e-3
    end

    # The first gate: a wave through a magnetized slab, on both solvers, whatever way the faces fall between the lines of the grid.
    @testset "4.2-D the transmission of a magnetized slab" begin
        @test slab_error(YeeFDTD(dx = 4e-6, courant = 0.9); cell = 8e-6) < 2.2e-3
        @test slab_error(YeeFDTD(dx = 2e-6, courant = 0.9); cell = 4e-6) < 3e-4
        @test slab_error(YeeFDTD(dx = 2e-6, courant = 0.9); cell = 4e-6, from = 0.6006e-3) < 1e-3
        @test slab_error(NodalDGTD(mesh = box_mesh_3d(size = (1.2e-3, 30e-6, 30e-6), n = (40, 1, 1)), degree = 3); D = 3, cell = 10e-6, tstop = 80e-12) < 2.5e-3
    end

    @testset "4.2-E the light and the magnet exchange energy without loss" begin
        box(D) = Box(magnetic(3.0); from = (100e-9, 60e-9, 40e-9)[1:D], to = (300e-9, 220e-9, 160e-9)[1:D])
        grid = YeeFDTD(dx = 10e-9, courant = 0.9)
        for D in 1:3
            @test lost_balance(magnet_in_box(D, grid, box(D))[2]) < 1e-9
        end
        @test lost_balance(magnet_in_box(3, grid, box(3); walls = false)[2]) < 1e-9
        @test lost_balance(magnet_in_box(3, grid, box(3); precision = MixedPrecision())[2]) < 1e-7
        ws, l = magnet_in_box(2, grid, Sphere(magnetic(3.0); center = (200e-9, 150e-9), radius = 83e-9))
        @test lost_balance(l) < 1e-9
        @test sum(fields(magnetic_state(ws)).volume) ≈ π * (83e-9)^2 * 40e-9 rtol = 2e-3
        # A magnet that touches the walls, and a film inside one cell of the grid.
        ws, l = magnet_in_box(2, grid, nothing)
        @test lost_balance(l) < 1e-9 && sum(fields(magnetic_state(ws)).volume) ≈ 400e-9 * 300e-9 * 40e-9
        ws, l = magnet_in_box(1, grid, Slab(magnetic(3.0); from = 203e-9, to = 205e-9))
        @test lost_balance(l) < 1e-9 && fields(magnetic_state(ws)).volume ≈ [2e-9 * 40e-9 * 40e-9]
        mesh = box_mesh_3d(size = (400e-9, 300e-9, 200e-9), n = (8, 6, 4))
        @test lost_balance(magnet_in_box(3, NodalDGTD(; mesh, degree = 2), Box(magnetic(3.0); from = (100e-9, 50e-9, 50e-9), to = (300e-9, 200e-9, 150e-9)); steps = 500)[2]) < 2e-4
        # A balance needs the whole magnet or none of it.
        ledger(box) = MaxwellModel(ws.model.scene; ws.model.terms, monitors = (l = EnergyLedger(; box),))
        @test_throws "cuts the magnet" solve!(discretize(ledger((0.0, 204e-9)), grid; backend = BACKEND, verbose = false); tstop = 1e-15)
    end

    # The second gate: the resonance of a film, within 0.05 % of Kittel's formula γ √(B₀ (B₀ + μ₀M_s)), and next to the exact mode, which radiates.
    @testset "4.2-F the resonance of a film" begin
        γ, d = MP.γ_e, 1e-6
        function mode(w)
            ω₀ = 10γ - 0.01im * w
            μ, κ = 1 + γ * ω₀ / (ω₀^2 - w^2), γ * w / (ω₀^2 - w^2)
            n = sqrt((μ^2 - κ^2) / μ)
            return (cos(n * w / MP.c₀ * d) - im / 2 * (n + 1 / n) * sin(n * w / MP.c₀ * d)) / n^2
        end
        kittel = γ * sqrt(10 * 11)
        w, exact = ringing_film(0.5e-6), zero_near(mode, kittel * (1 - 0.01im))
        @test real(w) ≈ kittel rtol = 5e-4
        @test abs(w - exact) < 2e-6 * abs(exact)
    end

    # The third gate: a wave that runs along the surfaces of a film.
    @testset "4.2-G the surface wave of a film" begin
        exact = exact_surface_wave()
        errors = [abs(surface_wave(2, YeeFDTD(; dx, courant = 0.95); cell = dx) - exact) / abs(exact) for dx in (1e-6, 0.5e-6)]
        @test errors[2] < 4.5e-3 && 3.5 < errors[1] / errors[2] < 4.5
        mesh = box_mesh_3d(size = (16e-6, 36e-6, 1e-6), n = (8, 18, 1))
        @test abs(surface_wave(3, NodalDGTD(; mesh, degree = 2); cell = 0.5e-6) - exact) < 3.5e-3 * abs(exact)
    end

    # The surface of a sphere cuts the cells of a Yee grid at every angle.
    @testset "4.2-H the resonance of a sphere" begin
        for (axis, side, bound) in (((0, 0, 1), (1, 1, 0), 2.5e-3), ((1, 1, 1), (1, 0, -1), 7e-3))
            w, exact = sphere_resonance(YeeFDTD(dx = 1e-6, courant = 0.95), 1e-6, unit_vector(axis), unit_vector(side))
            @test abs(w - exact) < bound * exact
        end
    end

    @testset "4.2-I the state of a ferromagnet" begin
        # Without light a sphere precesses at γB₀ at any angle, because its own field is along m.
        s = SpinState(; saturation = M_s, damping = 0.0, cell = (5e-9, 6e-9, 7e-9), energies = Zeeman((0, 0, 1.0)), initial = (1, 0, 1), demagnetization = (1 / 3, 1 / 3, 1 / 3))
        E = fields(s).energy
        @test E ≈ 210e-27 * (-M_s / sqrt(2) + MP.μ₀ * M_s^2 / 6)
        r = evolve!(s, 2π / MP.γ_e; step = 1e-14)
        @test maximum(abs, s.m[1] .- unit_vector((1, 0, 1))) < 1e-6
        @test fields(s).energy ≈ E rtol = 1e-10
        @test length(r.t) > 200 && r.t[end] ≈ 2π / MP.γ_e && fields(s).volume ≈ [210e-27]
        # A run leaves a state, which starts another one on a finer grid, on a mesh of the other solver, or evolves on its own.
        size, film = (0.8e-6, 60e-9, 60e-9), Box(magnetic(3.0); from = (0.4e-6, 0.0, 0.0), to = (0.44e-6, 60e-9, 30e-9))
        function run(settings, initial; D = 3, medium = magnetic(3.0), cell = 20e-9, terms = ())
            llg = DynamicLLG(medium; saturation = M_s, damping = 0.1, cell, energies = (Zeeman((0, 0, 2)), Exchange(1e-11)), initial)
            scene = Scene(s -> add!(s, D == 3 ? film : Slab(medium; from = 0.4e-6, to = 0.44e-6)); size = size[1:D])
            model = MaxwellModel(scene; terms = (LinearMaxwell(), llg, terms...), boundaries = D == 1 ? () : (Periodic((:y, :z)[1:D-1]...),))
            return discretize(model, settings; backend = BACKEND, verbose = false)
        end
        mesh = box_mesh_3d(; size, n = (20, 2, 2))
        ws = run(YeeFDTD(dx = (10e-9, 10e-9, 10e-9)), (x, y, z) -> (sin(3e7 * y), 0.2, cos(3e7 * z)))
        solve!(ws; tstop = 2e-15)
        state = magnetic_state(ws)
        @test state isa SpinState && state.t ≈ MP.si(ws.units, ws.t, MP.Time()) && state.steps == ws.n
        for settings in (YeeFDTD(dx = 5e-9), NodalDGTD(; mesh, degree = 1))
            next = magnetic_state(run(settings, state))
            @test fields(next).m == fields(state).m && fields(next).volume ≈ fields(state).volume && next.steps == state.steps
        end
        # A probe turns the same way in the state as in the magnetization that the state has.
        up = magnetic_state(run(YeeFDTD(dx = 4e-9), (1, 0, 0); D = 1, medium = gdfeco(), terms = (DispersivePoles(), VoigtGyrotropy())))
        function probe(magnetization)
            scene = Scene1D(s -> add!(s, Slab(gdfeco(); from = 0.4e-6, to = 0.44e-6)); length = 0.8e-6)
            model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(; magnetization)))
            w = discretize(model, YeeFDTD(dx = 4e-9); backend = BACKEND, verbose = false)
            set_initial_field!(w, x -> (0.0, exp(-((x - 0.2e-6) / 50e-9)^2), 0.0))
            foreach(_ -> step!(w), 1:400)
            return fields(w).E
        end
        a, b = probe(up), probe((1.0, 0.0, 0.0))
        @test maximum(abs, a[3]) > 1e-4
        @test maximum(abs, a[3] .- b[3]) < 1e-12 * maximum(abs, a[2])
        # What does not fit together says so.
        @test_throws "another magnet" run(YeeFDTD(dx = 5e-9), state; cell = 10e-9)
        @test_throws "too few for the precession" run(NodalDGTD(mesh = rectangle_mesh(size = size[1:2], n = (20, 2))), (0, 0, 1); D = 2)
        thin = MaxwellModel(Scene(s -> add!(s, Slab(magnetic(3.0); from = 0.4e-6, to = 0.41e-6)); size = (0.81e-6, 60e-9, 60e-9)); terms = ws.model.terms)
        @test_throws "is a sheet" discretize(thin, NodalDGTD(mesh = cut_mesh(mesh, 1, 0.4e-6, 10e-9), film = SheetFilmGSTC()); backend = BACKEND, verbose = false)
        @test_throws "needs real fields" discretize(MaxwellModel(Scene(s -> add!(s, film); size); terms = (LinearMaxwell(), ws.model.terms[2]),
                                                                boundaries = (BlochPeriodic(y = 1e6),)), YeeFDTD(dx = 10e-9); backend = BACKEND, verbose = false)
        @test_throws "no shape of the magnet" discretize(MaxwellModel(Scene1D(length = 1e-6); terms = (LinearMaxwell(), ws.model.terms[2])), YeeFDTD(dx = 1e-8);
                                                         backend = BACKEND, verbose = false)
        # A magnet inside an absorbing layer: a mesh refuses it, and a grid warns if the layer has no shift.
        layered(alpha_max) = MaxwellModel(Scene(s -> add!(s, Box(magnetic(3.0); from = (0.0, 0.2e-6), to = (1e-6, 0.3e-6))); size = (1e-6, 0.5e-6));
                                          terms = (LinearMaxwell(), DynamicLLG(magnetic(3.0); law..., cell = 50e-9)), boundaries = (CPML(; thickness = 0.1e-6, alpha_max),))
        law = (; saturation = M_s, damping = 0.1, cell = 1e-9)
        build(model) = discretize(model, YeeFDTD(dx = 10e-9); backend = BACKEND, verbose = false)
        @test_logs (:warn, r"reaches into an absorbing layer") match_mode = :any build(layered(0.0))
        @test_logs build(layered(1e13))
        @test_throws "must be positive" SpinState(; law..., saturation = 0)
        @test_throws "must not be negative" SpinState(; law..., damping = -0.1)
        @test_throws "damping > 0" SpinState(; law..., damping = 0, temperature = 300)
        @test_throws "at most 1" SpinState(; law..., demagnetization = (1, 1, 0))
        @test_throws "not a MagneticEnergy" SpinState(; law..., energies = (3.0,))
        @test_throws "three components" Zeeman((0, 1))
        @test_throws "not all zero" UniaxialAnisotropy(1.0; axis = (0, 0, 0))
        @test_throws "not all zero" SpinState(; law..., initial = (0, 0, 0))
        @test_throws "three numbers of cells" SpinState(; law..., count = (1, 1))
    end
end
