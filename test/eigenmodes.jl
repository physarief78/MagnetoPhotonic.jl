# Discrete eigenmodes of the Yee scheme. With the wave vector k replaced by the discrete
# K, Kₐ = (2/Δₐ) sin(kₐΔₐ/2), and ω by Ω = (2/Δt) sin(ωΔt/2), the Yee equations are the
# continuous ones, so a mode built from them evolves exactly, with Ω = c₀|K|.

cross(a, b) = [a[2] * b[3] - a[3] * b[2], a[3] * b[1] - a[1] * b[3], a[1] * b[2] - a[2] * b[1]]
norm(a) = sqrt(sum(abs2, a))
normalize(a) = a / norm(a)

"The fields of a workspace against the exact E(x, y, z, t) at the current time: the largest difference."
function mode_error(ws, Eexact)
    f = fields(ws)
    err = 0.0
    for c in 1:3, I in CartesianIndices(f.E[c])
        J = (Tuple(I)..., ntuple(_ -> 1, 3 - ndims(f.E[c]))...)
        MP.is_active_E(c, J, MP.ncells(ws.grid), MP.periodic_axes(ws.grid)) || continue
        r = MP.site_position(ws.grid, :E, c, J)
        x = ntuple(a -> MP.si(ws.units, r[a], MP.Length()), MP.dimension(ws.grid))
        err = max(err, abs(f.E[c][I] - Eexact(x..., f.t)[c]))
    end
    return err
end

"Discrete K and ω for the wave vector k on cells Δ with the time step of `ws`."
function discrete_dispersion(ws, k, Δ)
    dt = MP.si(ws.units, ws.grid.dt, MP.Time())
    K = [2 / Δ[a] * sin(k[a] * Δ[a] / 2) for a in eachindex(k)]
    ω = 2 / dt * asin(c0 * dt / 2 * norm(K))
    return K, ω, dt, 2 / dt * sin(ω * dt / 2)
end

@testset "1.1-A exact eigenmodes in 2D and 3D" begin
    # An oblique plane wave in a periodic 3D box, all three components of E nonzero.
    L, Δ, m = (1.2e-6, 0.8e-6, 1.0e-6), [40e-9, 40e-9, 50e-9], (2, 1, 1)
    model = MaxwellModel(Scene(size = L); terms = (LinearMaxwell(),), boundaries = (Periodic(:x, :y, :z),))
    ws = discretize(model, YeeFDTD(dx = Tuple(Δ), courant = 0.9); backend = BACKEND, verbose = false)
    k = [2π * m[a] / L[a] for a in 1:3]
    K, ω, dt, Ω = discrete_dispersion(ws, k, Δ)
    A = normalize(cross(K, [0.3, 1.0, -0.4]))             # A ⟂ K: no discrete divergence
    B = cross(K, A) / (Ω / c0) / MP.Z₀
    wave(x, y, z, t, V) = Tuple(V[c] * cos(k[1] * x + k[2] * y + k[3] * z - ω * t) for c in 1:3)
    set_initial_field!(ws, (x, y, z) -> wave(x, y, z, 0.0, A); H = (x, y, z) -> wave(x, y, z, -dt / 2, B))
    for _ in 1:2000                                       # about 100 periods
        step!(ws)
    end
    @test mode_error(ws, (x, y, z, t) -> wave(x, y, z, t, A)) < 1e-12

    # A 2D plane wave with both polarizations (E in the plane and E along z).
    L2, Δ2 = (1.0e-6, 0.6e-6), [25e-9, 20e-9]
    model = MaxwellModel(Scene(size = L2); terms = (LinearMaxwell(),), boundaries = (Periodic(:x, :y),))
    ws = discretize(model, YeeFDTD(dx = Tuple(Δ2), courant = 0.95); backend = BACKEND, verbose = false)
    k2 = [2π * 3 / L2[1], -2π / L2[2]]
    K, ω, dt, Ω = discrete_dispersion(ws, k2, Δ2)
    K3 = [K; 0.0]
    A = 0.6 * normalize(cross(K3, [0, 0, 1])) + [0, 0, 0.8]
    B = cross(K3, A) / (Ω / c0) / MP.Z₀
    wave2(x, y, t, V) = Tuple(V[c] * cos(k2[1] * x + k2[2] * y - ω * t) for c in 1:3)
    set_initial_field!(ws, (x, y) -> wave2(x, y, 0.0, A); H = (x, y) -> wave2(x, y, -dt / 2, B))
    for _ in 1:3000
        step!(ws)
    end
    @test mode_error(ws, (x, y, t) -> wave2(x, y, t, A)) < 1e-12

    # A standing mode of a closed 3D cavity with perfectly conducting walls.
    Lc, Δc, mc = (0.9e-6, 0.6e-6, 0.75e-6), [30e-9, 30e-9, 25e-9], (2, 1, 3)
    model = MaxwellModel(Scene(size = Lc); terms = (LinearMaxwell(),))
    ws = discretize(model, YeeFDTD(dx = Tuple(Δc), courant = 0.8); backend = BACKEND, verbose = false)
    k = [π * mc[a] / Lc[a] for a in 1:3]
    K, ω, dt, Ω = discrete_dispersion(ws, k, Δc)
    A = normalize(cross(K, [1.0, -0.5, 0.2]))
    KA = cross(K, A)
    s(a, x) = sin(k[a] * x)
    co(a, x) = cos(k[a] * x)
    cavity_E(x, y, z, t) = (A[1] * co(1, x) * s(2, y) * s(3, z), A[2] * s(1, x) * co(2, y) * s(3, z),
                            A[3] * s(1, x) * s(2, y) * co(3, z)) .* cos(ω * t)
    cavity_H(x, y, z, t) = (KA[1] * s(1, x) * co(2, y) * co(3, z), KA[2] * co(1, x) * s(2, y) * co(3, z),
                            KA[3] * co(1, x) * co(2, y) * s(3, z)) .* (-sin(ω * t) / (Ω / c0) / MP.Z₀)
    set_initial_field!(ws, (x, y, z) -> cavity_E(x, y, z, 0.0); H = (x, y, z) -> cavity_H(x, y, z, -dt / 2))
    for _ in 1:2000
        step!(ws)
    end
    @test mode_error(ws, cavity_E) < 1e-12
end
