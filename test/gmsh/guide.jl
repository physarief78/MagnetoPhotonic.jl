# A silicon nitride slab in silica that runs into a CPML, on an automatic mesh: a broadband
# guided pulse passes a trace, meets the layer, and what comes back is the reflection.

@testset "2.4 a guide that runs into a CPML" begin
    core, clad = Medium("nitride"; eps_inf = 4.0), Medium("silica"; eps_inf = 2.085)
    g = SlabGuide(core = 4.0, clad = 2.085, width = 0.5, center = 1.5, wall = 1.5)
    thickness, room, gap = 0.5, 4.0, 3.5            # room for the pulse on each side of its start; trace to layer
    start = thickness + room
    probe = start + room
    size_µm = (probe + gap + thickness, 3.0)
    k0, σ = 4.26, 0.7                               # rad/µm: 1.3–1.7 µm lies within 0.82 σ of the centre
    s = Scene(size = size_µm .* 1e-6, background = clad) do s
        add!(s, Slab(core; from = 1.25e-6, to = 1.75e-6, axis = :y))
    end
    m = model(s; boundaries = (CPML(thickness = thickness * 1e-6, axes = (:x,)),),
              monitors = (Hz = FieldTrace(position = (probe * 1e-6, 1.5e-6), component = :Hz),))
    ws = discretize(m, NodalDGTD(mesh = GmshMesher(h_max = 0.25e-6), degree = 4); verbose = false)

    # Eʸ jumps at the surface of the core: every node takes the value inside its own element.
    pulse, mesh, q = guided_pulse(g; start, k0, σ), ws.mesh, zeros(size(ws.q))
    for k in 1:MP.nelements(mesh), n in axes(mesh.y, 1)
        middle = sum(@view mesh.y[:, k]) / size(mesh.y, 1)
        q[n, :, k] .= pulse(mesh.x[n, k], mesh.y[n, k] + 1e-9 * (middle - mesh.y[n, k]))
    end
    copyto!(ws.q, q)

    group_index = (propagation(g, 1.001k0) - propagation(g, 0.999k0)) / 0.002k0
    fs = 1e-6 / c0                                  # seconds per µm of c₀t
    r = solve!(ws; tstop = (2room + 2gap) * group_index * fs)
    turn = (room + gap) * group_index * fs          # the pulse is in the layer
    spectrum(part, λ) = abs(sum(r.Hz.values[part] .* cis.(2π * 1e6 / λ * c0 .* r.Hz.t[part])))
    for λ in 1.3:0.1:1.7                            # −80 dB; the release gate is −60 dB
        @test spectrum(r.Hz.t .> turn, λ) < 1e-4 * spectrum(r.Hz.t .≤ turn, λ)
    end
end
