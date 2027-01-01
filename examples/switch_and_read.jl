# All-optical switching of a GdFeCo film with a thickness of 8 nm, and its optical read-out, in both solvers. A strong
# pulse at 800 nm heats the film, and its magnetization reverses within picoseconds. The polarization of a subsequent weak
# pulse at 532 nm is then rotated in the opposite sense (Faraday effect behind the film, Kerr effect in front of it).
#     julia --project=examples examples/switch_and_read.jl
using MagnetoPhotonic, Gmsh, Printf

const c0 = 299792458.0
# A fit to the index of Gd26Fe65Co9 at 800 and 532 nm. The magnetization turns the currents of the poles with an omega_c.
gdfeco = Medium("GdFeCo"; eps_inf = 4.545, poles = (
    Drude(omega_p = 1.006e16, gamma = 1e15, omega_c = -5.1e13),
    Lorentz(delta_eps = 8.458, omega_0 = 2.5e15, gamma = 2e15, omega_c = -5.3e13),
    Lorentz(delta_eps = 3.228, omega_0 = 5e15, gamma = 4e15)))
cell = 0.1e-6                                                     # of a scene that repeats along y and z
scene = Scene(size = (2.2e-6, cell, cell)) do s
    add!(s, Slab(gdfeco; from = 1.1e-6, to = 1.108e-6))
end

function simulate(solver, terms, pulse, monitors; tstop)
    model = MaxwellModel(scene; monitors,
        terms = (LinearMaxwell(), DispersivePoles(), terms...),
        sources = (PlaneWavePulse(; position = 0.8e-6, pulse...),),                 # Eʸ, towards +x
        boundaries = (CPML(thickness = 0.5e-6), Periodic(:y, :z)))
    ws = discretize(model, solver; verbose = false)
    return ws, solve!(ws; tstop)
end

"The state of the magnet after the pump and 20 ps in the dark, and its history."
function pump(solver)
    # VoigtGyrotropy() without a magnetization follows that of the FourTemperatureLLB.
    magnet = FourTemperatureLLB(gdfeco; easy_axis = :x, cell = cell / 2)
    ws, r = simulate(solver, (magnet, VoigtGyrotropy()), (wavelength = 800e-9, duration = 10e-15, amplitude = 6.5e8),
                     (; magnet = MagnetTrace(every = 100)); tstop = 80e-15)
    state = magnetic_state(ws)
    return state, r.magnet, evolve!(state, 20e-12; every = 0.1e-12)
end

"The angles (°) by which the film turns the polarization behind it and in front of it."
function probe(solver, magnetization; λ = 532e-9)
    trace(x, component) = FieldTrace(; position = (x, 0.3cell, 0.4cell), component)
    _, r = simulate(solver, (VoigtGyrotropy(; magnetization),), (wavelength = λ, duration = 5e-15),
                    (y1 = trace(0.65e-6, :Ey), z1 = trace(0.65e-6, :Ez), y2 = trace(1.6e-6, :Ey), z2 = trace(1.6e-6, :Ez)); tstop = 70e-15)
    at(trace) = sum(trace.values .* cis.(2π * c0 / λ .* trace.t))
    turned(y, z) = rad2deg(atan(2real(conj(at(y)) * at(z)), abs2(at(y)) - abs2(at(z))) / 2)
    return turned(r.y2, r.z2), turned(r.y1, r.z1)
end

for (name, solver) in ("Yee grid, 2 nm" => YeeFDTD(dx = (2e-9, cell / 2, cell / 2)),
                       "DG, film as a sheet" => NodalDGTD(mesh = GmshMesher(h_max = cell), degree = 4, film = SheetFilmGSTC()))
    state, light, dark = pump(solver)
    @printf("\n%s: the film absorbs %.4g J/m³, and its electrons reach %.0f K\n", name, light.absorbed[end], maximum(light.Te))
    println("   t (ps)   electrons (K)   lattice (K)   m of FeCo   m of Gd")
    for t in (0, 0.5e-12, 1e-12, 2e-12, 5e-12, 20e-12)
        i = argmin(abs.(dark.t .- dark.t[1] .- t))
        @printf("   %5.1f       %6.1f         %6.1f       %+.4f    %+.4f\n", 1e12t, dark.Te[i], dark.Tl[i], dark.m_TM[i], dark.m_RE[i])
    end
    for (when, m) in ("before" => (1.0, 0.0, 0.0), "after" => state)
        @printf("   %-6s the pulse: Faraday %+.4f°, Kerr %+.4f°\n", when, probe(solver, m)...)
    end
end
