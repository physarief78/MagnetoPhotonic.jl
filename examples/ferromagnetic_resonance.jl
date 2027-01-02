# The resonance of a ferromagnetic film, 2 µm thick, in a static field. Tilted a little at the start, its magnetization
# precesses and sends out waves in the gigahertz range, which take energy away. The frequency next to Kittel's formulas,
#     γ √(B₀ (B₀ + μ₀M_s)) for a film magnetized in its plane,    γ (B₀ − μ₀M_s) for one magnetized along its normal.
#     julia --project=examples examples/ferromagnetic_resonance.jl
using MagnetoPhotonic, Printf

const μ₀, γ = 1.25663706127e-6, 1.76085963023e11
Ms = 1 / μ₀                                                       # A/m, so μ₀M_s = 1 T
film = Medium("ferromagnet"; eps_inf = 10.0)
scene = Scene1D(length = 60e-6) do s
    add!(s, Slab(film; from = 29e-6, to = 31e-6))
end

"The frequency (Hz) of an oscillation around zero, from its first and its last passage upwards."
function frequency(t, x)
    passages = [t[i] - x[i] * (t[i+1] - t[i]) / (x[i+1] - x[i]) for i in 1:length(x)-1 if x[i] < 0 ≤ x[i+1]]
    return (length(passages) - 1) / (passages[end] - passages[1])
end

function ring(B₀, axis)
    # The field of the simulation starts at zero, so the stray field of the initial magnetization comes from the demagnetizing factors.
    initial, demagnetization = axis == :x ? ((1, 0, 0.001), (1, 0, 0)) : ((0, 0.001, 1), (0, 0, 0))
    magnet = DynamicLLG(film; saturation = Ms, damping = 0.005, cell = 0.5e-6, energies = Zeeman(axis == :x ? (B₀, 0, 0) : (0, 0, B₀)), initial, demagnetization)
    model = MaxwellModel(scene; terms = (LinearMaxwell(), magnet), boundaries = (CPML(thickness = 15e-6),), monitors = (; m = MagnetTrace(every = 50)))
    ws = discretize(model, YeeFDTD(dx = 0.5e-6); verbose = false)
    m = solve!(ws; tstop = 20 * 2π / (γ * B₀)).m
    return frequency(m.t, m.my)
end

println("\nB₀ (T)   magnetization        run (GHz)   Kittel (GHz)")
for B₀ in (2, 4, 8), (axis, kittel) in (:z => γ * sqrt(B₀ * (B₀ + 1)), :x => γ * (B₀ - 1))
    @printf("%4.0f     %-18s  %8.3f    %8.3f\n", B₀, axis == :x ? "along the normal" : "in the plane", ring(B₀, axis) / 1e9, kittel / 2π / 1e9)
end
