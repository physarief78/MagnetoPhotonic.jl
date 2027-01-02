# Determines the pulse energy required to switch a GdFeCo film and the parameters that influence it. After a weak pulse the magnetization of FeCo
# recovers, whereas after a strong one it is reversed. Between the two lies a pulse after which it remains near zero for picoseconds.
# `design_gradient` returns the derivatives of m at a late time with respect to all parameters of the pulse and of the magnet in the time of about
# three runs. These derivatives lead to the threshold pulse and show how each parameter shifts the threshold. The script takes about two minutes.
#     julia -t auto --project=examples examples/switching_threshold.jl
using MagnetoPhotonic, Printf

glass = Medium("glass"; eps_inf = 2.11)
gdfeco = Medium("GdFeCo"; eps_inf = 4.545, poles = (               # a fit to the index at 800 and 532 nm
    Drude(omega_p = 1.006e16, gamma = 1e15, omega_c = -5.1e13),
    Lorentz(delta_eps = 8.458, omega_0 = 2.5e15, gamma = 2e15, omega_c = -5.3e13),
    Lorentz(delta_eps = 3.228, omega_0 = 5e15, gamma = 4e15)))
scene = Scene(size = (1.2e-6,)) do s
    add!(s, Slab(glass; from = 0.608e-6, to = 2e-6))
    add!(s, Slab(gdfeco; from = 0.6e-6, to = 0.608e-6))
end

# The pulse and the magnet. Of a pair of numbers the first is that of FeCo, the second that of Gd.
start = (amplitude = 2.4e8, duration = 50e-15, wavelength = 800e-9,
         electron_heat = 300.0, lattice_heat = 2.3e6, electron_lattice = 6e17, fading_FeCo = 100e-15, fading_Gd = 430e-15, recovery_FeCo = 2.8e-12, recovery_Gd = 3.2e-12,
         damping_FeCo = 0.05, damping_Gd = 0.05, exchange_FeCo = 3.46e-21, exchange_Gd = 1.389e-21, exchange_between = -4.77e-21)

"The film for the numbers θ, with a look at its magnet the time `after` the end of the run."
function film(θ, after)
    magnet = Ferrimagnet(; θ.electron_heat, θ.lattice_heat, θ.electron_lattice, demagnetization_time = (θ.fading_FeCo, θ.fading_Gd), recovery_time = (θ.recovery_FeCo, θ.recovery_Gd),
                         damping = (θ.damping_FeCo, θ.damping_Gd), exchange = (θ.exchange_FeCo, θ.exchange_Gd, θ.exchange_between))
    return MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(), FourTemperatureLLB(gdfeco; magnet, easy_axis = :x, smooth = true)),
        sources = (PlaneWavePulse(; θ.wavelength, θ.duration, θ.amplitude, delay = 100e-15, position = 0.3e-6),), boundaries = (CPML(thickness = 0.2e-6),),
        monitors = (; magnet = MagnetSnapshot(; after)))
end
grid, tstop = YeeFDTD(dx = 2e-9), 300e-15
order(r) = r.magnet.m_TM[1, 1]                                     # of FeCo, along the easy axis

"""
The amplitude of the threshold for the other numbers of θ, by Newton's method between a pulse that is too weak and one that is too strong. The later the look, the closer
to the threshold is the pulse with m = 0, and the steeper m falls there.
"""
function threshold(θ; report = false)
    local gradient
    for after in (1e-12, 2e-12)
        weak, strong = 0.0, Inf
        for _ in 1:30
            (; value, gradient) = design_gradient(order, θ -> film(θ, after), θ, grid; tstop)
            report && @printf("   look after %.1f ps   amplitude %.5e V/m   m of FeCo %+.4f\n", 1e12after, θ.amplitude, value)
            value > 0 ? (weak = θ.amplitude) : (strong = θ.amplitude)
            next = θ.amplitude - value / gradient.amplitude
            abs(next - θ.amplitude) < 1e-7 * θ.amplitude && break
            if !(weak < next < strong) || abs(value) > 0.5
                next = weak == 0 ? 0.96strong : strong == Inf ? 1.04weak : (weak + strong) / 2
            end
            θ = merge(θ, (; amplitude = next))
        end
    end
    return θ, gradient
end
fluence(θ) = 0.5 * 8.8541878128e-12 * 299792458.0 * θ.amplitude^2 * θ.duration * sqrt(π / 4log(2))      # J/m²

θ, gradient = threshold(start; report = true)
@printf("The film switches above %.3f J/m².\n", fluence(θ))
for part in (0.998, 1.002)
    r = solve!(discretize(film(merge(θ, (; amplitude = θ.amplitude * sqrt(part))), 20e-12), grid; verbose = false); tstop)
    @printf("   %.1f %% of this fluence: m of FeCo after 20 ps %+.3f\n", 100part, order(r))
end

# m stays zero at the late look if dA/dp = −(∂m/∂p)/(∂m/∂A). The fluence goes as A² times the duration.
moves = [name => -2 * θ[name] * gradient[name] / (θ.amplitude * gradient.amplitude) + (name === :duration) for name in keys(θ) if name !== :amplitude]
println("\n1 % more of         moves the threshold by")
foreach(((name, x),) -> @printf("   %-17s %+.3f %%\n", name, x), sort(moves; by = x -> -abs(last(x))))

# The derivatives against another threshold.
other = first(threshold(merge(θ, (; electron_lattice = 1.01 * θ.electron_lattice))))
@printf("\nThe threshold with 1 %% more coupling of electrons and lattice: %+.3f %%, by its derivative %+.3f %%\n", 100 * (fluence(other) / fluence(θ) - 1), Dict(moves)[:electron_lattice])
