# Coherent optical excitation of a standing spin wave (magnon) in a garnet film on a gold mirror. A circularly
# polarized pulse enters the film and acts on its magnetization through the inverse Faraday effect. Reflection
# from the gold mirror forms a standing optical wave inside the film, whose wavelength determines where the
# optical torque peaks across the 20 exchange-coupled magnetic cells. After 20 ps of precession in the dark, m_y
# is projected onto the first standing mode, and the square of this component at that instant serves as the
# design objective. The wavelength and the duration are first tuned at fixed fluence. Ten independent
# sensitivities are then studied for a film with a small initial tilt.
#     julia -t auto --project=examples examples/magnon_design.jl
using MagnetoPhotonic, Printf

const ε₀, c₀ = 8.8541878128e-12, 299_792_458.0
const FLUENCE = 100.0                                            # J/m², held fixed during the pulse search

garnet = Medium("garnet"; eps_inf = 4.8)
gold = Medium("gold"; eps_inf = 9.0, poles = (Drude(omega_p = 1.37e16, gamma = 1e14),))
x_lo, L = 0.90e-6, 0.40e-6                                       # 400 nm film, 20 magnetic cells of 20 nm
scene = Scene1D(length = 2.0e-6) do s
    add!(s, Slab(garnet; from = x_lo, to = x_lo + L))
    add!(s, Slab(gold; from = x_lo + L, to = x_lo + L + 0.10e-6))
end

"Peak electric field (V/m) for a Gaussian pulse of the given `duration` (FWHM, s) and `fluence` (J/m²)."
amplitude_for(duration, fluence = FLUENCE) = sqrt(fluence / (0.5 * ε₀ * c₀ * duration * sqrt(π / (4log(2)))))

"The coupled garnet–mirror model for the optical and magnetic parameters θ, observed after `after` s in the dark."
function film_model(θ; after = 20e-12, fixed_fluence = false)
    amp = fixed_fluence ? amplitude_for(θ.duration) : θ.amplitude
    energies = (Zeeman((0.0, 0.0, θ.zeeman)), UniaxialAnisotropy(θ.anisotropy; axis = :z), Exchange(θ.exchange))
    magnet = DynamicLLG(garnet; saturation = θ.saturation, damping = θ.damping, cell = 20e-9,
                        demagnetization = (1.0, 0.0, 0.0), energies, initial = (0.0, sin(θ.tilt), cos(θ.tilt)))
    torque = InverseFaradayTorque(garnet; strength = θ.ife, wavelength = 800e-9)
    wave = PlaneWave(wavelength = θ.wavelength, duration = θ.duration, amplitude = amp,
                     delay = 100e-15, direction = :x, polarization = (0, 1, im))
    return MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), magnet, torque),
                        sources = (HuygensSurfaceSource(wave; position = 0.40e-6),),
                        boundaries = (CPML(thickness = 0.24e-6, alpha_max = 1e13),),
                        monitors = (; magnet = MagnetSnapshot(; after, step = 1e-13)))
end

grid, tstop = YeeFDTD(dx = 10e-9), 220e-15

"Amplitude of the standing spin-wave mode k (0 = uniform Kittel mode, 1 = first standing magnon cos(π(x − x₀)/L))."
function mode_amplitude(r, k)
    x, m = r.magnet.x, r.magnet.m
    w = k == 0 ? 1.0 : 2.0
    return w * sum(cos(k * π * (x[c] - x_lo) / L) * m[2, c] for c in eachindex(x)) / length(x)
end

"Squared n = 1 projection of m_y at the observation time."
magnon_power(r) = mode_amplitude(r, 1)^2

"Tune wavelength (550–1050 nm) and duration (10–30 fs) at fixed fluence by gradient ascent with backtracking."
function optimize_pulse(pulse, base; iterations = 15)
    bounds = (wavelength = (550e-9, 1050e-9), duration = (10e-15, 30e-15))
    scale = (wavelength = 1e-7, duration = 1e-14)
    clamp_pulse(p) = (wavelength = clamp(p.wavelength, bounds.wavelength...), duration = clamp(p.duration, bounds.duration...))
    α = 0.4
    for it in 1:iterations
        (; value, gradient, results) = design_gradient(magnon_power, p -> film_model(merge(base, p); fixed_fluence = true), pulse, grid; tstop)
        a0, a1 = mode_amplitude(results[1], 0), mode_amplitude(results[1], 1)
        @printf("  iter %2d   λ = %6.1f nm   τ = %5.2f fs   |a₁| = %.4e   |a₀| = %.4e   |a₁|/|a₀| = %.2f\n",
                it, 1e9 * pulse.wavelength, 1e15 * pulse.duration, abs(a1), abs(a0), abs(a1) / max(1e-30, abs(a0)))
        gλ, gτ = gradient.wavelength * scale.wavelength, gradient.duration * scale.duration
        gnorm = hypot(gλ, gτ)
        gnorm < 1e-14 && break
        dλ, dτ = scale.wavelength * gλ / gnorm, scale.duration * gτ / gnorm
        accepted = false
        step = min(α * 1.4, 0.4)
        while step ≥ 1e-4
            trial = clamp_pulse((wavelength = pulse.wavelength + step * dλ, duration = pulse.duration + step * dτ))
            trial == pulse && break
            r = solve!(discretize(film_model(merge(base, trial); fixed_fluence = true), grid; verbose = false); tstop)
            if magnon_power(r) > value
                pulse, α, accepted = trial, step, true
                break
            end
            step /= 2
        end
        accepted || break
    end
    return pulse
end

base = (saturation = 1.4e5, damping = 0.02, zeeman = 0.2, anisotropy = 2e4, exchange = 3.7e-12, ife = 3e-16, tilt = 0.0)
initial_pulse = (wavelength = 720e-9, duration = 20e-15)
println("Tuning the n = 1 projection at $(Int(FLUENCE)) J/m² with zero initial tilt (up to 15 iterations)")
pulse = optimize_pulse(initial_pulse, base)

# The last accepted trial can differ from the pulse at the start of the last iteration.
function projection(p)
    model = film_model(merge(base, p); fixed_fluence = true)
    return mode_amplitude(solve!(discretize(model, grid; verbose = false); tstop), 1)
end
a_start, a_tuned = projection(initial_pulse), projection(pulse)
@printf("Tuned pulse at %.2f nm and %.3f fs gives a₁ = %+.6e and %.3f times the initial |a₁|.\n",
        1e9 * pulse.wavelength, 1e15 * pulse.duration, a_tuned, abs(a_tuned / a_start))

# A relative change of a zero angle is undefined. Use a tilted film for this separate calculation.
# Here duration varies at fixed peak amplitude. The tuning above varies it at fixed fluence.
opt = merge(base, pulse, (; amplitude = amplitude_for(pulse.duration), tilt = 0.02))
(; value, gradient) = design_gradient(r -> mode_amplitude(r, 1), θ -> film_model(θ; fixed_fluence = false), opt, grid; tstop)
@printf("\nSensitivities at the tuned pulse with tilt = %.2f rad and a₁ = %+.6e\n", opt.tilt, value)
println("Each parameter varies independently, including amplitude and duration.")
println("Parameter         local change in a₁ per 1 %   (centred diff)   rel err")
rows = map(collect(keys(opt))) do name
    x = opt[name]
    h = 1e-6 * abs(x)
    f_at(v) = mode_amplitude(solve!(discretize(film_model(merge(opt, NamedTuple{(name,)}((v,))); fixed_fluence = false), grid; verbose = false); tstop), 1)
    fd = (f_at(x + h) - f_at(x - h)) / (2h)
    an = gradient[name]
    pct_an, pct_fd = 100 * 0.01 * x * an / value, 100 * 0.01 * x * fd / value
    rel = abs(an - fd) / max(1e-30, abs(an), abs(fd))
    (name, pct_an, pct_fd, rel)
end
for (name, pct_an, pct_fd, rel) in sort(rows; by = r -> -abs(r[2]))
    @printf("  %-14s    %+10.4f %%             %+10.4f %%       %.1e\n", string(name), pct_an, pct_fd, rel)
end
