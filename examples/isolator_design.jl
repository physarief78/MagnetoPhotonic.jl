# Design of a pattern that transmits light from the left and blocks it from the right. A strip of a magnet, magnetized out of the plane, connects two
# silicon guides in glass. The pattern above and below it consists of 3,600 cells, and `design_gradient` returns the derivatives with respect to all
# of them from two runs for each port. The magnet is a model material whose response is far stronger than that of garnets at this wavelength, so that
# a pattern of 3 µm is sufficient.
#     julia -t auto --project=examples examples/isolator_design.jl
using MagnetoPhotonic, Printf

glass, silicon = Medium("SiO2"; eps_inf = 2.085), Medium("Si"; eps_inf = 12.1)
magnet = Medium("model magnet"; eps_inf = 3.0, poles = (Lorentz(delta_eps = 2.0, omega_0 = 4e15, gamma = 5e13, omega_c = 3e15),))
wavelengths = [1.54e-6, 1.55e-6, 1.56e-6]
middle, left_end, right_end = 2.2e-6, 1.5e-6, 4.5e-6
# The magnet acts on light with E in the plane: the second mode of the guides.
ports = (left = ModePort(position = 1.1e-6, modes = 2), right = ModePort(position = 4.9e-6, direction = -1, modes = 2))

"The device with a pattern, under light that comes in at a port."
function device(density, port; steepness = 0)
    scene = Scene(size = (6e-6, 2middle), background = glass) do s
        for (from, to) in ((-1e-6, left_end), (right_end, 7e-6))
            add!(s, Box(silicon; from = (from, middle - 0.12e-6), to = (to, middle + 0.12e-6)))
        end
        add!(s, DesignRegion(silicon; from = (left_end, middle - 0.96e-6), to = (right_end, middle + 0.96e-6), density, radius = 0.12e-6, steepness))
        add!(s, Box(magnet; from = (left_end, middle - 0.16e-6), to = (right_end, middle + 0.16e-6)))
    end
    return MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = (0, 0, 1))),
        sources = (ModeSource(ports[port]; wavelength = 1.55e-6, duration = 40e-15, mode = 2),), boundaries = (CPML(thickness = 0.5e-6),),
        monitors = (; S = SParameterMonitor(ports; wavelengths)))
end
settings, tstop = YeeFDTD(dx = 40e-9), 600e-15

"The mean part of the light that passes from the left, |S₂₁|², and from the right, |S₁₂|²."
rightwards(r) = sum(abs2, r.S.S.right[:, 2]) / length(wavelengths)
leftwards(r) = sum(abs2, r.S.S.left[:, 2]) / length(wavelengths)
isolation(from_left, from_right) = rightwards(from_left) - leftwards(from_right)
both(density; kw...) = map(port -> device(density, port; kw...), (:left, :right))

"Climbs along the gradient, with a step of its own for each density (Adam). The steepness rises from 3 to 40 on the way, so that most points hold silicon or glass alone in the end."
function search(density; steps = 60, rate = 0.08)
    mean, square = zero(density), zero(density)
    for n in 1:steps
        steepness = 3 * (40 / 3)^((n - 1) / (steps - 1))
        (; gradient, results) = design_gradient(isolation, both(density; steepness), settings; tstop)
        n % 10 == 1 && @printf("step %2d   steepness %4.1f   from the left %.3f   from the right %.3f\n", n, steepness, rightwards(results[1]), leftwards(results[2]))
        mean .= 0.8 .* mean .+ 0.2 .* gradient
        square .= 0.95 .* square .+ 0.05 .* gradient .^ 2
        typical = sqrt.(square ./ (1 - 0.95^n)) .+ 1e-3 * maximum(abs, gradient)
        density = clamp.(density .+ rate .* mean ./ (1 - 0.8^n) ./ typical, 0, 1)
    end
    return density
end

run(density; kw...) = map(m -> solve!(discretize(m, settings; verbose = false); tstop), both(density; kw...))
start = [0.5 + 0.1 * sin(0.7i + 1.3j) for i in 1:75, j in 1:48]

# The derivative along one direction, against a centred difference.
(; gradient) = design_gradient(isolation, both(start), settings; tstop)
direction = [cos(1.1i - 0.4j) for i in 1:75, j in 1:48]
difference = (isolation(run(start .+ 1e-4 .* direction)...) - isolation(run(start .- 1e-4 .* direction)...)) / 2e-4
@printf("derivative %.8f, centred difference %.8f\n", sum(gradient .* direction), difference)

density = search(start)
for steepness in (40, 1000)
    from_left, from_right = run(density; steepness)
    @printf("steepness %4d   from the left %.3f   from the right %.3f   isolation %.1f dB\n", steepness, rightwards(from_left), leftwards(from_right),
            10log10(rightwards(from_left) / leftwards(from_right)))
end
