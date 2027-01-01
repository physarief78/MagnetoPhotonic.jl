# Design of a gold rod beside a magnet. Light arrives from the left, and in one direction the rods scatter almost nothing. A magnetization along the
# rods makes this direction different above and below them. The script determines the radii and the gap for which the direction at 120° above is dark
# while light still reaches 120° below. `design_gradient` returns the derivatives with respect to all three dimensions in the time of three runs, and
# the mesh follows the curved surfaces. The script takes several minutes.
#     julia -t auto --project=examples examples/dimer_design.jl
using MagnetoPhotonic, Gmsh, Printf

gold = Medium("Au"; eps_inf = 9.5, poles = (Drude(omega_p = 1.36e16, gamma = 1.05e14),))
magnet = Medium("model garnet"; eps_inf = 3.5, poles = (Lorentz(delta_eps = 1.8, omega_0 = 4.2e15, gamma = 4e14, omega_c = 1.5e14),))
centre, wavelength = (0.55e-6, 0.45e-6), 500e-9
around(x, y) = (centre .- (x, y), centre .+ (x, y))                # a box around the rods

"Both rods in the plane across them, for the radii and the gap θ (m)."
function rods(θ)
    scene = Scene(size = 2 .* centre) do s
        left = centre[1] - (2θ.gold + θ.gap + 2θ.magnet) / 2
        add!(s, Sphere(gold; center = (left + θ.gold, centre[2]), radius = θ.gold))
        add!(s, Sphere(magnet; center = (left + 2θ.gold + θ.gap + θ.magnet, centre[2]), radius = θ.magnet))
    end
    pulse = PlaneWave(; wavelength, duration = 5e-15, direction = (1, 0, 0), polarization = (0, 1, 0))
    directions = [(cosd(120), sind(120)), (cosd(120), -sind(120))]
    return MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = (0, 0, 1))),
        sources = (HuygensSurfaceSource(pulse; box = around(0.27e-6, 0.17e-6)),), boundaries = (CPML(thickness = 0.2e-6),),
        monitors = (; far = NearToFarMonitor(; box = around(0.31e-6, 0.21e-6), wavelengths = [wavelength], field_domain = :scattered, directions)))
end
solver(mesh) = NodalDGTD(; mesh, degree = 4)

"The field scattered above, in units of that below."
ratio(r) = ((above, below) = r.far.intensity[:, 1]; sqrt(above / below))

θ = (gold = 40e-9, magnet = 80e-9, gap = 30e-9)
mesh = generate_mesh(rods(θ), GmshMesher(h_max = 150e-9, curvature_grading = 12); degree = 4)

# The derivative along one direction, against a centred difference on meshes that follow the rods. The runs have to last until the light has left.
direction, h, long = (gold = 1.0, magnet = -0.6, gap = 0.8), 1e-11, 140e-15
function beside(h)
    θ′ = map((x, d) -> x + h * d, θ, direction)
    return ratio(solve!(discretize(rods(θ′), solver(moved_mesh(mesh, rods, θ, θ′)); verbose = false); tstop = long))
end
(; gradient) = design_gradient(ratio, rods, θ, solver(mesh); tstop = long)
@printf("derivative %.6f per nm, centred difference %.6f per nm\n\n", 1e-9 * sum(values(map(*, gradient, direction))), 1e-9 * (beside(h) - beside(-h)) / 2h)

"Goes to where the ratio would vanish if it went on falling as it does here, but at most 8 nm at once, and less far if that makes it worse."
function search(θ, mesh; steps = 5, longest = 8e-9, tstop = 80e-15)
    slopes(θ, mesh) = (; θ, mesh, design_gradient(ratio, rods, θ, solver(mesh); tstop)...)
    now = slopes(θ, mesh)
    for n in 0:steps
        @printf("step %d   radii %.2f nm (gold) and %.2f nm (magnet)   gap %.2f nm   ratio %.3f\n", n, (1e9 .* values(now.θ))..., now.value)
        steepness = sqrt(sum(abs2, values(now.gradient)))
        way = min(longest, now.value / steepness)
        while n < steps && way > 1e-12
            θ′ = map((x, g) -> x - way * g / steepness, now.θ, now.gradient)
            next = slopes(θ′, moved_mesh(now.mesh, rods, now.θ, θ′))
            next.value < now.value && (now = next; break)
            way /= 3
        end
    end
    return now
end
best = search(θ, mesh)
