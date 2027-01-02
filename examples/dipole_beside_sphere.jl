# The emission of a dipole beside a silicon sphere relative to that of an isolated dipole (the Purcell
# factor), compared with the exact series, and the distribution of the emitted light.
#     julia --project=examples examples/dipole_beside_sphere.jl
using MagnetoPhotonic, Printf

L, ε, radius, gap = 1.0e-6, 12.25, 100e-9, 65e-9                  # the dipole lies on a site of Eᶻ, in the middle of a cell
c = L / 2                                                         # the centre of the sphere
wavelengths = [550e-9, 600e-9, 650e-9, 700e-9, 750e-9]
θs, φs = 0:15:180, 0:30:330                                       # angles from the z axis, on which the dipole lies
directions = [(sind(θ) * cosd(φ), sind(θ) * sind(φ), cosd(θ)) for θ in θs, φ in φs]
around(b) = ((c - b, c - b, c - b), (c + b, c + b, c + b))

scene = Scene(size = (L, L, L)) do s
    add!(s, Sphere(Medium("silicon"; eps_inf = ε); center = (c, c, c), radius))
end
dipole = PointDipole(position = (c, c, c + radius + gap), polarization = :z, wavelength = 630e-9, duration = 4e-15, moment = 1e-29)
model = MaxwellModel(scene; terms = (LinearMaxwell(),), sources = (dipole,), boundaries = (CPML(thickness = 0.16e-6),),
    monitors = (; far = NearToFarMonitor(; box = around(0.26e-6), wavelengths, directions)))
workspace = discretize(model, YeeFDTD(dx = 10e-9, subpixel = AnisotropicSubpixel()))
(; far) = solve!(workspace; tstop = 160e-15)

"The exact Purcell factor of a dipole that points at the sphere, at the distance r from its centre."
function exact(λ, r)
    k, m = 2π / λ, sqrt(ε)
    x, y = k * radius, k * r
    # zjₙ(z) and zhₙ(z) for n = 0 … 12, and the derivatives of n = 1 … 12
    function riccati(z)
        ψ, χ = zeros(40), zeros(14)
        ψ[39] = 1e-30                                             # downwards, where the recurrence is stable
        for n in 38:-1:2; ψ[n-1] = (2n - 1) / z * ψ[n] - ψ[n+1]; end
        ψ .*= abs(ψ[1]) > abs(ψ[2]) ? sin(z) / ψ[1] : (sin(z) / z - cos(z)) / ψ[2]
        χ[1], χ[2] = -cos(z), -cos(z) / z - sin(z)
        for n in 2:13; χ[n+1] = (2n - 1) / z * χ[n] - χ[n-1]; end
        ξ = ψ[1:14] .+ im .* χ
        slope(f) = [f[n] - n / z * f[n+1] for n in 1:12]
        return ψ[2:13], slope(ψ), ξ[2:13], slope(ξ)
    end
    (ψ, dψ, ξ, dξ), (ψₘ, dψₘ, _, _), (ψ_y, _, ξ_y, _) = riccati(x), riccati(m * x), riccati(y)
    a = @. (m * ψₘ * dψ - ψ * dψₘ) / (m * ψₘ * dξ - ξ * dψₘ)
    return 1.5 * sum((2n + 1) * n * (n + 1) * abs2(ψ_y[n] - a[n] * ξ_y[n]) / y^4 for n in 1:12)
end

println("\nλ (nm)   Purcell factor   exact    up / down")
for (i, λ) in enumerate(wavelengths)
    ring(half) = sum(sind(θ) * far.intensity[t, p, i] for (t, θ) in enumerate(θs), p in eachindex(φs) if half(θ))
    purcell = far.flux[i] / only(dipole_spectrum(dipole, [λ]))
    @printf("%5.0f        %.3f         %.3f      %.2f\n", λ * 1e9, purcell, exact(λ, radius + gap), ring(<(90)) / ring(>(90)))
end
