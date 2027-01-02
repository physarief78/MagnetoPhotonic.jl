# The bands of a square lattice of dielectric rods. For E along the rods they are compared with an expansion in
# plane waves, and for H along the rods the results of both solvers are compared.
#     julia --project=examples examples/photonic_bands.jl
using MagnetoPhotonic, Gmsh, LinearAlgebra, Printf

const c0 = 299792458.0
a, ε, radius = 500e-9, 8.9, 100e-9                                # the period and the rods
lattice = Scene(size = (a, a)) do s
    add!(s, Sphere(Medium("rod"; eps_inf = ε); center = (a / 2, a / 2), radius))
end

"The frequencies a/λ of the modes whose phase changes by π k from cell to cell. A dipole along `polarization` excites them."
function bands(solver, k, polarization)
    model = MaxwellModel(lattice; terms = (LinearMaxwell(),), boundaries = (BlochPeriodic(x = k[1] * π / a, y = k[2] * π / a),),
        sources = (PointDipole(; position = (0.13a, 0.21a), polarization, wavelength = a / 0.5, duration = 3e-15, moment = 1e-24),),
        monitors = (; trace = FieldTrace(position = (0.31a, 0.12a), component = Symbol(:E, polarization), every = 8)))
    (; t, values) = solve!(discretize(model, solver; verbose = false); tstop = 600e-15).trace
    late = t .> 40e-15                                            # the dipole is off: only the modes are left
    s = range(0, 2π; length = count(late))
    ringing = values[late] .* @. 0.3636 - 0.4892cos(s) + 0.1366cos(2s) - 0.0106cos(3s)
    f = 0.1:0.001:0.7
    S = [abs(sum(ringing .* cis.(2π * x * c0 / a .* t[late]))) for x in f]
    peaks = [i for i in 2:length(f)-1 if S[i-1] < S[i] ≥ S[i+1] && S[i] > 1e-3 * maximum(S)]
    return map(peaks) do i                                        # the top of a parabola through log S
        l, m, r = log.(S[i-1:i+1])
        f[i] + step(f) * (l - r) / (2 * (l - 2m + r))
    end
end

"The lowest bands for E along the rods from plane waves: |k + G|² E = (ω/c)² ε E."
function expansion(k; N = 12, count = 3)
    J₁(x) = sum(cos(θ - x * sin(θ)) for θ in (1:200) .* (π / 100)) / 200
    disc(g) = (x = 2π * radius / a * hypot(g...); π * (radius / a)^2 * (x == 0 ? 1.0 : 2J₁(x) / x))
    waves = vec([(m, n) for m in -N:N, n in -N:N])
    table = Dict(g => (g == (0, 0)) + (ε - 1) * disc(g) for g in ((m, n) for m in -2N:2N, n in -2N:2N))
    ε̂ = Symmetric([table[g .- h] for g in waves, h in waves])
    return sqrt.(max.(eigvals(Symmetric(Matrix(Diagonal([sum(abs2, k ./ 2 .+ g) for g in waves]))), ε̂)[1:count], 0))
end

yee = YeeFDTD(dx = a / 40, subpixel = AnisotropicSubpixel())
dg = NodalDGTD(mesh = GmshMesher(h_max = 0.25a, curvature_grading = 12), degree = 4)
nearest(list, f) = list[argmin(abs.(list .- f))]
points = ((0.5, 0.0), (1.0, 0.0), (1.0, 0.5), (1.0, 1.0))         # k a/π
along = [expansion(k) for k in points]
println("\nBands a/λ      E along the rods           H along the rods\n   k a/π       Yee      plane waves       Yee       DG")
for (k, exact) in zip(points, along)
    of_E, of_H, dg_H = bands(yee, k, :z), bands(yee, k, :y), bands(dg, k, :y)
    for band in 1:2                                               # where two bands meet there is one line for both
        f = dg_H[min(band, end)]
        @printf("(%.1f, %.1f)   %.4f     %.4f         %.4f   %.4f\n", k..., nearest(of_E, exact[band]), exact[band], nearest(of_H, f), f)
    end
end
@printf("\nNo light with E along the rods and a/λ from %.3f to %.3f travels through the lattice.\n", maximum(first, along), minimum(e -> e[2], along))
