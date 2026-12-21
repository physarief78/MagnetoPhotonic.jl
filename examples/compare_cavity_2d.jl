# Same PEC cavity mode and observable on a Yee grid and a triangular DG mesh.
# Run from the repository with julia --project=. examples/compare_cavity_2d.jl
using MagnetoPhotonic

function square_triangles(L, n)
    points = [(i * L / n, j * L / n) for j in 0:n for i in 0:n]
    vertex(i, j) = 1 + i + (n + 1) * j
    triangles = NTuple{3,Int}[]
    for j in 0:n-1, i in 0:n-1
        a, b = vertex(i, j), vertex(i + 1, j)
        c, d = vertex(i + 1, j + 1), vertex(i, j + 1)
        push!(triangles, (a, b, c), (a, c, d))
    end
    return TriangleMesh(points, triangles)
end

function compare_cavity()
    L, c = 1e-6, 299_792_458.0
    probe = FieldTrace(position = (L/2, L/2), component = :Ey)
    model = MaxwellModel(Scene(size = (L, L)); terms = (LinearMaxwell(),), monitors = (ey = probe,))
    methods = (YeeFDTD(dx = L/32, courant = 1/sqrt(2)),
               NodalDGTD(mesh = square_triangles(L, 8), degree = 3))
    for method in methods
        ws = discretize(model, method)
        E(x, y) = (0., sinpi(x/L), 0.)
        if method isa YeeFDTD
            # Yee H starts half a step before E. Here c Δt = L/64.
            set_initial_field!(ws, E; H = (x, y) -> (0., 0., cospi(x/L)*sinpi(1/128)/MagnetoPhotonic.Z₀))
        else
            set_initial_field!(ws, E)
        end
        trace = solve!(ws; tstop = 2L/c).ey
        # The mode is uniform in y. Compare at each solver's actual site and timestamps.
        exact = sinpi(trace.position[1]/L) .* cospi.(c .* trace.t ./ L)
        error = maximum(abs, trace.values .- exact)
        println(nameof(typeof(method)), " at ", trace.position, " m, peak error ", error, " V/m")
    end
end

compare_cavity()
