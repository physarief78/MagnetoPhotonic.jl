# Small meshes for the DGTD tests, and Bessel functions for their exact solutions.

"""
    disk_mesh(; center, radius, rings) -> TriangleMesh

A disk (m) of `rings` rings of triangles: ring j has 6j points at the radius j/rings of
`radius`, so the triangles are nearly equilateral and the circle of every ring is followed
by edges.
"""
function disk_mesh(; center, radius, rings)
    points = [Tuple(center)]
    first = [1]                                     # index of the first point of each ring
    for j in 1:rings
        push!(first, length(points) + 1)
        for i in 0:6j-1
            θ = 2π * i / 6j
            push!(points, (center[1] + radius * j / rings * cos(θ), center[2] + radius * j / rings * sin(θ)))
        end
    end
    triangles = NTuple{3,Int}[]
    for j in 1:rings
        inner = j == 1 ? [1] : collect(first[j]:first[j]+6(j-1)-1)
        outer = collect(first[j+1]:first[j+1]+6j-1)
        angle(i, n) = 2π * i / n
        if j == 1
            for i in 1:6
                push!(triangles, (1, outer[i], outer[mod1(i + 1, 6)]))
            end
            continue
        end
        a, b = 0, 0                                 # walk both rings once around
        na, nb = length(inner), length(outer)
        while a < na || b < nb
            if b < nb && (a == na || angle(b + 1, nb) <= angle(a + 1, na))
                push!(triangles, (inner[mod(a, na)+1], outer[mod(b, nb)+1], outer[mod(b + 1, nb)+1]))
                b += 1
            else
                push!(triangles, (inner[mod(a, na)+1], outer[mod(b, nb)+1], inner[mod(a + 1, na)+1]))
                a += 1
            end
        end
    end
    return TriangleMesh(points, triangles)
end

"""
    cut_mesh(mesh, a, at, d) -> mesh

The mesh cut along the plane x_a = `at` (m), which its faces must follow, with everything
behind the plane moved by `d`: the empty layer that a film of thickness d needs.
"""
function cut_mesh(mesh, a, at, d)
    behind(p) = p[a] > at * (1 + 1e-9)
    shift(p) = Base.setindex(p, p[a] + d, a)
    points = [behind(p) ? shift(p) : p for p in mesh.points]
    copies = Dict{Int,Int}()                        # the points of the plane, for the elements behind it
    cells = map(MP.simplices(mesh)) do cell
        sum(mesh.points[v][a] for v in cell) > length(cell) * at || return cell
        return map(v -> behind(mesh.points[v]) ? v : get!(() -> length(push!(points, shift(mesh.points[v]))), copies, v), cell)
    end
    return typeof(mesh)(points, cells)
end

"The mesh with its points where `move` puts them (m)."
moved(move, mesh) = typeof(mesh)(map(move, mesh.points), collect(MP.simplices(mesh)))
"Puts the points of the plane x_a = `from` at x_a = `to` (m), for thin elements in front of it or behind it."
plane_to(a, from, to) = p -> isapprox(p[a], from) ? Base.setindex(p, to, a) : p
"The same for a circle or sphere about `center`, from the radius `from` to `to` (m)."
circle_to(center, from, to) = p -> isapprox(hypot((p .- center)...), from) ? center .+ (p .- center) .* (to / from) : p

"""
    rectangle_mesh(; size, n) -> TriangleMesh

The rectangle 0 ≤ x ≤ size[1], 0 ≤ y ≤ size[2] (m) cut into n[1] × n[2] squares, each
split into two triangles along alternating diagonals.
"""
function rectangle_mesh(; size, n)
    nx, ny = n
    points = [(size[1] * i / nx, size[2] * j / ny) for j in 0:ny for i in 0:nx]
    id(i, j) = j * (nx + 1) + i + 1
    triangles = NTuple{3,Int}[]
    for j in 0:ny-1, i in 0:nx-1
        a, b, c, d = id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)
        if iseven(i + j)
            push!(triangles, (a, b, c), (a, c, d))
        else
            push!(triangles, (a, b, d), (b, c, d))
        end
    end
    return TriangleMesh(points, triangles)
end

"Bessel function Jₘ(x) from its integral, exact to round-off for |x| ≲ 30."
besselj_int(m, x) = sum(cos(m * τ - x * sin(τ)) for τ in range(0, 2π, 129)[1:128]) / 128

"Derivative of Jₘ."
dbesselj_int(m, x) = (besselj_int(m - 1, x) - besselj_int(m + 1, x)) / 2

"The first zero of J′ₘ above `x0`, by Newton's method."
function besselj_prime_zero(m, x0)
    x = x0
    for _ in 1:50
        f = dbesselj_int(m, x)
        df = (besselj_int(m - 2, x) - 2besselj_int(m, x) + besselj_int(m + 2, x)) / 4
        x -= f / df
        abs(f) < 1e-15 && break
    end
    return x
end

"""
    cavity_mode(m, k, x, y, t) -> (Ex, Ey, Hz)

A TE mode of a perfectly conducting circular cavity of radius 1 centered at the origin, in
vacuum with c = 1 and Z = 1: Hᶻ = Jₘ(kr) cos(mθ) cos(kt), with J′ₘ(k) = 0.
"""
function cavity_mode(m, k, x, y, t)
    r, θ = hypot(x, y), atan(y, x)
    ∂r = k * dbesselj_int(m, k * r) * cos(m * θ)
    ∂θ_r = r < 1e-12 ? (m == 1 ? -k / 2 * sin(θ) * m : 0.0) : -m / r * besselj_int(m, k * r) * sin(m * θ)
    ∂x = cos(θ) * ∂r - sin(θ) * ∂θ_r
    ∂y = sin(θ) * ∂r + cos(θ) * ∂θ_r
    h = besselj_int(m, k * r) * cos(m * θ)
    return (∂y * sin(k * t) / k, -∂x * sin(k * t) / k, h * cos(k * t))
end
