# The logo of MagnetoPhotonic.jl: a laser pulse is reflected by a ferromagnet and turns the
# spins of one domain from down to up. The script writes the pictures of the README and the
# documentation site. It needs CairoMakie, which the package itself does not use:
#
#     julia docs/logo.jl [folder]
#
# The scene is three-dimensional and seen in perspective. The spins and the cells are
# polygons. The light is computed at each point of the picture, so that it has no steps.
using CairoMakie, LinearAlgebra

# ------------------------------------------------------------------ the view
# x points to the right, y away from the viewer and z up, out of the film.
const ELEVATION, DISTANCE = deg2rad(25), 27.0
const TO_EYE = [0.0, -cos(ELEVATION), sin(ELEVATION)]
const EYE = DISTANCE * TO_EYE

"The place of the point p in the picture."
function project(p)
    scale = DISTANCE / (DISTANCE - dot(p, TO_EYE))
    return Point2f(scale * p[1], scale * (p[2] * sin(ELEVATION) + p[3] * cos(ELEVATION)))
end

"The point at the height z that appears at q in the picture."
function unproject(q, z)
    s, c = sincos(ELEVATION)
    y = (DISTANCE * z * c - q[2] * (DISTANCE - z * s)) / (q[2] * c - DISTANCE * s)
    return [q[1] * (DISTANCE + y * c - z * s) / DISTANCE, y, z]
end

# ------------------------------------------------------------------ colours
const WHITE, BLACK = RGBf(1, 1, 1), RGBf(0, 0, 0)
mix(a, b, t) = RGBf(((1 - t) .* (a.r, a.g, a.b) .+ t .* (b.r, b.g, b.b))...)
clear(c, alpha) = RGBAf(c.r, c.g, c.b, alpha)

"The value at t of a sequence of colours with the positions `at`."
function gradient(at, colors, t)
    t = clamp(t, first(at), last(at))
    k = clamp(count(≤(t), at), 1, length(at) - 1)
    return mix(colors[k], colors[k+1], (t - at[k]) / (at[k+1] - at[k]))
end

"The colours on a light page and on a dark one."
const LIGHT_PAGE = (down = RGBf(0.06, 0.24, 0.84), wall = RGBf(0.56, 0.16, 0.72),
                    up = RGBf(0.90, 0.10, 0.10), glass = RGBf(0.28, 0.52, 1.00),
                    edge = RGBf(0.22, 0.42, 0.88), suffix = RGBf(0.42, 0.46, 0.53),
                    shadow = RGBAf(0.10, 0.16, 0.38, 0.26), pulse = RGBf(0.72, 0.02, 0.10))
const DARK_PAGE = (down = RGBf(0.25, 0.50, 1.00), wall = RGBf(0.72, 0.34, 0.92),
                   up = RGBf(1.00, 0.24, 0.16), glass = RGBf(0.35, 0.58, 1.00),
                   edge = RGBf(0.50, 0.70, 1.00), suffix = RGBf(0.72, 0.76, 0.82),
                   shadow = RGBAf(0.20, 0.42, 1.00, 0.20), pulse = RGBf(1.00, 0.22, 0.14))

"Blue for spins that point down, violet at the wall, and red for those that point up."
spin_color(page, t) = gradient((-0.92, -0.05, 0.80), (page.down, page.wall, page.up), t)

"The light of the intensity I in 0 … 1: clear, red, orange, yellow and almost white."
function light_color(I, strength = 1)
    at = (0.0, 0.18, 0.42, 0.70, 1.0)
    colors = (RGBf(0.86, 0.08, 0.16), RGBf(0.96, 0.20, 0.10), RGBf(1.0, 0.45, 0.08),
              RGBf(1.0, 0.74, 0.20), RGBf(1.0, 0.95, 0.66))
    return clear(gradient(at, colors, I), strength * 0.96 * (1 - (1 - clamp(I, 0, 1))^2.2))
end

# ------------------------------------------------------------------ the light
"The beam: angle of incidence, waist, length until it has faded, and the reflected part."
const BEAM = (angle = deg2rad(42), waist = 1.05, reach = 6.6, spread = 4.6,
              reflected = 0.62)
smooth(t) = (t = clamp(t, 0, 1); t^2 * (3 - 2t))

"The direction from the spot to the source (-1) or along the reflected beam (1)."
ray(side) = [side * sin(BEAM.angle), 0.0, cos(BEAM.angle)]
across(side) = [cos(BEAM.angle), 0.0, -side * sin(BEAM.angle)]

"The intensity of a beam at the point q of the picture."
function beam_intensity(q, side; scale = 1)
    (; waist, reach, spread) = BEAM
    along = normalize(project(scale * ray(side)) - project(zeros(3)))
    s, r = dot(q, along) / scale, (q[1] * along[2] - q[2] * along[1]) / scale
    width = waist * sqrt(1 + (s / spread)^2)
    ends = s < 0 ? exp(-(s / 0.35waist)^2) : 1 - smooth((s / reach - 0.35) / 0.65)
    return exp(-2(r / width)^2) * ends * sqrt(waist / width)
end

"The intensity inside the film and on its surface, which is brightest at the spot."
function film_intensity(p; scale = 1)
    x, y, z = p ./ scale
    w = 1.25BEAM.waist
    return exp(-2 * ((x * cos(BEAM.angle) * 1.15)^2 + y^2) / w^2) * exp(z / 0.9)
end

"The light at the point q of the picture: both beams, the spot and the glow below it."
function light(q; scale, depth)
    I = 1 - (1 - 0.80beam_intensity(q, -1; scale)) *
            (1 - 0.80BEAM.reflected * beam_intensity(q, 1; scale))
    for z in range(0, -depth; length = 8)
        I = 1 - (1 - I) * (1 - 0.30film_intensity(unproject(q, z * scale); scale))
    end
    return I
end

"Paint `color(q)` at each point q of the rectangle `limits`. It fades out before the edges."
function paint!(ax, color, limits; n = 700)
    x0, x1, y0, y1 = limits
    xs, ys = range(x0, x1; length = n), range(y0, y1; length = n)
    function faded(x, y)
        c, edge = color(Point2f(x, y)), min(x - x0, x1 - x, y - y0, y1 - y) / (x1 - x0)
        return RGBAf(c.r, c.g, c.b, c.alpha * smooth(edge / 0.09))
    end
    image!(ax, (x0, x1), (y0, y1), [faded(x, y) for x in xs, y in ys]; interpolate = true)
end

"The colour of a surface at p with the unit normal n, in daylight and in the light itself."
function shade(color, n, p; scale)
    lamp = normalize([-0.45, -0.45, 0.90])
    day = smooth(0.5 + 0.5dot(n, lamp))
    shine = max(0, dot(n, normalize(lamp + normalize(EYE - p))))^30
    base = mix(mix(color, BLACK, 0.50), mix(color, WHITE, 0.14), day)
    lit = max(0, dot(n, normalize(ray(-1) + [0, -0.5, 0])))
    warm = film_intensity(p; scale) * (0.25 + 0.75lit)
    return mix(mix(base, RGBf(1.0, 0.72, 0.28), clamp(0.95warm, 0, 0.85)), WHITE, 0.45shine)
end

# ------------------------------------------------------------------ the spins
"""
The direction of the spin at (x, y), and its place between down (-1) and up (1), which sets
its colour. Spins near the wall at `radius` lean along it, and a small wave runs outward.
"""
function spin(x, y; radius, wall)
    r, φ = hypot(x, y), atan(y, x)
    near = exp(-((r - radius) / 0.8wall)^2)
    wave = r > radius ? 0.10exp(-(r - radius) / 2.5) : 0.0
    lean, ψ = deg2rad(27) * near + wave, φ + 0.5π + 0.9 * (r - radius)
    θ = r < radius ? lean : π - lean
    return [sin(θ) * cos(ψ), sin(θ) * sin(ψ), cos(θ)], tanh((radius - r) / wall)
end

pairs_of(v) = zip(v[1:end-1], v[2:end])

"""
The facets of an arrow with its middle at c along the unit vector m, as polygons and their
colours from the back to the front. `shape` gives its length and radii.
"""
function arrow(c, m, color, shape; scale, sides = 28)
    (; len, shaft, head, tip) = shape
    a = normalize(cross(m, [0.0, 1.0, 0.0]))
    b = cross(m, a)
    at(h, r, t) = c + h * m + r * (cos(t) * a + sin(t) * b)
    polygons, colors = Vector{Point2f}[], RGBf[]
    function add!(points, n)
        push!(polygons, project.(points))
        push!(colors, shade(color, n, sum(points) / length(points); scale))
    end
    function band!(h1, r1, h2, r2)                      # the facets between two rings
        for (t1, t2) in pairs_of(range(0, 2π; length = sides + 1))
            n = normalize((h2 - h1) * (at(0, 1, (t1 + t2) / 2) - c) + (r1 - r2) * m)
            dot(n, EYE - at(h1, r1, t1)) > 0 || continue
            add!([at(h1, r1, t1), at(h1, r1, t2), at(h2, r2, t2), at(h2, r2, t1)], n)
        end
    end
    function part!(from, to, radius)                    # a shaft or a cone, with its end
        for (h1, h2) in pairs_of(range(from, to; length = 7))
            band!(h1, radius(h1), h2, radius(h2))
        end
        dot(-m, EYE - (c + from * m)) > 0 || return
        add!([at(from, radius(from), t) for t in range(0, 2π; length = sides)], -m)
    end
    neck = len / 2 - tip
    cylinder!() = part!(-len / 2, neck, h -> shaft)
    cone!() = part!(neck, len / 2, h -> head * (len / 2 - h) / tip)
    dot(m, EYE - c) > 0 ? (cylinder!(); cone!()) : (cone!(); cylinder!())
    return polygons, colors
end

# ------------------------------------------------------------------ the film
"The film: two layers of `n` by `n` cells of the size `cell`, turned by `angle`."
Base.@kwdef struct Film
    n::Int = 7
    cell::Float64 = 1.0
    depth::Float64 = 1.5
    angle::Float64 = deg2rad(27)
    radius::Float64 = 1.72                  # of the domain that the light turns
    wall::Float64 = 0.62                    # the width of its edge
end

"The point with the cell coordinates (u, v) at the height z. The surface is at z = 0."
function place(f::Film, u, v, z = 0.0)
    s, c = sincos(f.angle)
    return [f.cell * (u * c - v * s), f.cell * (u * s + v * c), z]
end

"A pane of glass with the corners `points`, which are warmer near the spot."
function pane!(ax, points, page, alpha; scale)
    heat = film_intensity(sum(points) / length(points); scale)
    color = mix(page.glass, RGBf(1.0, 0.35, 0.20), 0.85heat)
    poly!(ax, project.(points); color = (color, alpha * (1 + 1.2heat)))
end

"An edge from a to b, which is brighter near the spot."
function edge!(ax, a, b, page, alpha, linewidth; scale)
    points = [a + t * (b - a) for t in range(0, 1; length = 40)]
    heat = [film_intensity(p; scale) for p in points]
    hot = RGBf(1.0, 0.80, 0.50)
    colors = [clear(mix(page.edge, hot, min(1, 1.2h)), alpha * (1 + 0.8h)) for h in heat]
    lines!(ax, project.(points); color = colors, linewidth)
end

"One level of the cells at the height z."
function level!(ax, f::Film, page, z, alpha, line, width; scale)
    h = f.n / 2
    for i in -h:h-1, j in -h:h-1
        corners = ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
        pane!(ax, [place(f, c..., z) for c in corners], page, alpha; scale)
    end
    for s in -h:h
        edge!(ax, place(f, s, -h, z), place(f, s, h, z), page, line, width; scale)
        edge!(ax, place(f, -h, s, z), place(f, h, s, z), page, line, width; scale)
    end
end

"The two sides in front, which get deeper in colour toward the floor."
function sides!(ax, f::Film, page, width; scale)
    h, d = f.n / 2, f.depth
    for (edge, tone) in ((s -> (s, -h), 0.07), (s -> (-h, s), 0.12))
        at(s, z) = place(f, edge(s)..., z)
        line!(a, b) = edge!(ax, a, b, page, 0.45, width; scale)
        for s in -h:h-1, k in 0:7
            z1, z2 = -d * k / 8, -d * (k + 1) / 8
            corners = [at(s, z1), at(s + 1, z1), at(s + 1, z2), at(s, z2)]
            pane!(ax, corners, page, tone * (0.6 + 1.5k / 7); scale)
        end
        foreach(s -> line!(at(s, 0.0), at(s, -d)), -h:h)
        foreach(z -> line!(at(-h, z), at(h, z)), (-d / 2, -d))
    end
end

"The soft shadow below the film, or its glow on a dark page."
function shadow(f::Film, page, q)
    p = unproject(q, -f.depth - 0.35f.cell)
    s, c = sincos(f.angle)
    u, v = (p[1] * c + p[2] * s) / f.cell, (-p[1] * s + p[2] * c) / f.cell
    outside = max(abs(u), abs(v)) - f.n / 2
    return clear(page.shadow, page.shadow.alpha * (1 - smooth(0.5 + outside / 1.5)))
end

# ------------------------------------------------------------------ the pulse
"A pulse along a beam: a line that swells with its envelope, and an arrowhead."
function pulse!(ax, side, page, limits; center, duration, period, amplitude, width, scale)
    envelope(t) = exp(-(t / duration)^2)
    wave(t) = amplitude * envelope(t) * cos(2π * t / period)
    point(t) = project(scale * ((center + t) * ray(side) + wave(t) * across(side)))
    t = range(-2.1duration, 2.1duration; length = 2600)
    points, strength = point.(t), envelope.(t)

    few = 1:8:length(t)
    function glow(q)
        I = maximum(strength[k] * exp(-sum(abs2, q - points[k]) / 0.15^2) for k in few)
        return RGBAf(1.0, 0.22, 0.08, 0.42I)
    end
    paint!(ax, glow, limits; n = 420)

    dark, red, hot = page.pulse, RGBf(1.0, 0.18, 0.06), RGBf(1.0, 0.88, 0.66)
    dots!(points, markersize, color) =
        scatter!(ax, points; markersize, color, strokewidth = 0)
    dots!(points, width .* (0.42 .+ 0.58strength), [mix(dark, red, s) for s in strength])
    core = strength .> 0.25
    dots!(points[core], 0.34width .* (strength[core] .- 0.2), hot)

    front = center + 2.1side * duration                 # toward the film or away from it
    head(a, b) = project(scale * ((front + side * a) * ray(side) + b * across(side)))
    corners = [head(0, 0.16), head(0.50, 0), head(0, -0.16), head(0.10, 0)]
    poly!(ax, corners; color = dark, strokecolor = dark, strokewidth = width / 5,
          joinstyle = :round)
end

# ------------------------------------------------------------------ the pictures
"The spins at the middle of the cells, drawn from the back to the front."
function spins!(ax, f::Film, page, shape; scale)
    row = -(f.n ÷ 2):(f.n ÷ 2)
    sites = [place(f, i, j, -f.depth / 2) for i in row for j in row]
    polygons, colors = Vector{Point2f}[], RGBf[]
    for p in sort(sites; by = p -> p[2], rev = true)
        m, t = spin(p[1], p[2]; f.radius, f.wall)
        facets = arrow(p, m, spin_color(page, t), shape; scale)
        append!(polygons, facets[1])
        append!(colors, facets[2])
    end
    poly!(ax, Makie.Polygon.(polygons); color = colors, strokecolor = colors,
          strokewidth = 1.3)                            # closes the gaps between the facets
end

"The film with its spins in the light. `scale` relates the size of the beam to the cells."
function scene!(ax, film, page, limits; shape, pulse, width, scale = 1.0)
    d = film.depth
    paint!(ax, q -> shadow(film, page, q), limits)
    level!(ax, film, page, -d, 0.10, 0.16, width; scale)
    level!(ax, film, page, -d / 2, 0.04, 0.16, width; scale)
    paint!(ax, q -> light_color(light(q; scale, depth = d)), limits)
    spins!(ax, film, page, shape; scale)
    level!(ax, film, page, 0.0, 0.05, 0.42, width; scale)
    sides!(ax, film, page, width; scale)
    paint!(ax, q -> light_color(light(q; scale, depth = 0.3), 0.22), limits)
    pulse === nothing && return
    weaker = (amplitude = 0.68pulse.amplitude, width = 0.85pulse.width)
    pulse!(ax, 1, page, limits; pulse..., weaker..., scale)
    pulse!(ax, -1, page, limits; pulse..., scale)
end

"The name, whose letters run from blue over violet and red to orange."
function name!(ax, page, position; fontsize)
    letters = collect("MagnetoPhotonic")
    at = (0.0, 0.36, 0.50, 0.62, 1.0)
    colors = (page.down, mix(page.down, page.wall, 0.55), mix(page.wall, page.up, 0.65),
              page.up, RGBf(1.0, 0.46, 0.08))
    color(k) = gradient(at, colors, (k - 1) / (length(letters) - 1))
    parts = [rich(string(c); color = color(k)) for (k, c) in enumerate(letters)]
    suffix = rich(".jl"; color = page.suffix, font = :regular)
    text!(ax, position; text = rich(parts..., suffix), font = :bold, fontsize,
          align = (:center, :center))
end

"A picture of `size` that shows `limits` of the projected scene."
function picture(draw!; size, limits, background = :transparent)
    fig = Figure(; size, backgroundcolor = background, figure_padding = 0)
    ax = Axis(fig[1, 1]; aspect = DataAspect(), backgroundcolor = background, limits)
    hidedecorations!(ax); hidespines!(ax)
    draw!(ax, limits)
    return fig
end

"The film with the light and the name."
function logo(page = LIGHT_PAGE; kw...)
    size, limits = (1000, 980), (-5.15, 5.15, -5.10, 5.00)
    return picture(; size, limits, kw...) do ax, limits
        shape = (len = 1.32, shaft = 0.13, head = 0.31, tip = 0.57)
        pulse = (center = 3.75, duration = 0.86, period = 0.52, amplitude = 0.86,
                 width = 11)
        scene!(ax, Film(), page, limits; width = 1.6, shape, pulse)
        name!(ax, page, (0, -4.42); fontsize = 102)
    end
end

"The sign for small sizes: nine cells, of which the one in the middle has turned."
function icon(page = LIGHT_PAGE; kw...)
    size, limits = (1000, 1000), (-2.3, 2.3, -2.25, 2.35)
    return picture(; size, limits, kw...) do ax, limits
        film = Film(n = 3, depth = 1.3, radius = 0.55, wall = 0.28)
        shape = (len = 1.16, shaft = 0.14, head = 0.32, tip = 0.52)
        scene!(ax, film, page, limits; width = 5.0, scale = 0.5, shape, pulse = nothing)
    end
end

"""
Write a figure as a PNG file with a transparent background. CairoMakie 0.15 multiplies the
colours by their opacity, and a PNG file needs them without this factor. If it remained, the
light would look dirty on a white page.
"""
function save_png(path, fig; px_per_unit)
    plain(x, α) = α > 0 ? min(1, x / α) : zero(x)
    image = map(Makie.colorbuffer(fig; px_per_unit)) do c
        (; r, g, b, alpha) = RGBAf(c)
        RGBAf(plain(r, alpha), plain(g, alpha), plain(b, alpha), alpha)
    end
    save(path, image)
end

# The site shows `logo.png` and `logo-dark.png` above its menu, where the icon is legible.
if abspath(PROGRAM_FILE) == @__FILE__
    folder = mkpath(isempty(ARGS) ? joinpath(@__DIR__, "src", "assets") : ARGS[1])
    path(name) = joinpath(folder, name * ".png")
    for (suffix, page) in (("", LIGHT_PAGE), ("-dark", DARK_PAGE))
        save_png(path("magnetophotonic" * suffix), logo(page); px_per_unit = 1)
        save_png(path("logo" * suffix), icon(page); px_per_unit = 0.4)
    end
end
