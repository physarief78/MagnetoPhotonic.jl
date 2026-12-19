"""
    Slab(medium; from, to)

The region `from ≤ x ≤ to` (m) filled with `medium`.
"""
struct Slab
    medium::Medium
    from::Float64
    to::Float64
    function Slab(medium::Medium, from::Float64, to::Float64)
        from < to || throw(ArgumentError("a Slab needs from < to; got from = $from m, to = $to m"))
        return new(medium, from, to)
    end
end
Slab(medium::Medium; from, to) = Slab(medium, to_si(from, Length()), to_si(to, Length()))

"""
    Scene1D(; length, background = vacuum)
    Scene1D(build!; length, background = vacuum)

The line 0 ≤ x ≤ `length` (m). Add shapes with [`add!`](@ref), or in a `do` block:

    scene = Scene1D(length = 4e-6) do s
        add!(s, Slab(gold; from = 2e-6, to = 2.02e-6))
    end

Where shapes overlap, the shape added last wins.
"""
struct Scene1D
    length::Float64
    background::Medium
    shapes::Vector{Slab}
end
Scene1D(; length, background::Medium = vacuum) = Scene1D(to_si(length, Length()), background, Slab[])

function Scene1D(build!::Function; kwargs...)
    scene = Scene1D(; kwargs...)
    build!(scene)
    return scene
end

"""
    add!(scene, shape)

Add a shape to the scene. It covers the shapes added before it where they overlap.
"""
function add!(scene::Scene1D, slab::Slab)
    push!(scene.shapes, slab)
    return scene
end

"""
    segments(scene) -> Vector{Tuple{Float64,Float64,Medium}}

The scene painted onto the line: sorted segments (from, to, medium) covering
[0, length], with later shapes painted over earlier ones.
"""
function segments(scene::Scene1D)
    painted = [(0.0, scene.length, scene.background)]
    for slab in scene.shapes
        a = clamp(slab.from, 0.0, scene.length)
        b = clamp(slab.to, 0.0, scene.length)
        a < b || continue
        kept = Tuple{Float64,Float64,Medium}[]
        for (x0, x1, m) in painted
            x0 < a && push!(kept, (x0, min(x1, a), m))
            x1 > b && push!(kept, (max(x0, b), x1, m))
        end
        push!(kept, (a, b, slab.medium))
        painted = sort!(kept; by = first)
    end
    return painted
end

"""
    media_between(scene, a, b) -> Vector{Medium}

The media of all segments that overlap the open interval (a, b), in m.
"""
media_between(scene::Scene1D, a::Real, b::Real) = [m for (x0, x1, m) in segments(scene) if x0 < b && x1 > a]

"""
    medium_at(scene, x)

The medium at the point `x` (m). At a boundary between two segments, the one to the right.
"""
function medium_at(scene::Scene1D, x::Real)
    for (x0, x1, m) in segments(scene)
        x0 ≤ x < x1 && return m
    end
    return last(segments(scene))[3]
end
