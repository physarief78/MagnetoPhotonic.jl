"""
    Scene(; size, background = vacuum)
    Scene(build!; size, background = vacuum)

The box 0 ≤ x ≤ `size[1]` (and y, z), in m. `size` has one length per dimension: a
number or a 1-tuple in 1D, a 2-tuple in 2D, a 3-tuple in 3D. Add shapes with
[`add!`](@ref), or in a `do` block:

    scene = Scene(size = (2e-6, 2e-6, 4e-6)) do s
        add!(s, Slab(gold; from = 2e-6, to = 2.02e-6, axis = :z))
        add!(s, Sphere(silver; center = (1e-6, 1e-6, 3e-6), radius = 0.2e-6))
    end

Where shapes overlap, the shape added last takes precedence, with the exception of a [`DesignRegion`](@ref), which
mixes with those below it. Media are identified by their names.
"""
struct Scene{N}
    size::NTuple{N,Float64}
    background::Medium
    shapes::Vector{Shape}
end

function Scene(; size, background::Medium = vacuum)
    L = Tuple(to_si(v, Length()) for v in (size isa Tuple ? size : (size,)))
    1 ≤ length(L) ≤ 3 || throw(ArgumentError("a Scene has 1, 2 or 3 dimensions; got size = $size"))
    all(>(0), L) || throw(ArgumentError("a Scene needs a positive size along every axis; got $size"))
    return Scene{length(L)}(L, background, Shape[])
end

function Scene(build!::Function; kwargs...)
    scene = Scene(; kwargs...)
    build!(scene)
    return scene
end

"""
    Scene1D(; length, background = vacuum)
    Scene1D(build!; length, background = vacuum)

The line 0 ≤ x ≤ `length` (m): the same as `Scene(size = (length,))`.
"""
Scene1D(; length, background::Medium = vacuum) = Scene(; size = (length,), background)
Scene1D(build!::Function; length, background::Medium = vacuum) = Scene(build!; size = (length,), background)

dimension(::Scene{N}) where {N} = N

"""
    add!(scene, shape)

Add a shape to the scene. Where it overlaps shapes added before it, it covers them.
"""
function add!(scene::Scene{N}, shape::Shape) where {N}
    d = shape_dimension(shape)
    d == 0 || d == N || throw(ArgumentError("a $(nameof(typeof(shape))) for $d dimensions cannot go into a $(N)D scene"))
    shape isa Slab && shape.axis > N && throw(ArgumentError("a Slab along $(AXIS_NAMES[shape.axis]) cannot go into a $(N)D scene"))
    shape isa Polygon && (N == 1 || N == 2 && (shape.axis != 3 || isfinite(shape.from) || isfinite(shape.to))) && throw(ArgumentError(
        N == 1 ? "a Polygon cannot go into a 1D scene" : "a Polygon in a 2D scene lies in its plane: leave out axis, from and to"))
    push!(scene.shapes, shape)
    return scene
end

"""
    media_in(scene, lo, hi) -> Vector{Medium}

The media that may be present in the box [lo, hi] (m, one coordinate per dimension): a
conservative answer for checks such as "a source must sit in vacuum".
"""
function media_in(scene::Scene{N}, lo::NTuple{N}, hi::NTuple{N}) where {N}
    found = Medium[scene.background]
    for shape in scene.shapes
        slo, shi = bounds(shape, Val(N))
        all(overlap(slo[a], shi[a], lo[a], hi[a]) > 0 for a in 1:N) || continue
        if is_boxlike(shape) || shape isa Polygon                                      # their fraction is exact
            f = coverage(shape, lo, hi)
            f == 0 && continue
            f == 1 && is_opaque(shape) && empty!(found)
        end
        push!(found, shape.medium)
    end
    return unique(found)
end
