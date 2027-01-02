# Derivatives of a result by the shapes of a scene, from one more run.
#
# The vertices of the mesh follow the shapes (dgtd/moved_mesh.jl), so a parameter θ of the shapes moves the nodes of some elements, and changes the
# geometric factors in the discrete rates ∂ₜq = L q of the curl there. What the media do at a node stays the same. With the spectra q̂
# of a run, and those μ̂ of the light that the second run sends back from the monitors (design/mesh_slopes.jl), an objective f changes by
#
#     df/dθ = Re Σ_ω μ̂ᵀ W (∂L/∂θ) q̂ + ∂f/∂θ with q̂ fixed .
#
# The last term belongs to a monitor at a point inside an element that moves. L is linear in q̂ and known for all shapes, so ∂L/∂θ is taken as the centred difference
# of the solver's own rates on two meshes: the surfaces lie so close to each other that the error is about 10⁻⁹. No simulation is repeated for that.

"The spectra of all fields in some elements of a mesh: a monitor of the two runs of `design_gradient`."
struct ElementSpectra <: AbstractMonitor
    ω::Vector{Float64}       # internal units
    elements::Vector{Int}
end
supports_dg(::ElementSpectra) = true
validate_monitor(::ElementSpectra, model, ::AbstractDGMesh) = nothing

function instantiate_monitor(s::ElementSpectra, m::AbstractDGMesh, ctx)
    K, place = nelements(m) ÷ ncopies(m), LinearIndices((m.npad, ncomponents(m), nelements(m)))
    elements = [k + c * K for c in 0:ncopies(m)-1 for k in s.elements]
    return SiteSpectra(vec(place[1:nnodes(m), :, elements]), s.ω, REGION_SAMPLES, ctx)
end
sample!(s::SiteSpectra, ws::DGWorkspace) = sample!(s, sampled_fields(ws), ws)

"The spectra of an [`ElementSpectra`](@ref) with the numbers `used`, as nodes × components × elements × frequencies; complex fields from the two copies of a mesh."
function element_fields(light, used, m)
    q = permutedims(reshape(light[used, :], length(used), nnodes(m), ncomponents(m), :), (2, 3, 4, 1))
    ncopies(m) == 1 && return q
    n = size(q, 3) ÷ 2
    return q[:, :, 1:n, :] .+ im .* q[:, :, n+1:2n, :]
end

# ---------------------------------------------------------------------------------------
# The parameters.

"The numbers of the parameters θ, one after the other."
parameters(θ::Real) = [Float64(θ)]
parameters(θ::AbstractArray{<:Real}) = Vector{Float64}(vec(θ))
parameters(θ::Union{Tuple,NamedTuple}) = reduce(vcat, map(parameters, values(θ)); init = Float64[])
parameters(θ) = throw(ArgumentError("the parameters of design_gradient are a number, an array of numbers, or a tuple or named tuple of them; got $(typeof(θ))"))

"The parameters θ with other numbers."
with_parameters(θ, v) = first(take_parameters(θ, v, 0))
take_parameters(::Real, v, i) = v[i + 1], i + 1
take_parameters(θ::AbstractArray{<:Real}, v, i) = reshape(v[i+1:i+length(θ)], size(θ)), i + length(θ)
function take_parameters(θ::Union{Tuple,NamedTuple}, v, i)
    taken = Any[]
    for x in values(θ)
        part, i = take_parameters(x, v, i)
        push!(taken, part)
    end
    return (θ isa Tuple ? Tuple(taken) : NamedTuple{keys(θ)}(taken)), i
end

"Match named fields by name and flatten steps or a second design in the order of θ."
function matching_parameters(θ, other, what)
    same_form(a::Real, b::Real) = b
    same_form(a::AbstractArray{<:Real}, b::AbstractArray{<:Real}) = size(a) == size(b) ? b : mismatch()
    same_form(a::Tuple, b::Tuple) = length(a) == length(b) ? map(same_form, a, b) : mismatch()
    function same_form(a::NamedTuple, b::NamedTuple)
        length(a) == length(b) && all(k -> haskey(b, k), keys(a)) || mismatch()
        return map(k -> same_form(a[k], b[k]), keys(a))
    end
    same_form(a, b) = mismatch()
    mismatch() = throw(ArgumentError("$what need the form of the parameters, including array sizes and field names"))
    return parameters(same_form(θ, other))
end

"The distance between the two distinct, finite Float64 neighbours used in a centred difference."
function difference_width(x, δ, p)
    lo, hi = x - δ, x + δ
    lo < x < hi && isfinite(hi - lo) || throw(ArgumentError(
        "the step $δ for parameter $p of design_gradient must give two distinct finite values around $x with finite separation"))
    return hi - lo
end

"The part of the shortest edge at the moving surfaces by which they move for the centred differences of the rates."
const SHAPE_STEP = 3e-5

"The largest change (m) of a number of the shapes between two models that differ in nothing else."
function largest_change(from, to)
    changed_shapes(from, to)
    return maximum(splat(shape_change), zip(from.scene.shapes, to.scene.shapes); init = 0.0)
end

"""
A small step of the parameter x that moves the surfaces by some 10⁻⁸ of the `size` (m) of the scene, where `change(δ)` is how far the step δ moves them;
`nothing` if none does.
"""
function probing_step(change, x, size)
    δ = 1e-9 * abs(x)
    iszero(δ) && (δ = 1e-15)                   # also when multiplication underflows
    while δ < 1e6 * max(1.0, abs(x))
        moved = change(δ)
        moved > 1e-10 * size && return δ * min(1.0, 1e-8 * size / moved)
        δ *= 100
    end
    return nothing
end

"The function that returns the models of a design as a tuple for the numbers x of its parameters θ."
function design_models(model, θ)
    return function (x)
        all(isfinite, x) || throw(ArgumentError("design_gradient needs finite parameters"))
        given = model(with_parameters(θ, x))
        models = given isa Tuple ? given : (given,)
        !isempty(models) && all(m -> m isa MaxwellModel, models) || throw(ArgumentError("the model function must return a MaxwellModel or a tuple of them"))
        return models
    end
end

"Each perturbed model must have a partner in the unperturbed design."
function matching_models(here, there)
    length(here) == length(there) || throw(ArgumentError("the number of models returned by design_gradient's model function must stay the same"))
    return there
end

"The numbers x with the step δ of the one with the number p."
beside(x, p, δ) = Base.setindex!(copy(x), x[p] + δ, p)

"""
    parameter_steps(models, x) -> (steps, changing)

A small step for each number of the parameters x, and for each model which shapes change with any of them.
"""
function parameter_steps(models, x)
    here = models(x)
    changing = map(m -> falses(length(m.scene.shapes)), here)
    steps = map(eachindex(x)) do p
        trial(δ) = matching_models(here, models(beside(x, p, δ)))
        δ = probing_step(δ -> maximum(splat(largest_change), zip(here, trial(δ))), x[p], minimum(here[1].scene.size))
        δ === nothing && throw(ArgumentError("the parameter number $p changes no shape"))
        difference_width(x[p], δ, p)
        foreach((c, from, to) -> c .|= changed_shapes(from, to), changing, here, trial(δ))
        return δ
    end
    return steps, changing
end

"""
    moved_mesh(mesh, model, θ, θ′; degree = 4, film = nothing) -> mesh

Return the `mesh` of `model(θ)`, moved to fit `model(θ′)` in the same way as in [`design_gradient`](@ref), for verification
by finite differences:

    f(θ′) = objective(solve!(discretize(model(θ′), NodalDGTD(; mesh = moved_mesh(mesh, model, θ, θ′))); tstop))

The position of the inner points of a mesh is to some extent arbitrary, and a result varies with it by an amount comparable to its error. This method
moves the points around all shapes that depend on θ, even if only some of them change with θ′. For a function that returns several models, the result
is a tuple of meshes.
"""
function moved_mesh(mesh::DGGeometryMesh, model, θ, θ′; degree::Integer = 4, film = nothing)
    models, x = design_models(model, θ), parameters(θ)
    changing = last(parameter_steps(models, x))
    here, there = models(x), models(matching_parameters(θ, θ′, "the new values of moved_mesh"))
    moved = map((from, to, c) -> move_mesh(mesh, from, to, c; degree, film), here, matching_models(here, there), changing)
    return length(moved) == 1 ? only(moved) : moved
end

"The length (m) of the shortest edge of a mesh that touches a surface of a changing shape."
function shortest_edge(g::MeshMotion)
    changes(v) = any(((i, _),) -> g.changing[i], get(g.parts, v, ()))
    (; points) = g.mesh
    return minimum(sqrt(sum(abs2, points[a] .- points[b])) for cell in simplices(g.mesh) for a in cell for b in cell if a < b && (changes(a) || changes(b)))
end

"The elements with a vertex that is at different places in the given lists of points."
function moving_elements(mesh, lists)
    moves = [any(points -> points[v] != first(lists)[v], lists) for v in eachindex(mesh.points)]
    return findall(cell -> any(v -> moves[v], cell), simplices(mesh))
end

# ---------------------------------------------------------------------------------------

@doc raw"""
    design_gradient(f, model, θ, settings::NodalDGTD; tstop, backend = CPU(), precision = Float64Precision(), tolerance = 1e-6, verbose = false)
        ->  (; value, gradient, unsettled, results)

Return the value of an objective and its derivatives with respect to parameters θ of the shapes in the scene, at the cost of about three
runs irrespective of the number of parameters:

```julia
model(θ) = MaxwellModel(Scene(size = (1e-6, 1e-6)) do s
    add!(s, Sphere(gold; center = (0.5e-6 - θ.gap / 2 - θ.radius, 0.5e-6), radius = θ.radius))
    add!(s, Sphere(gold; center = (0.5e-6 + θ.gap / 2 + θ.radius, 0.5e-6), radius = θ.radius))
end; terms, sources, boundaries, monitors = (; middle = FieldSpectrum(position = (0.5e-6, 0.5e-6), wavelengths = [700e-9])))
(; value, gradient) = design_gradient(r -> sum(abs2, r.middle.E), model, (gap = 20e-9, radius = 60e-9), NodalDGTD(degree = 4); tstop = 60e-15)
```

`model(θ)` returns the [`MaxwellModel`](@ref), or a tuple of models, for parameters θ, which may be a number, an array, or a tuple or named tuple of
these. The parameters may determine the positions and sizes of all shapes in 2D and 3D, such as radii, gaps, thicknesses and the points of a
[`Polygon`](@ref), but nothing else may depend on them. `gradient` has the form of θ. A fixed reference model in the tuple contributes its monitor
readings without a reverse run. The objective `f` receives the results of the monitors as for a [`DesignRegion`](@ref). If it uses θ explicitly, the
corresponding derivative has to be added by hand.

The existing elements follow the shapes ([`moved_mesh`](@ref)), so the surfaces remain curved and exact, and no remeshing introduces noise. A
[`GmshMesher`](@ref) generates the mesh for θ once. In the elements that move, the geometric factors of the curl change. With **q** the light of the
first run and **μ** that of the second, which travels back from the monitors with the magnetization reversed, the derivative is

```math
\frac{\partial f}{\partial θ} = \mathrm{Re} \sum_ω \hat{\mathbf μ}^\mathsf{T} \mathsf W \frac{\partial \mathsf L}{\partial θ}\, \hat{\mathbf q} ,
```

where ``\mathsf L`` contains the rates of the discrete equations, and ``\mathsf W`` the mass matrices multiplied by ε∞ for E and by −1 for H. As for a
pattern, the accuracy is limited by the light that remains at `tstop`, by the `tolerance` and by rounding. The time step is a fourth factor: the
gradient assumes exact integration in time, and the corresponding error is usually far below 10⁻⁴.

To verify the gradient by finite differences, move the mesh with `moved_mesh(mesh, model, θ, θ′)` and choose a long `tstop`. The phase of the light
that remains at the end varies rapidly with the shapes, so a difference of two runs converges later than the gradient. For a gold disk in 2D, the
difference deviated by 3 · 10⁻³ at a time when the gradient deviated by 8 · 10⁻⁵.

Moving surfaces have to remain at least two elements away from sources, monitors on surfaces, ports, films and absorbing layers, because the mesh is
not changed there. A magnet may move if its magnetization is uniform. The first run may use [`ADER_LTS`](@ref), which limits the accuracy of the
gradient to about 10⁻⁴. The second run uses Runge–Kutta steps.

If the light changes the magnet of a [`FourTemperatureLLB`](@ref) or a [`DynamicLLG`](@ref), the parameters describe the sources and the magnet
instead of the shapes, and the objective receives the results of a [`MagnetTrace`](@ref) or a [`MagnetSnapshot`](@ref). The keyword `steps` is
explained in the method for [`YeeFDTD`](@ref). On a mesh, the source of the `DynamicLLG` and the gyrotropic products use transposed Runge–Kutta
stages. If the magnet rotates the pole currents, the record stores those currents in the magnetic elements at each stage, and the checkpoint spacing
accounts for this storage. The products of the `FourTemperatureLLB` use trapezoidal integration in time, and their convergence should be verified
under refinement. Both perturbations of a parameter have to preserve the DG time step, which a pulse can determine on a coarse 3D mesh.
"""
function design_gradient(f, model, θ, settings::NodalDGTD; tstop, steps = nothing, backend = CPU(), precision::PrecisionPolicy = Float64Precision(),
                         units::OpticalUnits = OpticalUnits(), tolerance = 1e-6, verbose::Bool = false, ranks = nothing)
    ranks === nothing || throw(ArgumentError("design_gradient does not run on several ranks yet"))
    options = (; backend, precision, units, verbose)
    any(changes_magnet, design_models(model, θ)(parameters(θ))) && return switching_gradient(f, model, θ, settings; tstop, steps, options)
    steps === nothing || throw(ArgumentError("the `steps` of design_gradient belong to the numbers of the light and of a magnet that it changes. For shapes it finds them itself"))
    return shape_gradient(f, model, θ, settings; tstop, tolerance, options)
end

"The work of [`design_gradient`](@ref) for shapes. Without `reverse` the second runs keep m and k as they are, which is wrong for one-way devices."
function shape_gradient(f, model, θ, settings; tstop, tolerance, options, reverse = true)
    (; units) = options
    check_spectral_options(tstop, tolerance)
    settings.refinement === nothing || throw(ArgumentError("design_gradient does not take a RefinementPolicy: the elements of the mesh have to stay the same"))
    settings.film isa VolumetricFilm && throw(ArgumentError("design_gradient does not take a VolumetricFilm yet"))
    x = parameters(θ)
    isempty(x) && throw(ArgumentError("design_gradient needs a parameter"))
    models = design_models(model, θ)
    here, (steps, changing) = models(x), parameter_steps(models, x)
    solvers = map(m -> with_mesh(settings, first_mesh(m, settings)), here)
    # A fixed reference contributes to the objective but has no moving edges or shape derivative.
    grids = map((m, s, c) -> any(c) ? design_mesh(m, s, units) : nothing, here, solvers, changing)
    motions = map((grid, m, c) -> isnothing(grid) ? nothing : MeshMotion(grid, m, c, units), grids, here, changing)
    distance = SHAPE_STEP * minimum(shortest_edge(g) for g in motions if g !== nothing)

    # Both sides of each parameter, a little step away: its number, the weight in the centred difference, the models and the points of their meshes.
    sides = map(Iterators.product((-1, 1), eachindex(x))) do (sign, p)
        δ = steps[p] * distance / maximum(splat(largest_change), zip(here, models(beside(x, p, steps[p]))))
        width = difference_width(x[p], δ, p)
        there = matching_models(here, models(beside(x, p, sign * δ)))
        foreach(changed_shapes, here, there)     # check the full displacement on both sides, too
        (; p, weight = sign / width, models = there, points = map((g, m) -> isnothing(g) ? nothing : moved_points(g, m.scene.shapes), motions, there))
    end
    runs = ntuple(length(here)) do i
        if motions[i] === nothing
            ws = discretize(here[i], solvers[i]; options...)
            return (; ws.model, ws.monitors, ws.units, grid = grid_of(ws), results = solve!(ws; tstop))
        end
        moving = moving_elements(motions[i].mesh, map(s -> s.points[i], sides))
        moving_run(here[i], solvers[i], moving, with_neighbours(grids[i], moving), tstop, options)
    end
    value, slopes = objective_slopes(f, runs)

    gradient, before = zeros(length(x)), zeros(length(x))
    for (i, run) in enumerate(runs)
        motions[i] === nothing && continue
        back = second_run(run, slopes[i], tolerance, options; reverse)
        back === nothing && continue
        lights = map((q, μ) -> light_pair(run, back.used, q, μ), run.light, back.light)
        for side in sides
            ws = curl_workspace(side.models[i], with_mesh(run.settings, with_points(run.settings.mesh, side.points[i])), units)
            for (g, light) in zip((gradient, before), lights)
                g[side.p] += side.weight * (rate_product(ws, run, light) + point_product(ws, run, light, slopes[i]))
            end
        end
    end
    return (; value, gradient = with_parameters(θ, gradient), unsettled = unsettled_part((gradient,), (before,)), results = map(r -> r.results, runs))
end

function first_mesh(model, settings)
    settings.mesh isa GmshMesher || return settings.mesh
    return generate_mesh(model, settings.mesh; settings.degree, settings.film)
end

"The run of a model whose elements `moving` move with the shapes. It watches the light in these and in their neighbours."
function moving_run(model, settings, moving, recorded, tstop, options)
    ws, ω = watched_workspace(model, settings, options, ω -> ElementSpectra(ω, recorded))
    check_moving(model, ws.mesh, moving)
    return (; watched_run!(ws, model, settings, tstop, ω, ω -> ElementSpectra(ω, moving))..., moving, recorded)
end

"The given elements of a mesh and those across their faces."
with_neighbours(m::AbstractDGMesh{D}, elements) where {D} =
    sort!(union(elements, (k2 for k in elements for f in 1:D+1 for k2 in (neighbour(m, k, f),) if k2 > 0)))

function check_moving(model, m::AbstractDGMesh, moving)
    for t in model.terms
        t isa VoigtGyrotropy && !(t.magnetization isa Tuple) && any(k -> is_gyrotropic(m.media[m.medium[k]]), moving) && throw(ArgumentError(
            "a magnet moves with the parameters of design_gradient: it needs the same magnetization everywhere, given as a tuple"))
    end
    return nothing
end

# ---------------------------------------------------------------------------------------
# What the change of the rates makes of the light of both runs.

"""
The light of both runs: the spectra `q` of the first one in the recorded elements, and those of the second in the moving ones with the weights W, `Wμ`. Both
are nodes × components × elements × frequencies, at the frequencies with the numbers `used`.
"""
struct LightPair
    q::Array{ComplexF64,4}
    Wμ::Array{ComplexF64,4}
    used::Vector{Int}
end

function light_pair(run, used, q, μ)
    m = run.grid
    D, Wμ = dimension(m), element_fields(μ, eachindex(used), m)
    Threads.@threads for i in eachindex(run.moving)
        k = run.moving[i]
        M, ε = mass_matrix(m, k), m.media[m.medium[k]].eps_inf
        for w in axes(Wμ, 4), c in axes(Wμ, 2)
            Wμ[:, c, i, w] = (c ≤ D ? ε : -1.0) .* (M * Wμ[:, c, i, w])
        end
    end
    return LightPair(element_fields(q, used, m), Wμ, used)
end

"A workspace on the CPU, in double precision, for the rates of the curl on the mesh of a model alone."
function curl_workspace(model, settings, units)
    ends = filter(b -> b isa Union{Periodic,BlochPeriodic}, model.boundaries)
    mesh = bloch_mesh(design_mesh(model, settings, units), model, units)
    light = MaxwellModel(model.scene; terms = (LinearMaxwell(),), boundaries = ends)
    return _build_dg_workspace(light, mesh, settings, CPU(), Float64Precision(), units, false, 0; report = false)
end

"Re Σ_ω μ̂ᵀ W L q̂ over the elements that move, with the rates L of a [`curl_workspace`](@ref)."
function rate_product(ws, run, light)
    m, total = ws.mesh, 0.0
    n, K = nnodes(m), nelements(m) ÷ ncopies(m)
    rates(k) = view(ws.res, 1:n, :, k)
    for w in axes(light.q, 4)
        q, Wμ = view(light.q, :, :, :, w), view(light.Wμ, :, :, :, w)
        if ncopies(m) == 1
            for (part, sign) in ((real, 1), (imag, -1))
                ws.q[1:n, :, run.recorded] .= part.(q)
                maxwell_rates!(ws)
                total += sign * dot(part.(Wμ), rates(run.moving))
            end
        else
            ws.q[1:n, :, run.recorded] .= real.(q)
            ws.q[1:n, :, run.recorded .+ K] .= imag.(q)
            maxwell_rates!(ws)
            total += dot(real.(Wμ), rates(run.moving)) - dot(imag.(Wμ), rates(run.moving .+ K))
        end
    end
    return total
end

"""
The part of an objective, with the derivatives `slopes`, that a [`FieldSpectrum`](@ref) in an element that moves makes of the spectra: the place of its point
in the element changes.
"""
function point_product(ws, run, light, slopes)
    m, total, scale = ws.mesh, 0.0, field_scale(run)
    for name in keys(run.monitors)
        state = run.monitors[name]
        state isa FieldSpectrumState || continue
        s, k = slopes[monitor_name(name)].E, last(site_indices(run.grid, Array(state.spectra.site)[1]))
        k in run.moving || continue
        r = [internal(run.units, x, Length()) for x in run.model.monitors[name].position]
        φ, e = last(element_basis(m, k, r)), findfirst(==(k), run.recorded)
        for (j, ω) in enumerate(monitor_frequencies(state)), c in 1:dimension(m)
            iszero(s[c, j]) && continue
            w = findfirst(==(searchsortedfirst(run.ω, ω)), light.used)
            total += real(conj(s[c, j]) * scale * sum(φ .* view(light.q, :, c, e, w)))
        end
    end
    return total
end
