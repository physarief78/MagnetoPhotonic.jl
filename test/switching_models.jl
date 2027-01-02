# Runs in which light heats and turns a magnet, for the derivatives by the numbers of the light and of the magnet: one for each kind of source on Yee grids and on DG meshes.

"GdFeCo whose poles turn ten times as fast, so that a wrong direction of the magnetization shows."
turning() = Medium("turning"; eps_inf = 4.545,
    poles = (Drude(omega_p = 1.006e16, gamma = 1e15, omega_c = -5e14),
             Lorentz(delta_eps = 8.458, omega_0 = 2.5e15, gamma = 2e15, omega_c = 5e14)))

"The terms of a run whose magnet has the damping and the electron–lattice coupling of θ, if it has them."
switching_terms(medium, θ; kw...) =
    (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(), FourTemperatureLLB(medium; cell = 20e-9, every = 8, smooth = true, seed = 3, kw...,
     magnet = Ferrimagnet(damping = (get(θ, :damping, 0.05), 0.05), electron_lattice = get(θ, :coupling, 6e17))))
switching_monitors(after) = (trace = MagnetTrace(every = 20), final = MagnetSnapshot(; after))
"A number of all that the magnet does: temperatures, and both directions of its magnetization, during the run and at its end."
switched(r) = r.trace.m_TM[end] + 1e-4 * r.trace.Te[end ÷ 2] + sum(r.final.m[1, :] .+ r.final.m[3, :]) / length(r.final.Te) + 0.3 * r.final.m_RE[2, 1] + 1e-3 * r.final.Tl[end]

"""
    switching_run(kind; …) -> (; model, θ, settings, tstop, objective)

A magnet on a Yee grid under one of the sources: `:film`, a plane pulse in 1D, with 20 nm of the medium `behind` it; `:circular`, circular light with the inverse Faraday effect in 1D
to 3D (`D`); `:oblique`, a pulse from the side in a Bloch-periodic cell; `:particle`, a disc in a total-field box; `:dipole`, a disc beside a dipole; `:guide`, a magnet on a guide of silicon.
"""
function switching_run(kind; D = kind in (:film, :circular) ? 1 : 2, medium = turning(), noise = false, after = 0.0, behind = vacuum)
    terms(θ; kw...) = switching_terms(medium, θ; noise, easy_axis = D == 2 ? :z : :x, kw...)
    spin(θ) = InverseFaradayTorque(medium; strength = θ.strength, wavelength = 800e-9)
    monitors, objective = switching_monitors(after), switched
    if kind === :film || kind === :circular
        dx, size = (4e-9, 10e-9, 10e-9)[1:D], (0.5e-6, 40e-9, 40e-9)[1:D]
        film = (Box(medium; from = (0.3e-6, 0.0, 0.0)[1:D], to = (0.32e-6, D == 1 ? 0.0 : 20e-9, 40e-9)[1:D]), Box(behind; from = (0.32e-6, 0.0, 0.0)[1:D], to = (0.34e-6, 40e-9, 40e-9)[1:D]))
        light(θ) = kind === :film ?
            PlaneWavePulse(; θ.wavelength, θ.duration, θ.delay, θ.amplitude, position = 0.15e-6) :
            HuygensSurfaceSource(PlaneWave(; wavelength = 800e-9, θ.duration, θ.delay, θ.amplitude, direction = :x, polarization = (0, 1, im)); position = 0.15e-6)
        model = θ -> MaxwellModel(Scene(s -> foreach(shape -> add!(s, shape), film); size);
            terms = (terms(θ)..., (kind === :film ? () : (spin(θ),))...), sources = (light(θ),),
            boundaries = kind === :film ? (MurBoundary(),) : (CPML(thickness = 60e-9, axes = (:x,)), (D == 1 ? () : (Periodic((:y, :z)[1:D-1]...),))...), monitors)
        θ = kind === :film ? (amplitude = 1.5e10, duration = 3e-15, delay = 10e-15, wavelength = 800e-9) :
                             (amplitude = 1.5e10, duration = 5e-15, delay = 14e-15, strength = 1e-15, damping = 0.05, coupling = 6e17)
        return (; model, θ, settings = YeeFDTD(; dx, courant = 0.9), tstop = kind === :film ? 24e-15 : 32e-15, objective)
    elseif kind === :oblique
        wave(θ) = PlaneWave(; wavelength = 800e-9, θ.duration, θ.amplitude, θ.delay, direction = (cosd(25), sind(25)), polarization = (0, 0, 1))
        model = θ -> MaxwellModel(Scene(s -> add!(s, Box(medium; from = (0.3e-6, 20e-9), to = (0.33e-6, 60e-9))); size = (0.5e-6, 80e-9));
            terms = terms(θ; easy_axis = :y), sources = (HuygensSurfaceSource(wave(θ); position = 0.15e-6),),
            boundaries = (CPML(thickness = 60e-9, axes = (:x,)), BlochPeriodic(wave(θ), :y)), monitors)
        return (; model, θ = (amplitude = 1.5e10, duration = 6.5e-15, delay = 18e-15), settings = YeeFDTD(dx = 10e-9, courant = 0.9), tstop = 40e-15, objective)
    elseif kind === :particle || kind === :dipole
        source(θ) = kind === :particle ?
            PlaneWavePulse(; wavelength = 800e-9, θ.duration, θ.amplitude, delay = 10e-15, position = 0.12e-6, polarization = :y, box = ((0.12e-6, 0.12e-6), (0.36e-6, 0.36e-6))) :
            PointDipole(; position = (0.17e-6, 0.21e-6), polarization = :x, θ.wavelength, duration = 3e-15, delay = 10e-15, θ.moment)
        disc = Sphere(medium; center = (0.24e-6, 0.25e-6), radius = 30e-9)
        model = θ -> MaxwellModel(Scene(s -> add!(s, disc); size = (0.48e-6, 0.48e-6));
            terms = terms(θ), sources = (source(θ),),
            boundaries = (CPML(thickness = 80e-9),), monitors)
        return (; model, θ = kind === :particle ? (amplitude = 1.5e10, duration = 3e-15) : (moment = 4e-15, wavelength = 800e-9), settings = YeeFDTD(dx = 10e-9, courant = 0.9), tstop = 24e-15, objective)
    elseif kind === :guide
        port = ModePort(position = 0.5e-6)
        scene = Scene(size = (1.5e-6, 1.4e-6)) do s
            add!(s, Box(silicon(); from = (-1e-6, 0.6e-6), to = (3e-6, 0.84e-6)))
            add!(s, Box(medium; from = (0.8e-6, 0.84e-6), to = (0.9e-6, 0.88e-6)))
        end
        model = θ -> MaxwellModel(scene; terms = terms(θ),
            sources = (ModeSource(port; wavelength = 1.55e-6, θ.duration, θ.power, θ.delay),), boundaries = (CPML(thickness = 0.24e-6),), monitors)
        return (; model, θ = (power = 7e10, duration = 9e-15, delay = 24e-15), settings = YeeFDTD(dx = 20e-9, courant = 0.9), tstop = 50e-15, objective)
    end
    throw(ArgumentError("no switching run :$kind"))
end

"""
    switching_mesh_run(kind; …) -> (; model, θ, settings, tstop, objective)

The runs of [`switching_run`](@ref) on DG meshes, `:circular` in 3D and `:dipole` with a round magnet on curved elements.
"""
function switching_mesh_run(kind; medium = turning(), noise = false, after = 0.0, degree = 2, every = 8, settings...)
    terms(θ; kw...) = switching_terms(medium, θ; noise, every, easy_axis = :z, kw...)
    layer(; kw...) = CPML(; thickness = 80e-9, reflection = 1e-2, kw...)
    of(model, θ, tstop, mesh; kw...) = (; model, θ, tstop, objective = switched, settings = NodalDGTD(; mesh, degree, settings..., kw...))
    monitors = switching_monitors(after)
    if kind === :film
        scene = Scene(size = (0.5e-6, 40e-9)) do s
            add!(s, Box(medium; from = (0.3e-6, 0.0), to = (0.32e-6, 20e-9)))
            add!(s, Box(gold_cp(); from = (0.32e-6, 0.0), to = (0.34e-6, 40e-9)))
        end
        model = θ -> MaxwellModel(scene; terms = terms(θ), sources = (PlaneWavePulse(; θ.wavelength, θ.duration, θ.delay, θ.amplitude, position = 0.16e-6),),
                                  boundaries = (layer(axes = (:x,)), Periodic(:y)), monitors)
        return of(model, (amplitude = 1.5e10, duration = 3e-15, delay = 10e-15, wavelength = 800e-9), 24e-15, rectangle_mesh(size = scene.size, n = (25, 2)))
    elseif kind === :circular
        scene = Scene(s -> add!(s, Box(medium; from = (0.4e-6, 0.0, 0.0), to = (0.44e-6, 40e-9, 80e-9))); size = (0.72e-6, 80e-9, 80e-9))
        light(θ) = PlaneWave(; wavelength = 800e-9, θ.duration, θ.delay, θ.amplitude, direction = :x, polarization = (0, 1, im))
        model = θ -> MaxwellModel(scene; terms = (terms(θ; easy_axis = :x)..., InverseFaradayTorque(medium; strength = θ.strength, wavelength = 800e-9)),
                                  sources = (HuygensSurfaceSource(light(θ); position = 0.24e-6),), boundaries = (layer(thickness = 160e-9, axes = (:x,)), Periodic(:y, :z)), monitors)
        return of(model, (amplitude = 1.5e10, duration = 5e-15, delay = 14e-15, strength = 1e-15, damping = 0.05, coupling = 6e17), 32e-15, box_mesh_3d(size = scene.size, n = (18, 2, 2)))
    elseif kind === :oblique
        scene = Scene(s -> add!(s, Box(medium; from = (0.3e-6, 20e-9), to = (0.34e-6, 60e-9))); size = (0.5e-6, 80e-9))
        wave(θ) = PlaneWave(; wavelength = 800e-9, θ.duration, θ.amplitude, θ.delay, direction = (cosd(25), sind(25)), polarization = (-sind(25), cosd(25), 0))
        model = θ -> MaxwellModel(scene; terms = terms(θ), sources = (HuygensSurfaceSource(wave(θ); position = 0.16e-6),), boundaries = (layer(axes = (:x,)), BlochPeriodic(wave(θ), :y)), monitors)
        return of(model, (amplitude = 1.5e10, duration = 6.5e-15, delay = 18e-15), 40e-15, rectangle_mesh(size = scene.size, n = (25, 4)))
    elseif kind === :particle
        scene = Scene(s -> add!(s, Box(medium; from = (0.2e-6, 0.2e-6), to = (0.28e-6, 0.24e-6))); size = (0.48e-6, 0.48e-6))
        pulse(θ) = PlaneWavePulse(; wavelength = 800e-9, θ.duration, θ.amplitude, delay = 10e-15, position = 0.12e-6, polarization = :y, box = ((0.12e-6, 0.12e-6), (0.36e-6, 0.36e-6)))
        model = θ -> MaxwellModel(scene; terms = terms(θ), sources = (pulse(θ),), boundaries = (layer(),), monitors)
        return of(model, (amplitude = 1.5e10, duration = 3e-15), 24e-15, rectangle_mesh(size = scene.size, n = (12, 12)))
    elseif kind === :dipole
        c = (0.25e-6, 0.25e-6)
        scene = Scene(s -> add!(s, Sphere(medium; center = c, radius = 40e-9)); size = (0.5e-6, 0.5e-6))
        dipole(θ) = PointDipole(; position = (0.17e-6, 0.23e-6), polarization = :x, θ.wavelength, duration = 3e-15, delay = 10e-15, θ.moment)
        model = θ -> MaxwellModel(scene; terms = terms(θ), sources = (dipole(θ),), monitors)
        return of(model, (moment = 6e-15, wavelength = 800e-9), 24e-15, disk_mesh(center = c, radius = 0.2e-6, rings = 5); boundary = :absorbing)
    elseif kind === :guide
        port = ModePort(position = 0.5e-6)
        scene = Scene(size = (1.5e-6, 1.4e-6)) do s
            add!(s, Box(silicon(); from = (-1e-6, 0.4e-6), to = (3e-6, 0.8e-6)))
            add!(s, Box(medium; from = (0.8e-6, 0.8e-6), to = (0.9e-6, 0.9e-6)))
        end
        model = θ -> MaxwellModel(scene; terms = terms(θ; cell = 40e-9), sources = (ModeSource(port; wavelength = 1.55e-6, θ.duration, θ.power, θ.delay),),
                                  boundaries = (layer(thickness = 0.2e-6),), monitors)
        return of(model, (power = 7e10, duration = 14e-15, delay = 36e-15), 70e-15, rectangle_mesh(size = scene.size, n = (15, 14)))
    end
    throw(ArgumentError("no switching run :$kind on a mesh"))
end

"""
    switching_check(run; …) -> (; value, plain, gradient, differences, names)

The gradient of a [`switching_run`](@ref) and the centred `differences` of its runs, both multiplied by the parameters. With `together` both are the derivatives by all parameters
at once, each with another share.
"""
function switching_check(run; backend = BACKEND, precision = Float64Precision(), step = 2e-6, differences = true, together = false, kw...)
    options = (; backend, precision, units = OpticalUnits(), verbose = false)
    value(θ) = run.objective(solve!(discretize(run.model(θ), run.settings; options...); run.tstop))
    back = MP.switching_gradient(run.objective, run.model, run.θ, run.settings; run.tstop, steps = nothing, options, kw...)
    n = length(run.θ)
    ways = together ? ((1.0, -0.7, 0.4, 0.9, -0.5, 0.6, -0.35, 0.8)[1:n],) : ntuple(i -> ntuple(j -> Float64(i == j), n), n)
    gradient = map(d -> sum(d .* values(back.gradient) .* values(run.θ)), ways)
    differences || return (; back.value, gradient)
    slopes = map(ways) do d
        at(s) = value(NamedTuple{keys(run.θ)}(values(run.θ) .* (1 .+ s * step .* d)))
        (8 * (at(1) - at(-1)) - (at(2) - at(-2))) / 12step
    end
    return (; back.value, plain = value(run.θ), gradient, differences = slopes, names = together ? (:together,) : keys(run.θ))
end

"More steps than a run of the tests has. Its record then holds every step, whatever the free memory."
const WHOLE_RUN = 10^9

"The way back of a [`switching_run`](@ref) at its end, and the number of windows that it goes through."
function way_back(run; backend = BACKEND)
    options = (; backend, precision = Float64Precision(), units = OpticalUnits(), verbose = false)
    there = MP.SwitchingRun(run.model(run.θ), run.settings, run.tstop, options, WHOLE_RUN)
    seen = MP.objective_view(there)
    slopes = only(last(MP.objective_slopes(run.objective, (seen,))))
    sides = [(; s.p, s.width, models = map(only, s.models)) for s in MP.parameter_sides(MP.design_models(run.model, run.θ), collect(values(run.θ)), nothing)]
    return MP.WayBack(there, seen, slopes, sides, zeros(length(run.θ)), run.settings, options; reverse = true), cld(there.nsteps, there.magnet.term.every)
end

"""
    light_product(back, ws) -> (Σ W μ y, Σ |W μ y|)

The product of two states of the light with the weights W of design/light_back.jl or of design/mesh_light_back.jl, μ of the workspace `back` and y of `ws`: D · E over the volume,
less that of H and those of the currents and polarizations of the poles.
"""
function light_product(back, ws::MP.YeeWorkspace)
    grid, place, poles = ws.grid, CartesianIndices(size(ws.E)), MP.pole_state(ws)
    volume(field) = [MP.site_volume(grid, field, I[4], Tuple(I)[1:3]) for I in place]
    D, tensor = ws.material.eps_inf[Int.(Array(ws.material.class))] .* Array(ws.E), ws.material.tensor
    tensor === nothing || (D[tensor.host.site] .= Array(only(s for s in ws.states if s isa MP.LinearMaxwellState).D))
    fill_, first, medium, coeff = Array(poles.entry_fill), Array(poles.entry_first), Array(poles.entry_medium), Array(poles.coeff)
    J, P = zeros(size(poles.J)), zeros(size(poles.J))
    for site in eachindex(poles.site_volume), e in first[site]:first[site + 1]-1, p in axes(J, 1)
        c = coeff[p, medium[e]]
        c.S == 0 && continue
        J[p, e] = -fill_[e] * poles.site_volume[site] / c.S
        P[p, e] = -J[p, e] * c.ω₀²
    end
    μ = MP.pole_state(back)
    parts = (volume(:E) .* Array(back.E) .* D, -volume(:H) .* Array(back.H) .* Array(ws.H), J .* Array(μ.J) .* Array(poles.J), P .* Array(μ.P) .* Array(poles.P))
    return sum(sum, parts), sum(x -> sum(abs, x), parts)
end

function light_product(back, ws::MP.DGWorkspace)
    (; mesh) = ws
    D, N, poles, μ = Val(MP.dimension(ws)), MP.nnodes(mesh), MP.pole_state(ws), MP.pole_state(back)
    q, p, coeff, medium, npoles = Array(ws.q), Array(back.q), Array(poles.coeff), Array(poles.medium), Array(poles.npoles)
    at(A, d, c, i) = [MP.pole_value(A, n, d, c, i, D) for n in 1:N]
    # Complex fields are two copies of real ones, whose products have the signs of the real part of a product.
    mass(k) = MP.mass_matrix(mesh, k) .* (k > MP.nelements(mesh) ÷ MP.ncopies(mesh) ? -1 : 1)
    parts = [(c ≤ MP.dimension(ws) ? mesh.media[mesh.medium[k]].eps_inf : -1) * MP.dot(p[1:N, c, k], mass(k), q[1:N, c, k]) for c in axes(q, 2), k in 1:MP.nelements(mesh)][:]
    J, P, μJ, μP = map(Array, (poles.J, poles.P, μ.J, μ.P))
    for (d, k) in enumerate(Int.(Array(poles.elements))), i in 1:npoles[medium[d]], c in 1:MP.dimension(ws)
        (; S, ω₀²) = coeff[i, medium[d]]
        push!(parts, -MP.dot(at(μJ, d, c, i), mass(k), at(J, d, c, i)) / S, ω₀² / S * MP.dot(at(μP, d, c, i), mass(k), at(P, d, c, i)))
    end
    return sum(parts), sum(abs, parts)
end

"Fill the fields and the poles of a workspace with reproducible numbers wherever its steps change them."
function scatter_light!(ws::MP.YeeWorkspace, seed)
    place, n, periodic, poles = CartesianIndices(size(ws.E)), MP.ncells(ws.grid), MP.periodic_axes(ws.grid), MP.pole_state(ws)
    E, H = [MP.is_active_E(I[4], Tuple(I)[1:3], n, periodic) for I in place], [MP.is_active_H(I[4], Tuple(I)[1:3], n) for I in place]
    for (k, (x, on)) in enumerate(((ws.E, E), (ws.H, H), (poles.J, true), (poles.P, true)))
        numbers(s) = reverse(scattered(size(x)...)) .* cos.(s .* LinearIndices(x))
        copyto!(x, eltype(x).((eltype(x) <: Complex ? complex.(numbers(seed + k), numbers(seed + k + 17)) : numbers(seed + k)) .* on))
    end
    foreach(s -> MP.refresh_term!(s, ws), ws.states)
    return ws
end

function scatter_light!(ws::MP.DGWorkspace, seed)
    (; mesh) = ws
    D, N, poles, elements = MP.dimension(ws), MP.nnodes(mesh), MP.pole_state(ws), 1:MP.nelements(mesh)
    numbers(s, sizes...) = reverse(scattered(sizes...)) .* cos.(s .* LinearIndices(sizes))
    q = zeros(eltype(ws.q), size(ws.q))
    q[1:N, :, elements] .= numbers(seed, N, size(q, 2), length(elements))
    copyto!(ws.q, q)
    MP.fill_halo!(ws)
    coeff, medium, npoles = Array(poles.coeff), Array(poles.medium), Array(poles.npoles)
    for (s, x) in ((seed + 1, poles.J), (seed + 2, poles.P))
        values_ = zeros(eltype(x), size(x))
        for d in eachindex(medium), i in 1:npoles[medium[d]]
            x === poles.P && coeff[i, medium[d]].ω₀² == 0 && continue
            r = numbers(s + 0.1d + 7i, N, D)
            foreach(I -> values_[MP.pole_place(I[1], d, I[2], i, Val(D))...] = r[I], CartesianIndices(r))
        end
        copyto!(x, values_)
    end
    foreach(s -> MP.refresh_term!(s, ws), ws.states)
    return ws
end
