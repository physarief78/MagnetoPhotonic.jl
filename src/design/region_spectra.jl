# The light in the design regions, and what a change of their densities does with it.

"The spectra of E at the sites that the design regions reach: a monitor of the two runs of `design_gradient`."
struct RegionSpectra <: AbstractMonitor
    ω::Vector{Float64}       # internal units
end

"Samples per period of the shortest wavelength that `RegionSpectra` takes."
const REGION_SAMPLES = 8

"The sites of E that the grid updates and a design region reaches."
function region_sites(r::Raster, grid::YeeGrid)
    place, n, periodic = CartesianIndices(r.pure), ncells(grid), periodic_axes(grid)
    return filter(s -> (I = Tuple(place[s]); is_active_E(I[4], I[1:3], n, periodic)), r.design_site)
end

function instantiate_monitor(m::RegionSpectra, grid::YeeGrid, ctx)
    every = max(1, floor(Int, 2π / maximum(m.ω) / (REGION_SAMPLES * grid.dt)))
    return SiteSpectra(region_sites(ctx.raster, grid), m.ω, every, ctx)
end

sample!(s::SiteSpectra, ws::YeeWorkspace) = sample!(s, ws.E, ws)
result(s::SiteSpectra, ws) = (; E = ComplexF64.(Array(s.dft)))

"The design regions of a scene."
design_regions(scene) = [s for s in scene.shapes if s isa DesignRegion]

"""
    DesignMixture{N}

How the media at the [`region_sites`](@ref) of a grid change with the densities. Entry e belongs to the site `site[e]` in this list and to
a region, whose number in the scene is `region[e]`: with the density at the point `centre[e]` (m) of the `shape[e]`, the
region or its periodic image, the fraction of the medium `medium[i]` changes by `change[i]` for i in `first[e]:first[e+1]-1`.
"""
struct DesignMixture{N}
    site::Vector{Int}
    region::Vector{Int}
    shape::Vector{DesignRegion{N}}
    centre::Vector{NTuple{N,Float64}}
    first::Vector{Int}
    medium::Vector{UInt8}
    change::Vector{Float64}
end

function DesignMixture(scene::Scene{N}, grid::YeeGrid{N}, raster::Raster; plane) where {N}
    d = DesignMixture{N}(Int[], Int[], DesignRegion{N}[], NTuple{N,Float64}[], [1], UInt8[], Float64[])
    regions, boxes, place, sites = design_regions(scene), site_boxes(grid), CartesianIndices(raster.pure), region_sites(raster, grid)
    # The shapes near the regions, and the number of the region that each of them is or repeats.
    corners = [site_box(boxes, place[s]) for s in sites]
    lowest, highest = (reduce((a, b) -> f.(a, b), map(side, corners); init) for (f, side, init) in ((min, first, scene.size), (max, last, scene.size .* 0)))
    painted = filter(s -> (b = bounds(s, Val(N)); all(b[1] .< highest) && all(b[2] .> lowest)), painted_shapes(scene, grid))
    number = [s isa DesignRegion ? findfirst(r -> r.fraction === s.fraction, regions) : 0 for s in painted]
    id = Dict(m.name => UInt8(i) for (i, m) in enumerate(raster.media))
    # The fractions are linear in the density of each region: with it filled by its medium alone, less those without it.
    filled = Dict(k => setindex!(copy(painted), painted[k].box, k) for k in findall(>(0), number))
    for (j, (lo, hi)) in enumerate(corners)
        base, list = shapes_over(painted, scene.background, lo, hi; plane)
        for (k, covered) in list
            number[k] > 0 || continue
            if length(list) == 1
                full, none = ((id[painted[k].medium.name], covered), (id[base.name], 1 - covered)), ((id[base.name], 1.0),)
            else
                full = site_mixture(list, id[base.name], filled[k], id, lo, hi)
                none = site_mixture(filter(((other, _),) -> other != k, list), id[base.name], painted, id, lo, hi)
            end
            for m in unique((first.(full)..., first.(none)...))
                change = fraction_of(m, full) - fraction_of(m, none)
                abs(change) > 1e-9 || continue
                push!(d.medium, m)
                push!(d.change, change)
            end
            push!(d.first, length(d.medium) + 1)
            push!(d.site, j)
            push!(d.region, number[k])
            push!(d.shape, painted[k])
            push!(d.centre, (lo .+ hi) ./ 2)
        end
    end
    return d
end

"""
    region_slopes(run, ω, E, λ) -> Vector

The derivatives of an objective by the `fraction` of each design region of a scene. `E` holds the spectra of the light at the
[`region_sites`](@ref) (frequencies × sites) and `λ` those of the light that runs back from the monitors. A
site of the volume V whose medium m takes the fraction f_m changes the objective by

    Re Σ_ω −iΩ V λ(ω) E(ω) Σ_m ε_m(W) δf_m ,

with the frequencies Ω and W that the grid makes of ω ([`grid_frequencies`](@ref)).
"""
function region_slopes(run, ω, E, λ)
    (; grid, raster, units, scene, mixture) = run
    slopes, place = [zero(r.fraction) for r in design_regions(scene)], CartesianIndices(raster.pure)
    volume = [(I = Tuple(place[s]); site_volume(grid, :E, I[4], I[1:3])) for s in region_sites(raster, grid)]
    rate = [-im * first(grid_frequencies(grid.dt, w)) for w in ω]
    ε = [permittivity(m, last(grid_frequencies(grid.dt, w)) * unit_scale(units, Rate())) for w in ω, m in raster.media]
    for (e, j) in enumerate(mixture.site)
        media = mixture.first[e]:mixture.first[e + 1]-1
        slope = volume[j] * sum(real(rate[w] * λ[w, j] * E[w, j] * sum(mixture.change[i] * ε[w, mixture.medium[i]] for i in media; init = 0.0im))
                                for w in eachindex(ω))
        for (cell, share) in cells_around(mixture.shape[e], mixture.centre[e])
            slopes[mixture.region[e]][cell] += share * slope
        end
    end
    return slopes
end
