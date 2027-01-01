# Public settings for the two-way hybrid Yee FDTD – Nodal DGTD solver.

"""
    HybridFDTD_DGTD(; yee, dg = NodalDGTD(), box, padding = 3)

A bidirectionally coupled hybrid solver that combines an outer [`YeeFDTD`](@ref) grid with
an embedded [`NodalDGTD`](@ref) mesh inside `box = (from, to)` (m), in 2D or 3D.

A single [`MaxwellModel`](@ref) is discretized for both solvers automatically:

- `yee`: [`YeeFDTD`](@ref) settings for the outer grid covering the whole scene.
- `dg`: [`NodalDGTD`](@ref) settings for the inner box. Pass a [`GmshMesher`](@ref)
  (the default, with `using Gmsh`) to mesh the cropped box automatically, or a
  [`TriangleMesh`](@ref) / [`TetrahedronMesh`](@ref) in either global scene coordinates
  or local `[0, to - from]` coordinates.
- `box = (from, to)`: two opposite corners (m), snapped to the nearest nodes of the outer
  Yee grid. Along a periodic axis that `from` and `to` cover whole (`from ≤ 0` and
  `to ≥ L`), the DG box spans the axis periodically without a coupling face there.
- `padding`: width in Yee cells (≥ 2, default `3`) of the smooth coupling collar inside
  the box where DG fields blend into Yee via a Hermite ramp `w ∈ [0, 1]`.

On the outer boundary of the DG box, Yee fields are interpolated to the DG boundary face
nodes with fourth-order spatial Lagrange stencils and quadratic temporal interpolation
(using a single-half-step collar-only curl lookahead that never touches outer CPML layers)
and injected through the exact upwind Maxwell flux. The DG time step is chosen as an even
integer submultiple `Δt_dg = Δt_yee / (2 m_half)` so that `H` at `t + Δt_yee/2` and `E` at
`t + Δt_yee` transfer from DG back into the Yee collar at exact DG timestamps.

Curved scatterers, dispersive metals, thin films ([`SheetFilmGSTC`](@ref) or
[`VolumetricFilm`](@ref)) and magnets ([`FourTemperatureLLB`](@ref), [`DynamicLLG`](@ref))
inside the box have to remain clear of the coupling collar. Straight non-dispersive
structures, such as dielectric waveguides, may cross the coupling faces. `VolumeAverage()`
is required where sites of the anisotropic subpixel tensor would otherwise lie in the region
of the field transfer.

With `SheetFilmGSTC()`, the box has to span a periodic axis in every direction along the
film, because the gap of the sheet extends across the patch even where the film material
ends. For a finite film, use `VolumetricFilm()` or resolve the thickness explicitly.

The collar interpolates fields and can dissipate energy. For long-lived resonances,
convergence with respect to the mesh resolution and the position of the patch should be
verified. An [`EnergyLedger`](@ref) covers a region within one solver and cannot span the
interface.
"""
struct HybridFDTD_DGTD{Y<:YeeFDTD,D<:NodalDGTD,N}
    yee::Y
    dg::D
    box::NTuple{2,NTuple{N,Float64}}
    padding::Int
end

function HybridFDTD_DGTD(; yee::YeeFDTD, dg::NodalDGTD = NodalDGTD(), box, padding::Integer = 3)
    box isa Tuple && length(box) == 2 ||
        throw(ArgumentError("HybridFDTD_DGTD box must be a pair of corners (from, to)"))
    lo = Tuple(to_si(v, Length()) for v in box[1])
    hi = Tuple(to_si(v, Length()) for v in box[2])
    N = length(lo)
    N == length(hi) && N in (2, 3) ||
        throw(ArgumentError("HybridFDTD_DGTD works in 2D and 3D; got box corners of length $(length(lo)) and $(length(hi))"))
    all(isfinite, lo) && all(isfinite, hi) && all(lo .< hi) ||
        throw(ArgumentError("HybridFDTD_DGTD box needs finite corners with from < to along every axis; got $box"))
    pad = Int(padding)
    pad ≥ 2 || throw(ArgumentError("HybridFDTD_DGTD padding must be at least 2 Yee cells; got $padding"))
    dg.stepper isa RungeKutta ||
        throw(ArgumentError("HybridFDTD_DGTD uses RungeKutta time stepping on the inner DG box; ADER_LTS is not supported in hybrid runs yet"))
    dg.refinement === nothing ||
        throw(ArgumentError("HybridFDTD_DGTD uses a fixed mesh on the inner DG box; RefinementPolicy is not supported in hybrid runs yet"))
    return HybridFDTD_DGTD{typeof(yee),typeof(dg),N}(yee, dg, (lo, hi), pad)
end

"Parameters (d0, W) of the Hermite smoothstep ramp w(d) ∈ [0, 1] over `padding` Yee cells."
function collar_ramp(padding::Int)
    d0 = padding == 2 ? 0.25 : 0.5
    W = Float64(padding) - 2.0 * d0
    return d0, W
end

@inline function blend_weight(d_cells::Float64, d0::Float64, W::Float64)
    d_cells ≤ d0 && return 0.0
    d_cells ≥ d0 + W && return 1.0
    t = (d_cells - d0) / W
    return t * t * (3.0 - 2.0 * t)
end
