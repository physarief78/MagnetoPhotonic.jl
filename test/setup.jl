# Shared media, models and helpers for the tests.

# Cubic Lagrange interpolation of reference trace onto target timestamps (in case PML caps dt).
function interp_trace(t_ref, v_ref, t_eval)
    n = length(t_ref)
    out = zeros(length(t_eval))
    for (i, t) in enumerate(t_eval)
        j = clamp(searchsortedlast(t_ref, t) - 1, 1, n - 3)
        s = 0.0
        for a in 0:3
            L = 1.0
            ta = t_ref[j + a]
            for b in 0:3
                b == a && continue
                L *= (t - t_ref[j + b]) / (ta - t_ref[j + b])
            end
            s += L * v_ref[j + a]
        end
        out[i] = s
    end
    return out
end

const c0 = 299_792_458.0

# The backend of every test: the CPU, or CUDA when MP_TEST_BACKEND=cuda and the active
# environment has CUDA (see test/gpu/parity.jl).
const ON_CUDA = get(ENV, "MP_TEST_BACKEND", "cpu") == "cuda"
if ON_CUDA
    using CUDA
end
const BACKEND = ON_CUDA ? CUDA.CUDABackend() : MP.KernelAbstractions.CPU()

"Gold's Drude part (Vial and Laroche, Appl. Phys. B 93, 139 (2008))."
gold_drude() = Medium("Au, Drude part"; eps_inf = 1.1431,
                      poles = (Drude(omega_p = 1.3202e16, gamma = 1.0805e14),))

"Gold with a Drude pole and two critical points (Vial and Laroche, Appl. Phys. B 93, 139 (2008)); NodalDGTD only."
gold_cp() = Medium("Au"; eps_inf = 1.1431,
    poles = (Drude(omega_p = 1.3202e16, gamma = 1.0805e14),
             CriticalPoint(amplitude = 0.26698, phase = -1.2371, omega = 3.8711e15, gamma = 4.4642e14),
             CriticalPoint(amplitude = 3.0834, phase = -1.0968, omega = 4.1684e15, gamma = 2.3555e15)))

"A silver-like test medium with one Drude and one Lorentz pole."
silver_like() = Medium("Ag-like"; eps_inf = 3.7,
                       poles = (Drude(omega_p = 1.39e16, gamma = 2.7e13),
                                Lorentz(delta_eps = 1.2, omega_0 = 7.0e15, gamma = 5.0e14)))

"""
    slab_setup(scene; wavelengths, amplitude = 1.0)

A 4 µm line with a pulse entering at 1 µm, flux monitors at 0.8 µm (reflected) and
3.2 µm (transmitted), and absorbing ends.
"""
function slab_setup(scene; wavelengths = [650e-9, 800e-9, 950e-9], amplitude = 1.0)
    return MaxwellModel(scene;
        terms = (LinearMaxwell(), DispersivePoles()),
        sources = (PlaneWavePulse(wavelength = 800e-9, duration = 5e-15, position = 1e-6; amplitude),),
        boundaries = (MurBoundary(),),
        monitors = (reflected = FluxSpectrum(position = 0.8e-6, wavelengths = wavelengths, field_domain = :scattered),
                    transmitted = FluxSpectrum(position = 3.2e-6, wavelengths = wavelengths)))
end

"""
    slab_errors(medium, dx; offsets, d = 20e-9, wavelengths) -> errors

The largest error of the reflectance and transmittance of a slab of thickness `d`,
against the exact solution, for each offset φ in `offsets`: the slab starts at
2 µm + φ dx, so both faces sit the same fraction φ of a cell past a node. Fluxes are
normalized by a run without the slab.
"""
function slab_errors(medium, dx; offsets, d = 20e-9, wavelengths = [650e-9, 800e-9, 950e-9])
    settings = YeeFDTD(; dx, courant = 1.0)
    simulate(scene) = solve!(discretize(slab_setup(scene; wavelengths), settings; backend = BACKEND, verbose = false); tstop = 100e-15)
    incident = simulate(Scene1D(length = 4e-6)).transmitted.flux
    exact = [slab_rt(permittivity(medium, 2π * c0 / λ), d, λ) for λ in wavelengths]
    return map(offsets) do φ
        from = 2e-6 + φ * dx
        res = simulate(Scene1D(length = 4e-6) do s
            add!(s, Slab(medium; from, to = from + d))
        end)
        R = -res.reflected.flux ./ incident
        T = res.transmitted.flux ./ incident
        max(maximum(abs.(R .- first.(exact))), maximum(abs.(T .- last.(exact))))
    end
end

"The largest change of a ledger's total, relative to the largest energy stored."
ledger_drift(res) = maximum(abs.(res.total .- res.total[1])) / maximum(sum(res.stored; dims = 2))

"The state of the first term of type `T` in a workspace."
state_of(ws, ::Type{T}) where {T} = ws.states[findfirst(s -> s isa T, ws.states)]

"Two Yee grids have the same axes and time step."
same_grid(a, b) = a.dt == b.dt && all(x.widths == y.widths && x.nodes == y.nodes && x.nodes_si == y.nodes_si &&
                                      x.periodic == y.periodic for (x, y) in zip(a.axes, b.axes))

"Two rasters hold the same media, sites and fractions."
same_raster(a, b) = a.media == b.media && a.pure == b.pure && a.mixed_site == b.mixed_site &&
                    a.mixed_first == b.mixed_first && a.mixed_id == b.mixed_id && a.mixed_fill == b.mixed_fill

"All arrays held by two states are equal (==), field by field."
function same_arrays(a, b)
    typeof(a) == typeof(b) || return false
    for f in fieldnames(typeof(a))
        x, y = getfield(a, f), getfield(b, f)
        x isa AbstractArray && (Array(x) == Array(y) || return false)
    end
    return true
end
