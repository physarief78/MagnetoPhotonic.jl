# A pulse of circularly polarized light acts on a magnet like a short magnetic field along its path (inverse Faraday effect). It rotates the
# magnetization of a transparent film in its plane by an angle whose sign depends on the helicity, and the magnetization subsequently precesses
# for nanoseconds. The two helicities excite the precession with opposite phases, whereas linearly polarized light excites none. Experiments on
# garnets demonstrate this effect, for example Hansteen et al., Phys. Rev. Lett. 95, 047402 (2005).
#     julia --project=examples examples/light_driven_precession.jl
using MagnetoPhotonic, Printf

garnet = Medium("garnet"; eps_inf = 4.8)
scene = Scene1D(length = 6e-6) do s
    add!(s, Slab(garnet; from = 2.5e-6, to = 3.5e-6))
end
# In the plane along z, in a field of 0.1 T. The film resists a magnetization along its normal x: demagnetizing factors (1, 0, 0).
magnet = DynamicLLG(garnet; saturation = 4.4e4, damping = 0.02, cell = 0.1e-6, energies = (Zeeman((0, 0, 0.1)), Exchange(3.7e-12)),
                    initial = (0, 0, 1), demagnetization = (1, 0, 0))
torque = InverseFaradayTorque(garnet; strength = 3e-16, wavelength = 800e-9)

"The magnetization right after a pulse of 20 PW/m² with the polarization p, and its motion in the next nanosecond."
function shoot(p)
    light = PlaneWave(wavelength = 800e-9, duration = 50e-15, direction = :x, polarization = p, amplitude = 3.9e9)
    model = MaxwellModel(scene; terms = (LinearMaxwell(), magnet, torque), sources = (HuygensSurfaceSource(light; position = 1.5e-6),),
                         boundaries = (CPML(thickness = 1e-6),))
    ws = discretize(model, YeeFDTD(dx = 20e-9); verbose = false)
    solve!(ws; tstop = 300e-15)
    state = magnetic_state(ws)
    return state, evolve!(state, 1e-9; step = 1e-13, every = 50e-12)            # without light, in larger steps
end

runs = [last(shoot(p)) for p in ((0, 1, im), (0, 1, -im), (0, 1, 0))]
println("\nafter the pulse        σ⁺                    σ⁻                 linear")
println(" t (ps)      m along the normal, and across the field in the plane (10⁻³)")
for i in eachindex(runs[1].t)
    @printf("%6.0f ", 1e12 * runs[1].t[i])
    foreach(r -> @printf("   %+7.3f  %+7.3f  ", 1e3r.mx[i], 1e3r.my[i]), runs)
    println()
end
