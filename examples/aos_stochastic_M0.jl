# Small CPU stochastic M=0 AOS smoke.
#
# This is intentionally tiny compared with the production 60 um GPU campaign. It
# demonstrates the v0.2 flag surface: demagnetized initial state, Langevin fields,
# and the calibrated runtime latch. For a true ensemble estimate, increase `seeds`
# and the grid/relaxation duration.
#
#   julia --project=. examples/aos_stochastic_M0.jl

using MagnetoPhotonic
using Printf

cfg = SimConfig(
    grid = GridConfig(xlim=(0.0, 1.2e-6), ylim=(-0.3e-6, 0.3e-6), zlim=(-0.3e-6, 0.3e-6),
                      dx=0.1e-6, courant=0.3),
    source = SourceConfig(component=:Ez, amplitude=1e2, tau=15e-15, t0=45e-15),
    device = DeviceConfig(wg_width=0.25e-6, wg_height=0.25e-6, film_thickness=0.2e-6,
                          x_film_start=0.6e-6, x_film_end=0.8e-6),
    model = ModelConfig(multiphysics_subcycle=4),
    steps = 80,
    precision = Float64,
)

seeds = 1:6
occupancies = Float64[]
net_m = Float64[]
latches = Float64[]

for seed in seeds
    res = run_pump_probe_sim(cfg;
        model = MagnetoOpticModel(),
        pump_steps = cfg.steps,
        thermal_kick = 1150.0,
        relax_steps = 5000,
        relax_dt = 1e-15,
        switching_model = :physical_calibrated,
        initial_magnetization = :zero,
        stochastic_noise = true,
        noise_seed = seed,
    )
    qeff = MagnetoOpticModel().params.Q_voigt_TM .* res.m_TM_x .+
           MagnetoOpticModel().params.Q_voigt_RE .* res.m_RE_x
    push!(occupancies, res.branch_occupancy)
    push!(net_m, isempty(qeff) ? NaN : sum(qeff) / length(qeff))
    push!(latches, res.latch_decided_fraction)
    @printf("seed=%d  branch(TM-,RE+) occupancy=%.3f  latch_decided=%.3f  mean_qeff=%+.3e\n",
            seed, res.branch_occupancy, res.latch_decided_fraction, net_m[end])
    MagnetoPhotonic.free_state!(res.state)
end

@printf("\nmean occupancy = %.3f +/- %.3f\n", sum(occupancies) / length(occupancies),
        sqrt(sum((occupancies .- sum(occupancies) / length(occupancies)).^2) / length(occupancies)))
@printf("mean latch decided fraction = %.3f\n", sum(latches) / length(latches))
@printf("mean qeff over seeds = %+.3e\n", sum(net_m) / length(net_m))
