# Thermal-noise spread of the written maps at the operating point of the revision campaign. The
# +M and -M writes are repeated with Langevin seeds 2-9 (the campaign maps use seed 1). The first
# run repeats seed 1 from +M and is compared with written_up in replay_ez.h5.
#
#   julia -t 8 --project=. examples/written_seeds.jl
#
# Output: PAPER_DATA_DIR/revision_2026_12/replay_ez_written_seeds.h5, one group per start with
# the seeds, the final m_TM_x of every run (cells x seeds) and the switched fractions.

include(joinpath(@__DIR__, "revision_campaign.jl"))

let
    d = load_pump(:Ez)
    gd = rev_model().params
    P, dtw = replay_pabs(d)
    Vf = d["geometry/film_volume_m3"]
    common = (subcycles=PHYS_SUBCYCLE_REV, switching_model=:physical_calibrated, V_cell=Vf,
              equilibrate_dt=EQUIL_DT, relax_dt=RELAX_DT)
    nrel = relax_steps_to(READ_TIME_S)
    run(start, seed) = replay_cells(gd, OP_MULT .* P, dtw; common..., stochastic_noise=true,
                                    langevin_seed=seed, noise_refresh=:substep, initial_magnetization=start,
                                    equilibrate_steps=EQUIL_STEPS_REV, relax_steps=nrel)
    switched(r) = (r.m_TM_x .* r.m_TM_x0 .< 0) .& (abs.(r.m_TM_x) .> 0.5)
    fvol(r) = sum(Vf .* switched(r)) / sum(Vf)
    ref = h5open(f -> Dict(s => read(f["written_$(s)"]["m_TM_x"]) for s in ("up", "down")),
                 rev_path("replay_ez.h5"), "r")
    r1 = run(:up, 1)
    @info "seed 1 reproduction from +M" max_abs_dm_TM_x = maximum(abs.(r1.m_TM_x .- ref["up"]))
    seeds = 2:9
    out = rev_path("replay_ez_written_seeds.h5")
    h5open(out, "w") do f
        for (start, name) in ((:up, "up"), (:down, "down"))
            mx = Vector{Float64}[]; fv = Float64[]; ndiff = Int[]
            for s in seeds
                rr = run(start, s)
                push!(mx, copy(rr.m_TM_x)); push!(fv, fvol(rr))
                push!(ndiff, count(sign.(rr.m_TM_x) .!= sign.(ref[name])))
                @info "written" start seed = s switched = fv[end] cells_differing_from_seed1 = ndiff[end]
            end
            g = create_group(f, name)
            g["seeds"] = collect(seeds)
            g["m_TM_x"] = reduce(hcat, mx)
            g["switched_volume_fraction"] = fv
            g["cells_differing_from_seed1"] = ndiff
        end
        gm = create_group(f, "metadata")
        gm["operating_multiplier"] = OP_MULT
        gm["read_time_s"] = READ_TIME_S
    end
    @info "written" out
end
