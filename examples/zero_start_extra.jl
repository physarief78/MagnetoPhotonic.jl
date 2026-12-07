# Sixteen further zero starts at the operating point of the revision campaign (seeds 1017-1032),
# to test whether the negative-branch offset of the first sixteen (0.508 +- 0.003) is a sampling
# fluctuation. The first run repeats seed 1001 and is compared with replay_ez.h5.
#
#   julia -t 8 --project=. examples/zero_start_extra.jl
#
# Output: PAPER_DATA_DIR/revision_2026_12/replay_ez_zero_extra.h5 (group finals: label, m_TM_x)

include(joinpath(@__DIR__, "revision_campaign.jl"))

let
    d = load_pump(:Ez)
    gd = rev_model().params
    P, dtw = replay_pabs(d)
    Vf = d["geometry/film_volume_m3"]
    common = (subcycles=PHYS_SUBCYCLE_REV, switching_model=:physical_calibrated, V_cell=Vf,
              equilibrate_dt=EQUIL_DT, relax_dt=RELAX_DT)
    nrel = relax_steps_to(READ_TIME_S)
    run(s) = replay_cells(gd, OP_MULT .* P, dtw; common..., initial_magnetization=:zero, init_seed=s,
                          stochastic_noise=true, langevin_seed=s, noise_refresh=:substep,
                          equilibrate_steps=0, relax_steps=nrel)
    # reproduction check against the campaign run with seed 1001
    ref = h5open(rev_path("replay_ez.h5"), "r") do f
        labels = read(f["finals"]["label"])
        read(f["finals"]["m_TM_x"])[:, findfirst(==("zero init 1001 langevin 1001"), labels)]
    end
    r1 = run(1001)
    @info "seed 1001 reproduction" max_abs_dm_TM_x = maximum(abs.(r1.m_TM_x .- ref))
    labels = String[]; mx = Vector{Float64}[]
    for s in 1017:1032
        rr = run(s)
        push!(labels, @sprintf("zero init %d langevin %d", s, s)); push!(mx, copy(rr.m_TM_x))
        @info "zero start" seed = s negative = count(<(0), rr.m_TM_x) / length(rr.m_TM_x)
    end
    out = rev_path("replay_ez_zero_extra.h5")
    h5open(out, "w") do f
        g = create_group(f, "finals")
        g["label"] = labels
        g["m_TM_x"] = reduce(hcat, mx)
        gm = create_group(f, "metadata")
        gm["operating_multiplier"] = OP_MULT
        gm["read_time_s"] = READ_TIME_S
    end
    @info "written" out
end
