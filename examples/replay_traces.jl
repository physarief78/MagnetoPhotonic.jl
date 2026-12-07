# Time traces of the recorded Ez pump at the operating point (examples/revision_campaign.jl, OP_MULT),
# for the switching-dynamics figure: film-volume averages and three cells (the hottest cell, a
# switched cell near the threshold contour, an unswitched cell), from +M and -M, deterministic.
#
#   julia -t 8 --project=. examples/replay_traces.jl
#
# Output: PaperData/revision_2026_12/traces_ez_op.csv (long format: start, series, t_s, quantity, value).
# The quantities are REPLAY_TRACE_QUANTITIES: the x components and magnitudes of both sublattices and
# the electron, lattice, FeCo-spin and Gd-spin temperatures.

include(joinpath(@__DIR__, "revision_campaign.jl"))

function replay_traces(; mult=OP_MULT, relax_s=20e-12, every_window=10, every_relax=20)
    d = load_pump(:Ez)
    gd = rev_model().params
    P, dtw = replay_pabs(d)
    Vf = d["geometry/film_volume_m3"]
    w = Vf ./ sum(Vf)
    U = mult .* d["pump/U_abs_J_m3"]
    lv = (U_th=2.153802e8,)
    hot = argmax(U)
    near = argmin(abs.(U .- 1.05 * lv.U_th))   # switched, just above the threshold
    cold = argmin(abs.(U .- 0.80 * lv.U_th))   # unswitched, below the threshold
    common = (subcycles=PHYS_SUBCYCLE_REV, switching_model=:physical_calibrated, V_cell=Vf,
              equilibrate_dt=EQUIL_DT, relax_dt=RELAX_DT, equilibrate_steps=EQUIL_STEPS_REV,
              relax_steps=round(Int, relax_s / RELAX_DT), trace_every_window=every_window,
              trace_every_relax=every_relax)
    out = rev_path("traces_ez_op.csv")
    open(out, "w") do io
        println(io, "start,series,t_s,quantity,value")
        for start in (:up, :down)
            r = replay_cells(gd, mult .* P, dtw; common..., initial_magnetization=start)
            q = MP.REPLAY_TRACE_QUANTITIES
            for (k, t) in enumerate(r.trace_t)
                for (iq, name) in enumerate(q)
                    @printf(io, "%s,film_mean,%.6e,%s,%.6e\n", start, t, name, sum(w .* r.trace[:, iq, k]))
                    for (lab, c) in (("cell_hot", hot), ("cell_near_threshold", near), ("cell_below_threshold", cold))
                        @printf(io, "%s,%s,%.6e,%s,%.6e\n", start, lab, t, name, r.trace[c, iq, k])
                    end
                end
            end
            @info "traces" start ncells = length(Vf) U_hot = U[hot] U_near = U[near] U_cold = U[cold] switched_near = r.m_TM_x[near] * r.m_TM_x0[near] < 0
        end
    end
    @info "traces written" out
end

if abspath(PROGRAM_FILE) == @__FILE__
    replay_traces()
end
