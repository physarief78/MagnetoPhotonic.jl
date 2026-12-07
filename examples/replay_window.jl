# Switching window of a recorded pump: offline replays from +M and -M at absorbed-energy
# multipliers of the reference pump (scale 1.27) below the production scan, with the film-volume
# fractions that switch, that heat the lattice to T_Curie, and that do both, and the energy-density
# map against the single-cell threshold and Curie-heating levels (tau_sub 50 ps, 67 fs pulse).
#
#   julia -t 8 --project=. examples/replay_window.jl [ez|ey] [mult ...]
#
# Output: PaperData/revision_2026_12/replay_<tag>_window.csv and replay_<tag>_window.h5
# (per-cell maps of every run, groups "m<mult>_<start>").

include(joinpath(@__DIR__, "revision_campaign.jl"))

const WINDOW_MULTS = (0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22)

# single-cell levels at the device pulse (single_cell_studies.jl, tau_sub 50 ps, FWHM 66.6 fs)
function single_cell_levels()
    f = joinpath(PAPER_DATA_DIR_REV, "single_cell", "threshold_vs_pulse_fwhm.csv")
    for l in readlines(f)[2:end]
        c = split(l, ",")
        if parse(Float64, c[1]) == 50 && abs(parse(Float64, c[2]) - 6.660437e-14) < 1e-18
            return (U_th=parse(Float64, c[3]), U_tc=parse(Float64, c[4]))
        end
    end
    error("no tau_sub 50 ps, 66.6 fs row in $f")
end

function replay_window(component::Symbol, mults)
    tag = lowercase(String(component))
    d = load_pump(component)
    gd = rev_model().params
    P, dtw = replay_pabs(d)
    Vf = d["geometry/film_volume_m3"]
    w = Vf ./ sum(Vf)
    U = d["pump/U_abs_J_m3"]
    E_abs = sum(U .* Vf)
    lv = single_cell_levels()
    common = (subcycles=PHYS_SUBCYCLE_REV, switching_model=:physical_calibrated, V_cell=Vf,
              equilibrate_dt=EQUIL_DT, relax_dt=RELAX_DT, stochastic_noise=true, langevin_seed=1,
              noise_refresh=:substep)
    nrel = relax_steps_to(READ_TIME_S)
    rows = String[]
    out = rev_path("replay_$(tag)_window.h5")
    h5open(out * ".part", "w") do f
        gm = create_group(f, "metadata")
        gm["multipliers_of_reference"] = collect(Float64, mults)
        gm["U_threshold_single_cell_J_m3"] = lv.U_th
        gm["U_lattice_Tc_single_cell_J_m3"] = lv.U_tc
        gm["E_abs_J_at_reference"] = E_abs
        gm["read_time_s"] = READ_TIME_S
        for mult in mults, start in (:up, :down)
            rr = replay_cells(gd, mult .* P, dtw; common..., initial_magnetization=start,
                              equilibrate_steps=EQUIL_STEPS_REV, relax_steps=nrel)
            sm = replay_summary(rr, d, gd; label="window")
            Us = mult .* U
            F_abs = mult * E_abs / (sum(Vf) / 8e-9) / 10.0   # film-mean absorbed fluence, mJ cm^-2
            above_th = sum(w .* (Us .>= lv.U_th))
            above_tc = sum(w .* (Us .>= lv.U_tc))
            push!(rows, @sprintf("%s,%.3f,%s,%.5f,%.4e,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.1f",
                                 tag, mult, start, F_abs, sum(w .* Us), above_th, above_tc, sm.switched,
                                 sm.multidomain, sm.switched_not_multidomain, sm.latched, sm.neg_TM, sm.small,
                                 sum(w .* rr.peak_Tl), sm.peak_Tl_max))
            @info rows[end]
            save_map!(f, @sprintf("m%.3f_%s", mult, start), rr)
        end
    end
    csv = rev_path("replay_$(tag)_window.csv")
    open(csv, "w") do io
        println(io, "pump,mult,start,F_abs_mJcm2,U_mean_J_m3,frac_U_above_threshold,frac_U_above_Tc_level," *
                    "switched,lattice_above_Tc,switched_lattice_below_Tc,latched,neg_TM,small_mx," *
                    "peak_Tl_mean_K,peak_Tl_max_K")
        foreach(l -> println(io, l), rows)
    end
    mv(out * ".part", out; force=true)
    @info "window products written" out csv
end

if abspath(PROGRAM_FILE) == @__FILE__
    comp = isempty(ARGS) ? :Ez : Symbol(uppercasefirst(ARGS[1]))
    mults = length(ARGS) > 1 ? Tuple(parse.(Float64, ARGS[2:end])) : WINDOW_MULTS
    replay_window(comp, mults)
end
