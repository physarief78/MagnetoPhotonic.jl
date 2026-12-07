# Single-cell studies of the calibrated 4TM + LLB switching model (no Maxwell solve).
#
#   julia -t 12 --project=. examples/single_cell_studies.jl [study ...]
#
# Studies (CSV files in PAPER_DATA_DIR/single_cell/):
#   cooling   outcome vs absorbed energy density for tau_sub = 2, 20, 50, 100 ps
#   pulse     threshold energy density vs pulse FWHM (Gorchon et al. 2016, Fig. 4b)
#   base      threshold vs initial temperature at 55 fs (Gorchon et al. 2016, Fig. 4a)
#   latch     threshold with each latch threshold at 0.8x and 1.2x, and with the latch removed
#   inputs    threshold and lattice-T_C energy with each magnetic input at 0.8x and 1.2x
#             (opt-in, not part of the default list)
#   heatcap   threshold vs pulse FWHM and base temperature with 1, 10 and 20 times the spin heat
#             capacities (opt-in, not part of the default list)
#   noise     switching probability with Langevin noise (+M start), tau_sub = 2 and 50 ps
#   zero      negative-branch occupancy from a zero start: initial seed vs Langevin seed
#
# The device pump is a Gaussian field envelope with sigma = 40 fs, i.e. an intensity FWHM of
# 2 sqrt(ln 2) 40 fs = 66.6 fs. Time steps follow the device run: 8 substeps of 1.1219e-17 s per
# window during the pump, then 1 fs steps for the cool-down.

using MagnetoPhotonic
using Printf
using Random

const LAB_DIR = normpath(joinpath(@__DIR__, "..", ".."))
const PAPER_DATA_DIR = get(ENV, "PAPER_DATA_DIR", joinpath(LAB_DIR, "PaperData"))
const OUT = joinpath(PAPER_DATA_DIR, "single_cell")
mkpath(OUT)

const DT_EM = 1.1218649561077176e-17
const DT_WINDOW = 8 * DT_EM
const DEVICE_FWHM = 2 * sqrt(log(2)) * 40e-15
const RELAX_DT = 1e-15
const EQUIL_STEPS = 10000
const EQUIL_DT = 0.5e-15

params(; kw...) = gdfeco_parameters(; kw...)

relax_steps_for(tau_sub) = round(Int, max(300e-12, 10 * tau_sub) / RELAX_DT)

"""One deterministic +M run. Returns a NamedTuple with the outcome and peak temperatures."""
function single_run(gd, U, fwhm; relax_steps=relax_steps_for(gd.tau_sub), switching_model=:physical_calibrated,
                    initial=:up, stochastic=false, langevin_seed=1, init_seed=1, ncells=1,
                    noise_refresh=:substep, zero_scale=1e-3, threaded=false)
    p, W = gaussian_pabs(U, fwhm; dt_window=DT_WINDOW)
    r = replay_cells(gd, p, DT_WINDOW; ncells=ncells, nwindows=W, initial_magnetization=initial,
                     switching_model=switching_model, stochastic_noise=stochastic,
                     langevin_seed=langevin_seed, init_seed=init_seed, noise_refresh=noise_refresh,
                     zero_thermal_seed_scale=zero_scale, V_cell=fill(1.6e-24, ncells),
                     equilibrate_steps=(initial === :zero ? 0 : EQUIL_STEPS), equilibrate_dt=EQUIL_DT,
                     relax_steps=relax_steps, relax_dt=RELAX_DT, threaded=threaded)
    return r
end

switched(r, i=1) = r.m_TM_x[i] * r.m_TM_x0[i] < 0 && abs(r.m_TM_x[i]) > 0.5

"""Smallest U in [Ulo, Uhi] that switches, by a log scan then bisection. NaN if none."""
function threshold(gd, fwhm; Ulo=0.03e9, Uhi=4.0e9, nscan=48, iters=14, kw...)
    Us = exp.(range(log(Ulo), log(Uhi); length=nscan))
    prev = Ulo
    for U in Us
        if switched(single_run(gd, U, fwhm; kw...))
            a, b = prev, U
            for _ in 1:iters
                c = sqrt(a * b)
                switched(single_run(gd, c, fwhm; kw...)) ? (b = c) : (a = c)
            end
            return b
        end
        prev = U
    end
    return NaN
end

"""Energy density at which the peak lattice temperature reaches T_C (multidomain criterion)."""
function lattice_tc_energy(gd, fwhm; Ulo=0.05e9, Uhi=6.0e9, iters=30)
    a, b = Ulo, Uhi
    hot(U) = single_run(gd, U, fwhm; relax_steps=round(Int, 3 * gd.tau_sub / RELAX_DT)).peak_Tl[1] >= gd.T_Curie
    hot(b) || return NaN
    for _ in 1:iters
        c = sqrt(a * b)
        hot(c) ? (b = c) : (a = c)
    end
    return b
end

function study_cooling()
    path = joinpath(OUT, "cooling_outcome_vs_energy.csv")
    taus = (2e-12, 20e-12, 50e-12, 100e-12)
    Us = collect(0.02e9:0.02e9:1.6e9)
    rows = Vector{String}(undef, length(taus) * length(Us))
    Threads.@threads :dynamic for k in eachindex(rows)
        it, iu = fldmod1(k, length(Us))
        gd = params(; tau_sub=taus[it])
        r = single_run(gd, Us[iu], DEVICE_FWHM)
        rows[k] = @sprintf("%.0f,%.6e,%.6f,%.6f,%.1f,%.1f,%.1f,%d,%.6e,%d",
                           taus[it] * 1e12, Us[iu], r.m_TM_x0[1], r.m_TM_x[1], r.peak_Te[1], r.peak_Tl[1],
                           r.Tl[1], Int(r.latch[1]), r.latch_time[1], switched(r))
    end
    open(path, "w") do io
        println(io, "tau_sub_ps,U_J_m3,mTMx0,mTMx_final,peak_Te_K,peak_Tl_K,final_Tl_K,latch,latch_time_s,switched")
        foreach(l -> println(io, l), rows)
    end
    @info "cooling study written" path
end

function study_pulse()
    path = joinpath(OUT, "threshold_vs_pulse_fwhm.csv")
    # 6.4 and 12.5 ps are measured durations of Gorchon et al. (PRB 94, 184406, figure 4b)
    fwhms = (55e-15, DEVICE_FWHM, 100e-15, 200e-15, 500e-15, 1e-12, 1.5e-12, 2e-12, 3e-12, 5e-12, 6.4e-12,
             10e-12, 12.5e-12, 15e-12)
    taus = (2e-12, 50e-12)
    jobs = [(t, f) for t in taus for f in fwhms]
    res = Vector{NTuple{4,Float64}}(undef, length(jobs))
    Threads.@threads :dynamic for k in eachindex(jobs)
        t, f = jobs[k]
        gd = params(; tau_sub=t)
        res[k] = (t, f, threshold(gd, f), lattice_tc_energy(gd, f))
    end
    open(path, "w") do io
        println(io, "tau_sub_ps,fwhm_s,U_threshold_J_m3,U_lattice_Tc_J_m3")
        for r in res
            @printf(io, "%.0f,%.6e,%.6e,%.6e\n", r[1] * 1e12, r[2], r[3], r[4])
        end
    end
    @info "pulse-duration study written" path
end

function study_base()
    path = joinpath(OUT, "threshold_vs_base_temperature.csv")
    T0s = (250.0, 275.0, 300.0, 325.0, 350.0, 375.0, 400.0, 425.0, 450.0)
    taus = (2e-12, 50e-12)
    jobs = [(t, T0) for t in taus for T0 in T0s]
    res = Vector{NTuple{4,Float64}}(undef, length(jobs))
    Threads.@threads :dynamic for k in eachindex(jobs)
        t, T0 = jobs[k]
        gd = params(; tau_sub=t, T0=T0)
        res[k] = (t, T0, threshold(gd, 55e-15), lattice_tc_energy(gd, 55e-15))
    end
    open(path, "w") do io
        println(io, "tau_sub_ps,T0_K,U_threshold_J_m3,U_lattice_Tc_J_m3")
        for r in res
            @printf(io, "%.0f,%.1f,%.6e,%.6e\n", r[1] * 1e12, r[2], r[3], r[4])
        end
    end
    @info "base-temperature study written" path
end

function study_latch()
    path = joinpath(OUT, "threshold_latch_bracket.csv")
    base = (latch_hot_w_min=0.5, latch_tm_quench_max=0.25, latch_tm_to_re_ratio=0.35, latch_re_memory_min=0.30)
    variants = Any[("reference", NamedTuple())]
    for (name, v) in pairs(base), f in (0.8, 1.2)
        push!(variants, (@sprintf("%s x%.1f", name, f), NamedTuple{(name,)}((v * f,))))
    end
    push!(variants, ("latch removed", (latch_enabled=false,)))
    taus = (2e-12, 50e-12)
    jobs = [(t, v) for t in taus for v in variants]
    res = Vector{String}(undef, length(jobs))
    Threads.@threads :dynamic for k in eachindex(jobs)
        t, (name, kw) = jobs[k]
        gd = params(; tau_sub=t, kw...)
        Uth = threshold(gd, DEVICE_FWHM)
        # outcome at three energies: threshold-scale points of the reference model
        outs = [switched(single_run(gd, U, DEVICE_FWHM)) ? 1 : 0 for U in (0.3e9, 0.5e9, 1.0e9)]
        res[k] = @sprintf("%.0f,%s,%.6e,%d,%d,%d", t * 1e12, name, Uth, outs...)
    end
    open(path, "w") do io
        println(io, "tau_sub_ps,variant,U_threshold_J_m3,switch_at_0p3GJ,switch_at_0p5GJ,switch_at_1p0GJ")
        foreach(l -> println(io, l), res)
    end
    @info "latch bracket written" path
end

"""
Threshold and lattice-T_C energy with each magnetic input at 0.8x and 1.2x (tau_sub = 50 ps, device
pulse). The inputs are those without a measured source (saturation magnetizations, anisotropy, spin
heat capacities) and the literature model values (exchange constants, damping). Two wider cases test
the exchange normalization (|J_TMRE| / 12, the per-spin value without the 12 neighbours) and spin
heat capacities 5, 10 and 20 times larger.
"""
function study_inputs()
    path = joinpath(OUT, "threshold_input_bracket.csv")
    base = (Ms_TM=1.10e6, Ms_RE=0.55e6, K_total=3.8e4, Cs_TM=5.0e4, Cs_RE=2.0e4, J_TMRE=-4.77e-21,
            J_TMTM=3.46e-21, J_RERE=1.389e-21)
    variants = Any[("reference", NamedTuple())]
    for (name, v) in pairs(base), f in (0.8, 1.2)
        push!(variants, (@sprintf("%s x%.1f", name, f), NamedTuple{(name,)}((v * f,))))
    end
    for f in (0.8, 1.2)
        push!(variants, (@sprintf("alpha0 x%.1f", f), (alpha0_TM=0.05 * f, alpha0_RE=0.05 * f)))
    end
    push!(variants, ("J_TMRE /12", (J_TMRE=base.J_TMRE / 12,)))
    for f in (5, 10, 20)
        push!(variants, ("Cs_TM and Cs_RE x$f", (Cs_TM=f * base.Cs_TM, Cs_RE=f * base.Cs_RE)))
    end
    res = Vector{String}(undef, length(variants))
    Threads.@threads :dynamic for k in eachindex(variants)
        name, kw = variants[k]
        gd = params(; tau_sub=50e-12, kw...)
        res[k] = @sprintf("%s,%.6e,%.6e", name, threshold(gd, DEVICE_FWHM), lattice_tc_energy(gd, DEVICE_FWHM))
        @info res[k]
    end
    open(path, "w") do io
        println(io, "variant,U_threshold_J_m3,U_lattice_Tc_J_m3")
        foreach(l -> println(io, l), res)
    end
    @info "input bracket written" path
end

"""
Threshold and lattice-T_C energy against pulse duration and base temperature with the spin heat
capacities at 1, 10 and 20 times their reference values (tau_sub = 50 ps). Tests whether a spin heat
capacity closer to that of Gorchon et al. (2016) changes the threshold tests of the main text.
"""
function study_heatcap()
    path = joinpath(OUT, "threshold_spin_heat_capacity.csv")
    cases = ((55e-15, 300.0), (DEVICE_FWHM, 300.0), (1e-12, 300.0), (6.4e-12, 300.0), (12.5e-12, 300.0),
             (15e-12, 300.0), (55e-15, 450.0))
    jobs = [(f, c...) for f in (1, 10, 20) for c in cases]
    res = Vector{String}(undef, length(jobs))
    Threads.@threads :dynamic for k in eachindex(jobs)
        f, fwhm, T0 = jobs[k]
        gd = params(; tau_sub=50e-12, T0=T0, Cs_TM=f * 5.0e4, Cs_RE=f * 2.0e4)
        res[k] = @sprintf("%d,%.6e,%.1f,%.6e,%.6e", f, fwhm, T0, threshold(gd, fwhm),
                          lattice_tc_energy(gd, fwhm))
        @info res[k]
    end
    open(path, "w") do io
        println(io, "Cs_factor,fwhm_s,T0_K,U_threshold_J_m3,U_lattice_Tc_J_m3")
        foreach(l -> println(io, l), res)
    end
    @info "spin heat capacity study written" path
end

function study_noise(; ncells=128)
    path = joinpath(OUT, "switching_probability_noise.csv")
    taus = (2e-12, 50e-12)
    Us = collect(0.1e9:0.05e9:1.6e9)
    open(path, "w") do io
        println(io, "tau_sub_ps,noise_refresh,U_J_m3,ncells,P_switched,P_latched,mean_peak_Tl_K")
        for t in taus, refresh in (:substep, :window), U in Us
            gd = params(; tau_sub=t)
            r = single_run(gd, U, DEVICE_FWHM; stochastic=true, langevin_seed=7, ncells=ncells,
                           noise_refresh=refresh, threaded=true)
            ps = count(i -> switched(r, i), 1:ncells) / ncells
            pl = count(!=(0.0), r.latch) / ncells
            @printf(io, "%.0f,%s,%.6e,%d,%.6f,%.6f,%.1f\n", t * 1e12, refresh, U, ncells, ps, pl,
                    sum(r.peak_Tl) / ncells)
            flush(io)
        end
    end
    @info "noise study written" path
end

function study_zero(; ncells=256)
    path = joinpath(OUT, "zero_start_branch_occupancy.csv")
    Us = (0.2e9, 0.3e9, 0.5e9, 0.8e9)
    cases = (("initial seed + Langevin", 1e-3, true),
             ("initial seed only", 1e-3, false),
             ("Langevin only (exact zero start)", 0.0, true))
    open(path, "w") do io
        println(io, "tau_sub_ps,case,U_J_m3,init_seed,langevin_seed,ncells,frac_negative_TM,frac_small")
        for t in (2e-12, 50e-12), (name, scale, noisy) in cases, U in Us, (is, ls) in ((1, 1), (1, 2), (2, 1))
            gd = params(; tau_sub=t)
            r = single_run(gd, U, DEVICE_FWHM; initial=:zero, stochastic=noisy, init_seed=is,
                           langevin_seed=ls, zero_scale=scale, ncells=ncells, threaded=true)
            neg = count(<(-0.5), r.m_TM_x) / ncells
            small = count(x -> abs(x) <= 0.5, r.m_TM_x) / ncells
            @printf(io, "%.0f,%s,%.6e,%d,%d,%d,%.6f,%.6f\n", t * 1e12, name, U, is, ls, ncells, neg, small)
            flush(io)
        end
    end
    @info "zero-start study written" path
end

const STUDIES = Dict("cooling" => study_cooling, "pulse" => study_pulse, "base" => study_base,
                     "latch" => study_latch, "inputs" => study_inputs, "heatcap" => study_heatcap,
                     "noise" => study_noise, "zero" => study_zero)

for name in (isempty(ARGS) ? ["cooling", "pulse", "base", "latch", "noise", "zero"] : ARGS)
    t = @elapsed STUDIES[name]()
    @info "study done" name seconds = round(t; digits=1)
end
