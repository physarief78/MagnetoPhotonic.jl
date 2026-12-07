# Analysis of the revision campaign products (examples/revision_campaign.jl).
#
#   julia --project=. examples/revision_analysis.jl [product_dir]
#
# Reads pump_<c>.h5, replay_<c>.h5, replay_<c>_summary.csv and probe_shots.h5 from product_dir
# (default PAPER_DATA_DIR/revision_2026_12) and writes revision_summary.md and
# revision_numbers.csv there. Every value quoted in the revised manuscript comes from these files.

using HDF5
using Printf
using Statistics

const LAB_DIR_RA = normpath(joinpath(@__DIR__, "..", ".."))
const DIR_RA = isempty(ARGS) ? joinpath(get(ENV, "PAPER_DATA_DIR", joinpath(LAB_DIR_RA, "PaperData")), "revision_2026_12") :
               ARGS[1]
const FILM_T = 8e-9

const NUMBERS = Tuple{String,Float64,String}[]
num!(key, val, note="") = (push!(NUMBERS, (key, Float64(val), note)); val)

readgroup(f, g) = haskey(f, g) ? Dict(k => read(f[g][k]) for k in keys(f[g])) : Dict{String,Any}()

# ---------------------------------------------------------------- pump
"""Column (y, z) map of the absorbed fluence (mJ cm^-2) from the per-cell U_abs and film volumes."""
function column_map(geo, U)
    Vf = geo["film_volume_m3"]
    key = collect(zip(geo["j"], geo["k"]))
    cols = sort(unique(key))
    idx = Dict(c => i for (i, c) in enumerate(cols))
    E = zeros(length(cols)); V = zeros(length(cols)); y = zeros(length(cols)); z = zeros(length(cols))
    for n in eachindex(U)
        i = idx[key[n]]
        E[i] += U[n] * Vf[n]; V[i] += Vf[n]; y[i] = geo["y"][n]; z[i] = geo["z"][n]
    end
    F = E ./ (V ./ FILM_T) ./ 10.0
    return (y=y, z=z, F=F, cols=cols)
end

function pump_section(io, tag)
    path = joinpath(DIR_RA, "pump_$tag.h5")
    isfile(path) || (println(io, "pump_$tag.h5 missing\n"); return nothing)
    h5open(path, "r") do f
        geo = readgroup(f, "geometry"); pm = readgroup(f, "pump"); eb = readgroup(f, "energy_budget")
        md = readgroup(f, "metadata")
        U = pm["U_abs_J_m3"]; Vf = geo["film_volume_m3"]
        E_abs = sum(U .* Vf)
        A_film = sum(Vf) / FILM_T
        F_mean = E_abs / A_film / 10
        cm = column_map(geo, U)
        println(io, "## Pump $(uppercase(tag))\n")
        @printf(io, "- film volume %.4e m^3 (geometric 0.4 x 0.4 um x 8 nm = 1.2800e-21), %d cells, %d columns\n",
                sum(Vf), length(U), length(cm.F))
        @printf(io, "- absorbed energy %.4e J, mean absorbed fluence %.4f mJ cm^-2\n", E_abs, F_mean)
        @printf(io, "- column fluence min/median/max %.4f / %.4f / %.4f mJ cm^-2, max/mean %.3f\n",
                minimum(cm.F), median(cm.F), maximum(cm.F), maximum(cm.F) / F_mean)
        @printf(io, "- per-cell U_abs min/max %.3e / %.3e J m^-3 (film-volume weighted mean %.3e)\n",
                minimum(U), maximum(U), E_abs / sum(Vf))
        num!("pump_$(tag)_E_abs_J", E_abs)
        num!("pump_$(tag)_F_abs_mean_mJcm2", F_mean)
        num!("pump_$(tag)_F_abs_col_max_mJcm2", maximum(cm.F))
        num!("pump_$(tag)_F_abs_col_min_mJcm2", minimum(cm.F))
        num!("pump_$(tag)_U_mean_J_m3", E_abs / sum(Vf))
        if !isempty(eb)
            println(io, "\nEnergy budget (pump pulse, end of the pump window):\n")
            println(io, "| quantity | J | fraction of incident |")
            println(io, "|---|---|---|")
            Einc = eb["E_incident_J"]
            for (k, lab) in (("E_incident_J", "incident through 4 um"), ("E_back_through_4um_J", "back through 4 um"),
                             ("E_transmitted_48um_J", "transmitted past 48 um"),
                             ("E_transmitted_48um_core_J", "transmitted past 48 um, core window"),
                             ("A_dissipation_J", "absorbed in the film (pole dissipation)"),
                             ("A_flux_box_J", "absorbed, flux difference 39.5/40.5 um"),
                             ("stored_4_to_48um_J", "EM energy left in 4-48 um"),
                             ("remainder_side_losses_J", "remainder (radiated sideways)"))
                haskey(eb, k) || continue
                @printf(io, "| %s | %.4e | %.4f |\n", lab, eb[k], eb[k] / Einc)
                num!("pump_$(tag)_budget_$(k)", eb[k])
                num!("pump_$(tag)_budget_frac_$(k)", eb[k] / Einc)
            end
            println(io)
        end
        haskey(md, "pump_wall_s") && @printf(io, "pump wall time %.2f h\n\n", md["pump_wall_s"] / 3600)
        return (E_abs=E_abs, F_mean=F_mean, cm=cm)
    end
end

# ---------------------------------------------------------------- replay
function read_csv(path)
    lines = readlines(path)
    hdr = split(lines[1], ",")
    rows = [Dict(zip(hdr, split(l, ","))) for l in lines[2:end] if !isempty(strip(l))]
    return rows
end
pf(x) = parse(Float64, x)

function replay_section(io, tag)
    csv = joinpath(DIR_RA, "replay_$(tag)_summary.csv")
    isfile(csv) || (println(io, "replay_$(tag)_summary.csv missing\n"); return nothing)
    rows = read_csv(csv)
    println(io, "## Replay $(uppercase(tag))\n")
    println(io, "Fluence series (read at 500 ps):\n")
    println(io, "| pump scale | start | F_abs mJ/cm2 | switched | multidomain | switched, not multidomain | latched | small |m_x| | peak T_l K |")
    println(io, "|---|---|---|---|---|---|---|---|---|")
    for r in filter(r -> r["kind"] == "fluence", rows)
        @printf(io, "| %s | %s | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %.0f |\n", r["a"], r["b"], pf(r["F_abs_mJcm2"]),
                pf(r["switched"]), pf(r["multidomain"]), pf(r["switched_not_multidomain"]), pf(r["latched"]),
                pf(r["small_mx"]), pf(r["peak_Tl_max_K"]))
        num!("replay_$(tag)_fluence_$(r["a"])_$(r["b"])_F_abs", pf(r["F_abs_mJcm2"]))
        num!("replay_$(tag)_fluence_$(r["a"])_$(r["b"])_switched", pf(r["switched"]))
        num!("replay_$(tag)_fluence_$(r["a"])_$(r["b"])_multidomain", pf(r["multidomain"]))
    end
    wr = filter(r -> r["kind"] == "written", rows)
    if !isempty(wr)
        println(io, "\nWritten maps at the operating point (multiplier $(wr[1]["a"]) of the reference absorbed energy):\n")
        println(io, "| start | F_abs mJ/cm2 | switched | lattice >= T_C | switched, lattice < T_C | latched | small |m_x| | peak T_l K |")
        println(io, "|---|---|---|---|---|---|---|---|")
        for r in wr
            @printf(io, "| %s | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f | %.0f |\n", r["b"], pf(r["F_abs_mJcm2"]),
                    pf(r["switched"]), pf(r["multidomain"]), pf(r["switched_not_multidomain"]), pf(r["latched"]),
                    pf(r["small_mx"]), pf(r["peak_Tl_max_K"]))
            num!("replay_$(tag)_written_$(r["b"])_F_abs", pf(r["F_abs_mJcm2"]))
            num!("replay_$(tag)_written_$(r["b"])_switched", pf(r["switched"]))
            num!("replay_$(tag)_written_$(r["b"])_hot", pf(r["multidomain"]))
            num!("replay_$(tag)_written_$(r["b"])_peak_Tl_max", pf(r["peak_Tl_max_K"]))
        end
    end
    scan = filter(r -> r["kind"] == "scan", rows)
    if !isempty(scan)
        println(io, "\nSwitching curve from +M (multiplier of the reference absorbed energy):\n")
        println(io, "| multiplier | F_abs mJ/cm2 | switched | lattice >= T_C | switched, lattice < T_C | small |m_x| | peak T_l K |")
        println(io, "|---|---|---|---|---|---|---|")
        for r in scan
            @printf(io, "| %s | %.4f | %.4f | %.4f | %.4f | %.4f | %.0f |\n", r["a"], pf(r["F_abs_mJcm2"]), pf(r["switched"]),
                    pf(r["multidomain"]), pf(r["switched_not_multidomain"]), pf(r["small_mx"]), pf(r["peak_Tl_max_K"]))
            num!("replay_$(tag)_scan_$(r["a"])_switched", pf(r["switched"]))
            num!("replay_$(tag)_scan_$(r["a"])_hot", pf(r["multidomain"]))
        end
    end
    zs = filter(r -> r["kind"] == "zero_start" && r["a"] == r["b"], rows)
    if !isempty(zs)
        neg = [pf(r["neg_TM"]) for r in zs]; sml = [pf(r["small_mx"]) for r in zs]
        nonsmall = [pf(r["neg_TM"]) / max(1 - pf(r["small_mx"]), eps()) for r in zs]
        println(io, "\nZero starts, $(length(zs)) matched seeds:\n")
        @printf(io, "- negative-branch fraction %.4f +- %.4f (SD %.4f)\n", mean(neg), std(neg) / sqrt(length(neg)), std(neg))
        @printf(io, "- small |m_x| <= 0.5 fraction %.4f +- %.4f\n", mean(sml), std(sml) / sqrt(length(sml)))
        @printf(io, "- negative share of the resolved cells %.4f +- %.4f\n", mean(nonsmall), std(nonsmall) / sqrt(length(nonsmall)))
        num!("replay_$(tag)_zero_neg_mean", mean(neg)); num!("replay_$(tag)_zero_neg_sem", std(neg) / sqrt(length(neg)))
        num!("replay_$(tag)_zero_small_mean", mean(sml))
        num!("replay_$(tag)_zero_negshare_mean", mean(nonsmall))
    end
    vr = filter(r -> r["kind"] == "variant", rows)
    if !isempty(vr)
        println(io, "\nVariants at the reference pump from +M:\n")
        println(io, "| variant | switched | multidomain | latched | small |m_x| | peak T_l K |")
        println(io, "|---|---|---|---|---|---|")
        for r in vr
            @printf(io, "| %s | %.4f | %.4f | %.4f | %.4f | %.0f |\n", r["a"], pf(r["switched"]), pf(r["multidomain"]),
                    pf(r["latched"]), pf(r["small_mx"]), pf(r["peak_Tl_max_K"]))
            num!("replay_$(tag)_variant_$(replace(r["a"], " " => "_"))_switched", pf(r["switched"]))
        end
    end
    h5 = joinpath(DIR_RA, "replay_$tag.h5")
    if isfile(h5)
        h5open(h5, "r") do f
            if haskey(f, "check_15ps")
                c = readgroup(f, "check_15ps")
                println(io, "\nReplay check against the in-run 15.2 ps cool-down:\n")
                for k in ("max_abs_dm_TM_x", "max_abs_dm_RE_x", "switched_device", "switched_replay")
                    haskey(c, k) && @printf(io, "- %s = %.3e\n", k, c[k])
                end
            end
            haskey(f, "finals") && seed_separation(io, tag, f)
        end
    end
    println(io)
    return rows
end

# Cell-level agreement of the zero-start outcomes: same initial seed with a different Langevin
# seed, and the reverse. Agreement counts cells that end on the same branch (sign of m_TM_x,
# |m_TM_x| > 0.5 in both runs).
function seed_separation(io, tag, f)
    lab = read(f["finals"]["label"]); mx = read(f["finals"]["m_TM_x"])
    col(l) = (i = findfirst(==(l), lab); i === nothing ? nothing : mx[:, i])
    function agree(a, b)
        (a === nothing || b === nothing) && return NaN
        ok = (abs.(a) .> 0.5) .& (abs.(b) .> 0.5)
        return sum(sign.(a[ok]) .== sign.(b[ok])) / max(sum(ok), 1)
    end
    pairs = (("same initial seed, other Langevin seed", "zero init 1001 langevin 1001", "zero init 1001 langevin 2001"),
             ("same initial seed, other Langevin seed", "zero init 1001 langevin 1001", "zero init 1001 langevin 2002"),
             ("other initial seed, same Langevin seed", "zero init 1001 langevin 1001", "zero init 2001 langevin 1001"),
             ("other initial seed, same Langevin seed", "zero init 1001 langevin 1001", "zero init 2002 langevin 1001"),
             ("both seeds differ", "zero init 1001 langevin 1001", "zero init 1002 langevin 1002"))
    println(io, "\nZero-start branch agreement between runs (resolved cells):\n")
    for (what, a, b) in pairs
        v = agree(col(a), col(b))
        isnan(v) && continue
        @printf(io, "- %s (%s vs %s): %.4f\n", what, a, b, v)
        num!("replay_$(tag)_agree_" * replace(b, " " => "_"), v, what)
    end
    # all matched-seed pairs
    zl = filter(l -> startswith(l, "zero init") && split(l)[3] == split(l)[5], lab)
    if length(zl) >= 2
        vals = Float64[]
        for i in 1:length(zl), j in i+1:length(zl)
            push!(vals, agree(col(zl[i]), col(zl[j])))
        end
        @printf(io, "- all %d matched-seed pairs: %.4f +- %.4f (SD %.4f)\n", length(vals), mean(vals),
                std(vals) / sqrt(length(vals)), std(vals))
        num!("replay_$(tag)_agree_pairs_mean", mean(vals)); num!("replay_$(tag)_agree_pairs_sd", std(vals))
    end
end

# ---------------------------------------------------------------- probe
cplx(v) = complex(v[1], v[2])
stokes2(Ey, Ez) = 2 * real(Ez * conj(Ey)) / (abs2(Ey) + abs2(Ez))

function shot_table(f)
    out = Dict{String,Dict{String,Any}}()
    for label in keys(f)
        g = f[label]
        for key in keys(g)
            d = Dict(k => read(g[key][k]) for k in keys(g[key]))
            out["$label/$key"] = d
        end
    end
    return out
end

function probe_section(io)
    path = joinpath(DIR_RA, "probe_shots.h5")
    isfile(path) || (println(io, "probe_shots.h5 missing\n"); return nothing)
    S = h5open(shot_table, path, "r")
    println(io, "## Probe shots (532 nm)\n")
    println(io, "| shot | readout | T | R | A | Faraday rot | Faraday ell | Kerr rot | Kerr ell | S2/S0 trans | S2/S0 refl |")
    println(io, "|---|---|---|---|---|---|---|---|---|---|---|")
    sig = Dict{String,NamedTuple}()
    for k in sort(collect(keys(S)))
        d = S[k]
        haskey(d, "T") || continue
        st = haskey(d, "jones_faraday_Ey_re_im") ? stokes2(cplx(d["jones_faraday_Ey_re_im"]), cplx(d["jones_faraday_Ez_re_im"])) : NaN
        sr = haskey(d, "jones_kerr_reflected_Ey_re_im") ?
             stokes2(cplx(d["jones_kerr_reflected_Ey_re_im"]), cplx(d["jones_kerr_reflected_Ez_re_im"])) : NaN
        label, ro = split(k, "/")
        @printf(io, "| %s | %s | %.5f | %.5f | %.5f | %.5f | %.5f | %.5f | %.5f | %.6f | %.6f |\n", label, ro,
                d["T"], d["R"], d["A"], d["theta_faraday_deg"], d["ellipticity_faraday_deg"],
                d["theta_kerr_reflected_deg"], d["ellipticity_kerr_reflected_deg"], st, sr)
        sig[k] = (T=d["T"], R=d["R"], A=d["A"], F=d["theta_faraday_deg"], Fe=d["ellipticity_faraday_deg"],
                  K=d["theta_kerr_reflected_deg"], Ke=d["ellipticity_kerr_reflected_deg"], st=st, sr=sr)
    end
    println(io)
    # numerical spread: same state, other readout planes or the longer window
    println(io, "Numerical spread for the same state (readout shift main->shift, window 0.6->0.75 ps):\n")
    println(io, "| shot | compare | dT | dR | dFaraday deg | dKerr deg | dS2/S0 trans | dS2/S0 refl |")
    println(io, "|---|---|---|---|---|---|---|---|")
    spreadF = Float64[]; spreadK = Float64[]
    for k in keys(sig)
        label, ro = split(k, "/")
        ro == "main_1" || continue
        for other in ("shift_1", "main_2")
            k2 = "$label/$other"
            haskey(sig, k2) || continue
            a = sig[k]; b = sig[k2]
            @printf(io, "| %s | main_1 vs %s | %.2e | %.2e | %.5f | %.5f | %.2e | %.2e |\n", label, other,
                    b.T - a.T, b.R - a.R, b.F - a.F, b.K - a.K, b.st - a.st, b.sr - a.sr)
            label == "reference" || (push!(spreadF, abs(b.F - a.F)); push!(spreadK, abs(b.K - a.K)))
        end
    end
    if !isempty(spreadF)
        @printf(io, "\nmax |dFaraday| %.5f deg, max |dKerr| %.5f deg over the magnetic shots\n", maximum(spreadF), maximum(spreadK))
        num!("probe_spread_faraday_max_deg", maximum(spreadF)); num!("probe_spread_kerr_max_deg", maximum(spreadK))
    end
    # contrasts
    println(io, "\nContrasts (main readout, 0.6 ps window):\n")
    println(io, "| pair | dT | dR | dA | dFaraday deg | dKerr deg | dS2/S0 trans | dS2/S0 refl |")
    println(io, "|---|---|---|---|---|---|---|---|")
    pairs = (("written_down", "written_up"), ("uniform_minus", "uniform_plus"), ("uniform_zero", "uniform_plus"),
             ("texture_seed1001", "texture_seed1001_reversed"), ("texture_seed1002", "texture_seed1002_reversed"),
             ("texture_seed1001", "uniform_plus"), ("written_up_eypump", "written_up"))
    for (a, b) in pairs
        ka = "$a/main_1"; kb = "$b/main_1"
        (haskey(sig, ka) && haskey(sig, kb)) || continue
        x = sig[ka]; y = sig[kb]
        @printf(io, "| %s - %s | %.5f | %.5f | %.5f | %.5f | %.5f | %.6f | %.6f |\n", a, b, x.T - y.T, x.R - y.R,
                x.A - y.A, x.F - y.F, x.K - y.K, x.st - y.st, x.sr - y.sr)
        num!("contrast_$(a)_minus_$(b)_faraday_deg", x.F - y.F)
        num!("contrast_$(a)_minus_$(b)_kerr_deg", x.K - y.K)
        num!("contrast_$(a)_minus_$(b)_S2S0_trans", x.st - y.st)
        num!("contrast_$(a)_minus_$(b)_S2S0_refl", x.sr - y.sr)
        num!("contrast_$(a)_minus_$(b)_dT", x.T - y.T)
        num!("contrast_$(a)_minus_$(b)_dR", x.R - y.R)
        num!("contrast_$(a)_minus_$(b)_dA", x.A - y.A)
    end
    # T/R/A range over the magnetic states
    ks = [k for k in keys(sig) if endswith(k, "/main_1") && !startswith(k, "reference")]
    if length(ks) >= 2
        for q in (:T, :R, :A)
            v = [getproperty(sig[k], q) for k in ks]
            @printf(io, "\nrange of %s over %d magnetic states: %.5f", q, length(v), maximum(v) - minimum(v))
            num!("probe_range_$(q)", maximum(v) - minimum(v))
        end
        println(io)
    end
    println(io)
    return sig
end

# ---------------------------------------------------------------- readout (detector signals)
# z = s2 + i s3 (section 2.6 of the manuscript) of the transmitted (post-plane) and the reflected
# (pre-plane minus reference) Jones vectors. Background b = [z(+M) + z(-M)]/2 at the same readout;
# every quoted signal is z - b or a difference of two states. The TE- and TM-like modes of the
# guide have different effective indices, so between the two plane pairs a guided signal turns by
# a common phase and keeps its magnitude. Uncertainty of a signal q at the main planes:
#   plane   | |q(shift)| - |q(main)| |
#   window  relative 0.6 -> 0.75 ps change of the difference of the written maps x |q|
#   weight  largest change of q under the two alternative weights, both even in y (core indicator,
#           even part of the reference |Ez|); the not-even reference |Ez| is reported as a check only
#   mesh    MESH_REL_RA x |q|  (largest relative odd-part change in probe_refinement.csv)
const MESH_REL_RA = Dict("T" => 0.13, "R" => 0.04)
stokes_z(jy, jz) = 2 * jy * conj(jz) / (abs2(jy) + abs2(jz))
const NANZ = complex(NaN, NaN)

function z_inrun(f)
    Z = Dict{Tuple{String,String,String},ComplexF64}()
    for label in keys(f), key in keys(f[label])
        g = f[label][key]
        haskey(g, "jones_faraday_Ey_re_im") || continue
        cj(n) = (v = read(g[n]); complex(v[1], v[2]))
        Z[(label, key, "T")] = stokes_z(cj("jones_faraday_Ey_re_im"), cj("jones_faraday_Ez_re_im"))
        jy, jz = cj("jones_kerr_reflected_Ey_re_im"), cj("jones_kerr_reflected_Ez_re_im")
        (isfinite(jy) && isfinite(jz)) && (Z[(label, key, "R")] = stokes_z(jy, jz))
    end
    return Z
end

planefield(g, n) = complex.(read(g[n * "_re"]), read(g[n * "_im"]))

"z recomputed from the stored centre-bin planes; weight(key, :pre | :post) gives w(y, z)."
function z_reproject(f, weight, area)
    Z = Dict{Tuple{String,String,String},ComplexF64}()
    haskey(f, "reference") || return Z
    proj(F, w) = sum(w .* F .* area)
    for label in keys(f), key in keys(f[label])
        g = f[label][key]
        (haskey(g, "plane_Ez_post_re") && haskey(f["reference"], key)) || continue
        r = f["reference"][key]
        wpost, wpre = weight(key, :post), weight(key, :pre)
        Z[(label, key, "T")] = stokes_z(proj(planefield(g, "plane_Ey_post"), wpost),
                                        proj(planefield(g, "plane_Ez_post"), wpost))
        label == "reference" && continue
        jy = proj(planefield(g, "plane_Ey_pre"), wpre) - proj(planefield(r, "plane_Ey_pre"), wpre)
        jz = proj(planefield(g, "plane_Ez_pre"), wpre) - proj(planefield(r, "plane_Ez_pre"), wpre)
        Z[(label, key, "R")] = stokes_z(jy, jz)
    end
    return Z
end

const READOUT_STATES = ["uniform_plus", "written_up", "written_up_eypump", "texture_seed1001",
                        "texture_seed1001_reversed", "texture_seed1002", "texture_seed1002_reversed",
                        "uniform_zero", "written_down", "uniform_minus"]

"Background-free signals and contrasts at one readout key."
function readout_quantities(Z, key)
    z(l, ch) = get(Z, (l, key, ch), NANZ)
    out = Tuple{String,String,ComplexF64}[]
    for ch in ("T", "R")
        zp, zm = z("uniform_plus", ch), z("uniform_minus", ch)
        b = (zp + zm) / 2
        for l in READOUT_STATES
            push!(out, ("state " * l, ch, z(l, ch) - b))
        end
        wu, wd = z("written_up", ch), z("written_down", ch)
        push!(out, ("odd part of the uniform pair", ch, (zp - zm) / 2))
        push!(out, ("mirror sum of the written maps", ch, wu + wd - 2b))
        push!(out, ("difference of the written maps", ch, wu - wd))
        push!(out, ("write signal from +M", ch, wu - zp))
        push!(out, ("write signal from -M", ch, wd - zm))
        push!(out, ("write signal from +M by the Ey pump", ch, z("written_up_eypump", ch) - zp))
        for s in ("1001", "1002")
            push!(out, ("reversal sum of zero start $s", ch,
                        z("texture_seed$s", ch) + z("texture_seed$(s)_reversed", ch) - 2b))
        end
    end
    return out
end

function readout_section(io)
    path = joinpath(DIR_RA, "probe_shots.h5")
    gpath = joinpath(DIR_RA, "probe_plane_grid.h5")
    isfile(path) || return nothing
    Z, alt = h5open(path, "r") do f
        Zin = z_inrun(f)
        alt = Dict{String,Any}()
        if isfile(gpath)
            G = h5open(gpath, "r") do g
                Dict(k => read(g[k]) for k in ("y_m", "z_m", "dy_m", "dz_m", "readout_weight"))
            end
            area = G["dy_m"] .* G["dz_m"]'
            core = Float64.((abs.(G["y_m"]) .<= 0.2e-6) .* (0.0 .<= G["z_m"]' .<= 0.4e-6))
            # The detector is a filter for the modes that are even in y (the probe also fills the odd
            # modes of the multimode guide), so every alternative weight is even in y. The magnitude
            # of the reference Ez itself is not: it holds the odd modes and is used only as a check.
            evenpart(E) = (E .+ reverse(E; dims=1)) ./ 2   # dims 1 = y, symmetric grid
            refmag = Dict{Tuple{String,Symbol},Matrix{Float64}}()
            refraw = Dict{Tuple{String,Symbol},Matrix{Float64}}()
            for key in keys(f["reference"])
                r = f["reference"][key]
                haskey(r, "plane_Ez_post_re") || continue
                for (p, n) in ((:post, "plane_Ez_post"), (:pre, "plane_Ez_pre"))
                    refmag[(key, p)] = abs.(evenpart(planefield(r, n)))
                    refraw[(key, p)] = abs.(planefield(r, n))
                end
            end
            alt["cos (in-run weight)"] = z_reproject(f, (k, p) -> G["readout_weight"], area)
            alt["core indicator"] = z_reproject(f, (k, p) -> core, area)
            isempty(refmag) || (alt["reference |Ez|, even part"] = z_reproject(f, (k, p) -> refmag[(k, p)], area))
            isempty(refraw) || (alt["check: reference |Ez|, not even"] = z_reproject(f, (k, p) -> refraw[(k, p)], area))
        end
        (Zin, alt)
    end
    println(io, "## Detector signals (z = s2 + i s3, background-free, x 1e-3)\n")
    # check: re-projection with the in-run weight reproduces the in-run Jones signals
    if haskey(alt, "cos (in-run weight)")
        d = [abs(v - Z[k]) for (k, v) in alt["cos (in-run weight)"] if haskey(Z, k) && isfinite(v - Z[k])]
        isempty(d) || @printf(io, "re-projection check: max |z_reproj - z_inrun| = %.2e over %d signals\n\n",
                              maximum(d), length(d))
    end
    main = readout_quantities(Z, "main_1")
    shift = Dict((q, ch) => v for (q, ch, v) in readout_quantities(Z, "shift_1"))
    # window: only the reference and the written maps are read again at 0.75 ps. The film states
    # share their non-magnetic optics, so the window shifts their raw signals alike and the shift
    # cancels in every background-free signal. The relative change of the difference of the
    # written maps, the one film quantity read at both times, is applied to every signal.
    relwin = Dict{String,Float64}()
    for ch in ("T", "R")
        d1 = get(Z, ("written_up", "main_1", ch), NANZ) - get(Z, ("written_down", "main_1", ch), NANZ)
        d2 = get(Z, ("written_up", "main_2", ch), NANZ) - get(Z, ("written_down", "main_2", ch), NANZ)
        relwin[ch] = (isfinite(d1) && isfinite(d2)) ? abs(d2 - d1) / abs(d1) : 0.0
        @printf(io, "window: relative change of the difference of the written maps (%s), 0.6 -> 0.75 ps: %.4f\n",
                ch, relwin[ch])
    end
    println(io)
    altq = Dict(name => Dict((q, ch) => v for (q, ch, v) in readout_quantities(Zw, "main_1"))
                for (name, Zw) in alt if name != "cos (in-run weight)" && !startswith(name, "check"))
    chk = haskey(alt, "check: reference |Ez|, not even") ?
          Dict((q, ch) => v for (q, ch, v) in readout_quantities(alt["check: reference |Ez|, not even"], "main_1")) :
          Dict{Tuple{String,String},ComplexF64}()
    println(io, "| quantity | ch | s2 | s3 | abs | turn to shift planes (deg) | u plane | u window | u weight | u mesh | u total | check: not-even weight |")
    println(io, "|---|---|---|---|---|---|---|---|---|---|---|---|")
    rows = String[]
    for (q, ch, v) in main
        occursin(',', q) && error("readout quantity names go into a CSV without quotes: $q")
        isfinite(v) || continue
        vs = get(shift, (q, ch), NANZ)
        uplane = isfinite(vs) ? abs(abs(vs) - abs(v)) : NaN
        turn = isfinite(vs) ? rad2deg(angle(vs / v)) : NaN
        uwin = relwin[ch] * abs(v)
        uw = 0.0
        for (_, A) in altq
            va = get(A, (q, ch), NANZ)
            isfinite(va) && (uw = max(uw, abs(va - v)))
        end
        umesh = MESH_REL_RA[ch] * abs(v)
        utot = (isfinite(uplane) ? uplane : 0.0) + uwin + uw + umesh
        vc = get(chk, (q, ch), NANZ)
        ucheck = isfinite(vc) ? abs(vc - v) : NaN
        @printf(io, "| %s | %s | %+.4f | %+.4f | %.4f | %+.1f | %.4f | %.4f | %.4f | %.4f | %.4f | %.4f |\n", q, ch,
                1e3 * real(v), 1e3 * imag(v), 1e3 * abs(v), turn, 1e3 * uplane, 1e3 * uwin, 1e3 * uw, 1e3 * umesh,
                1e3 * utot, 1e3 * ucheck)
        key = replace(lowercase(q), r"[^a-z0-9]+" => "_") * "_" * ch
        num!("readout_" * key * "_s2", real(v)); num!("readout_" * key * "_s3", imag(v))
        num!("readout_" * key * "_abs", abs(v)); num!("readout_" * key * "_u", utot)
        push!(rows, @sprintf("%s,%s,%.9e,%.9e,%.9e,%.9e,%.9e,%.9e,%.9e,%.9e,%.3f,%.9e", q, ch, real(v), imag(v), abs(v),
                             uplane, uwin, uw, umesh, utot, turn, ucheck))
    end
    open(joinpath(DIR_RA, "readout_signals.csv"), "w") do f
        println(f, "quantity,channel,s2,s3,abs,u_plane,u_window,u_weight,u_mesh,u_total,turn_to_shift_deg,u_check_noneven_weight")
        foreach(r -> println(f, r), rows)
    end
    # bare-guide polarization between the plane pairs (turn of the geometric part)
    for (k1, k2) in (("main_1", "shift_1"),)
        a, b = get(Z, ("reference", k1, "T"), NANZ), get(Z, ("reference", k2, "T"), NANZ)
        isfinite(a) && isfinite(b) && @printf(io, "\nbare guide, transmission: |z| %.4f (main) %.4f (shift), turn %+.1f deg\n",
                                              abs(a), abs(b), rad2deg(angle(b / a)))
    end
    println(io)
    return Z
end

function main()
    io = IOBuffer()
    println(io, "# Revision campaign summary\n")
    println(io, "Products: `$(DIR_RA)`\n")
    for tag in ("ez", "ey")
        pump_section(io, tag)
        replay_section(io, tag)
    end
    probe_section(io)
    readout_section(io)
    md = joinpath(DIR_RA, "revision_summary.md")
    write(md, take!(io))
    open(joinpath(DIR_RA, "revision_numbers.csv"), "w") do f
        println(f, "key,value,note")
        for (k, v, n) in NUMBERS
            println(f, "$k,$(repr(v)),$n")
        end
    end
    println(read(md, String))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
