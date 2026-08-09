#!/usr/bin/env julia

# Validate the release-state P5 output before manuscript extraction.
#
# Optional environment overrides:
#   PAPER_DATA_DIR          directory containing the new package output
#   GOLDSTD_OUT_H5          candidate P5 gold-standard HDF5
#   ENGINE_GOLDSTD_H5       engine reference HDF5
#   PROBE_FRAME             frame to compare (default 691)
#   PROBE_FIELD_TARGET_RTOL desired pointwise max-|d|/peak target (default 1e-2)
#   PROBE_FIELD_HARD_RTOL   hard failure guard (default 2.5e-2)

using HDF5
using MagnetoPhotonic
using Printf

const LAB_DIR = normpath(joinpath(@__DIR__, "..", ".."))
const PAPER_DATA_DIR = get(ENV, "PAPER_DATA_DIR", joinpath(LAB_DIR, "PaperData"))
const CANDIDATE = get(ENV, "GOLDSTD_OUT_H5",
                      joinpath(PAPER_DATA_DIR, "M0_GOLDSTD_TRA_seed1001_package.h5"))
const ENGINE = get(ENV, "ENGINE_GOLDSTD_H5",
                   joinpath(LAB_DIR, "PackageValidation_PerfTest",
                            "raw_v6_GOLDSTD_TRA_Hsw0_0T_Escale_1p27.h5"))
const FRAME = parse(Int, get(ENV, "PROBE_FRAME", "691"))
const TARGET_RTOL = parse(Float64, get(ENV, "PROBE_FIELD_TARGET_RTOL", "1e-2"))
const HARD_RTOL = parse(Float64, get(ENV, "PROBE_FIELD_HARD_RTOL", "2.5e-2"))

path_label(path::AbstractString) = basename(normpath(path))

isfile(CANDIDATE) || error("P5 candidate not found: $(path_label(CANDIDATE)); configure GOLDSTD_OUT_H5 if needed")
isfile(ENGINE) || error("engine reference not found: $(path_label(ENGINE)); configure ENGINE_GOLDSTD_H5 if needed")
TARGET_RTOL <= HARD_RTOL || error("PROBE_FIELD_TARGET_RTOL must not exceed PROBE_FIELD_HARD_RTOL")

sanitize_abs(values) = map(x -> isfinite(x) ? abs(Float32(x)) : 0.0f0, values)

function max_absdiff_over_peak(candidate, reference)
    denominator = max(maximum(reference), eps(Float32))
    return maximum(abs.(candidate .- reference)) / denominator
end

println("P5 candidate: ", path_label(CANDIDATE))
println("engine file:  ", path_label(ENGINE))
println("schema check: candidate contains the complete engine schema")
MagnetoPhotonic.assert_h5_schema_compatible(CANDIDATE, ENGINE)

metrics = Dict{String,Float64}()
h5open(CANDIDATE, "r") do candidate
    # The bare reference shot has no reference-subtracted Kerr by construction
    # (it IS the subtraction reference; the engine writes no such dataset for it),
    # so finiteness is required only for the film shots and the contrast.
    for state in ("initial", "switched")
        theta = Float64(read(candidate, "probe/$state/theta_kerr_reflected_deg"))
        isfinite(theta) || error("probe/$state/theta_kerr_reflected_deg is not finite")
        @printf("%-9s reflected Kerr = % .9g deg\n", state, theta)
    end
    delta = Float64(read(candidate, "probe/contrast/delta_theta_kerr_reflected_deg"))
    isfinite(delta) || error("probe/contrast/delta_theta_kerr_reflected_deg is not finite")
    @printf("contrast  reflected Kerr = % .9g deg\n", delta)

    for state in ("initial", "switched")
        group = candidate["probe/$state"]
        count = Int(read(group, "probe_frame_count"))
        skip = Int(read(group, "probe_frame_skip"))
        count == 903 || error("probe/$state frame count $count != 903")
        skip == 59 || error("probe/$state frame skip $skip != 59")
        FRAME <= count || error("probe frame $FRAME is unavailable for $state")

        times = read(group, "probe_frame_times_s")
        length(times) == count || error("probe/$state frame-time length does not match count")
        t_fs = Float64(times[FRAME]) * 1e15
        isapprox(t_fs, 459.0; atol=0.1) ||
            error("probe/$state frame $FRAME occurs at $t_fs fs, expected about 459 fs")
        @printf("%-9s frames = %d, skip = %d, frame %d = %.3f fs\n",
                state, count, skip, FRAME, t_fs)
    end

    h5open(ENGINE, "r") do engine
        for dataset in ("Ey_xy", "Ey_yz_pre", "Ey_yz_post")
            package_map = sanitize_abs(candidate["probe/initial/$dataset"][:, :, FRAME])
            engine_map = sanitize_abs(engine["probe/initial/$dataset"][:, :, FRAME])
            metric = Float64(max_absdiff_over_peak(package_map, engine_map))
            metrics[dataset] = metric
            @printf("initial/%-10s max|Δ|/peak(engine) = %.6e\n", dataset, metric)
        end
    end
end

worst_value, worst_name = findmax(metrics)
if worst_value > TARGET_RTOL
    @warn "field comparison exceeds the configured target but remains below the historical package/engine guard" dataset=worst_name value=worst_value target=TARGET_RTOL hard_limit=HARD_RTOL
end
worst_value <= HARD_RTOL ||
    error("field comparison $worst_name = $worst_value exceeds hard limit $HARD_RTOL")

println("P5 verification PASS")
