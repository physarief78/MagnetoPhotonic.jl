using MagnetoPhotonic
using Printf

const LAB_DIR = normpath(joinpath(@__DIR__, "..", ".."))
const PAPER_DATA_DIR = get(ENV, "PAPER_DATA_DIR", joinpath(LAB_DIR, "PaperData"))
const CONVERGENCE_DIR = joinpath(PAPER_DATA_DIR, "convergence")
mkpath(CONVERGENCE_DIR)

# Grid-convergence study for free-space 3D pulse propagation.
#
# Dense, fully-resolved ladder (all Δx well under λ/14 for the 800 nm pulse) so the study
# lands squarely in the asymptotic regime. The primary metric is REFERENCE-based: every
# resolution's trace is compared to the finest (22 nm) one, giving a clean error ∝ Δx^p
# power law with N-1 data points. (Successive-difference Cauchy is also reported, but it is
# noisy on a dense ladder because each value is a difference of neighbours.)
const DXS = (50e-9, 45e-9, 40e-9, 36e-9, 32e-9, 28e-9, 25e-9, 22e-9)
cv = run_convergence_study_3D(; dxs=DXS, L=1.0e-6, T_max=120e-15, nsample=900)

dx_ref = cv.dxs[end]
println("Δx (nm)          : ", round.(cv.dxs .* 1e9, digits=1))
println("reference L2     : ", round.(cv.reference_l2, sigdigits=4), "   (", length(cv.reference_l2), " points vs finest = ", round(dx_ref*1e9, digits=0), " nm)")
@printf("fitted order p   : %.2f   (model  L2 = K(Δx^p - Δx_ref^p);  R^2 = %.4f;  Yee ≈ 2)\n",
        cv.reference_order, cv.reference_fit_R2)
println("[legacy] Cauchy  : ", round.(cv.cauchy_l2, sigdigits=4), "   (successive-difference, noisy on a dense ladder)")
@printf("time stability   : %s   (max|e| tail/body per Δx = %s;  <=~1 => error bounded, not growing)\n",
        cv.error_stable ? "STABLE" : "CHECK", string(round.(cv.error_tail_over_body, digits=2)))

# Reference-convergence CSV: one row per resolution (excluding the finest = reference, error 0).
# `model_l2` is the fitted K(Δx^p - Δx_ref^p) for overlaying the fit line on the figure.
out = joinpath(CONVERGENCE_DIR, "convergence_dielectric.csv")
open(out, "w") do io
    println(io, "point,dx_m,dx_nm,dx_over_dxref,reference_l2,model_l2,dx_ref_m,fitted_order,fit_R2")
    for i in eachindex(cv.reference_l2)
        dx = cv.reference_dxs[i]
        model = cv.reference_fit_K * (dx^cv.reference_order - dx_ref^cv.reference_order)
        @printf(io, "%d,%.17g,%.9g,%.6g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
                i, dx, dx * 1e9, dx / dx_ref, cv.reference_l2[i], model, dx_ref,
                cv.reference_order, cv.reference_fit_R2)
    end
end

# Successive-difference (Cauchy) CSV kept for completeness / cross-check.
outc = joinpath(CONVERGENCE_DIR, "convergence_dielectric_cauchy.csv")
open(outc, "w") do io
    println(io, "pair,dx_coarse_nm,dx_fine_nm,cauchy_l2,observed_order")
    for i in eachindex(cv.cauchy_l2)
        order = i <= length(cv.orders) ? cv.orders[i] : NaN
        @printf(io, "%d,%.9g,%.9g,%.17g,%.17g\n",
                i, cv.dxs[i] * 1e9, cv.dxs[i + 1] * 1e9, cv.cauchy_l2[i], order)
    end
end

# Time-resolved error (numerical stability): |e(t)| and the running (cumulative) L2 up to t,
# for every resolution vs the finest. Bounded columns => stable propagation from 0 to T_max.
oute = joinpath(CONVERGENCE_DIR, "convergence_dielectric_error_vs_time.csv")
open(oute, "w") do io
    labels = [string(round(Int, dx * 1e9)) for dx in cv.reference_dxs]
    print(io, "time_s")
    for l in labels; print(io, ",abs_err_dx", l, "nm"); end
    for l in labels; print(io, ",run_l2_dx", l, "nm"); end
    println(io)
    for k in eachindex(cv.t_common)
        @printf(io, "%.9g", cv.t_common[k])
        for i in eachindex(cv.reference_dxs); @printf(io, ",%.9g", cv.error_abs_vs_time[i][k]); end
        for i in eachindex(cv.reference_dxs); @printf(io, ",%.9g", cv.error_running_l2[i][k]); end
        println(io)
    end
end
@info "persisted dielectric convergence results" reference=basename(out) cauchy=basename(outc) error_vs_time=basename(oute)
