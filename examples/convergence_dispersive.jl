using MagnetoPhotonic
using Printf

const LAB_DIR = normpath(joinpath(@__DIR__, "..", ".."))
const PAPER_DATA_DIR = get(ENV, "PAPER_DATA_DIR", joinpath(LAB_DIR, "PaperData"))
const CONVERGENCE_DIR = joinpath(PAPER_DATA_DIR, "convergence")
mkpath(CONVERGENCE_DIR)

# Convergence study in a uniform transparent Lorentz dielectric + transmitted-spectrum readout.
# Dense, fully-resolved ladder + reference-based error (each Δx vs the finest 22 nm trace)
# fitted to the physical model  L2 = K(Δx^p - Δx_ref^p)  to recover the scheme order.
const DXS = (50e-9, 45e-9, 40e-9, 36e-9, 32e-9, 28e-9, 25e-9, 22e-9)
cv = run_convergence_study_3D_dispersive(; dxs=DXS, L=1.0e-6, T_max=120e-15, nsample=900)

dx_ref = cv.dxs[end]
peak_THz = cv.spectrum.freq[argmax(cv.spectrum.amplitude)] / 1e12
println("Δx (nm)          : ", round.(cv.dxs .* 1e9, digits=1))
println("reference L2     : ", round.(cv.reference_l2, sigdigits=4), "   (", length(cv.reference_l2), " points vs finest = ", round(dx_ref*1e9, digits=0), " nm)")
@printf("fitted order p   : %.2f   (model  L2 = K(Δx^p - Δx_ref^p);  R^2 = %.4f;  Yee ≈ 2)\n",
        cv.reference_order, cv.reference_fit_R2)
println("[legacy] Cauchy  : ", round.(cv.cauchy_l2, sigdigits=4), "   (successive-difference, noisy on a dense ladder)")
@printf("time stability   : %s   (max|e| tail/body per Δx = %s;  <=~1 => error bounded, not growing)\n",
        cv.error_stable ? "STABLE" : "CHECK", string(round.(cv.error_tail_over_body, digits=2)))
println("spectral peak    : ", round(peak_THz, digits=1), " THz  (source ≈ 375 THz)")

out = joinpath(CONVERGENCE_DIR, "convergence_dispersive.csv")
open(out, "w") do io
    println(io, "point,dx_m,dx_nm,dx_over_dxref,reference_l2,model_l2,dx_ref_m,fitted_order,fit_R2,spectral_peak_THz")
    for i in eachindex(cv.reference_l2)
        dx = cv.reference_dxs[i]
        model = cv.reference_fit_K * (dx^cv.reference_order - dx_ref^cv.reference_order)
        @printf(io, "%d,%.17g,%.9g,%.6g,%.17g,%.17g,%.17g,%.17g,%.17g,%.17g\n",
                i, dx, dx * 1e9, dx / dx_ref, cv.reference_l2[i], model, dx_ref,
                cv.reference_order, cv.reference_fit_R2, peak_THz)
    end
end

# Time-resolved error (numerical stability): |e(t)| and running (cumulative) L2 up to t.
oute = joinpath(CONVERGENCE_DIR, "convergence_dispersive_error_vs_time.csv")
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
@info "persisted dispersive convergence results" reference=basename(out) error_vs_time=basename(oute)
