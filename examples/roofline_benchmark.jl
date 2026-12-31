# Stop 7.3 flagship example: STREAM bandwidth and Roofline analysis across 3D YeeFDTD,
# 3D matrix-free NodalDGTD (polynomial degrees 3 and 4), and 3D HybridFDTD_DGTD.
#
# Usage:
#   julia --project=. examples/roofline_benchmark.jl            # CPU
#   julia --project=<cuda-env> examples/roofline_benchmark.jl cuda

using MagnetoPhotonic
using Printf

const USE_CUDA = any(a -> lowercase(a) in ("cuda", "gpu"), ARGS)
if USE_CUDA
    using CUDA
    CUDA.allowscalar(false)
    const BACKEND = CUDABackend()
else
    const BACKEND = MagnetoPhotonic.KernelAbstractions.CPU()
end

function build_box_mesh_3d(size_m::NTuple{3,Float64}, n::NTuple{3,Int})
    nx, ny, nz = n
    points = [(size_m[1] * i / nx, size_m[2] * j / ny, size_m[3] * k / nz)
              for k in 0:nz for j in 0:ny for i in 0:nx]
    id(i, j, k) = (k * (ny + 1) + j) * (nx + 1) + i + 1
    tets = NTuple{4,Int}[]
    sizehint!(tets, 6 * nx * ny * nz)
    for k in 0:nz-1, j in 0:ny-1, i in 0:nx-1
        v000 = id(i, j, k);     v100 = id(i + 1, j, k)
        v010 = id(i, j + 1, k); v110 = id(i + 1, j + 1, k)
        v001 = id(i, j, k + 1); v101 = id(i + 1, j, k + 1)
        v011 = id(i, j + 1, k + 1); v111 = id(i + 1, j + 1, k + 1)
        push!(tets,
              (v000, v100, v110, v111), (v000, v100, v101, v111),
              (v000, v010, v110, v111), (v000, v010, v011, v111),
              (v000, v001, v101, v111), (v000, v001, v011, v111))
    end
    return TetrahedronMesh(points, tets)
end

function main()
    println("=== MagnetoPhotonic.jl Roofline Benchmark ===")
    println("Backend: ", USE_CUDA ? "CUDA" : "CPU ($(Threads.nthreads()) threads)")

    # 1. Empirical STREAM memory bandwidth
    stream_n = USE_CUDA ? 16_777_216 : 4_194_304
    sb32 = stream_bandwidth(BACKEND, Float32; n = stream_n)
    sb64 = stream_bandwidth(BACKEND, Float64; n = stream_n)
    @printf("\nSTREAM Float32: Copy %6.2f GB/s | Triad %6.2f GB/s\n", sb32.copy_gbs, sb32.triad_gbs)
    @printf("STREAM Float64: Copy %6.2f GB/s | Triad %6.2f GB/s\n\n", sb64.copy_gbs, sb64.triad_gbs)

    # 2. 3D Yee FDTD (periodic bulk and CPML open domain)
    n_yee = USE_CUDA ? 128 : 64
    dx = 20e-9
    L_yee = (n_yee * dx, n_yee * dx, n_yee * dx)
    sc_yee = Scene(; size = L_yee)
    m_yee_bulk = MaxwellModel(sc_yee; terms = (LinearMaxwell(),), boundaries = (Periodic(:x, :y, :z),))
    m_yee_cpml = MaxwellModel(sc_yee; terms = (LinearMaxwell(),), boundaries = (CPML(; thickness = 8 * dx),))

    for (label, model, prec) in (
            ("3D Yee $(n_yee)^3 bulk (MixedPrecision)",   m_yee_bulk, MixedPrecision()),
            ("3D Yee $(n_yee)^3 CPML (MixedPrecision)",   m_yee_cpml, MixedPrecision()),
            ("3D Yee $(n_yee)^3 CPML (Float64Precision)", m_yee_cpml, Float64Precision()))
        ws = discretize(model, YeeFDTD(; dx); backend = BACKEND, precision = prec, verbose = false)
        r = roofline_report(ws; measure_peak = USE_CUDA)
        println("--- ", label, " ---")
        println(r, "\n")
    end

    # 3. 3D Matrix-Free Nodal DGTD (degrees 3 and 4)
    L_dg = (2.4e-6, 2.4e-6, 2.4e-6)
    sc_dg = Scene(; size = L_dg)
    m_dg = MaxwellModel(sc_dg; terms = (LinearMaxwell(),), boundaries = (Periodic(:x, :y, :z),))
    n3 = USE_CUDA ? (16, 16, 16) : (8, 8, 8)
    n4 = USE_CUDA ? (12, 12, 12) : (6, 6, 6)
    for (label, n_box, deg, prec) in (
            ("3D DGTD N=3 straight (MixedPrecision)",   n3, 3, MixedPrecision()),
            ("3D DGTD N=4 straight (MixedPrecision)",   n4, 4, MixedPrecision()),
            ("3D DGTD N=3 straight (Float64Precision)", n3, 3, Float64Precision()))
        mesh = build_box_mesh_3d(L_dg, n_box)
        ws = discretize(m_dg, NodalDGTD(; mesh, degree = deg); backend = BACKEND, precision = prec, verbose = false)
        r = roofline_report(ws; measure_peak = USE_CUDA)
        println("--- ", label, " ---")
        println(r, "\n")
    end

    # 4. 3D Hybrid Yee FDTD – Nodal DGTD
    dx_h = 40e-9
    L_h = (3.2e-6, 3.2e-6, 3.2e-6)
    sc_h = Scene(; size = L_h)
    box_lo, box_hi = L_h .* 0.375, L_h .* 0.625
    add!(sc_h, Box(Medium("glass"; eps_inf = 2.25); from = L_h .* 0.4375, to = L_h .* 0.5625))
    mesh_h = build_box_mesh_3d(box_hi .- box_lo, USE_CUDA ? (8, 8, 8) : (4, 4, 4))
    m_h = MaxwellModel(sc_h; terms = (LinearMaxwell(),), boundaries = (CPML(; thickness = 6 * dx_h),))
    s_h = HybridFDTD_DGTD(; yee = YeeFDTD(; dx = dx_h), dg = NodalDGTD(; mesh = mesh_h, degree = 3), box = (box_lo, box_hi))
    ws_h = discretize(m_h, s_h; backend = BACKEND, precision = MixedPrecision(), verbose = false)
    r_h = roofline_report(ws_h; measure_peak = USE_CUDA)
    println("--- 3D HybridFDTD_DGTD (MixedPrecision) ---")
    println(r_h)
end

main()
