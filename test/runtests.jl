using MagnetoPhotonic
using Test

const MP = MagnetoPhotonic

include("reference/slab_rt.jl")
include("reference/cylinder.jl")
include("reference/layer_waves.jl")
include("reference/guide.jl")
include("reference/layered_guide.jl")
include("reference/stack_modes.jl")
include("reference/sphere.jl")
include("setup.jl")
include("toy_electron_heat.jl")
include("dg_meshes.jl")
include("dg_meshes3d.jl")
include("dg_models.jl")
include("oblique_models.jl")
include("magnet_models.jl")
include("design_models.jl")
include("switching_models.jl")
include("spin_models.jl")
include("hybrid_models.jl")

# The suite in parts. Without arguments all of them run, with `Pkg.test("MagnetoPhotonic"; test_args = ["steps", "quality"])` these two. On GitHub
# each part has a job of its own.
const PARTS = (
    yee = (
        "units.jl",
        "protocol.jl",
        "vacuum.jl",            # check 1: 1D vacuum at courant 1
        "eigenmodes.jl",        # check 1.1-A: exact 2D and 3D eigenmodes
        "slab.jl",              # check 2: dx² convergence of a Drude slab
        "equivalence.jl",       # check 1.1-B: 2D and 3D films give the 1D fields
        "permutation.jl",       # checks 3 and 1.1-D: the order of shapes does not matter
        "ledger.jl",            # checks 4 and 1.1-C: energy ledgers in 1D and 3D
        "cpml.jl",              # check 1.1-E: absorbing layers
        "open_ledger.jl",       # check 1.1-F: energy ledgers of boxes in open domains
        "subpixel.jl",          # check 1.2-A: anisotropic subpixel smoothing
        "total_field_box.jl",   # checks 2.4-A to 2.4-C: total-field box and box flux on the Yee grid
        "precision.jl",         # check 5: mixed precision
        "unitful.jl",           # check 6: Unitful inputs
    ),
    dg = (
        "dgtd.jl",              # checks 2.1-A to 2.1-G: nodal DGTD on triangles
        "dgtd3d.jl",            # checks 2.2-A to 2.2-G: nodal DGTD on tetrahedra
        "dg_monitors.jl",       # checks 2.4-D to 2.4-H: periodic axes, fluxes, dipoles and ledgers on DG meshes
    ),
    films = (
        "dg_films.jl",          # checks 3.1-A to 3.1-I: thin films and magnetized media on DG meshes
        "film_validation.jl",
    ),
    ports = (
        "dg_ports.jl",          # checks 3.2-A to 3.2-I: guided modes, mode sources and ports on DG meshes
        "dg_safety.jl",
    ),
    waves = (
        "layer_media.jl",       # check 3.3-A: absorbing layers in a medium
        "incident_waves.jl",    # checks 3.3-B to 3.3-E: waves in any direction from a HuygensSurfaceSource
        "bloch.jl",             # checks 3.3-F to 3.3-I: Bloch-periodic boundaries
        "far_field.jl",         # checks 3.3-J to 3.3-M: far fields and diffraction orders
    ),
    magnets = (
        "magnetic_media.jl",    # checks 4.1-A to 4.1-C: magnetized media on the Yee grid
        "magnet.jl",            # checks 4.1-D to 4.1-I: heat and magnetization of a ferrimagnet
        "ferromagnet.jl",       # checks 4.2-A to 4.2-I: the magnetization of a ferromagnet
        "inverse_faraday.jl",   # checks 4.2-J to 4.2-M: the inverse Faraday effect
        "yee_ports.jl",         # checks 4.1-J to 4.1-P: guided modes, mode sources and ports on Yee grids
        "whole_cells.jl",       # check 4.1-Q: curved metals from whole cells of a Yee grid
        "polygons.jl",          # check 4.1-R: polygons and guides along a path
    ),
    steps = (
        "dg_local_steps.jl",    # checks 5.1-A to 5.1-J: local time steps on DG meshes
    ),
    refinement = (
        "dg_refinement.jl",     # checks 5.2-A to 5.2-H: meshes that follow the fields
        "dg_cfs.jl",
        "dg_cfs_bias.jl",
    ),
    design = (
        "design.jl",            # checks 6.1-A to 6.1-H: design regions, reciprocity and gradients
    ),
    shapes = (
        "shape_design.jl",      # checks 6.2-A to 6.2-G: meshes that follow the shapes, and gradients by them
    ),
    switching = (
        "switching_design.jl",  # checks 6.2-I to 6.2-O: gradients of runs in which light changes a magnet
    ),
    spins = (
        "spin_design.jl",       # checks 6.3-A to 6.3-H: gradients of coupled Maxwell-DynamicLLG runs
    ),
    hybrid = (
        "hybrid.jl",            # checks 7.1-A to 7.1-G: two-way hybrid Yee FDTD – Nodal DGTD coupling
    ),
    checkpoint = (
        "checkpoint.jl",        # checks 7.2-A to 7.2-F: persistent HDF5 checkpointing and restart
    ),
    ranks_dg = (
        "ranks_dg.jl",          # checks 7.4-E to 7.4-G: DG meshes shared by several ranks
    ),
    ranks = (
        "ranks.jl",             # checks 7.4-A to 7.4-D: Yee grids shared by several ranks
    ),
    roofline = (
        "roofline.jl",          # checks 7.3-A to 7.3-F: Roofline telemetry and performance engineering
    ),
    quality = ON_CUDA ? ("public_api.jl",) : ("public_api.jl", "quality.jl"),   # check 7: allocations, JET, Aqua (CPU only)
)
issubset(ARGS, string.(keys(PARTS))) || error("the tests have the parts ", join(keys(PARTS), ", "), "; got ", join(ARGS, " "))

"Nothing for a test set. A file of a part that does not run still defines its functions, which others use."
without_tests(ex) = Meta.isexpr(ex, :macrocall) && ex.args[1] === Symbol("@testset") ? nothing : ex

@testset "MagnetoPhotonic v1" begin
    ci = get(ENV, "CI", "false") == "true"
    for (part, files) in pairs(PARTS), file in files
        if isempty(ARGS) || string(part) in ARGS
            # Report the active file even if the runner stops before the test summary.
            if ci
                println("Running $part / $file")
                flush(stdout)
            end
            include(file)
            if ci
                println("Finished $file (process peak RSS $(cld(Sys.maxrss(), 2^20)) MiB)")
                flush(stdout)
            end
        elseif !(part in (:checkpoint, :ranks, :ranks_dg))  # Other suites need no HDF5 or checkpoint test helpers.
            include(without_tests, file)
        end
    end
end
