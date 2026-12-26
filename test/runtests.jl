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

@testset "MagnetoPhotonic v1" begin
    include("units.jl")
    include("protocol.jl")
    include("vacuum.jl")        # check 1: 1D vacuum at courant 1
    include("eigenmodes.jl")    # check 1.1-A: exact 2D and 3D eigenmodes
    include("slab.jl")          # check 2: dx² convergence of a Drude slab
    include("equivalence.jl")   # check 1.1-B: 2D and 3D films give the 1D fields
    include("permutation.jl")   # checks 3 and 1.1-D: the order of shapes does not matter
    include("ledger.jl")        # checks 4 and 1.1-C: energy ledgers in 1D and 3D
    include("cpml.jl")          # check 1.1-E: absorbing layers
    include("open_ledger.jl")   # check 1.1-F: energy ledgers of boxes in open domains
    include("subpixel.jl")      # check 1.2-A: anisotropic subpixel smoothing
    include("total_field_box.jl")   # checks 2.4-A to 2.4-C: total-field box and box flux on the Yee grid
    include("precision.jl")     # check 5: mixed precision
    include("unitful.jl")       # check 6: Unitful inputs
    include("dgtd.jl")          # checks 2.1-A to 2.1-G: nodal DGTD on triangles
    include("dgtd3d.jl")        # checks 2.2-A to 2.2-G: nodal DGTD on tetrahedra
    include("dg_monitors.jl")   # checks 2.4-D to 2.4-H: periodic axes, fluxes, dipoles and ledgers on DG meshes
    include("dg_films.jl")      # checks 3.1-A to 3.1-I: thin films and magnetized media on DG meshes
    include("film_validation.jl")
    include("dg_ports.jl")      # checks 3.2-A to 3.2-I: guided modes, mode sources and ports on DG meshes
    include("dg_safety.jl")
    include("layer_media.jl")   # check 3.3-A: absorbing layers in a medium
    include("incident_waves.jl")    # checks 3.3-B to 3.3-E: waves in any direction from a HuygensSurfaceSource
    include("bloch.jl")         # checks 3.3-F to 3.3-I: Bloch-periodic boundaries
    include("far_field.jl")     # checks 3.3-J to 3.3-M: far fields and diffraction orders
    include("magnetic_media.jl")    # checks 4.1-A to 4.1-C: magnetized media on the Yee grid
    include("magnet.jl")        # checks 4.1-D to 4.1-I: heat and magnetization of a ferrimagnet
    include("ferromagnet.jl")       # checks 4.2-A to 4.2-I: the magnetization of a ferromagnet
    include("inverse_faraday.jl")   # checks 4.2-J to 4.2-M: the inverse Faraday effect
    include("yee_ports.jl")     # checks 4.1-J to 4.1-P: guided modes, mode sources and ports on Yee grids
    include("whole_cells.jl")   # check 4.1-Q: curved metals from whole cells of a Yee grid
    include("polygons.jl")      # check 4.1-R: polygons and guides along a path
    include("dg_local_steps.jl")    # checks 5.1-A to 5.1-I: local time steps on DG meshes
    include("dg_cfs.jl")
    include("dg_cfs_bias.jl")
    ON_CUDA || include("quality.jl")   # check 7: allocations, JET, Aqua (CPU only)
end
