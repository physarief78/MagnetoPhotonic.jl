"""
    MagnetoPhotonic

MagnetoPhotonic simulates light in structures that contain magnets, in the time domain. A
[`MaxwellModel`](@ref) lists the physics as terms, sources, boundaries and monitors, in SI units.
[`discretize`](@ref) places it on a Yee grid ([`YeeFDTD`](@ref)), on a mesh ([`NodalDGTD`](@ref)) or on
both ([`HybridFDTD_DGTD`](@ref)), and [`solve!`](@ref) runs it on the processor or on a graphics card.

Exported names and those marked `public` follow semantic versioning. All other names may change in any release.
"""
module MagnetoPhotonic

using Adapt: Adapt
using ForwardDiff: ForwardDiff, Dual, partials
using KernelAbstractions
using LinearAlgebra: Diagonal, I, SymTridiagonal, Symmetric, UpperTriangular, cholesky, cond, cross, det, dot, eigen, eigmax, eigvals, ldiv!,
                     qr, lmul!, lu, mul!, norm, normalize, pinv
using Printf
using SparseArrays: SparseMatrixCSC, dropzeros!, findnz, sparse, spzeros
using StaticArrays: MArray, MMatrix, MVector, SVector

export OpticalUnits, PrecisionPolicy, Float64Precision, MixedPrecision
export Medium, Drude, Lorentz, CriticalPoint, permittivity, vacuum
export Scene, Scene1D, Slab, Box, Sphere, Cylinder, Polygon, Strip, cosine_bend, circular_bend, DesignRegion, add!
export MaxwellModel, LinearMaxwell, DispersivePoles, VoigtGyrotropy, PlaneWavePulse, PointDipole
export HuygensSurfaceSource, PlaneWave, GaussianBeam, incident_spectrum, dipole_spectrum
export CPML, SphericalPML, Periodic, BlochPeriodic, MurBoundary
export Ferrimagnet, FourTemperatureLLB, MagneticState, magnetic_state, evolve!
export DynamicLLG, SpinState, Zeeman, UniaxialAnisotropy, Exchange, InverseFaradayTorque
export FluxSpectrum, NearToFarMonitor, FieldTrace, FieldSpectrum, EnergyLedger, MagnetTrace, MagnetSnapshot
export ModePort, ModeSource, SParameterMonitor, guided_modes
export YeeFDTD, VolumeAverage, AnisotropicSubpixel
export NodalDGTD, TriangleMesh, TetrahedronMesh, GmshMesher, generate_mesh, read_msh
export HybridFDTD_DGTD
export SheetFilmGSTC, VolumetricFilm, RungeKutta, ADER_LTS, RefinementPolicy
export discretize, step!, solve!, results, fields, set_initial_field!, design_gradient, moved_mesh
export save_checkpoint, load_checkpoint!, load_checkpoint, resume_from, checkpoint_info
export mpi_ranks
export roofline_report, RooflineReport, step_work, stream_bandwidth

# The protocol for writing new terms and monitors. Extend these names with the module in front.
public AbstractTerm, validate_term, instantiate_term, apply_term!, term_energetics
public acts_on, runs_at, runs_in_stages, clock, provides, needs, uses, provided, just_updated, Lagged, EveryStep, Every
public refresh_term!, reports_energy, changes_inside, check_time_step, box_weight
public MagneticEnergy, energy_density, couples_cells
public HStep, EStep, EndStep, StepInfo, RKStage, StageInfo
public AbstractMonitor, validate_monitor, instantiate_monitor, sample!, result
public checkpoint_state, restore_checkpoint_state!
public supports_ranks
public YeeWorkspace, DGWorkspace, HybridWorkspace
public internal, si, to_si, unit_scale
public Dimension, Length, Time, Rate, Wavenumber, ElectricField, MagneticField, FluxDensity, EnergyDensity, PowerDensity
public EnergyPerArea, EnergyPerLength, Energy, HeatCapacity, DipoleMoment
public field_type, geometry_type, accum_type, time_type, to_device, device_zeros
public c₀, μ₀, ε₀, Z₀

include("core/physical_constants.jl")
include("core/units.jl")
include("core/precision_policy.jl")
include("core/schedule.jl")
include("core/device.jl")
include("core/random.jl")
include("materials/laws.jl")
include("materials/medium.jl")
include("materials/ferrimagnet.jl")
include("geometry/primitives.jl")
include("geometry/polygon.jl")
include("geometry/parts.jl")
include("geometry/design_region.jl")
include("geometry/scenes.jl")
include("geometry/magnetic_cells.jl")
include("terms/protocol.jl")
include("monitors/protocol.jl")
include("model.jl")
include("ports/guided_modes.jl")
include("parallel/ranks.jl")
include("fdtd/grid.jl")
include("parallel/grid_part.jl")
include("parallel/halo.jl")
include("fdtd/balance_box.jl")
include("fdtd/raster.jl")
include("fdtd/whole_cells.jl")
include("fdtd/subpixel.jl")
include("fdtd/octants.jl")
include("fdtd/workspace.jl")
include("fdtd/ports.jl")
include("dgtd/reference_triangle.jl")
include("dgtd/reference_tetrahedron.jl")
include("dgtd/meshing.jl")
include("parallel/mesh_part.jl")
include("dgtd/validation.jl")
include("dgtd/periodic.jl")
include("dgtd/film_mesh.jl")
include("dgtd/mesh.jl")
include("dgtd/mesh3d.jl")
include("dgtd/element_tree.jl")
include("dgtd/workspace.jl")
include("dgtd/element_series.jl")
include("dgtd/exchange_rate.jl")
include("dgtd/regions.jl")
include("dgtd/volume_points.jl")
include("dgtd/tree_mesh.jl")
include("dgtd/mode_solver.jl")
include("dgtd/ports.jl")
include("terms/linear_maxwell.jl")
include("terms/voigt_gyrotropy.jl")
include("terms/dispersive_poles.jl")
include("terms/sheet_film.jl")
include("terms/volume_energy_map.jl")
include("terms/four_temperature_llb.jl")
include("terms/magnetic_energies.jl")
include("terms/dynamic_llg.jl")
include("terms/inverse_faraday.jl")
include("terms/spin_state.jl")
include("terms/magnetic_state.jl")
include("terms/plane_wave_pulse.jl")
include("terms/total_field_box.jl")
include("terms/incident_waves.jl")
include("terms/huygens_source.jl")
include("terms/mode_source.jl")
include("terms/point_dipole.jl")
include("terms/periodic.jl")
include("terms/bloch_periodic.jl")
include("terms/cpml.jl")
include("terms/spherical_pml.jl")
include("terms/cfs_pml.jl")
include("terms/mur_boundary.jl")
include("monitors/flux_spectrum.jl")
include("monitors/near_to_far.jl")
include("monitors/s_parameters.jl")
include("monitors/field_trace.jl")
include("monitors/field_spectrum.jl")
include("monitors/magnet_trace.jl")
include("monitors/magnet_snapshot.jl")
include("monitors/energy_ledger.jl")
include("monitors/energy_ledger_dg.jl")
include("dgtd/bloch.jl")
include("parallel/mesh_halo.jl")
include("dgtd/stable_step.jl")
include("dgtd/local_steps.jl")
include("dgtd/carry_over.jl")
include("dgtd/refinement.jl")
include("dgtd/moved_mesh.jl")
include("parallel/support.jl")
include("fdtd/discretize.jl")
include("core/run_state.jl")
include("design/spectral_currents.jl")
include("design/region_spectra.jl")
include("design/design_gradient.jl")
include("design/mesh_slopes.jl")
include("design/transposed_layers.jl")
include("dgtd/discretize.jl")
include("hybrid/settings.jl")
include("hybrid/scene_split.jl")
include("hybrid/coupler.jl")
include("hybrid/workspace.jl")
include("design/shape_gradient.jl")
include("design/magnet_back.jl")
include("design/spin_back.jl")
include("design/light_back.jl")
include("design/source_slopes.jl")
include("design/mesh_light_back.jl")
include("design/switching_gradient.jl")
include("core/checkpoint_io.jl")
include("parallel/restart.jl")
include("preflight.jl")
include("core/roofline.jl")

end
