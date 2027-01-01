# The public names of version 1. Removing one of them, or changing what it means, needs version 2. A new name goes into these lists.
const EXPORTED_NAMES = [
    :add!, :ADER_LTS, :AnisotropicSubpixel, :BlochPeriodic, :Box, :checkpoint_info, :circular_bend, :cosine_bend, :CPML,
    :CriticalPoint, :Cylinder, :design_gradient, :DesignRegion, :dipole_spectrum, :discretize, :DispersivePoles, :Drude,
    :DynamicLLG, :EnergyLedger, :evolve!, :Exchange, :Ferrimagnet, :fields, :FieldSpectrum, :FieldTrace, :Float64Precision,
    :FluxSpectrum, :FourTemperatureLLB, :GaussianBeam, :generate_mesh, :GmshMesher, :guided_modes, :HuygensSurfaceSource,
    :HybridFDTD_DGTD, :incident_spectrum, :InverseFaradayTorque, :LinearMaxwell, :load_checkpoint, :load_checkpoint!, :Lorentz,
    :magnetic_state, :MagneticState, :MagnetSnapshot, :MagnetTrace, :MaxwellModel, :Medium, :MixedPrecision, :ModePort,
    :ModeSource, :moved_mesh, :mpi_ranks, :MurBoundary, :NearToFarMonitor, :NodalDGTD, :OpticalUnits, :Periodic, :permittivity,
    :PlaneWave, :PlaneWavePulse, :PointDipole, :Polygon, :PrecisionPolicy, :read_msh, :RefinementPolicy, :results, :resume_from,
    :roofline_report, :RooflineReport, :RungeKutta, :save_checkpoint, :Scene, :Scene1D, :set_initial_field!, :SheetFilmGSTC,
    :Slab, :solve!, :SParameterMonitor, :Sphere, :SphericalPML, :SpinState, :step!, :step_work, :stream_bandwidth, :Strip,
    :TetrahedronMesh, :TriangleMesh, :UniaxialAnisotropy, :vacuum, :VoigtGyrotropy, :VolumeAverage, :VolumetricFilm, :YeeFDTD,
    :Zeeman,
]

# Public without an export: the protocol for new terms, monitors and energies, and what they need of the units and arrays.
const PUBLIC_NAMES = [
    :AbstractMonitor, :AbstractTerm, :accum_type, :acts_on, :apply_term!, :box_weight, :changes_inside, :check_time_step,
    :checkpoint_state, :clock, :couples_cells, :c₀, :device_zeros, :DGWorkspace, :Dimension, :DipoleMoment, :ElectricField,
    :EndStep, :Energy, :energy_density, :EnergyDensity, :EnergyPerArea, :EnergyPerLength, :EStep, :Every, :EveryStep, :field_type,
    :FluxDensity, :geometry_type, :HeatCapacity, :HStep, :HybridWorkspace, :instantiate_monitor, :instantiate_term, :internal,
    :just_updated, :Lagged, :Length, :MagneticEnergy, :MagneticField, :needs, :PowerDensity, :provided, :provides, :Rate,
    :refresh_term!, :reports_energy, :restore_checkpoint_state!, :result, :RKStage, :runs_at, :runs_in_stages, :sample!, :si,
    :StageInfo, :StepInfo, :supports_ranks, :term_energetics, :Time, :time_type, :to_device, :to_si, :unit_scale, :uses,
    :validate_monitor, :validate_term, :Wavenumber, :YeeWorkspace, :Z₀, :ε₀, :μ₀,
]

@testset "7.6 public names" begin
    declared = filter(!=(:MagnetoPhotonic), names(MP))
    exported = filter(n -> Base.isexported(MP, n), declared)
    @test isempty(symdiff(exported, EXPORTED_NAMES))
    @test isempty(symdiff(setdiff(declared, exported), PUBLIC_NAMES))
    @test all(n -> isdefined(MP, n), declared)
    documented = Set(b.var for b in keys(Base.Docs.meta(MP)))
    @test isempty(setdiff(declared, documented))                    # each has a docstring
end
