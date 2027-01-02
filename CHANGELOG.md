# Changelog

## v1.0.0 - 2027-01-03

Version 1 is a new code with a new interface, and scripts and restart files of v0.3.0 are not compatible with it. The research paper is based on
v0.3.0, which remains available at its tag. The correspondence of the names is given on the documentation page "Coming from v0.3.0".

### New

- **One model, three solvers.** `MaxwellModel` lists terms, sources, boundaries and monitors in SI units. `discretize` places the model on a Yee grid
  in 1D, 2D or 3D (`YeeFDTD`), on triangles or tetrahedra (`NodalDGTD`), or on a grid with a mesh in one box (`HybridFDTD_DGTD`), and `solve!` runs it
  on the processor or on an NVIDIA card.
- **Yee grids** can be uniform or graded, with smoothed interfaces (`AnisotropicSubpixel`) and with curved metals built from whole cells
  (`whole_cell_metals`).
- **Meshes** support curved elements, automatic generation with Gmsh (`GmshMesher`), local time steps (`ADER_LTS`) and refinement that follows the
  light (`RefinementPolicy`).
- **Thin films** are represented as sheets (`SheetFilmGSTC`) or as flat elements (`VolumetricFilm`).
- **Media** include Drude, Lorentz and critical-point poles, as well as magnetized media with any direction of the magnetization (`VoigtGyrotropy`).
- **Magnets that change under light:** `FourTemperatureLLB` describes the heat and the switching of a ferrimagnet, `DynamicLLG` a ferromagnet with
  Zeeman, anisotropy, exchange and user-defined energies, and `InverseFaradayTorque` the torque of circularly polarized light. `MagneticState` and
  `SpinState` continue the evolution without light.
- **Sources** comprise plane waves along an axis or in any direction, Gaussian beams, dipoles and guided modes. Scattered and total fields are
  separated at a plane, a box or a sphere.
- **Boundaries** comprise absorbing layers (`CPML`, `SphericalPML`) and periodic and Bloch-periodic cells.
- **Monitors** record flux spectra, far fields and diffraction orders, scattering parameters, field traces and spectra, the history of a magnet, and
  an energy ledger.
- **Inverse design:** `design_gradient` returns the derivatives of a result with respect to a material pattern, to shapes on a mesh, or to the
  parameters of the pulse and the magnet.
- **Restart files** are written with HDF5, and a continued run on the same backend is exact.
- **Runs on several processes** use MPI, for Yee grids and meshes. The results have been tested with 2 and 4 processes, whereas the speed on several
  cards has not been measured.
- **Performance reports:** `step_work` estimates the work of a step, and `roofline_report` measures its speed.
- **A Python package**, `magnetophotonic`, describes and runs the same models from Python and returns NumPy arrays, on the
  processor and on NVIDIA cards. Initial fields, magnetizations and the objectives of inverse design can be functions in Python. The site contains a
  guide and a reference, three notebooks introduce the package, and its tests run on Linux, Windows and macOS.
- **A public protocol** allows users to define terms, monitors and magnetic energies. `test/public_api.jl` contains the list of public names, which
  remain valid throughout version 1.
- The package now has a documentation site, 23 examples that share one environment, and scripts that determine the accuracy of each solver
  (`validation`).
- `CONTRIBUTING.md` describes how errors are reported and changes are submitted, and the documentation page "Notation and conventions" lists the
  symbols, units and positions of the fields that the code uses.

### Changed since v0.3.0

- Fields vary as e^(−iωt), all spectra use e^(+iωt), and loss corresponds to Im ε > 0. v0.3.0 used both signs.
- Float64 is the default precision on every backend. v0.3.0 computed in Float32 on a card, which corresponds to the fields of `MixedPrecision`.
- μ₀ has the CODATA 2022 value. v0.3.0 used 4π × 10⁻⁷ H/m, which differs by 5.5e-10.
- The `reflection` of an absorbing layer has the same meaning in every medium.
- ForwardDiff and StaticArrays are new required packages. CUDA, Gmsh, HDF5, MPI and Unitful are optional.

### Corrections to v0.3.0 (results change)

- The anisotropy energy released by the spins now heats them. In v0.3.0 it was subtracted from their heat, in violation of energy conservation. In
  four test pulses, the correction changed the electron temperature by at most 0.04 K and the magnetization by at most 1.3e-4.
- The noise of the `FourTemperatureLLB` now leads to thermal equilibrium. In v0.3.0, the fluctuations across the easy axis were about 1.2 times too
  strong at 300 K.
- Close to full order, the `FourTemperatureLLB` stops only the growth of |m|. v0.3.0 also stopped the rotation of m, so a cold magnet remained static:
  a field of 10 T applied for 100 fs rotated it by 1e-4 rad instead of 0.176 rad. Without noise and without a field across m, the state after a pulse
  changes by less than 2e-6, and by 5e-4 at the threshold of switching.
- With noise, the threshold of single cells is less sharp. For cells of 4 × 20 × 20 nm³, the switched fraction rises from 10 to 90 % between 217 and
  228 MJ/m³ absorbed, compared with 216 to 218 MJ/m³ under the rules of v0.3.0.
- The table of the equilibrium magnetization no longer contains zeros at 12 temperatures between 8 and 30 K.

### Removed

- The switching models `:forced` and `:physical`, the predefined devices and media, plotting and video output, and the scripts of the paper have been
  removed. All of them remain available in v0.3.0.

### For users of the branch `v1-dev` before the release

- In 2D, `NodalDGTD` could become unstable at degree 1, and at degree 2 on flat triangles, because the default time step was up to 1.3 times the
  stable one. Runs at these degrees now require 1.43 and 1.25 times as many steps, respectively. Runs of degree 3 and higher, and all runs in 3D, are
  unchanged.
- The examples have their own environment: `julia --project=examples`.

## v0.3.0 - 2026-12-07

- Fixed (changes results): the magneto-optic probe update. In v0.2.0 the diagonal pole state
  of a film node was advanced before the gyrotropic correction, so the diagonal poles responded
  to the off-diagonal field. On an 8 nm slab this made the Faraday rotation about 25 times too
  large and gave the Kerr rotation the wrong sign, and the error grew with mesh refinement. The
  new `mo_scheme = :joint` (default of `init_state`) advances the diagonal and gyrotropic poles
  of a node together and matches a transfer-matrix solution to 1e-3 deg on 4 nm cells and
  1e-4 deg on 1 nm cells. `mo_scheme = :v020` keeps the old kernel for reproducing v0.2.0 numbers.
- Fixed (changes results of the v0.2.0 production example): `examples/replicate_production.jl`
  projected the probe readout onto the analytic source profile centred on the probe input arm
  (y = -0.75 um), which lies 0.75 um beside the output guide at the monitor planes. Its Faraday and
  Kerr angles therefore sampled light outside the core. The energy fractions use full-plane fluxes
  and were not affected. `examples/revision_campaign.jl` centres the readout profile on the output
  guide and stores the centre-bin plane fields of every readout, so the projection can be repeated
  offline. `replicate_production.jl` keeps the arm-centred profile. Its probe now runs with the
  default `mo_scheme = :joint`, so its Faraday and Kerr angles differ from the v0.2.0 numbers;
  passing `mo_scheme = :v020` to its probe `init_state` reproduces them.
  Monitors without their own `mode` take the source profile, so a monitor in another guide than
  the source needs its own `mode`.
- Added `absorption_model = :dissipation`: heating from the pole dissipation
  sum_p gamma_p |dP_p/dt|^2 / (eps0 S_p). The v0.2.0 `:ade_work` heating integrated the positive
  part of E.J, which also counts the reversible work of the oscillators. On an 8 nm slab the
  dissipated fraction matches the transfer-matrix absorption to 8e-4 on 4 nm cells and 6e-5 on
  1 nm cells. Non-passive pole fits (negative
  strength) trigger a warning. The default stays `:cycle_average`.
- Added `film_x_subpixel` to the reference raster. With `true`, each E node carries the overlap of
  its own x extent with the film, so the rasterised film has the design thickness. The v0.2.0
  raster (`false`, default) gives three full Ey/Ez layers, a 12 nm film for an 8 nm design on
  4 nm cells.
- Added `GDFECO_OPTICS_KHORSAND2012`: measured Gd26Fe65Co9 optical constants (Khorsand et al.,
  PRL 108, 127205, 2012) at 800 and 532 nm and Voigt weights scaled to |Re(dn/n)| = 0.0179, as
  `gdfeco_parameters` overrides.
- `FerrimagnetParameters` gains `tau_sub` (lattice cooling to the substrate, previously a hard-coded
  2 ps, still the default) and the calibrated-latch thresholds `latch_hot_w_min`,
  `latch_tm_quench_max`, `latch_tm_to_re_ratio`, `latch_re_memory_min` and `latch_enabled`
  (previously module constants, same default values). These fields stay Float64 at every
  compute precision, as the constants did, so Float32 runs keep the v0.2.0 arithmetic.
- Added offline replay of the thermal-magnetic evolution (`src/physics/Replay.jl`):
  `record_pabs_history = true` stores the window-averaged absorbed power of every cell during a
  pump, and `replay_cells` reruns the four-temperature and LLB dynamics from it for any pump
  energy, initial state, seed or parameter variant. A replay of the 15.2 ps in-run cool-down
  reproduces the sublattice magnetization to 1.2e-6. With `trace_every_window` and
  `trace_every_relax`, it also records time traces of the quantities in
  `REPLAY_TRACE_QUANTITIES`, which include the FeCo and Gd spin temperatures.
- Examples for the December 2026 revision: `revision_campaign.jl` (pumps, replays and probes),
  `revision_analysis.jl`, `single_cell_studies.jl`, `slab_benchmark.jl`, `probe_refinement.jl`,
  `replay_traces.jl`, `replay_window.jl`, `zero_start_extra.jl` and `written_seeds.jl` (the
  written maps with other noise seeds). `revision_analysis.jl` re-projects the stored plane
  fields with weights that are even in y, which keep the fundamental modes of the multimode
  guide at 532 nm, and gives each detector signal an uncertainty from the monitor planes, the
  readout window, the projection weight and the mesh.
- Compat: CUDA.jl 6 and KernelAbstractions 0.10 are now allowed, alongside CUDA.jl 5 and
  KernelAbstractions 0.9, so the package installs with the current GPU stack on Julia 1.13.
  CUDA.jl 6.5 and later require KernelAbstractions 0.10. The `julia = "1.12"` entry is
  unchanged; it already admits every 1.x release from 1.12 on.
- KernelAbstractions 0.10 runs CPU kernels on PoCL instead of Julia tasks. On Julia 1.13.3 the
  test suite passes with KernelAbstractions 0.9.45 + CUDA.jl 6.4.2 and with 0.10.6 + 6.5.1.
  A coupled 3-D pump run gives bit-identical fields on the two stacks, on the CPU and on the
  GPU, and the production-mesh GPU pump runs at the same speed on both (about 85 s per
  1000 steps on an RTX 3050). A fresh install on Julia 1.13.3 without CUDA.jl resolves
  KernelAbstractions 0.10.9, and the test suite passes there too.
- Performance: a 3-D `FluxMonitor` record copies its four field planes with one kernel and one
  transfer into buffers that it keeps between records (`PlaneGather`, `src/sim/PlaneGather.jl`).
  Each record used to allocate four temporary device arrays and four host arrays. The fluxes are
  unchanged bit for bit.
- Performance: `examples/revision_campaign.jl` sums its energy-budget plane fluxes on the device
  and copies two numbers per plane per record. Its first version copied 30 planes (4.6 MB) to the
  host every 4 steps, which slowed the revision pump from about 87 to 107-110 s per 1000 steps.
  The device sums agree with the host sums to 1e-14 of each plane's peak flux.
- Speed against v0.2.0, measured back to back on the production mesh (4099 x 190 x 100,
  Float64) on an RTX 3050 at its 70 W limit, with CUDA.jl 6.4.2 and Julia 1.13.3, as the mean
  over steps 1001-4000: the production pump takes 86.6 s per 1000 steps (v0.2.0: 86.7), and the
  revision pump with the absorbed-power history and the flux budget 86.8. The production probe
  takes 86.8 s (v0.2.0: 86.9), and the revision probe with two readout plane pairs 87.2, of which
  the second pair adds 0.3 s. Over a run of tens of thousands of steps the card heats, and both versions
  settle about 3 s per 1000 steps slower.
- CI tests Julia 1.12 and the latest 1.x release. The documentation builds with the latest
  release.
- Fixed: the CairoMakie extension failed to precompile, because its `render_field_video` method
  had the same signature as the core fallback and so overwrote it, which Julia (since 1.10)
  rejects during precompilation. The core fallback is now untyped, so the extension adds a
  more specific method instead.
- Documentation correction: the v0.2.0 notes quote an FDT sigma of about 2.81 T. That is the
  FeCo amplitude for a 4 x 6.8 x 20 nm cell at a 0.5 fs step, neither of which the production
  run uses. For the production film cells (uniformly 4 x 20 x 20 nm) at 300 K, the 1 fs
  relaxation step gives about 1.2 T for FeCo and 1.6 T for Gd. The pump-stage magnetic step
  (8 x 1.12e-17 s) gives about 3.9 T and 5.5 T. The Gd value is larger by sqrt(Ms_TM/Ms_RE) =
  sqrt(2). No code changed.
- Documented parameter sources for the `:gdfeco` preset. `tau_TM_demag = 100 fs` and
  `tau_RE_demag = 430 fs` are the Fe (100 +/- 25 fs) and Gd (430 +/- 100 fs) XMCD decay
  constants measured by Radu et al., Nature 472, 205 (2011), on Gd25Fe65.6Co9.4 at 83 K.
  The electron-spin couplings `Ges = Cs / tau` are chosen so that the sublattices follow these
  measured decay times. `mu_TM = 1.92 muB`, `mu_RE = 7.63 muB`, `alpha0 = 0.05`, and
  `|J_TMRE| = 4.77e-21 J` are the atomistic-model values given in the same paper.
- Fixed (documentation and test): the CPU/GPU parity section of the EM-FDTD page showed a
  table older than v0.2.0 (max|Ez| = 8.395062e-02, where v0.2.0 gives 1.204949e-01) and called
  GPU Float64 bit-identical to CPU Float64. On CUDA, a Float64 run with a CPML uses the native
  `@cuda` Maxwell kernels. Their E update takes the time step as Float32, as the production
  CUDA reference does, so GPU Float64 differs from CPU Float64 by about 2e-7. The page shows the
  current table, and the GPU Float64 parity test allows 1e-6. Its 1e-10 bound failed on a GPU
  since v0.2.0, unnoticed because the test runs only with CUDA loaded.
- Documentation: the validation table of the capabilities page and the README compare the
  Faraday contrast with the production CUDA reference. That comparison uses
  `mo_scheme = :v020`, and both pages now say so.
- Tests: a new testset covers the v0.3.0 options: the `tau_sub` and latch defaults and their
  Float64 storage, the latch switch in `replay_cells`, the Khorsand optics, the pole
  dissipation coefficient and the non-passive warning, the sub-cell film raster, the
  `mo_scheme` keyword and the absorbed-power history.

Defaults: the magneto-optic update (`mo_scheme = :joint`) is the one default that changes
results. `absorption_model = :cycle_average`, `film_x_subpixel = false`, `tau_sub = 2 ps`, the
latch thresholds, `switching_model = :forced`, `stochastic_noise = false` and
`initial_magnetization = :equilibrium` keep their v0.2.0 values. With `mo_scheme = :v020`, the
coupled pump of `examples/cpu_gpu_parity.jl` and a 2500-step heated variant give the v0.2.0
fields, temperatures and magnetization bit for bit on the CPU, in Float64 and in Float32.

## v0.2.0 - 2026-08-10

- Added runtime-selectable AOS switching models: `:forced`, `:physical`, and
  `:physical_calibrated`. The calibrated model includes the runtime Gd-reservoir
  branch latch and hot inter-sublattice exchange decoupling from the validated July
  campaign.
- Added Langevin thermal fields with FDT amplitude, per-cell volume scaling,
  reproducible CPU/CUDA RNG hooks, and a 250 T finite clamp.
- Added `:zero`, `:up`, and `:down` initial magnetization modes, plus
  state-relative switching diagnostics for from-up, from-down, and M=0 starts.
- Added true reference-subtracted reflected Kerr readout via `incident_jones_kerr`
  chaining, while keeping the legacy pre-plane Kerr fields for compatibility.
- Added geometric/MO reflected-Kerr decomposition fields to
  `mo_consistency_metrics`.
- Added focused CPU tests for switching model selection, latch firing, FDT noise
  amplitude, initial states, state-relative diagnostics, Kerr subtraction, and MO
  decomposition.
- Added the P1-P6 paper-validation harness, a small stochastic M=0 example, and a
  non-destructive P5 schema/Kerr/frame/field-map verifier.
- Corrected the general `Simulation` path's dispersive ADE screening factor and
  expanded the convergence driver with finite-reference power-law fitting and
  time-resolved stability diagnostics.
- Added explicit state cleanup for multi-shot GPU runs and preserved the
  performance-oriented Float32 CPML storage option used by the validated campaign.
- Hardened release hygiene: generated research data and common credential files
  are ignored, HDF5/log provenance records basenames, native deserialization is
  documented as trusted-input only, secret scanning is configured, and pull-request
  workflows use read-only non-persistent checkout credentials.
- Added `CITATION.cff`, this changelog, and a guarded release checklist for the
  history-redacted v0.2.0 publication.

Defaults are unchanged: the solver still uses `switching_model=:forced`,
`stochastic_noise=false`, and `initial_magnetization=:equilibrium`, preserving the
v0.1 forced-channel behavior and the existing performance-oriented Maxwell paths.

Reference campaign anchors: production-scale validation reported P3 toggle
fractions near 0.859 in both directions, M=0 stochastic branch occupancy
0.5016 +/- 0.0163, FDT sigma about 2.81 T for the documented 300 K cell, Kerr
geometric pedestal about -11.77 deg, and pure MOKE about +/-8.24 deg.
