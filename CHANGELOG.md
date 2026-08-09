# Changelog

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
