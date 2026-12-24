# Stop 2.2 follow-up — DG absorbing layers

Accepted as the development baseline for Stop 2.3. Keep `alpha = 0` as the
default and validate any positive frequency shift for the intended band.

- [ ] Resolve late-time growth with nonzero fields initially inside the layer.
  In the degree-three 3D stress case, the final ratio was 1191.26 with zero
  history and 0.47477 with `pml_initialization = :normal`. That option covers
  a single Cartesian axis only. Derive and test consistent initial histories
  for overlapping axes and spherical layers, including mixed precision.
- [ ] Characterize instability in thin, high-order layers even with a shift.
  Keep the deliberately underresolved warning test. Check actual projected
  widths on generated meshes and repeat the source-free test under refinement.
  The cubic guideline of eight estimated nodes is empirical.
  Stop 3.2 found a case it misses: in 3D, fields can grow where layers overlap if n h Δσ in the
  elements at the wall (index n, width h, change Δσ of σ) exceeds about 9 at degree 4 and 5 or
  20 at degree 2 and 3, with and without a shift and at any time step. `discretize` warns about it.
  Stop 3.3 divides σ by the smallest index in the layer, so the factor is left only for denser media
  in the same layer.
- [ ] Measure low-frequency and grazing-incidence reflection under refinement.
  The 75° differential result was about −40 dB. Verify absolute reflection
  with calibrated 3D Si₃N₄/SiO₂ mode ports before claiming −60 dB across a band.
  Stop 2.4 measured a 2D guide of the same materials from 1.3 to 1.7 µm: at most
  −72 dB of the power comes back from layers of 0.32 to 1.5 µm (degree 4).
  Stop 3.2 measured a 3D guide with a core of 1.0 × 0.5 µm between mode ports from 1.45 to
  1.65 µm: at most −80 dB from layers of 0.8 µm at degree 4 and −93 dB at degree 5, with cells of
  0.25 µm. Grazing incidence is still open.
- [ ] Recheck exterior magnetic-field errors in the sphere cluster against
  an independent converged solution. Separate geometry, propagation and
  truncation errors by varying one at a time.

Retain CPU and CUDA parity, allocation and memory checks when changing the
layer equations or storage. See `test/dg_cfs.jl`, `test/dg_cfs_bias.jl`
and `test/dg_safety.jl` for the package regressions.

# Stop 3.1 follow-up — thin films

- [ ] Reach the plan's target of more than 50 times the speed at equal accuracy. For a
  magnetized 8 nm film across a Si₃N₄ guide on an RTX 3050, a sheet takes 39 s, one layer
  of flat elements 76 s and a Yee grid with 2 nm cells in the film 177 s, all within
  0.001 in T. Compare the cheapest converged run of each solver, at equal error in
  reflection, absorption and rotation too. Local time stepping (stop 5.1) changes the
  cost of resolved films. On CUDA, start with the kernel of the sheet: in a scene with 9,800
  film elements and 58,800 tetrahedra it takes 43.5 of the 50.4 ms per step in Float32, and
  53 ms in Float64 on a card that computes 64 times slower there. Its time goes into memory access.
  In a guide with 460 film elements and 17,700 tetrahedra (stop 4.1) it takes 2.4 of 9.8 ms. One work item
  per node in place of one per element should help, as it did for the volume and for the heat of a magnet.
- [ ] Compare the rotation at 800 nm with a measurement. The tests cover the model alone.

# Stop 3.2 follow-up — ports

- [ ] Warn if the mesh absorbs too much of a guided mode. A Si₃N₄ guide alone lost 3.9% of the
  power over 4 µm at degree 3 with `h_max = 0.5e-6`, 0.07% at degree 4 with `0.4e-6` and 0.002% at
  degree 5. The preflight knows the band of the source, the media and the size of the elements.
- [ ] A permeability tensor in `guided_modes`. Every medium has μ = μ₀ in both solvers today.
- [ ] A `FluxSpectrum` plane or `EnergyLedger` box across a round 3D guide. Faces of the plane have
  curved edges there, and both refuse them. The ports take them, with a mass matrix for each
  face (`flat_face`, `port_face_mass`).

# Stop 3.3 follow-up — light at an angle and far fields

- [ ] `SheetFilmGSTC` with `BlochPeriodic`, for oblique light on films a few nanometres thick. Until then
  they need `VolumetricFilm`.
- [ ] Particles on a substrate. The surfaces of `HuygensSurfaceSource` and `NearToFarMonitor` must lie
  in one medium. A layered background needs the incident wave of the empty layers for the
  source, and by reciprocity the same wave for the far field.
- [ ] A spectrum at one angle in one run. In a `BlochPeriodic` cell the angle changes with the
  wavelength; today it takes one run per wavelength.
- [ ] Curved faces on the surfaces of the source, `FluxSpectrum` and `NearToFarMonitor` on DG meshes. All of
  them need straight faces, so a sphere follows the facets of its mesh.
- [ ] A corner radius for `Box`. A right-angled corner of a metal with ε between −3 and −1/3 traps light, and results
  converge very slowly with the mesh. Two crossed boxes with a disc in each corner converge, but their mesh has thin
  triangles where the shapes touch and takes 25 times the time steps of the sharp box.

# Stop 4.1 follow-up — magnets, polygons and guides

- [ ] The noise of the `FourTemperatureLLB`, taken from v0.3.0, follows the fluctuation–dissipation relation only
  roughly: at 300 K the transverse variance is about 1.2 times that of equilibrium. Stop 4.2 needs the exact form.
- [ ] Memory on a GPU. A magnetization that varies keeps the turned currents of all dispersive elements, also of metals
  without a magnetization. A scene with much gold and a small magnet could store them for the magnet alone.
- [ ] Heat flow between the magnetic cells, and exchange between their magnetizations. Each cell stands alone today.
- [ ] Cheaper absorbing layers for DG. They set the time step in many scenes, because (σ + α) Δt has a limit of its own:
  24 as in a Si₃N₄ guide with a magnet, where the waves allow 34 as. An exact integration of the damping would lift that.
  The automatic mesh also refines the layers in all directions. In that guide it makes 100,000 tetrahedra,
  and 11,000 with `refine_pml = false`. Flat elements that are thin across the layer alone would do.
- [ ] Ready-made media of v0.3.0 (Si₃N₄, SiO₂ and GdFeCo at 532 and 800 nm), and a monitor for Kerr and Faraday angles.
