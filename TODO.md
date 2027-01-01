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
  reflection, absorption and rotation too. With `ADER_LTS` (stop 5.1) one layer of flat elements takes 20 s: half the time
  of the sheet, and 9 times faster than the grid.
  Stop 7.3 replaced the 1-thread-per-face CUDA sheet kernel with a node-parallel `@localmem` batched kernel
  (4.2× faster per film stage in MixedPrecision and 2.5× faster in Float64 on the 3,200-face benchmark);
  re-running the full waveguide cost-at-equal-accuracy comparison remains for Stop 7.6.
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

- [x] The noise of the `FourTemperatureLLB`, taken from v0.3.0, followed the fluctuation–dissipation relation only
  roughly: at 300 K the transverse variance was about 1.2 times that of equilibrium. Stop 4.2 has the exact form.
- [ ] Memory on a GPU. A magnetization that varies keeps the turned currents of all dispersive elements, also of metals
  without a magnetization. A scene with much gold and a small magnet could store them for the magnet alone.
- [ ] Heat flow between the magnetic cells, and exchange between their magnetizations. Each cell stands alone today.
- [ ] Cheaper absorbing layers for DG. They set the time step in many scenes, because (σ + α) Δt has a limit of its own:
  24 as in a Si₃N₄ guide with a magnet, where the waves allow 34 as. An exact integration of the damping would lift that.
  The automatic mesh also refines the layers in all directions. In that guide it makes 100,000 tetrahedra,
  and 11,000 with `refine_pml = false`. Flat elements that are thin across the layer alone would do.
- [ ] Ready-made media of v0.3.0 (Si₃N₄, SiO₂ and GdFeCo at 532 and 800 nm), and a monitor for Kerr and Faraday angles.

# Stop 4.2 follow-up — ferromagnets

- [ ] The stray field of an initial magnetization that varies, such as a domain wall. The `demagnetization` factors give
  that of a uniform one. A static solver, or a slow switch-on of M before the run, would give the exact field.
- [ ] `DynamicLLG` on 2D meshes, which hold Eˣ, Eʸ and Hᶻ only, in films as sheets (`SheetFilmGSTC`), with `BlochPeriodic`,
  and inside absorbing layers of a mesh. All of them say so in an error today.
- [ ] Slow waves of a strong magnet can grow inside an absorbing layer without a shift: with μ₀M_s = 5 T across the plane of a 2D scene
  from 2 to 100 V/m between 30,000 and 120,000 steps. `CPML(alpha_max = 1e13)` stops it, and `discretize` warns. A damping of the LLG
  equation that rises in the layer would absorb these waves.
- [ ] External fields that vary in space or time in `Zeeman`, and energies that a function of the position sets.
- [ ] The interfacial Dzyaloshinskii–Moriya interaction as an example of an energy between cells. The formula has all it needs (m, m′, r).
- [ ] The exchange fields of the two sublattices of a `Ferrimagnet` belong to one energy only if the moments have the ratio of the
  saturations. With the values of v0.3.0 they differ by a factor of 8, so the noise leads to the right strength in each sublattice
  and not to an exact joint equilibrium.

# Stop 5.1 follow-up — local time steps

- [ ] `SheetFilmGSTC` with `ADER_LTS`. The film needs a series of its own fields between those of its two neighbours, a corrector with time
  integrals in place of `film_stage!`, one step for all elements that touch it, and the same for its absorbing layers, mode sources, heat and
  ledger. Elements inside the film (`VolumetricFilm`) work today.
- [ ] A ledger that adds up to rounding with local steps. Each element would add its flux and its losses in its own steps.
- [ ] A `PointDipole` inside a dispersive medium with `ADER_LTS`.

# Stop 5.2 follow-up — meshes that follow the fields

- [ ] Magnets that change on such a mesh. Their cells would need a method of `carry_over!` for the magnetization, and the exchange between cells of several sizes.
- [ ] `ModeSource`, `SParameterMonitor` and films given with `film`.
- [ ] Curved surfaces that get closer to the shape in the scene when their elements are halved. Now they keep the shape of the first mesh, and its error stays: 4e-4 in the
  light that a gold sphere scatters and 2e-3 in what it absorbs with 12 elements around, whatever the tolerance.
- [ ] The rule for ∫φφ/J in curved elements is exact only where J is constant. When elements are joined, the energy that the solver itself finds in the part of the
  field that nothing resolves can rise a little, though that of the field falls. A finer rule keeps it within 2e-7.
- [ ] Larger elements in the absorbing layers of generated meshes: of the 39,000 to 58,000 tetrahedra around two spheres, 33,000 to 51,000 are in the layer.

# Stop 6.1 follow-up — design gradients

- [ ] Magneto-optic media in the `DesignRegion` itself. The derivative then needs the spectra of the currents of their poles as well, in both runs, and entries in the
  tables of `VoigtGyrotropy` where the density is zero.
- [ ] Derivatives by the magnetization, for example of the pattern of a magnetized film.
- [x] Shapes on DG meshes: stop 6.2.

# Stop 6.2 follow-up — gradients by shapes

- [ ] The thickness of a film as a parameter, for `SheetFilmGSTC` and `VolumetricFilm`, and surfaces that move at a film.
- [x] The step of a `SheetFilmGSTC` is now reciprocal to machine precision (`~10⁻¹⁵`–`10⁻¹⁶`): the exact reciprocity form $W_{\mathrm{eff}}$ includes the `(d/12) Kᵀ M_face K` tangential-slope inertia (off-film excitations match under volume $W_q$), and `TransposedFilmLayer` transposes `film.layer` when a film crosses a CPML.
- [ ] Derivatives by ε∞ and the poles of a medium in the same run, by the angle and the wavelength of a wave.
- [ ] Local time steps in the second run. `SpectralCurrents` would need the integrals of its pulses over the steps of each element. The first run can use `ADER_LTS` today, and the
  gradient is then right to about 1e-4.
- [ ] A magnetization that varies inside a magnet that moves.

# Stop 6.2 follow-up — gradients of runs that change a magnet

- [x] `DynamicLLG`: stop 6.3 (exact analytic implicit-midpoint transpose and nested energy derivatives on Yee grids and 3D DG meshes, CPU and CUDA).
- [ ] Support gradients when changing a pulse also changes the DG Runge–Kutta time step. The current derivative holds the step fixed and rejects this case.
  Include the change of the observation time and distinguish changes of step size from jumps in the number of steps.
- [x] Limit DG adjoint stage-current storage. Stop 7.3 replays windows of stages inside
  each checkpoint interval for gyrotropic 3D DG `DynamicLLG`. The tests compare the
  moment derivative across window sizes, including a partial final interval.
- [ ] Shapes, densities of a `DesignRegion` and the constants of media as parameters of such a run.
- [ ] Monitors of the light in the objective. Today a probe needs a run of its own, with the magnet as a `MagneticState` that stands still.
- [ ] A `CriticalPoint` in the medium of the magnet itself. Beside the magnet it works.
- [ ] `ADER_LTS`, `RefinementPolicy` and `SheetFilmGSTC`.
- [ ] The Curie temperature and the rule that switches GdFeCo as parameters.

# Stop 7.1 follow-up — hybrid Yee FDTD – Nodal DGTD

- [ ] Transfer Yee traces to the edges of a `SheetFilmGSTC` layer that ends at a hybrid interface and reconstruct Yee samples within the gap.
  Test a finite 8 nm film in a waveguide with the gap both on and between Yee samples. Until then, span the transverse periodic axes or resolve the thickness.
- [ ] `ADER_LTS` and `RefinementPolicy` inside the embedded DG box of a `HybridFDTD_DGTD` run (`RungeKutta` is used today).
- [ ] `design_gradient` across a `HybridFDTD_DGTD` workspace (coupled Yee–DG reverse-mode adjoint).
- [ ] Whole-scene `EnergyLedger` spanning the Yee–DG interface without splitting into separate Yee and DG ledger boxes.

# Stop 7.2 follow-up — persistent HDF5 checkpointing

- [x] Restart files that do not depend on the number of ranks (stop 7.4). The first rank gathers the run and writes it.
- [ ] Parallel collective HDF5 I/O, for runs that do not fit into the memory of one host.
- [ ] Optional lossless compression filters (`blosc` / `zstd` / `deflate`) and chunking presets for multi-gigabyte 3D checkpoints once large-scale HPC runs warrant trading write speed for disk footprint.
- [x] Measure peak host memory for large 3D restarts. In a paired Windows CPU test on a
  `192³` Yee grid with CPML, Julia save allocations fell from 380.85 to 0.61 MiB. The sampled
  process working set peaked at 1,380 MiB during save before the change and 1,164 MiB after it.
- [ ] Bound host memory during HDF5 load. The `192³` in-place restart still raised the working
  set by about 380 MiB. Consider streaming reads for multi-gigabyte checkpoints.
- [ ] Streaming field-frame writers (`FieldMovie` / time-slice HDF5 datasets) separate from restart checkpoints.
- [ ] Restartable `design_gradient` outer optimization checkpoints (persisting forward-solve records or optimizer state across wall-time limits).

# Stop 7.3 follow-up — measured performance

- [x] Reach 50% of nominal bandwidth for straight degree-4 DG in mixed precision.
  On the RTX 3050 the 10,368 and 24,576 element cases reached 59.0% and 61.1% on the idle
  card. An independent run with nonzero fields reached 53.2% and 54.0%. Both comparisons
  use the previous geometry count and assume neighbour reuse. The current work model
  counts eight stored scalars per packed face, up from six.
- [x] Assess Float64 DG against the compute limit. At degree 4 the packed kernel needs
  about 6.41 FLOP/byte. Half of 168.024 GB/s would require about 538 GFLOP/s on this
  RTX 3050, compared with about 118 GFLOP/s in the Float64 multiply-add benchmark.
  Interpret `roofline_efficiency` against its nominal clock and modeled work.
- [ ] Benchmark an even/odd split of the Float64 curl under vertex exchange. The estimated
  42 ms per 10,368-element degree-4 step assumes that fewer products offset the additional
  data exchange. Check both precisions and the error against the unsplit kernel.
- [ ] Measure traffic, cache hits and register spills on a host with profiling access.
  The current Windows account could not collect Nsight Compute hardware counters.
- [x] Retest the `128³` Yee bulk and subpixel gains across independent launches: three alternating pairs against
  stop 7.2 on an idle RTX 3050 in mixed precision. Bulk takes 1.089 ms after 1.071 ms, with a subpixel sphere 1.451 ms after 1.575 ms, and
  host allocations fell from 3,136 to 640 B. The original baseline of 3.249 ms did not come back.

# Stop 7.4 follow-up — runs on several ranks

- [x] `NodalDGTD` on several ranks, for static meshes, `ADER_LTS` and `RefinementPolicy`.
- [ ] `SheetFilmGSTC` on several ranks: the edges of films across the ranks, and the restart files. `VolumetricFilm` works.
- [ ] `ADER_LTS`: exchange while the inner elements compute, as the Runge–Kutta methods do on a card. On an RTX 3050 a rank with 10,368 elements and all
  its sides shared keeps 50 % (degree 3) to 66 % (degree 4) of its speed.
- [ ] Runge–Kutta on a card: the exchange after the last stage of a step still makes the card wait, because monitors may read the fields then.
- [ ] Send only the tangential components of E and H on straight faces: two thirds of the values.
- [ ] Meshes so large that no host holds them whole. Today every rank builds the whole mesh.
- [ ] Yee grids: exchange E while the inner cells compute. Today the exchange follows the update of E and the card waits for it:
  0.36 to 1.49 ms beside a step of 4.33 ms for 192³ cells on an RTX 3050 with messages through the host. Ghost cells take no measurable time.
- [ ] Measure strong scaling on 4 cards and weak scaling on 8 (`examples/slurm`). The targets are 75 % and 90 %. The computer of the tests has one card.
- [ ] Split large magnets, with a ring of ghost cells for the exchange energy. Today each rank keeps the whole magnet and
  all add up the light in its cells in every step or window.
- [ ] Hybrid runs and `design_gradient` on several ranks.
- [ ] Cuts that weigh cells with poles and absorbing layers more. Today all ranks get the same number of cells.

# Speed — after the release of 1.0

Ideas that wait until the features are complete. Try each at most three times.

- [x] The kernel of thin films on a graphics card, one work item per node (stop 7.3: batched `@localmem` `film_stage_gpu!` + coalesced 1D `film_slopes_gpu!`).
- [x] The sums between the field and the magnetic cells of a `DynamicLLG`, and those of an `InverseFaradayTorque`, which goes through
  eight octants of every Yee cell. Stop 7.3 added a verified uniform-grid fast path (`UniformYeeMagnet`, `UniformIFEBox`) with analytic energy fields,
  factored 8-octant cross products, and fused general octant reduction (4.6×–7.4× faster IFE and 1.3× faster LLG on RTX 3050). The 70-step Float64 test compares the two execution schedules over the pulse at a relative tolerance of `10⁻¹³`.
- [ ] Loading the package takes 0.07 s more with ForwardDiff (1.10 s). A dual number of our own, some 40 lines, would do for the energies.
- [ ] The CI job for Julia 1.12 takes two hours. Split the suite over several jobs, or run the long files on one version only.
- [ ] The exchange of fluxes in curved elements with `ADER_LTS`, which multiplies by dense matrices of each element: a quarter of the time for two gold
  spheres 5 nm apart. The curl of the series, already known, could take their place.
- [x] Memory with `ADER_LTS`: Stop 7.3 elided unused Runge–Kutta registers (`r`, `rP`, `rJ`) on 2D/3D `CPML`, `SphericalPML`, and `DispersivePoles`.
- [ ] An `EnergyLedger` looks at the fields after every Δt, and with `ADER_LTS` each look evaluates the fluxes once more (`sampled_fields`). A
  `FluxSpectrum` samples a few times per period only.
- [ ] Levels with few elements. Each takes a kernel launch for every kind of element in every step of its own.
- [ ] A change of the mesh (`RefinementPolicy`) with 70,000 tetrahedra takes 0.7 to 0.9 s, as long as 15 to 20 of the longest steps. Most of it goes into the operators
  of all elements, though few of them change: keep those of the others.
- [ ] The set-up of a scene with a large `DesignRegion`: with a million densities and eight million sites the grid takes 13 s and the derivatives of the mixtures 9 s, on one
  thread. The second run could keep the grid of the first one, and a search the parts of the scene that stay the same.
- [ ] Runs that stop when the light has left the scene. `tstop` is fixed now, for the light sent back too.
- [x] The absorbing layers of the second run on a mesh (`TransposedLayerState`): Stop 7.3 fused the three passes (`M q`, layer rates, `M⁻¹ rates`) into a single per-element CPU (`WorkMatrix`) and `@localmem` batched GPU kernel, eliminating the `u` buffer and two global passes.
- [ ] `design_gradient` with several models makes the mesh, its motion and its rates for each of them, also where the scenes are the same.
- [ ] For each parameter of the shapes `design_gradient` sets up the whole mesh twice, a little step to both sides: 0.5 s on a processor with 28,600 tetrahedra. With many
  parameters, such as the corners of a long wall, only the elements that move should be set up.
- [ ] The derivatives of an objective by the state of a magnet take one evaluation for every dozen numbers that it uses: 0.1 s for the mean m of 1,800 cells and 39 s for that of
  40,000. A number type that records the calculation would need one evaluation for all.
- [ ] The magnet's way back on graphics cards that are slow in Float64. With one derivative at a time in fourteen work items a cell takes 1.3 µs for a step on an RTX 3050. With all at
  once it takes 1.8 µs on a processor with six cores. The derivatives of a step written out by hand would need far fewer operations. Each constant of the magnet takes the steps again by
  itself. All in one launch would share the values.
- [ ] Memory while the light goes back: the fields of the run itself could wait on the host.
- [ ] A thin `SphericalPML` makes a generated mesh large: 102,000 tetrahedra with a layer of 0.2 µm, 20,000 with 0.6 µm around the same two gold spheres. The mesher could say so.
- [ ] The series of curved elements on a processor. The same functions compiled by Julia, on its own threads, take two thirds of the time that they take through
  KernelAbstractions (PoCL).
