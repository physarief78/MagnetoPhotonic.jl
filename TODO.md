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
- [ ] Measure low-frequency and grazing-incidence reflection under refinement.
  The 75° differential result was about −40 dB. Verify absolute reflection
  with calibrated 3D Si₃N₄/SiO₂ mode ports before claiming −60 dB across a band.
  Stop 2.4 measured a 2D guide of the same materials from 1.3 to 1.7 µm: at most
  −72 dB of the power comes back from layers of 0.32 to 1.5 µm (degree 4).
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
  cost of resolved films.
- [ ] Compare the rotation at 800 nm with a measurement. The tests cover the model alone.
