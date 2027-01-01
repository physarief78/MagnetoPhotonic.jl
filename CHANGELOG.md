# Changelog

## Unreleased: 1.0.0-DEV (branch v1-dev)

- Started the v1.0 rewrite. The v0.3.0 code is removed from this branch and stays on `main`.
- Added the stop-0.2 skeleton: `MaxwellModel`, then `discretize`, then `solve!` or `step!`; the
  term protocol (`validate_term`, `instantiate_term`, `apply_term!`, `term_energetics`, with the
  traits `acts_on`, `clock`, `provides`, `needs` and `Lagged`); a 1D Yee solver on
  KernelAbstractions; Drude and Lorentz poles with a trapezoidal update that keeps the discrete
  energy balance exact; a total-field/scattered-field plane-wave pulse; first-order Mur
  boundaries; the `FluxSpectrum` and `EnergyLedger` monitors; SI inputs with an optional Unitful
  extension; `Float64Precision` (default) and `MixedPrecision`.
- Changed conventions: fields vary as e^(−iωt), every DFT uses e^(+iωt), and loss gives Im ε > 0.
  v0.3.0 used both DFT signs.
- Changed the default precision to Float64 on every backend. v0.3.0 computed in Float32 on the GPU.
- μ₀ is the CODATA 2022 value 1.25663706127e-6 H/m. v0.3.0 used 4π × 10⁻⁷ H/m, which differs
  by 5.5e-10.

Stop 1.1 (Yee FDTD in 1D, 2D and 3D):

- One Yee scheme for every dimension. E and H are arrays of size (Nx, Ny, Nz, 3); an axis the
  scene does not have is periodic with one cell, so its derivatives vanish. Axes are uniform
  (`dx`) or graded (a vector of node positions).
- `Scene(; size)` in 1, 2 or 3 dimensions, with `Slab`, `Box`, `Sphere` and `Cylinder`.
  Shapes paint in the order they are added. Each E site gets the fill fraction of every
  medium in its averaging box: exact for slabs and boxes, sampled on 8 points per axis for
  curved shapes. ε∞ is averaged per site and stored as a class number with a table of 1/ε∞
  (no D array). Each medium keeps its own poles on mixed sites, so the order of disjoint
  shapes does not change the fields.
- New terms: `PointDipole`, `CPML` (complex-frequency-shifted, along any bounded axis) and
  `Periodic`. `PlaneWavePulse` runs along any axis whose transverse axes are periodic.
  `MurBoundary` stays 1D and now absorbs both transverse components.
- New monitor: `FieldTrace`. `FluxSpectrum` works along any axis and returns only the
  wavelengths and the flux (per unit length in 2D, per unit area in 1D).
- `EnergyLedger(; box = (from, to))` balances a box, in open domains too: the energy each
  term stores and dissipates inside it, the energy that has left through its faces
  (`outflow`, the discrete Poynting flux of Ē × H̄), and their sum, which stays constant to
  round-off. Sites on a face of the box count ½. Absorbing layers (`CPML`, `MurBoundary`)
  must lie outside the box; `PlaneWavePulse` and `PointDipole` report the work they do.
  Without `box` the ledger covers the whole scene, which must then be closed.
- `term_energetics(state, ws, box)` gives a term's energy inside a box, each site weighted
  by `box_weight`; `term_energetics(state, ws)` gives it on the whole grid. A term that
  does not report its energy declares with `changes_inside(state, box)` whether it changes
  fields inside a box.
- A `PlaneWavePulse` or a `FluxSpectrum` plane inside a CPML layer is refused.
- Fixed (changes results): a field set with `set_initial_field!` inside a dispersive medium
  lost energy on the first step, because the poles started from a zero previous field
  (0.14 % in the stop-0.2 ledger test). Terms now refresh their copies of the fields
  (`refresh_term!`), and monitors sample once before the first step.
- `validate_term` and `validate_monitor` take the grid instead of the settings.
  `set_initial_field!` takes one function of the coordinates that returns three components.
- `solve!` stops with the place, step and time of the first value that is not finite; it checks
  every 1024 steps.

Stop 1.2 (Yee FDTD fast, smoothed interfaces):

- `YeeFDTD(; subpixel)` sets how interfaces are put on the grid: `VolumeAverage()` (the
  default, as in stop 1.1) or `AnisotropicSubpixel()`. The latter gives each interface site
  between two non-dispersive media ε̃∞⁻¹ = ⟨ε⁻¹⟩ n nᵀ + ⟨ε⟩⁻¹ (I − n nᵀ) (Kottke, Farjadpour
  and Johnson 2008). Its off-diagonal parts couple the site to the four nearest sites of each
  other component, with symmetric weights, so the discrete energy stays exact; D is stored at
  those sites only. Sites with poles keep the volume average. Curved shapes then use the
  fraction cut off by the tangent plane instead of 8 samples per axis. On a row of ε = 12
  rods, E along the rods converges as dx² and E in their plane as dx^1.5, with errors 13 to
  120 times smaller than `VolumeAverage` at 160 cells per period.
- `discretize` refuses a courant number above the limit of the smoothed interfaces,
  1/√λmax of ε̃∞⁻¹, and the preflight prints the limit.
- `CPML` no longer has kernels of its own: `LinearMaxwell` stretches the derivatives inside
  its curl sweep, in every medium. A step on v0.2.0's production mesh (4099 × 190 × 100,
  Float32 fields) went from 80.1 to 55.1 ms. Each axis takes at most one `CPML`.
- New protocol function `runs_at(state, phase)`: a state can drop out of a phase in which
  its term may act but has nothing to do. `LinearMaxwell` acts at the end step only when
  interfaces are smoothed.
- `PointDipole` divides by the ε∞ of its site's class, which is the same value as before
  under `VolumeAverage`.
- `discretize` warns when the arrays take more than 95 % of the memory the device had free
  (the backend needs memory too). On Windows the driver puts memory that does not fit in
  system memory instead of failing, and the steps run much slower. The free memory comes
  from a new CUDA extension (CUDA.jl 6, a weak dependency); the preflight prints it, and
  its memory line now also counts arrays held in tuples.

Stop 2.4 (sources and monitors that Milestone 2 still needed):

- `CriticalPoint` poles run on Yee grids, with the same trapezoidal update as the other
  poles, so the discrete energy balance stays exact.
- `PlaneWavePulse(; box)` works on Yee grids: the total field fills a box and the scattered
  field the rest. The incident field comes from a plane wave of the grid itself, so an empty
  box leaks no more than rounding errors.
- `FluxSpectrum(; box)` measures the flux out of a box with both solvers, and
  `FluxSpectrum(; sphere)` out of a sphere with `NodalDGTD`. A monitor in the scattered field
  gives scattering, one in the total field absorption.
- `NodalDGTD` takes `FluxSpectrum`, `EnergyLedger`, `PointDipole`, `Periodic` and a
  `PlaneWavePulse` that enters at a plane, in 2D and 3D, on the CPU and on CUDA. The ledger
  lists the work of each source, the energy stored and lost in each term, and the outflow. The
  loss of the upwind flux counts for `LinearMaxwell`, and the sum drifts only by the error of
  the time stepping.
- `GmshMesher` cuts the mesh along the surfaces of sources and monitors, repeats it at the two
  ends of a periodic axis, and says clearly when it cannot draw a shape.
- An inverted element throws an `ArgumentError`, like the other faults of a mesh.
- New example `rod_both_solvers.jl`: the scattering width of a rod from both solvers.
- `discretize` warns about a curved metal on a Yee grid. The cells on its surface mix metal and
  vacuum and absorb too much: a gold rod of radius 50 nm on cells of 2 nm absorbs up to five
  times the exact power between 600 and 800 nm.

Stop 3.1 (thin films with `NodalDGTD`):

- `NodalDGTD(film = SheetFilmGSTC())` treats every `Box` and `Slab` at most 20 nm thick
  (`max_thickness`) as a sheet, in 2D and 3D, on the CPU and on CUDA. The mesh leaves the
  layer of the film empty, and one film element joins each pair of opposite faces. It keeps the
  thickness of the film, holds its mean fields and its poles, and lets the fields vary linearly
  across it. For an 8 nm slab of GdFeCo, the refined 50 nm benchmark at 800 and 532 nm
  agrees with the optical model to 1e-5 in transmission and reflection and 2e-5 degrees
  in Faraday and Kerr rotation. The 100 nm example uses a coarser, generated mesh.
- `NodalDGTD(film = VolumetricFilm(layers = 1))` fills the same layers with flat elements, as a
  reference on the same mesh. In 3D the time step of the sheet is 1 to 3 times that of one
  layer at 8 nm, 2 to 6 times at 4 nm and 3 to 11 times at 2 nm.
- A wave can propagate through a sheet. The total-field boundary of a `PlaneWavePulse`
  must stay off the entire film layer, including vacuum patches. Flux surfaces may
  cross the film along its plane. A dispersive film must stay outside the CPML over
  its full thickness.
- Fixed (changes results) — `FluxSpectrum` planes now exclude transverse CPML layers
  in both solvers. Use `include_layers = true` to reproduce the earlier full Yee plane.
  A position outside a nonperiodic axis raises an error. Periodic positions wrap.
- Saved Gmsh meshes use metres for periodic translations and entity bounds as well
  as nodes. Regenerate older periodic or sheet files from their scene before reuse.
  A tagged film gap needs the matching film selection at assembly.
- Film assembly checks material boundaries throughout each face extrusion and
  rejects mixed faces and conflicting medium names. The 2D initialization checks
  also apply to film fields. Zero-drive poles are omitted to keep energy finite.
  The positional Drude and Lorentz constructors retain zero gyrofrequency.
- New term `VoigtGyrotropy(; magnetization)`: a constant magnetization turns the current of the
  `Drude` and `Lorentz` poles that have an `omega_c`. The rotation term does no work on
  the current and preserves the passive pole energy balance in continuous time.
  `permittivity(medium, ω, m)` gives the tensor. The term runs with
  `NodalDGTD`, in 2D with m along z.
- `GmshMesher` leaves the layers of thin films empty and gives their two sides the same faces.
  `generate_mesh(model, options; degree, film)` does the same for a mesh to save.
- New example `film_rotation.jl`: the Faraday and Kerr angles of an 8 nm film next to the exact
  ones.

Stop 3.2 (waveguide ports with `NodalDGTD`, in 2D and 3D, on the CPU and on CUDA):

- `ModePort(; position, axis, direction, modes, window, index)` marks a cross-section of a
  waveguide. `guided_modes(ws, port; wavelength)` returns its modes: the effective index and E
  and H for 1 W. They solve the full vector equation of H for the whole complex permittivity
  tensor, so TE and TM parts mix, modes may be lossy, and β₊ ≠ β₋ in a magnetized guide. The
  finite elements follow the faces of the mesh, curved ones included.
- `ModeSource(port; wavelength, duration, mode, power, delay)` launches a pulse of one mode in one
  direction. The profile follows the frequency across the band of the pulse. The source reports
  its work to an `EnergyLedger`.
- `SParameterMonitor(ports; wavelengths)` returns the scattering parameters of a device that a
  `ModeSource` drives, and the effective indices at each port. It measures the amplitude of a mode
  with the mode of the reversed magnetization (Lorentz reciprocity), so it holds for lossy and
  magnetized guides.
- A port may cross a thin film along the guide, as a `SheetFilmGSTC` too: the mode is computed with
  the film resolved, and the film elements get their share of the source.
- `GmshMesher` puts element faces in the planes of the ports, under the facet names `port/<i>`.
- `discretize` warns when the CPML layers of a 3D mesh are too strong for their elements: fields
  then grow where layers overlap. At degree 4 and 5 the default layers are too strong for two
  elements across in vacuum and for three in silica, at degree 3 for three in silicon. A layer in
  a medium of index n is n times stronger than in vacuum, so `reflection = 1e-8^(1/n)` gives it
  its strength in vacuum.
- New example `one_way_guide.jl`: S₂₁ and S₁₂ of a Si₃N₄ guide with 8 nm of magnetized GdFeCo.

Stop 3.3 (waves in any direction, Bloch-periodic cells and far fields, in both solvers, on the CPU and on CUDA):

- Changed results of runs with a medium in an absorbing layer: σ of `CPML` and `SphericalPML` is
  divided by the refractive index of that medium, so `reflection` means the same in glass as in
  vacuum. Before, a layer in a medium of index n was n times as strong as asked, which needed finer
  elements. A layer that holds several media takes the smallest index, one with a dispersive medium
  takes 1, and the two ends of an axis may differ. Runs with vacuum in the layers are unchanged to the
  last bit. `reflection = R^n` gives the old layer of the reflection R.
- `HuygensSurfaceSource(wave; box)`, `(wave; sphere)` with `NodalDGTD`, or `(wave; position, axis)`
  brings a `PlaneWave` or a `GaussianBeam` into a region through the equivalent currents on its surface.
  The wave takes any direction and any polarization, circular ones included, in any medium without
  poles. On a Yee grid it is a wave of the grid itself, so an empty region leaks only rounding errors.
- `BlochPeriodic(; x, y, z)` or `BlochPeriodic(wave, axes...)`: periodic boundaries with a phase from
  cell to cell, for light at an angle, for lattices of dipoles and for the bands of photonic crystals.
  The fields are complex. `PlaneWavePulse`, `ModeSource`, `SParameterMonitor` and `SheetFilmGSTC`
  do not take it.
- `NearToFarMonitor` with a `box` or a `sphere` gives the far field in the listed `directions`. With
  the `position` of a plane across a periodic cell it gives the complex amplitude, the direction and
  the power of each diffraction order.
- `incident_spectrum(wave, wavelengths)` and `dipole_spectrum(dipole, wavelengths)` give the energy that a
  source brings, in the units of `FluxSpectrum`, for cross sections and Purcell factors.
- `GmshMesher` puts element faces on the surfaces of the new source and the new monitor, under the
  facet names `source/<i>` and `monitor/<name>`.
- New examples `oblique_grating.jl`, `photonic_bands.jl` and `dipole_beside_sphere.jl`.

Stop 4.1 (magnets heated by light, ports on Yee grids and polygons, in both solvers, on the CPU and on CUDA):

- New term `FourTemperatureLLB(medium; easy_axis)`: the light that the poles of a medium absorb heats the electrons
  of a ferrimagnet, and the temperatures of electrons, lattice and spins drive the Landau–Lifshitz–Bloch equation of its
  two sublattices. The physics and the parameters (`Ferrimagnet`) are those of v0.3.0 with its calibrated switching rule,
  apart from the corrections below. The magnetic cells are boxes of their own, the same for every grid and mesh.
- The absorbed energy goes to the magnetic cells without loss: the sum over the cells equals what the poles have taken, up
  to rounding errors on Yee grids and in resolved films and to 1e-9 in a `SheetFilmGSTC` (3e-9 in mixed precision).
- `VoigtGyrotropy()` without a `magnetization` follows the magnetization of the `FourTemperatureLLB`. The term also
  runs on Yee grids now, in every direction of the magnetization. In an element of a mesh the magnetization is a
  quadratic polynomial, no longer a constant, so a pattern may be finer than the elements.
- `magnetic_state(ws)` gives the state of the magnet, a `MagneticState`. It evolves on without light with `evolve!`,
  starts another run (`initial = state`), or stays fixed for a probe (`VoigtGyrotropy(magnetization = state)`). `fields`
  lists its values, and the monitor `MagnetTrace` records the means over the magnet.
- Corrected against v0.3.0: the anisotropy energy that the spins release now heats them. v0.3.0 took it from
  them, against the conservation of energy. In four test pulses this moved the electron temperature by at most 0.04 K and the
  magnetization by at most 1.3e-4. The table of the equilibrium magnetization no longer has zeros at 12 temperatures
  between 8 and 30 K, where the Brillouin function of v0.3.0 overflowed.
- Left out from v0.3.0: the switching models `:forced` and `:physical`.
- `ModePort`, `guided_modes`, `ModeSource` and `SParameterMonitor` run on Yee grids, in 2D and 3D. The modes are those
  of the grid itself, for the full permittivity tensor: along a uniform guide S₂₁ is the phase factor of the mode to 1e-9,
  and S₁₁ stays below 3e-6.
- `YeeFDTD(whole_cell_metals = true)` builds curved and slanted metals from the cells whose centres lie in them. A gold rod
  of radius 50 nm on cells of 2 nm absorbs 5 to 9 % too much instead of 37 to 410 %.
- New shapes: `Polygon`, a prism with any straight-edged outline along any axis, and `Strip`, a guide of any width along
  a path, with `cosine_bend` and `circular_bend` for bends. Yee grids take their exact volume fractions, and automatic
  meshes their exact faces. A thin film may cross them.
- `GmshMesher(h_media = (medium => h,))` gives the elements of a medium a size of their own.
- New examples `switch_and_read.jl` (a pulse reverses a GdFeCo film, and a probe reads it) and `y_branch.jl`.

Stop 4.2 (ferromagnets and the inverse Faraday effect, on the CPU and on CUDA):

- New term `DynamicLLG(medium; saturation, damping, cell, energies)`: the magnetization of a ferromagnet follows the
  Landau–Lifshitz–Gilbert equation in the field of the simulation and acts back on it, so spin waves, ferromagnetic
  resonance and their radiation come out of Maxwell's equations. Yee grids in 1D, 2D and 3D and 3D meshes of `NodalDGTD`.
- Each step is an implicit midpoint rule with an exact solution: |m| = 1 to rounding, and the damping never adds energy.
  On Yee grids the energy of the field, the magnet and the losses adds up to rounding errors, also with surfaces that cut the
  cells of the grid.
- The energies `Zeeman`, `UniaxialAnisotropy` and `Exchange`, and those a user adds with one formula: the effective field
  comes from automatic differentiation. This needs the package ForwardDiff, a new dependency.
- `temperature` adds the heat bath of the stochastic LLG equation.
- New term `InverseFaradayTorque(medium; strength, wavelength)`: circular light acts on the magnetization like a magnetic
  field along its spin. For a `DynamicLLG` or a `FourTemperatureLLB`, in both solvers and in films of both kinds.
- `SpinState` holds the magnetization of a ferromagnet as `MagneticState` does for a ferrimagnet: `magnetic_state(ws)` takes it from a
  run, `evolve!` moves it without light, and it starts another run or turns a probe. Built from numbers alone, it is a small
  simulator for blocks of spins.
- Changed (results with `noise = true`): the heat bath of the `FourTemperatureLLB` leads to thermal equilibrium exactly. The random field of
  v0.3.0 made the fluctuations of the ferrimagnet across its easy axis about 1.2 times too strong at 300 K. Near the threshold the heat
  bath now decides more often which cells switch: of cells of 4 × 20 × 20 nm³, 10 to 90 % switch between 217 and 228 MJ/m³ absorbed, and
  between 216 and 218 MJ/m³ with the rules of v0.3.0.
- Fixed (changes results): close to full order the `FourTemperatureLLB` stops the growth of |m|. As in v0.3.0, it stopped the turning of m
  with it, so a cold magnet stood still: 10 T for 100 fs turned it by 1e-4 rad in place of 0.176. Now m turns freely, and moments that
  recover from m = 0 in random directions reach the easy axis within some nanoseconds. Without noise and without a field across m, the state after a
  pulse changes by less than 2e-6, and by 5e-4 at the threshold of switching.
- The sublattices of the `FourTemperatureLLB` turn by the midpoint rule in the field that they share. Their exchange, up to 3000 T, turns m by half a
  radian in 1 fs, for which the explicit steps of v0.3.0 are unstable; the rule above had hidden this. Now the slow motion of the magnet is right
  to 1e-4 in steps of 1 fs and to 4e-3 in steps of 4 fs.
- A ferromagnet may reach through the absorbing layers of a Yee grid. Slow waves of a strong magnet can grow there in a long run unless
  the layer has a shift (`alpha_max`), and `discretize` warns about it.
- Fixed: a magnet that is the background of a scene without shapes stopped with an error on Yee grids.
- New in the protocol: `uses(term)` names quantities that a term reads if another one provides them, and `check_time_step(state, ws)` runs
  once the time step is known.
- New examples `ferromagnetic_resonance.jl` and `light_driven_precession.jl`.

Stop 5.1 (local time steps on DG meshes, in 2D and 3D, on the CPU and on CUDA):

- `NodalDGTD(stepper = ADER_LTS())` gives each element a time step near its own stability limit: Δt, Δt/2, Δt/4, …, with a factor of at most two
  between neighbours. An element extrapolates its fields and the variables of its poles or layer by a Taylor series, which begins with the
  rate of its neighbours, and then exchanges fluxes of the time integrals with them. The default stays `stepper = RungeKutta()`,
  whose results have not changed.
- Two gold spheres 5 nm apart (63,925 tetrahedra of degree 3, Float32, RTX 3050) take 165 s in place of 495 s, and two gold rods 5 nm
  apart (5,910 triangles of degree 4, Float64) 44 s in place of 173 s. The errors against the exact solutions are at most 1 % larger than with `RungeKutta`.
  On six threads of a Ryzen 5 8500G, in Float64, the spheres run 1.6 times faster and the rods 2.7 times.
- All media, sources, absorbing layers and monitors take local steps, and so do magnets whose magnetization changes. `SheetFilmGSTC` does not: use
  `VolumetricFilm()` or `RungeKutta()`. A `PointDipole` must lie outside dispersive media.
- Monitors sample between the longest steps and never change them. An `EnergyLedger` drifts by 1e-5 to 1e-2 with local steps.
- The preflight lists how many elements take which step, and how many updates that saves.
- New in the protocol: `series_memory(state)` gives the variables that a term keeps inside its elements to the Taylor series, and
  `sampled_fields(ws)` the fields that monitors see.
- New example `nanogap.jl`.

Stop 5.2 (DG meshes that follow the fields, in 2D and 3D, on the CPU and on CUDA):

- `NodalDGTD(refinement = RefinementPolicy(tolerance = 1e-2))` halves elements where the fields need smaller ones and joins the halves when the light is
  gone. It takes `stepper = ADER_LTS()`. Dispersive and magnetized media, plane waves, beams, dipoles, absorbing layers, periodic and Bloch-periodic cells,
  spectra, far fields, traces and ledgers work with it. Magnets that change, `ModeSource`, `SParameterMonitor` and films given with `film` do not yet.
- Splitting preserves the represented fields. Coarsening projects them onto a smaller basis. An `EnergyLedger` counts the change in stored
  energy as dissipation. On curved elements numerical integration can give a small apparent energy increase.
  Mesh changes take place between the longest steps. Reading results leaves the simulation unchanged.
- `FieldTrace` requires finite coordinates in the scene. Adaptive DG traces interpolate inside the initial mesh and reject points outside it.
  Element searches now include large elements surrounded by many smaller ones.
- This saves time where a short pulse crosses a long scene: over 25 wavelengths in a 3D bar (degree 3, RTX 3050) 18 s in place of 87 s for the same error. At sharp
  edges a run finds the place of the small elements by itself: a row of square gold rods takes 7.5 s (at most 980 triangles, 6 threads), and a fixed mesh with 5 nm
  elements in the gold is less accurate after 86 s. For two gold spheres 5 nm apart (Float32, RTX 3050) it takes 172 s, and the mesh that the mesher makes by itself
  has the same errors after 165 s, or 495 s with `RungeKutta`.
- A curved surface keeps the shape that the first mesh gives it.
- `max_elements` limits accepted meshes. Oversized split requests are screened before tree expansion. CUDA checks estimated array storage
  for both meshes during refinement and coarsening. A failed rebuild restores the previous tree and error history.
- Fixed (stop 5.1): `ADER_LTS` could become unstable on triangles that a curved edge almost folds, with an angle of about 1° or less between the arc and
  the next edge. Such triangles now take shorter steps. All others keep theirs.
- New in the protocol: `supports_refinement(x)` tells whether a term or a monitor can follow a mesh that changes, and `carry_over!` moves its variables.
- New example `adaptive_mesh.jl`.
- The tests can run in parts, for example with `Pkg.test("MagnetoPhotonic"; test_args = ["steps", "quality"])`. On GitHub each part has a job of its own.

Stop 6.1 (design gradients on Yee grids, in 1D, 2D and 3D, on the CPU and on CUDA):

- `design_gradient(f, model, settings; tstop)` returns the value of a function of the results and its derivatives by all densities of a design, for about the
  price of two runs. `f` may use every `FluxSpectrum`, `FieldSpectrum`, `SParameterMonitor` and `NearToFarMonitor`. With several models, for example one for
  each port, it takes the results of all.
- The second run sends light back from the monitors through the scene with −**m**, and with −**k** in a `BlochPeriodic` cell. So the derivatives hold for one-way
  devices too. They are those of the discrete equations and agree with centred differences to 1e-9 when no light is left at `tstop`. `unsettled` measures
  what is left, and above 1 % there is a warning.
- `DesignRegion(medium; from, to, density, radius, steepness)` is a box that a medium fills in part, for `YeeFDTD`. `radius` smooths the pattern, and
  `steepness` pushes it towards one medium or none. Metals and other dispersive media work, magneto-optic media in the region itself do not yet.
- `FieldSpectrum(position, wavelengths)` is the spectrum of E at a point, in both solvers.
- New example `isolator_design.jl`.

Stop 6.2, first part (gradients by shapes on DG meshes, in 2D and 3D, on the CPU and on CUDA):

- `design_gradient(f, model, θ, settings::NodalDGTD; tstop)` returns the value of a function of the results and its derivatives by the places and sizes θ of the
  shapes, for about the price of three runs. `model(θ)` returns a model, or a tuple of models. θ is a number, an array, or a tuple or named tuple of them, and
  the gradient has its form. All shapes work, curved ones too, and all monitors that a `DesignRegion` takes.
- The vertices of the mesh follow the surfaces, and the others their neighbours. In the elements that move the change of the discrete rates is known, so
  the derivatives are those of the discrete equations. They agree with centred differences to 3e-7 in 2D and to 4e-5 in 3D when hardly any light is left at `tstop`.
  For a gold cylinder they agree with Mie theory to 1e-7 for scattering and 3e-5 for absorption.
- The second run sends the light back with −**m** and −**k**. Its absorbing layers are the exact transposes of those of the first run, so the reciprocity of a step on a
  mesh now holds to 1e-13 with layers too. The film discrepancy observed here is addressed in Stop 7.1.
- `moved_mesh(mesh, from, to)` moves the mesh of one model to another with the same shapes at other places and in other sizes. `moved_mesh(mesh, model, θ, θ′)` moves it as
  `design_gradient` does, for a check by finite differences. An error says when an element would collapse.
- Fixed (stop 6.1): a `FieldSpectrum` on a 3D mesh with `RungeKutta()` stopped with an `InexactError` before the run, because it chose the time between its
  samples before the time step was known.
- New example `dimer_design.jl`.

Stop 6.2, second part (gradients of runs in which light changes a magnet, on Yee grids and DG meshes, on the CPU and on CUDA):

- With a `FourTemperatureLLB` in the models, `design_gradient(f, model, θ, settings; tstop)` returns the value of a function of a `MagnetTrace` or a
  `MagnetSnapshot` and its derivatives by the numbers θ of the light and of the magnet: amplitude, duration, delay, wavelength, power or dipole moment of any source, the constants of
  the `Ferrimagnet` but its Curie temperature, and the strength of an `InverseFaradayTorque`. It takes as long as two to three runs, however many numbers of the light
  there are, a little more for each constant of the magnet, and longer for a magnet of many cells: four runs with 1,800 cells in 3D on an RTX 3050, and seven with 14,400.
- The light goes back through all steps by reciprocity, with −**m** and −**k**, and each magnetic cell takes its steps again with numbers that carry their derivatives. On Yee
  grids the derivatives are those of the numbers that the run returns, and agree with centred differences to about 1e-9 of the largest of them. On meshes they are those for exact
  steps in time, and agree to between 1e-9 and 4e-6. The run keeps the light of as many steps as fit into the memory, and repeats the others from copies of its state.
- `FourTemperatureLLB(…; smooth = true)`, which these gradients need, lets the thresholds of the model take effect at the moment at which they are crossed. By default they take
  effect at the next step, so the result of a run jumps a little when the light changes a little. On average both differ by some 1e-4 or less. With steps of 1 fs in the dark single
  cells whose magnetization is near zero were off by up to 2e-2 by default, and by 6e-4 with smooth steps. The default and its results stay as they were.
  `evolve!` has the same keyword.
- New monitor `MagnetSnapshot(; after)`: the state of the magnet at the end of a run, or some time later in the dark.
- Fixed (stop 3.2, changes results a little): on a mesh the modes of a port took up a small part of the next solution, which is of no use, and which one that was could
  depend on chance. The dual fields change by up to 1e-5 of their size.
- The warning about a graphics card that is nearly full, and the free memory in the summary of a run, now count what other programs hold on the card. On Windows they did not.
- New example `switching_threshold.jl`.
- Fixed a case where cancellation in the large-objective shortcut discarded a nonzero gradient. A monitor named `design_light` now keeps its own results.
- Shape-gradient objectives can combine changing devices with fixed references. The reference requires only a forward solve.
- Gradient calculations reject nonfinite objectives and invalid perturbations, check model counts and preserve named parameter ordering.
  Shape probing advances even for subnormal parameters. A gradient that falls to zero late in a spectral run now reports `unsettled = Inf` and warns.

Stop 6.3 (gradients of coupled Maxwell–`DynamicLLG` ferromagnet runs, on Yee grids and 3D DG meshes, on the CPU and on CUDA):

- With a `DynamicLLG` in the models, `design_gradient(f, model, θ, settings; tstop)` returns the value of a function of a `MagnetTrace` or a
  `MagnetSnapshot` (`m` and `energy`, including dark evolution `after > 0`) and its derivatives by the numbers θ of the light and of the magnet:
  source pulse parameters at fixed placement, `SpinLaw` parameters (`saturation`, `damping`, `gyromagnetic_ratio`, `demagnetization`, positive `temperature`), built-in
  (`Zeeman`, `UniaxialAnisotropy`, `Exchange`) and custom local or asymmetric pairwise `MagneticEnergy` parameters, `initial` magnetization
  (constant tuple, spatial function or saved directions), and nonzero `InverseFaradayTorque.strength`. Works on 1D–3D `YeeFDTD` (including `AnisotropicSubpixel`) and
  3D `NodalDGTD` (`RungeKutta`), with or without `DispersivePoles`, `VoigtGyrotropy`, `InverseFaradayTorque`, `Periodic`, `CPML`/`SphericalPML`,
  and thermal noise (`temperature > 0`), in `Float64Precision()` and `MixedPrecision()`.
- The way back uses an exact analytic reverse-mode transpose of the implicit-midpoint LLG step (`llg_step_vjp`), nested-dual differentiation
  for arbitrary local and pairwise `MagneticEnergy` terms (`SpinTag ≺ EnergyTag`), exact transposes of the stray-field reaction and Maxwell–LLG
  coupling operators, and light reciprocity with −**m** and −**k**, with chunked checkpointing in both the coupled stage and dark evolution.
  On a DG mesh, source and gyrotropy derivatives use the transpose of the five or fourteen Runge–Kutta stages. The record keeps stage currents
  only in the magnetic elements with active gyrotropic feedback. The memory estimate includes these currents.
  Tests compare individual and directional derivatives with centred differences at fixed time steps and check CPU–CUDA agreement in both precisions.
- Magnetic energy and effective-field sensitivities now difference individual energy terms before summing them to preserve weak contributions.
  Both parameter perturbations must preserve the DG time step, the coupling between cells and the thermal noise sequence. Temperature can stay fixed at zero.
  The gradient releases completed forward records even if evaluating the objective or a subsequent model fails.
- The original 3D DG timings predate the Runge–Kutta stage products. On the 504,000-cell 3D Yee film on an RTX 3050 a gradient took
  4.1–5.6 runs with 1,800 magnetic cells and 5.4–7.4 runs with 14,400 cells.
- `MagnetSnapshot(; after, step)` now also supports `DynamicLLG`, recording `m`, `energy`, and cell coordinates after optional dark precession.
- Fixed (stop 6.2): in `YeeLightBack`, the adjoint inverse Faraday drive on `AnisotropicSubpixel` sites now applies the subpixel tensor
  end-step, reducing the gradient error on a 3D smoothed dielectric sphere from 5e-4 to 8.6e-11 (fixing both `DynamicLLG` and `FourTemperatureLLB`).
- Fixed (stop 6.2, Julia 1.12 compatibility): removed a captured-variable box in `part_shift(::SurfacePart, ::Polygon, …)` and made
  the static-vertex check in `moved_points` independent of `Dict` hash order.
- In `magnon_design.jl`, 15 iterations tune a fixed-fluence circular pulse on a 400 nm garnet film (20 exchange-coupled cells) on a gold mirror.
  The absolute n = 1 projection of m_y after 20 ps rises 3.2× (10.2× for its square). A separate run ranks ten independent sensitivities at 0.02 rad initial tilt.

Stop 7.1 (two-way hybrid Yee FDTD – Nodal DGTD coupling, in 2D and 3D, on the CPU and on CUDA):

- `HybridFDTD_DGTD(; yee, dg = NodalDGTD(), box, padding = 3)` compiles one `MaxwellModel` onto a `HybridWorkspace` uniting an outer `YeeFDTD` grid with an
  embedded `NodalDGTD` box (supplied mesh in local or global coordinates, or automatic `GmshMesher`), in 2D (TE) and 3D, on CPU and CUDA, in `Float64Precision()`
  and `MixedPrecision()`.
- Two-way subcycled coupling snaps `box` to exact Yee nodes, matches the outer step with `m_sub = 2 m_half` inner DG Runge–Kutta substeps, computes exterior
  DG traces via compact collar-only unstretched Yee lookahead (`collar_lookahead_E!`/`H!`, zero full-grid copy, zero CPML mutation, exact `BlochPeriodic` phase
  wraps across upper periodic boundaries), and injects DG fields back into the Yee interior with smooth Hermite collar blending (`3t² − 2t³`).
- In 10,000-step runs without sources, sampled field norms stayed bounded for the tested PEC cavities and CPML cases. The field norm counts the
  overlap twice and can increase between samples. Peak trace differences relative to the standalone Yee peak amplitude were `4.08×10⁻⁶`
  (2D x-slab), `2.90×10⁻⁵` (2D closed box), `1.27×10⁻⁵` (2D oblique dipole), `5.12×10⁻⁵` (2D `BlochPeriodic` 25°), `3.07×10⁻⁵` (2D glass ε = 2.25),
  `3.21×10⁻⁵` (3D closed box). Reflected power was `|S₁₁|² = 2.24×10⁻⁸` (`−76.5 dB`, `|S₂₁|² = 0.9998`) for a TE mode in a Si₃N₄/SiO₂ waveguide crossing the box.
- Supports dispersive curved scatterers, `SheetFilmGSTC`, `VoigtGyrotropy`, `FourTemperatureLLB`, `DynamicLLG`, and `InverseFaradayTorque` inside the DG box
  (local `EnergyLedger` drift `2.5×10⁻⁸` on an 8 nm GdFeCo sheet film, agreeing with standalone DG to `0.11–0.39%` in electron temperature and fluxes; `7.1×10⁻⁸`
  on a 3D `DynamicLLG` ferromagnet). `results`, `fields`, and `magnetic_state` return coordinates in global SI units.
- On a 3.6 × 3.6 µm scene around a curved 80 nm gold cylinder, a 0.6 × 0.6 µm DG box (`2.8%` of the scene area, `706` vs. `3,642` triangles) matches exact
  Bessel–Hankel Mie widths with relative L² errors of `0.45%` in scattering and `0.33%` in absorption over nine wavelengths (`2.16×` faster on CPU and `2.13×` faster on an RTX 3050 in Float64 than full-domain
  `NodalDGTD`). On a 3D curved gold sphere (`4,664` vs. `18,379` tetrahedra), `HybridFDTD_DGTD` runs `6.04×` faster on an RTX 3050 in Float64 (`95.2 s` vs.
  `574.8 s`, `75.3` vs. `100.2 MiB`) and `2.62×` faster in Float32 (`17.2 s` vs. `45.0 s`).
- `step!(ws::HybridWorkspace)` allocates `0` bytes on CPU; `RunState` checkpoint/restore is bit-exact on CPU and CUDA; CPU/CUDA Float64 parity holds to `< 10⁻¹¹`;
  3D CUDA integrates into the fused DG ping-pong stage schedule (`supports_starts_stage = true`).
- Fixed (stop 6.2 technical debt): resolved the `~10⁻⁴` `SheetFilmGSTC` reciprocity discrepancy down to machine precision (`1.2×10⁻¹⁶`–`5.0×10⁻¹⁶`). Added
  `TransposedFilmLayer` (`M_face⁻¹ D M_face`) in `src/terms/sheet_film.jl` for films crossing CPMLs, and verified the exact `(d/12) Kᵀ M_face K`
  tangential-slope inertia contribution in the reciprocity bilinear form $W_{\mathrm{eff}}$ (and volume $W_q$ for off-film excitations) in `test/shape_design.jl`.
- New example `hybrid_gold_cylinder.jl`.

Stop 7.2 (persistent HDF5 checkpointing and restart files, schema v1, on CPU and CUDA):

- Added optional `HDF5` (`0.17`) weak dependency and `MagnetoPhotonicHDF5Ext` extension (`Project.toml` core `[deps]` unchanged at 7 packages).
- Exported `save_checkpoint(path, state; metadata = nothing)`, `load_checkpoint!(target, path; check_model = true)`, `load_checkpoint(path)`,
  `resume_from(path, model, settings; backend = CPU(), precision = nothing, units = nothing, verbose = false, check_model = true)`, and
  `checkpoint_info(path)`, plus optional `checkpoint_path = nothing` and `checkpoint_every = 0` keywords on `solve!` and `run_to!` for
  `YeeWorkspace`, `DGWorkspace` and `HybridWorkspace`. Added `public` protocol hooks `checkpoint_state` and `restore_checkpoint_state!`
  (with an automatic fallback for supported numeric arrays, mutable scalars and references).
- Protect the previous file on a failed write or rename. Reject unsupported rank counts, inconsistent clocks,
  invalid field data and incompatible model parameters before loading. Rebuild an adaptive tree separately
  and install it after its fields and monitor data have been restored. Preserve normalized spin axes exactly.
- Schema-versioned (`format = "MagnetoPhotonic.Checkpoint"`, `schema_version = 1`), atomic sibling-temp-file HDF5 layout with `/provenance`
  (package version, pure-Julia `.git/HEAD` SHA, Julia version, pure-Julia UTC ISO-8601 timestamp, backend, precision, `OpticalUnits`,
  SHA-256 `manifest_hash`, `mesh_hash` and backend-independent `solver_fingerprint`, `mpi_ranks = 1`), `/clock`, `/geometry`, `/fields`,
  `/refinement`, `/terms`, `/monitors`, and optional `/metadata`.
- Canonical unpadded DG storage (`1:Np`, excluding Bloch ghosts and `ADER_LTS` neighbour columns), explicit `(re, im)` complex array encoding,
  and zeroed Runge–Kutta stage registers enable compact files and direct CPU ↔ CUDA migration without relaxing `check_model`.
- Full monitor serialization (`FieldTrace`, `PointTraceState`, `FluxSpectrum` Yee/DG incl. `SheetFilmGSTC` edges, `FieldSpectrum`, `NearToFarMonitor`,
  `SParameterMonitor` Yee/DG, `EnergyLedger` Yee/DG incl. all six `PowerIntegral` meters, `MagnetTrace`, `MagnetSnapshot`), adaptive `ElementTree` /
  `RefinementPolicy` split replay with exact curved-element metric restoration, and exact Philox thermal-noise continuation for `FourTemperatureLLB`,
  `DynamicLLG`, and standalone `MagneticState` / `SpinState`.
- Test same-backend restarts against uninterrupted runs, and compare mid-pulse restarts across CPU and CUDA
  for 3D Yee, 3D DG with CPML, dispersive and magnetic terms, adaptive DG and 3D hybrid runs.
- New example `checkpoint_and_resume.jl` and test part `checkpoint` (`test/checkpoint.jl`).

Stop 7.3 (CPU/GPU performance engineering and Roofline analysis):

- Added automated Roofline telemetry (`src/core/roofline.jl`, zero new core dependencies): exported
  `RooflineReport`, `roofline_report`, `step_work`, and `stream_bandwidth`, plus device hardware
  query hooks (`device_name`, `device_peak_bandwidth`, `device_peak_flops`, `device_used_memory`,
  `time_device`) in `src/core/device.jl` and `ext/MagnetoPhotonicCUDAExt.jl`. Extended `preflight`
  to print estimated work per step. The model includes 2D DG layers and poles, unfused
  RK field updates, and the active pole count of each Yee material. STREAM alone
  leaves the Roofline bound unknown. Invalid timing parameters fail before stepping.
- Added optional `measure_peak = true` for CUDA pool usage during warmup and stepping.
  The default preserves the pool’s high water mark. A disabled pool leaves usage unavailable.
- Set 3D `YeeFDTD` GPU curl workgroups to `(32, 4, 1)` for mixed precision and retained
  backend selection for real Float64. Interleaved tests on five RTX 3050 grids found that
  backend selection improved Float64 medians by about 2–5% over `(32, 4, 1)` with the same
  host allocations. One-dimensional sweeps use `(256, 1, 1)`. In mixed precision
  `(32, 4, 1)` takes 2–11% less time than backend selection on five of the six grids and
  1.5% more on a plain `128³` grid. Against `f7702b2`, three alternating pairs of launches on an idle card gave
  1.071 → 1.089 ms for that grid and 1.575 → 1.451 ms with a subpixel sphere.
  Across 12 Yee configurations, modeled bandwidth was 125.4–150.5 GB/s on this RTX 3050.
- Tuned 3D matrix-free `NodalDGTD` CUDA element batches and skipped the bulk Runge–Kutta
  residual read on stage 1. The report separates ideal traffic from the estimate including
  uncached face reads. FP64 rates use the device-reported precision ratio and typical clock.
- Added a GPU kernel for straight tetrahedra of degree 2 and higher. On a flat face
  the upwind flux has two independent tangential components because **f**ᴴ = −Z⁻ **n** × **f**ᴱ.
  The kernel lifts those two components, reconstructs all six and packs derivative,
  field and lift data in groups of four (`Vec4`). Degree 1 retains the original kernel.
  Curved elements use quadrature normals and skip the flat-face normalization.
- In paired tests on an idle RTX 3050, steps were 1.22–1.34× faster on straight meshes
  of degrees 3 and 4, 1.07–1.11× on mixed straight/curved meshes and 1.12–1.21× with sheets.
  In mixed precision the two straight degree-4 cases reached 59.0% and 61.1% of nominal
  bandwidth, up from 44.8% and 45.7%. A separate run with nonzero fields reached 53.2%
  and 54.0%. These comparisons use six scalars per face and assume neighbour reuse.
  `step_work` now counts the eight scalars stored per packed face. The RTX 3050 Float64
  results are consistent with a compute limit near the measured 118 GFLOP/s multiply-add rate.
- Replaced the 1-thread-per-face CUDA `SheetFilmGSTC` kernel with a coalesced 1D `film_slopes_gpu!`
  kernel and a node-parallel `@localmem` batched `film_stage_gpu!` kernel supporting 2D/3D,
  `Float64Precision`/`MixedPrecision`, dispersive poles, `VoigtGyrotropy`, CPML, `TransposedFilmLayer`,
  and `ModeSource`. On a mesh with 3,200 faces and 76,800 tetrahedra, the matched
  mixed-precision step fell from 18.649 to 15.071 ms. Isolated film-stage timings in the
  initial sweep were 1.561 → 0.364 ms in mixed precision and 2.918 → 1.155 ms in Float64.
- Accelerated `DynamicLLG` and `InverseFaradayTorque`: analytic `local_energy_field` and
  `joint_energy_field` for `Zeeman`, `UniaxialAnisotropy` and `Exchange` with `ForwardDiff`
  preserved for custom `MagneticEnergy` structs, coalesced `(n, 6)` `CellLinks`, and
  `UniformYeeMagnet` / `UniformIFEBox` fast paths for uniform Cartesian grids. At a PEC
  wall the LLG kernel handles half-cells and the optical reduction falls back to sparse
  weights for inactive corners. The fused `average_octants_fused!` reduction eliminates
  the per-octant product buffer. For a `160×100×100` Yee grid with 12,500 magnetic cells,
  the matched step fell from 2.572 to 1.164 ms in mixed precision and 3.996 to 2.253 ms
  in Float64.
- Cached device views in `KernelOps` for Maxwell, layers, dispersive poles, films, magnetic
  updates, and hybrid couplers. In the paired GPU run on mixed-precision meshes, per-step
  host allocations fell from 3,136 to 640 B on bulk Yee, 8,800 to 2,000 B on straight DG,
  19,520 to 4,000 B on curved DG, and 87,440 to 14,848 B on the 3D hybrid case.
- Fused `TransposedLayerState` (`src/design/transposed_layers.jl`) from three global passes into
  one per-element CPU (`WorkMatrix`) and `@localmem` GPU kernel, removing the `u` scratch buffer
  (CPU ↔ CUDA parity `6.85×10⁻¹⁵`).
- Added automatic two-level sub-window stage-current replay (`stage_window`, `ensure_stage_currents!`)
  for gyrotropic 3D DG `DynamicLLG` adjoints. Stage-current storage scales with the window
  length. Tests compare the moment derivative with full storage and with nested replay.
- Elided unused Runge–Kutta registers (`r`, `rP`, `rJ`) under `ADER_LTS` in 2D/3D `CPML`,
  `SphericalPML` and `DispersivePoles`.
- Eliminated redundant CPU host copies during HDF5 `save_checkpoint` (`host_array`, `checkpoint_state_io`)
  and restored DG fields in place on CPU (`restore_dg_fields!`, `copy_unpadded_dg!`), cutting `64³` Yee
  save allocations `28×` in the initial sweep (`15.34 → 0.55 MiB`). A paired CPU run on `192³`
  reduced save allocations from 380.85 to 0.61 MiB. Load allocations remained 380.59 MiB.
- Fixed (Stop 7.2 bug): checkpointing a monitor-less `ADER_LTS` workspace previously invoked
  `sampled_fields` on an empty `(0, 0, 0)` sample buffer, causing out-of-bounds writes
  (`CUDA_ERROR_ILLEGAL_ADDRESS` on GPU). Now guarded in `sampled_fields`, `write_dg_fields!`, and
  `restore_fields!`, with a regression test in `test/checkpoint.jl`.
- Added `examples/roofline_benchmark.jl` and CI coverage for `test/roofline.jl`. Tests include
  independent sparse and dense references and replay across nested checkpoint boundaries.

Stop 7.4 (runs on several processes with MPI):

- `discretize(model, YeeFDTD(…); ranks = mpi_ranks(), split)` cuts the grid into blocks, one for each process, on processors and graphics cards.
  `mpi_ranks` comes with the optional package MPI (`ext/MagnetoPhotonicMPIExt.jl`). A small protocol, `Ranks`, keeps the core free of it.
- Every rank holds its block with one layer of ghost cells, and a second one above with `AnisotropicSubpixel` or `VoigtGyrotropy`. The ranks exchange E once
  per step and compute H in the ghost cells themselves. `split` defaults to the cut with the least to exchange.
- It works with every term, source, boundary and monitor of the Yee solver, including `BlochPeriodic`, mode ports, far fields, `FourTemperatureLLB`, `DynamicLLG` and
  `InverseFaradayTorque`. Every rank keeps the whole magnet, and the light in its cells is a sum over the ranks.
- Restart files are the same for any number of ranks up to rounding, and any number can go on from them (`resume_from(…; ranks)`).
- The speed on one rank is that of stop 7.3. On an RTX 3050 in mixed precision, with neighbours simulated on the same card and all messages through the host, a rank with
  192³ cells keeps 94 % of its speed with cuts across z, 86 % with cuts across y and z, and 74 % with cuts across all axes.
  Runs on several cards have not been measured.
- `discretize(model, NodalDGTD(…); ranks = mpi_ranks())` shares a DG mesh. The elements are ordered along a Hilbert curve, which is cut into pieces with about the
  same work: more for curved elements, poles, absorbing layers and short local steps. It works with `RungeKutta`, `ADER_LTS` and `RefinementPolicy`,
  which shares the elements again after each change of the mesh, and with every term, source, boundary and monitor of the DG solver except `SheetFilmGSTC`.
- Every rank knows the whole mesh, and holds the fields and operators of its own elements and the values at the shared faces. The ranks take steps of the same length as one alone.
- With `RungeKutta` on a card the ranks exchange the shared faces on a second stream while the inner straight elements compute. On an RTX 3050 in mixed
  precision, with neighbours simulated on the same card, a rank with 48,000 elements of degree 3 and all sides shared keeps 79 % of its speed, and 59 % without this.
- `SheetFilmGSTC`, hybrid runs, `design_gradient`, `roofline_report` and terms or monitors without `supports_ranks` refuse several ranks with an error.
- New tests: the parts `ranks` and `ranks_dg` with tasks in place of processes, and `test/mpi` with 2 and 4 processes of MPI. New example
  `scaling_benchmark.jl`, for grids and meshes, with job scripts for SLURM.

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
