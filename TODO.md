# Roadmap

Readability and features take priority over speed. Each idea for higher speed is tried at most three times.

# Readability

The first principle of `CONTRIBUTING.md` is that the code can be compared with its equations line by line. The parts listed below do not meet it yet. In
`src` and `ext`, 46 of 1,850 functions have more than 50 lines and 10 have more than 100. Each part should be revised in a pull request of its own, which
leaves the results unchanged and is accompanied by a measurement of the time per step.

- Maxwell's equations on 3D meshes. The same equations are written five times: in `straight_element_3d!` and `curved_element_3d!` for processors, and in
  `dg3d_linear_block!`, `dg3d_straight_block!` and `dg3d_curved_wadg_block!` (147 lines) for graphics cards. The derivatives, the flux through the faces
  and the mass matrix should each be one function that all five use. The file `src/terms/linear_maxwell.jl` has 1,773 lines and should be divided into
  one file for the grid, one for 2D meshes and one for 3D meshes.
- Thin films as sheets. `film_stage!` (150 lines, processors) and `film_stage_gpu!` (304 lines, graphics cards) contain the same equations twice. One
  function for each step, namely the curl along the film, the exchange across it, the poles and the absorbing layers, should serve both.
- Coupling of a grid and a mesh. `build_hybrid_coupler` (184 lines) repeats the same search for E and for H, which one function could perform for both.
  The equations of the coupling are described only briefly in the documentation and should be added to the page "Mathematical formulation".
- Magnets on uniform grids. `follow_magnetization_uniform!` contains the same average three times, once for each axis, and `detect_uniform_yee_magnet`
  and `detect_uniform_ife_box` test the same conditions. One description of a uniform magnet and one function with the axis as an argument would
  suffice.
- Gradients through a magnet. `spin_param_step!` has 36 arguments, `turn_cells_back!` 19 and `window_back!` 18. Arguments that belong together should form
  a struct with a name, and the transposed equations should be derived in the documentation.
- The switching rule of GdFeCo. `switching_rule` contains about twenty calibrated numbers without names. They should become named parameters with a unit
  and a note on their origin.
- Preparation of a run: `geometry` in the extension for Gmsh (169 lines), `discretize` for hybrid runs (117), `dg_mesh` in 3D (110), `stable_time_step`
  (109), `YeeMaterial` (102) and `_build_dg_workspace` (95). Each of them should be divided into functions with names.
- Restart files. `src/core/checkpoint_io.jl` has 1,484 lines and the extension for HDF5 1,012. They could be divided according to the type of simulation.
- Links from each equation on the page "Mathematical formulation" to the function that implements it.
- Long lines. In `src`, 5,361 of 36,831 lines have more than 92 characters, as do 343 lines of the Python package. They should be shortened when the
  surrounding code is revised.

# Automatic checks

Each of the following items is in use at DFTK.jl or at the Atomic Simulation Environment and is still missing here:

- A rule on GitHub that permits a merge into `main` only after selected jobs have passed.
- Tests of the Julia package on Windows and macOS. At present they run on Linux only, and the Python package is tested on Linux and Windows.
- A measurement of the share of the code that the tests cover.
- Style and type checks of the Python package with ruff and mypy.
- Tests with the oldest supported versions of the dependencies. At present only the oldest version of Julia is tested.
- Tests that run the short scripts in `examples`.
- A place for questions, such as GitHub Discussions, and a page with answers to frequent questions once the first ones have been asked.

# After the release: other graphics cards and larger machines

These items were planned for version 1.0. They were moved behind it because they require hardware that is not available at present.

- Support for AMD cards through AMDGPU.jl. The kernels already use KernelAbstractions.jl. An extension comparable to the one for CUDA is still needed,
  with free memory, events for timings and a stream beside the main one, and the whole test suite has to run on such a card.
- Support for Apple cards through Metal.jl. These cards have no double precision, so all sums that `MixedPrecision` computes in double precision need
  another method there.
- Strong scaling on 4 cards and weak scaling on 8 (`examples/slurm`), with targets of 75 % and 90 %.
- Runs on several computers, with the MPI libraries installed there.
- A comparison with Meep in accuracy, time and memory on the same scenes.

# Python

- The first run of a session compiles for about 6 s longer than in Julia, because loading PythonCall.jl invalidates part of the stored code. An
  extension of the package for PythonCall.jl with a precompilation workload of its own would store the code in the state that Python needs.
- Runs on several processes start from a Julia script. From Python, MPI.jl would be a further optional package, `mpiexec` would
  start one Python process for each rank, and scripts that also use mpi4py would need the same MPI library for both.
- `state.evolve` and `design_gradient` cannot be interrupted, because each is a single call of Julia. A check between the steps, which the package
  would offer to its callers, would change this.
- Python functions of the position are called for one point at a time, which takes 1 to 3 µs per call. An option for functions that accept arrays of
  positions would reduce the time for an initial field on 128³ cells from 10 to 20 s to less than a second.

# Absorbing layers on meshes

- Late growth of fields that lie inside a layer at the start. In a 3D stress test of degree 3, the field reached 1191 times its initial value without
  a history of the layer, and 0.47 times with `pml_initialization = :normal`. This option covers a single Cartesian axis. Overlapping axes and
  spherical layers also need consistent initial histories, including in mixed precision.
- Instability of thin layers of high order, which can occur even with a shift. The test of the warning should be kept, the projected widths should be
  checked on generated meshes, and the source-free test should be repeated under refinement. The rule of eight nodes for the cubic grading is
  empirical. In 3D, fields can grow where layers overlap if n h Δσ in the elements at the wall (index n, width h, change Δσ of σ) exceeds about 9 at
  degree 4 and 5 or 20 at degree 2 and 3, with and without a shift and at any time step, and `discretize` warns of this. Since σ is divided by the
  smallest index in the layer, the factor remains only for denser media in the same layer.
- Reflection at low frequencies. The reflection at grazing incidence has been measured with `validation/absorbing_layers.jl`. For guided light in a 2D
  Si₃N₄ guide, it is at most −72 dB from 1.3 to 1.7 µm (layers of 0.32 to 1.5 µm, degree 4). In 3D, with a core of 1.0 × 0.5 µm, it is at most −80 dB
  from 1.45 to 1.65 µm (layers of 0.8 µm, degree 4).
- Errors of the exterior magnetic field in the sphere cluster, to be checked again against an independent converged solution. Errors of geometry,
  propagation and truncation should be separated by varying one of them at a time.

# Thin films

- The original target of a speed more than 50 times higher at equal accuracy. For a magnetized 8 nm film across a Si₃N₄ guide on an RTX 3050, a sheet
  takes 39 s, one layer of flat elements 76 s and a Yee grid with 2 nm cells in the film 177 s, all within 0.001 in T. With `ADER_LTS`, one layer of
  flat elements takes 20 s, which is half the time of the sheet and 9 times faster than the grid. The cheapest converged runs of each solver should be
  compared, at equal error in reflection, absorption and rotation as well. The kernel of the sheet has become 4.2 times faster since these
  measurements, so the comparison requires a new run.
- A comparison of the rotation at 800 nm with a measurement, since the tests cover only the model.

# Ports

- A warning if the mesh absorbs too much of a guided mode. Over 4 µm, a Si₃N₄ guide alone lost 3.9% of the power at degree 3 with `h_max = 0.5e-6`,
  0.07% at degree 4 with `0.4e-6` and 0.002% at degree 5. The band of the source, the media and the element sizes are all known before the run.
- A permeability tensor in `guided_modes`. At present every medium has μ = μ₀ in both solvers.
- A `FluxSpectrum` plane or an `EnergyLedger` box across a round 3D guide. The faces of the plane have curved edges there, which neither monitor
  accepts. The ports do accept them, with a mass matrix for each face (`flat_face`, `port_face_mass`).

# Oblique incidence and far fields

- `SheetFilmGSTC` with `BlochPeriodic`, for oblique light on films a few nanometres thick. Until then, such films require `VolumetricFilm`.
- Particles on a substrate. The surfaces of `HuygensSurfaceSource` and `NearToFarMonitor` have to lie in one medium. A layered background requires the
  incident wave of the empty layers for the source and, by reciprocity, the same wave for the far field.
- A spectrum at one angle in a single run. In a `BlochPeriodic` cell the angle changes with the wavelength, and at present each wavelength needs its
  own run.
- Curved faces on the surfaces of the source, `FluxSpectrum` and `NearToFarMonitor` on DG meshes. All three need straight faces, so a sphere follows
  the facets of its mesh.
- A corner radius for `Box`. A right-angled corner of a metal with ε between −3 and −1/3 traps light, and results converge very slowly with the mesh.
  Two crossed boxes with a disc in each corner converge, but their mesh has thin triangles where the shapes touch and requires 25 times as many time
  steps as the sharp box.

# Magnets heated by light

- Lower memory use on a graphics card. A magnetization that varies keeps the rotated currents of all dispersive elements, including metals without a
  magnetization. In a scene with much gold and a small magnet, they could be stored for the magnet alone.
- Heat flow between the magnetic cells, and exchange between their magnetizations. At present each cell is independent.
- Less expensive absorbing layers for DG. They determine the time step in many scenes, because (σ + α) Δt has a limit of its own: 24 as in a Si₃N₄
  guide with a magnet, where the waves permit 34 as. Exact integration of the damping would remove this limit. The automatic mesh also refines the
  layers in all directions. In that guide it generates 100,000 tetrahedra, compared with 11,000 with `refine_pml = false`. Flat elements that are thin
  only across the layer would be sufficient.
- The predefined media of v0.3.0 (Si₃N₄, SiO₂ and GdFeCo at 532 and 800 nm), and a monitor for Kerr and Faraday angles.

# Ferromagnets

- The stray field of an initial magnetization that varies, such as a domain wall. The `demagnetization` factors provide that of a uniform one. A
  static solver, or a gradual increase of M before the run, would yield the exact field.
- `DynamicLLG` on 2D meshes, which contain only Eˣ, Eʸ and Hᶻ, in films treated as sheets (`SheetFilmGSTC`), with `BlochPeriodic`, and inside the
  absorbing layers of a mesh. All of these cases currently stop with an error that names the limitation.
- Slow waves of a strong magnet, which can grow inside an absorbing layer without a shift. With μ₀M_s = 5 T across the plane of a 2D scene, they grew
  from 2 to 100 V/m between 30,000 and 120,000 steps. `CPML(alpha_max = 1e13)` prevents the growth, and `discretize` warns of it. A damping of the LLG
  equation that increases within the layer would absorb these waves.
- External fields that vary in space or time in `Zeeman`, and energies that are set by a function of position.
- The interfacial Dzyaloshinskii–Moriya interaction as an example of an energy between cells. The formula receives everything it requires (m, m′, r).
- A consistent energy for the two sublattices of a `Ferrimagnet`. Their exchange fields belong to one energy only if the moments have the ratio of the
  saturations. With the values of v0.3.0 they differ by a factor of 8, so the noise leads to the correct strength in each sublattice, while the joint
  equilibrium is approximate.

# Local time steps

- `SheetFilmGSTC` with `ADER_LTS`. The film requires a series of its own fields between those of its two neighbours, a corrector with time integrals
  in place of `film_stage!`, one step for all elements that touch it, and the same for its absorbing layers, mode sources, heat and ledger. Elements
  inside the film (`VolumetricFilm`) are already supported.
- A ledger that balances to rounding error with local steps, for which each element would add its flux and its losses in its own steps.
- A `PointDipole` inside a dispersive medium with `ADER_LTS`.

# Meshes that follow the fields

- Magnets that change on such a mesh. Their cells would need a method of `carry_over!` for the magnetization, and the exchange between cells of
  several sizes.
- `ModeSource`, `SParameterMonitor` and films specified with `film`.
- Curved surfaces that approach the shape in the scene when their elements are halved. At present they retain the shape of the first mesh and its
  error: with 12 elements around a gold sphere, 4e-4 in the scattered light and 2e-3 in the absorbed light, at any tolerance.
- A finer integration rule for ∫φφ/J in curved elements, as the present one is exact only where J is constant. When elements are joined, the energy
  that the solver assigns to the unresolved part of the field can increase slightly, although the energy of the field itself decreases. A finer rule
  limits the increase to 2e-7.
- Larger elements in the absorbing layers of generated meshes. Of the 39,000 to 58,000 tetrahedra around two spheres, 33,000 to 51,000 lie in the
  layer.

# Gradients with respect to a pattern

- Magneto-optic media in the `DesignRegion` itself. The derivative then also requires the spectra of the currents of their poles, in both runs, and
  entries in the tables of `VoigtGyrotropy` where the density is zero.
- Derivatives with respect to the magnetization, for example the pattern of a magnetized film.

# Gradients with respect to shapes

- The thickness of a film as a parameter, for `SheetFilmGSTC` and `VolumetricFilm`, and surfaces that move at a film.
- Derivatives with respect to ε∞ and the poles of a medium in the same run, and with respect to the angle and the wavelength of a wave.
- Local time steps in the second run. `SpectralCurrents` would need the integrals of its pulses over the steps of each element. The first run can
  already use `ADER_LTS`, in which case the gradient is accurate to about 1e-4.
- A magnetization that varies inside a moving magnet.

# Gradients of runs that change a magnet

- Gradients for the case in which a change of the pulse also changes the DG Runge–Kutta time step. The present derivative holds the step fixed and
  rejects this case. The change of the observation time has to be included, and changes of the step size have to be distinguished from jumps in the
  number of steps.
- Shapes, densities of a `DesignRegion` and the constants of media as parameters of such a run.
- Monitors of the light in the objective. At present a probe needs a separate run, in which the magnet is a static `MagneticState`.
- A `CriticalPoint` in the medium of the magnet itself. Outside the magnet it is already supported.
- `ADER_LTS`, `RefinementPolicy` and `SheetFilmGSTC`.
- The Curie temperature and the rule that switches GdFeCo as parameters.

# Hybrid runs

- Transfer of the Yee traces to the edges of a `SheetFilmGSTC` layer that ends at a hybrid interface, and reconstruction of the Yee samples within the
  gap. The test case is a finite 8 nm film in a waveguide, with the gap both on and between Yee samples. Until then, such a film has to span the
  transverse periodic axes or be resolved across its thickness.
- `ADER_LTS` and `RefinementPolicy` inside the embedded DG box of a `HybridFDTD_DGTD` run, which currently uses `RungeKutta`.
- `design_gradient` for a `HybridFDTD_DGTD` workspace, which requires a coupled Yee–DG adjoint in reverse mode.
- An `EnergyLedger` for the whole scene that spans the Yee–DG interface without separate Yee and DG boxes.

# Restart files

- Parallel collective HDF5 input and output, for runs that exceed the memory of one host.
- Optional lossless compression (`blosc`, `zstd`, `deflate`) and chunking presets for 3D checkpoints of several gigabytes, once large runs justify a
  lower writing speed for smaller files.
- Lower host memory during loading. The `192³` in-place restart still increased the working set by about 380 MiB, and streaming reads should be
  considered for checkpoints of several gigabytes.
- Streaming writers for field frames (`FieldMovie` or HDF5 datasets of time slices), separate from restart checkpoints.
- Restartable optimizations with `design_gradient`, which store the records of the first run or the state of the optimizer across wall-time limits.

# Measured performance

- A benchmark of an even/odd split of the Float64 curl under vertex exchange. The estimate of 42 ms per step for 10,368 elements of degree 4 assumes
  that the smaller number of products offsets the additional data exchange. Both precisions should be checked, as should the error relative to the
  unsplit kernel.
- Measurements of traffic, cache hits and register spills on a host with profiling access. The current Windows account could not collect the hardware
  counters of Nsight Compute.

# Runs on several processes

- `SheetFilmGSTC` on several ranks, including the edges of films across the ranks and the restart files. `VolumetricFilm` is already supported.
- Exchange during the computation of the inner elements with `ADER_LTS`, as the Runge–Kutta methods already do on a card. On an RTX 3050, a rank with
  10,368 elements and all its sides shared retains 50 % (degree 3) to 66 % (degree 4) of its speed.
- Removal of the remaining wait with Runge–Kutta on a card. The card still waits for the exchange after the last stage of a step, because monitors may
  read the fields at that point.
- Transmission of only the tangential components of E and H on straight faces, which are two thirds of the values.
- Meshes too large for any single host. At present every rank builds the whole mesh.
- Exchange of E during the computation of the inner cells on Yee grids. At present the exchange follows the update of E, and the card waits for it:
  0.36 to 1.49 ms compared with a step of 4.33 ms for 192³ cells on an RTX 3050, with messages through the host. The ghost cells themselves add no
  measurable time.
- Division of large magnets, with a ring of ghost cells for the exchange energy. At present each rank stores the whole magnet, and the light in its
  cells is summed over all ranks in every step or window.
- Hybrid runs and `design_gradient` on several ranks.
- Partitions that assign more weight to cells with poles and absorbing layers. At present all ranks receive the same number of cells.

# Speed

- A time step of 2D meshes derived from the eigenvalues of the operator, as in 3D. The rule for triangles leaves 20 to 60 % unused at degree 3 to 6 on
  regular meshes.
- A shorter loading time. ForwardDiff adds 0.07 s (1.10 s in total), and a purpose-built dual number of some 40 lines would suffice for the energies.
- A shorter CI job for Julia 1.12, which takes two hours. The suite could be split over several jobs, or the long files could run on one version only.
- The exchange of fluxes in curved elements with `ADER_LTS`, which multiplies by dense matrices of each element and takes a quarter of the time for
  two gold spheres 5 nm apart. The curl of the series, which is already known, could replace it.
- Less frequent evaluation for an `EnergyLedger`. It reads the fields after every Δt, and with `ADER_LTS` each reading evaluates the fluxes once more
  (`sampled_fields`). A `FluxSpectrum` samples only a few times per period.
- Levels with few elements. Each of them launches a kernel for every type of element in each of its steps.
- Faster changes of the mesh (`RefinementPolicy`). With 70,000 tetrahedra, a change takes 0.7 to 0.9 s, as long as 15 to 20 of the longest steps. Most
  of this time is spent on the operators of all elements although few of them change, so the operators of the others should be kept.
- Faster set-up of a scene with a large `DesignRegion`. With a million densities and eight million sites, the grid takes 13 s and the derivatives of
  the mixtures 9 s on one thread. The second run could reuse the grid of the first one, and a search could reuse the parts of the scene that remain
  the same.
- Runs that stop once the light has left the scene. At present `tstop` is fixed, also for the light that is sent back.
- Shared set-up of several models in `design_gradient`, which generates the mesh, its motion and its rates for each of them even if the scenes are
  identical.
- Local set-up for the parameters of the shapes. For each parameter, `design_gradient` sets up the whole mesh twice, displaced slightly to both sides,
  which takes 0.5 s on a processor with 28,600 tetrahedra. With many parameters, such as the corners of a long wall, only the elements that move
  should be set up.
- Faster derivatives of an objective with respect to the state of a magnet. They require one evaluation for every dozen numbers used: 0.1 s for the
  mean m of 1,800 cells and 39 s for that of 40,000. A number type that records the calculation would need one evaluation for all of them.
- The backward run of the magnet on graphics cards that are slow in Float64. With one derivative at a time in fourteen work items, a cell takes 1.3 µs
  per step on an RTX 3050, compared with 1.8 µs with all derivatives at once on a processor with six cores. Derivatives of a step written out by hand
  would need far fewer operations. Each constant of the magnet also repeats the steps separately, and a single launch for all constants would share
  the values.
- Lower memory use while the light is sent back, for which the fields of the run itself could be kept on the host.
- A notice from the mesher about the cost of a thin `SphericalPML`, which makes a generated mesh large: 102,000 tetrahedra with a layer of 0.2 µm,
  compared with 20,000 with 0.6 µm around the same two gold spheres.
- The series of curved elements on a processor. The same functions, compiled by Julia and run on its own threads, take two thirds of the time required
  through KernelAbstractions (PoCL).
