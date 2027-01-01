# MagnetoPhotonic.jl

> **Branch `v1-dev`, first half of Stop 7.4.** Use one `MaxwellModel` with `YeeFDTD` on
> Cartesian grids in 1D–3D, `NodalDGTD` on supplied or generated triangles and tetrahedra,
> or `HybridFDTD_DGTD` uniting an outer Yee grid with an embedded DG box in 2D and 3D.
> Load Gmsh for [automatic DG meshing](test/gmsh/README.md). The
> [disk example](examples/automatic_mesh.jl) builds both solvers from the same scene.
> See the [open absorbing-layer checks](TODO.md) before planning a reflection study.
> See [the scattering of a rod](examples/rod_both_solvers.jl) and
> [the same cavity](examples/compare_cavity_2d.jl) in both solvers, and
> [the Yee slab example](examples/drude_slab_1d.jl). Both support CPU and CUDA.
>
> Include `DispersivePoles()` for dispersive media. For an instantaneous control,
> construct a separate `Medium` with only `eps_inf`. Both solvers support Drude, Lorentz and
> critical-point laws, `PlaneWavePulse`, `HuygensSurfaceSource`, `PointDipole`, `Periodic`,
> `BlochPeriodic`, `FluxSpectrum`, `NearToFarMonitor`, `EnergyLedger`, `FieldTrace` and `FieldSpectrum`. Use DG for
> curved metals: a Yee grid mixes metal and vacuum in its surface cells, which then absorb too much.
> `YeeFDTD(whole_cell_metals = true)` builds them from whole cells instead. On cells of 2 nm a gold rod
> of radius 50 nm then absorbs 5 to 9 % too much between 600 and 800 nm, against 37 to 410 % before.
>
> Besides slabs, boxes, spheres and cylinders there are prisms with any straight-edged outline
> (`Polygon`). A `Strip` is a guide along a path, and `cosine_bend` and `circular_bend` give the path of
> a bend. See [a Y-branch](examples/y_branch.jl), whose splitting both solvers agree on to 0.002, and to
> 0.0002 on finer meshes.
>
> A `HuygensSurfaceSource` brings a `PlaneWave` or a `GaussianBeam` of any direction and
> polarization into a box, a sphere or a periodic cell. At an angle to a periodic axis the fields
> change their phase from cell to cell, which is what `BlochPeriodic` is for. A `NearToFarMonitor`
> gives the diffraction orders of such a cell with their amplitudes, phases and powers:
>
> ```julia
> wave = PlaneWave(wavelength = 600e-9, duration = 8e-15, direction = (cosd(25), sind(25)), polarization = :y)
> sources = (HuygensSurfaceSource(wave; position = 0.6e-6),)
> boundaries = (CPML(thickness = 0.4e-6), BlochPeriodic(wave, :y))
> monitors = (; ahead = NearToFarMonitor(position = 1.4e-6, wavelengths = [560e-9, 600e-9, 650e-9]))
> ```
>
> With a box or a sphere around a particle it gives the far field in the `directions` you list.
> `incident_spectrum(wave, wavelengths)` turns a flux into a cross section and
> `dipole_spectrum(dipole, wavelengths)` into a Purcell factor. See
> [a grating of magnetized bars at 25°](examples/oblique_grating.jl),
> [the bands of a photonic crystal](examples/photonic_bands.jl) and
> [a dipole beside a sphere](examples/dipole_beside_sphere.jl).
>
> The fields of a Bloch-periodic cell are complex, so a run takes twice the memory and about twice
> the time. One run holds the wavevector along the cell fixed. The angle therefore changes with the
> wavelength across the pulse: a spectrum at one angle takes one run per wavelength.
>
> A `FluxSpectrum` plane excludes the side CPML layers in both solvers. Set
> `include_layers = true` only to integrate the entire plane, including the absorbers.
> Positions wrap on periodic axes and must be interior on other axes.
>
> Films a few nanometres thick need no elements across them with
> `NodalDGTD(film = SheetFilmGSTC())`; `film = VolumetricFilm()` resolves them with flat
> elements. `VoigtGyrotropy(magnetization = (1, 0, 0))` gives the `Drude` and `Lorentz` poles
> with an `omega_c` their magneto-optic response in both solvers. See
> [the light that a magnetized film turns](examples/film_rotation.jl).
> When reusing a mesh, match the film layers used during meshing. Keep the total-field
> injection boundary away from those layers and all dispersive media out of the CPML.
>
> A `FourTemperatureLLB` makes such a film a magnet: the light that its poles absorb heats the
> electrons, and the temperatures of electrons, lattice and spins drive the Landau–Lifshitz–Bloch equation
> of the two sublattices. `VoigtGyrotropy()` then turns the light with the changing magnetization.
> `magnetic_state(ws)` takes the magnet out of a run. It evolves on in the dark with `evolve!`, starts the
> next run, or stands still while a probe reads it:
>
> ```julia
> terms = (LinearMaxwell(), DispersivePoles(), FourTemperatureLLB(gdfeco; easy_axis = :x), VoigtGyrotropy())
> state = magnetic_state(ws)                       # after solve!(ws)
> evolve!(state, 20e-12)
> probe = VoigtGyrotropy(magnetization = state)    # a term of the next model
> ```
>
> The magnetic cells and the heat they receive are the same in both solvers, and none of the absorbed
> energy gets lost between the optical mesh and the cells. See
> [a film that a pulse switches](examples/switch_and_read.jl). The rule that switches GdFeCo is calibrated
> to experiments; `Ferrimagnet(switching = false)` leaves it out.
>
> A `DynamicLLG` makes a medium a ferromagnet, whose magnetization precesses in the field of the simulation and sends out
> waves. Its energies are terms of their own, and a new one takes one formula: the field that it exerts comes from automatic
> differentiation. An `InverseFaradayTorque` lets circular light turn the magnetization of either kind of magnet:
>
> ```julia
> film = Medium("ferromagnet"; eps_inf = 10.0)
> energies = (Zeeman((0, 0, 0.5)), UniaxialAnisotropy(1e4; axis = :z), Exchange(1.3e-11))
> magnet = DynamicLLG(film; saturation = 8e5, damping = 0.01, cell = 5e-9, energies)
> torque = InverseFaradayTorque(film; strength = 3e-16, wavelength = 800e-9)
> model = MaxwellModel(scene; terms = (LinearMaxwell(), magnet, torque), …)
> ```
>
> It runs on Yee grids and on 3D meshes. The field of a simulation starts at zero, so give the `demagnetization` factors of the
> magnet if its initial magnetization has a stray field. See [the resonance of a film](examples/ferromagnetic_resonance.jl)
> and [the precession that a pulse starts](examples/light_driven_precession.jl).
>
> Waveguides have ports in both solvers, in 2D and 3D. A `ModePort` marks a cross-section,
> `guided_modes` returns its modes for the full permittivity tensor of a magnetized medium,
> `ModeSource` launches a pulse of one mode, and `SParameterMonitor` returns the scattering
> parameters between the ports:
>
> ```julia
> ports = (left = ModePort(position = 2e-6), right = ModePort(position = 6e-6, direction = -1))
> sources = (ModeSource(ports.left; wavelength = 1.55e-6, duration = 20e-15),)
> monitors = (; S = SParameterMonitor(ports; wavelengths = range(1.5e-6, 1.6e-6, 11)))
> ```
>
> This run gives S₁₁ and S₂₁; one that starts at the other port gives S₁₂ and S₂₂. See
> [a guide with a magnetized film](examples/one_way_guide.jl), where S₂₁ ≠ S₁₂.
>
> A coarse mesh absorbs light too. Run the guide alone once: all the power should arrive. Over
> 4 µm of a Si₃N₄ guide at 1.55 µm, 3.9% was lost at degree 3 with `h_max = 0.5e-6`, 0.07% at
> degree 4 with `0.4e-6` and 0.002% at degree 5. `GmshMesher(h_media = (nitride => 0.15e-6,))` makes the
> elements small in the core alone. A Yee grid loses nothing, but its waves run a little slow. Use
> `AnisotropicSubpixel()`: the index of a 0.4 × 0.4 µm² Si₃N₄ guide on glass at 800 nm is then 0.3 % too
> high on cells of 20 nm and 0.07 % on cells of 10 nm.
>
> A mesh with a few tiny elements, as in a gap of 5 nm between two particles or in a film of 8 nm, runs faster with local
> time steps: each element then takes a step near its own stability limit.
>
> ```julia
> settings = NodalDGTD(; mesh, degree = 3, stepper = ADER_LTS())
> ```
>
> For two gold spheres 5 nm apart (63,925 tetrahedra, RTX 3050) a run takes 165 s in place of 495 s, and both are equally
> close to the exact solution. On a processor with six cores the same steps are 1.6 times faster, and those of two gold rods in 2D
> 2.7 times. Media, sources, layers, monitors and magnets work as before, films with `VolumetricFilm()`;
> `SheetFilmGSTC` keeps the default stepper. See [the gap between two gold rods](examples/nanogap.jl).
>
> The mesh can follow the fields as well. With a `RefinementPolicy` the solver halves elements where the fields need smaller ones, and joins the
> halves again when the light is gone:
>
> ```julia
> settings = NodalDGTD(; mesh, degree = 3, stepper = ADER_LTS(), refinement = RefinementPolicy(tolerance = 1e-2))
> ```
>
> The mesh you give is the coarsest one. It should resolve the light far from small structures, and the shape of curved surfaces. This saves time in two cases:
>
> - A short pulse in a long scene. Over 25 wavelengths in a 3D bar a run takes 18 s on an RTX 3050, and a fixed mesh takes 87 s for the same error.
> - Sharp edges, where the field has no limit. For [a row of square gold rods](examples/adaptive_mesh.jl), at most 980 elements give the transmission at
>   550 nm to 0.4 % in 7.5 s on six threads. A fixed mesh with 5 nm elements in the gold is 0.7 % off after 86 s.
>
> Around smooth curved metals the mesher makes small elements by itself, and a fixed mesh does as well: for two spheres 5 nm apart both take about 170 s
> for the same errors. A `RefinementPolicy` does not work yet with magnets that change, `ModeSource`, `SParameterMonitor` and `film`.
>
> Set `max_elements` to cap the accepted mesh. CUDA also checks the estimated storage for the current
> and proposed arrays together against 90% of the memory initially free. Leave room for temporary
> allocations during transfer. If a rebuild fails, the current mesh and refinement history stay available.
>
> A pattern with thousands of free values needs the derivatives of a result by all of them. A `DesignRegion` is a box that a medium fills in part, with a
> density for each of its cells, and `design_gradient` gives any function of the spectra, far fields and scattering parameters together with its
> derivatives, for about the price of two runs:
>
> ```julia
> pattern(ρ) = DesignRegion(nitride; from = (2e-6, 1e-6), to = (5e-6, 2e-6), density = ρ, radius = 0.1e-6, steepness = 8)
> (; value, gradient) = design_gradient(r -> abs2(r.S.S.right[1]), model(pattern(ρ)), YeeFDTD(dx = 25e-9); tstop = 500e-15)
> ```
>
> The second run sends light back from the monitors with the magnetization reversed, so the derivatives of one-way devices are right too. Give each
> run time until the light has left: a warning tells when it has not. Magnets lie beside the region and stay the same during the run. The region needs `YeeFDTD`.
> See [an isolator](examples/isolator_design.jl).
>
> On a mesh the shapes themselves can be the parameters: radii, gaps, thicknesses, the corners of a polygon. `model(θ)` returns the model for the sizes θ, and
> `gradient` has the same form as θ:
>
> ```julia
> settings = NodalDGTD(mesh = GmshMesher(h_max = 80e-9), degree = 4)
> (; value, gradient) = design_gradient(r -> sum(abs2, r.middle.E), model, (gap = 20e-9, radius = 60e-9), settings; tstop = 60e-15)
> ```
>
> The mesh follows the shapes with the elements that it has, so round surfaces stay round and no new mesh adds noise.
> A tuple of models can include a fixed reference for normalization. Only models with moving shapes need a reverse solve.
> The number of field solves is independent of the number of parameters. Evaluating perturbed geometry still adds work for each parameter.
> For a gold cylinder it agrees with the exact theory to 1e-7 in the scattered light and 3e-5 in the absorbed light. Magnets may move
> too. Surfaces that move must keep away from sources, ports, absorbing layers, films and the surfaces of monitors, by at least two elements. `moved_mesh` moves a mesh in the
> same way for other uses. See [a gold rod beside a magnet](examples/dimer_design.jl), whose search makes one side dark.
>
> If light changes the magnet of a `FourTemperatureLLB` or a `DynamicLLG`, the numbers of the pulse and of the magnet are the parameters, in both solvers:
>
> ```julia
> magnet = FourTemperatureLLB(gdfeco; easy_axis = :x, smooth = true)
> monitors = (; final = MagnetSnapshot(after = 2e-12))
> (; value, gradient) = design_gradient(r -> r.final.m_TM[1, 1], model, (amplitude = 2.6e8, duration = 50e-15), YeeFDTD(dx = 2e-9); tstop = 300e-15)
> ```
>
> Use `smooth = true` for `FourTemperatureLLB` and keep its initial configuration fixed. For `DynamicLLG`, vary the `SpinLaw` parameters, initial directions,
> built-in or custom `MagneticEnergy` parameters and nonzero `InverseFaradayTorque.strength` on 1D–3D Yee grids or 3D `NodalDGTD` meshes.
> The gradient includes dark evolution in `MagnetSnapshot(after = …)`. A thermal gradient follows one noise realization. Keep the seed and restart step
> fixed and vary temperature only above zero. See [how much light it takes to switch a film](examples/switching_threshold.jl)
> and [coherent optical excitation of a standing magnon](examples/magnon_design.jl).
>
> For a zero parameter, supply `steps` with the same field names and array sizes as the parameters. Each step must yield two distinct finite perturbations.
> Both must preserve the DG time step. If a pulse sets that step on a coarse mesh, refine the mesh or compare full forward runs.
> For magnetic objectives `unsettled` is always zero. Check the observation time and time-step convergence separately.
>
> For density and shape gradients, check `unsettled` before using a result. It compares the gradient at the end of the run
> with the gradient a tenth of the run earlier. If a nonzero gradient falls to zero, the relative change is `Inf`.
> Increase `tstop` and verify the observable before continuing an optimization.
>
> Large scenes with small curved metals, thin sheets or magnets can combine both solvers in one run with `HybridFDTD_DGTD`:
>
> ```julia
> settings = HybridFDTD_DGTD(
>     yee = YeeFDTD(dx = 12.5e-9, courant = 0.95),
>     dg  = NodalDGTD(mesh = GmshMesher(h_max = 60e-9, curvature_grading = 36), degree = 4),
>     box = ((1.5e-6, 1.5e-6), (2.1e-6, 2.1e-6)),
> )
> ws = discretize(model, settings)
> ```
>
> The outer `YeeFDTD` grid carries propagation, `CPML`, `Periodic`/`BlochPeriodic` boundaries, `HuygensSurfaceSource`, `ModeSource` and outer monitors,
> while the embedded `NodalDGTD` box resolves curved shapes, `SheetFilmGSTC` films and magnets (`FourTemperatureLLB`, `DynamicLLG`, `VoigtGyrotropy`, `InverseFaradayTorque`)
> on CPU and CUDA in both `Float64Precision()` and `MixedPrecision()`. In six 2D and 3D pulse tests, the maximum difference from the standalone Yee
> trace divided by its peak amplitude was `4.1×10⁻⁶` to `5.1×10⁻⁵`. A separate Si₃N₄ waveguide test measured reflected power `|S₁₁|² = 2.2×10⁻⁸` (`−76.5 dB`).
> The coupling can dissipate energy. The sampled field norm remained bounded in the 10,000-step cavity tests and sometimes rose between samples.
> Check convergence with the patch size and resolution when measuring long-lived resonances.
>
> In the [gold cylinder example](examples/hybrid_gold_cylinder.jl), a `0.6 × 0.6 µm` DG box covers `2.8%` of a `3.6 × 3.6 µm` scene.
> Against Mie theory the relative L² errors over nine wavelengths were `0.45%` in scattering and `0.33%` in absorption. The maximum errors at individual
> wavelengths were `0.54%` and `0.82%`. The hybrid solve was `2.16×` faster on CPU and `2.13×` faster on an RTX 3050 in Float64 than full-domain DG.
> For a 3D curved gold sphere on an RTX 3050, `HybridFDTD_DGTD` ran `6.04×` faster in Float64 (`95.2 s` vs. `574.8 s`, `75.3` vs. `100.2 MiB`) and `2.62×` faster in Float32
> (`17.2 s` vs. `45.0 s`). Keep dispersive and magnetic media, sources and `EnergyLedger` boxes clear of the `padding`-cell coupling collar (`padding ≥ 2`, default `3`).
> With `SheetFilmGSTC()`, the DG box must span periodic axes along the sheet. For a closed patch use `VolumetricFilm()` or mesh the film thickness.
> In 2D, `HybridFDTD_DGTD` holds TE fields (`Eˣ, Eʸ, Hᶻ`) only.
>
> Any `YeeWorkspace`, `DGWorkspace` (including `ADER_LTS` and adaptive `RefinementPolicy`),
> `HybridWorkspace`, `MagneticState` or `SpinState` can be saved to an atomic, schema-versioned
> HDF5 checkpoint file via the optional `HDF5` weak extension (`using HDF5`, zero new core
> dependencies):
>
> ```julia
> using MagnetoPhotonic, HDF5
> solve!(ws; tstop = 35e-15, checkpoint_path = "run.h5", checkpoint_every = 500)
> info = checkpoint_info("run.h5")
> ws2 = resume_from("run.h5", model, settings)  # or pass backend = CUDABackend() after using CUDA
> res = solve!(ws2; tstop = 70e-15)
> ```
>
> Save at a completed step. The writer closes a sibling temporary file and renames it
> over the previous checkpoint. Use a filesystem with atomic replacement. This protects
> the previous file on a failed write and does not guarantee durability after power loss.
>
> `checkpoint_info(path)` reports the Julia manifest hash, the grid or root-mesh hash,
> and a solver fingerprint covering the model and precision. A different environment is
> allowed. Keep the original model and settings, including source parameters, monitor
> locations, noise seeds and mesh ordering. For custom functions, also preserve their
> implementation and any external data they read. The fingerprint checks configuration,
> and cannot detect changes to code or external files.
>
> Single-rank files include unpadded fields, Philox counters, monitor history and any
> adaptive mesh changes. The checkpoint tests compare same-backend restarts with continuous
> runs exactly. The CPU ↔ CUDA tests use a relative tolerance of `1e-11`. Standalone
> `MagneticState` and `SpinState` files with built-in energies reload via `load_checkpoint(path)`.
> For a custom magnetic energy, construct the matching state and use `load_checkpoint!`.
> See [checkpoint and resume](examples/checkpoint_and_resume.jl).
>
> Several processes can share a run, each with its part of the grid or mesh on its own processor or graphics card. Load `MPI`,
> pass `ranks`, and start the script with `mpiexec -n 4 julia script.jl`:
>
> ```julia
> using MagnetoPhotonic, HDF5, MPI
>
> MPI.Init()
> ws = discretize(model, YeeFDTD(dx = 5e-9); ranks = mpi_ranks())       # split = (2, 2, 1) chooses the cuts
> solve!(ws; tstop = 200e-15, checkpoint_path = "run.h5", checkpoint_every = 5000)
> r = results(ws)                                                        # the same on every rank
> ```
>
> All ranks call the same functions in the same order. `results` returns the whole results on every rank, and `fields` the part
> of the rank. A restart file does not depend on the number of ranks: `resume_from("run.h5", model, settings; ranks = mpi_ranks())`
> goes on with any number, and without `ranks` on one. To write it, the first rank collects the whole run in the memory of its host.
> Every rank keeps the whole magnet of a `FourTemperatureLLB` or `DynamicLLG`. Both reading and writing require
> enough host memory on the first rank for a full workspace and the transfer buffers. The MPI extension
> sends each checkpoint part in chunks of up to 64 MiB. The first rank reads and writes the HDF5 file serially.
> For CUDA, choose the device on each process before building the workspace. For example,
>
> ```julia
> using CUDA
> node = MPI.Comm_split_type(MPI.COMM_WORLD, MPI.COMM_TYPE_SHARED, MPI.Comm_rank(MPI.COMM_WORLD))
> CUDA.device!(MPI.Comm_rank(node) % length(CUDA.devices()))
> ws = discretize(model, settings; backend = CUDABackend(), ranks = mpi_ranks())
> ```
>
> `mpi_ranks()` queries `MPI.has_cuda()`. Use `mpi_ranks(device_arrays = false)` to pass messages through host memory.
> With `NodalDGTD` a curve through the mesh is cut into pieces with about the same work, also with `ADER_LTS`, and again after each change of a
> `RefinementPolicy`. Every rank knows the whole mesh and stores the fields of its own part.
> `SheetFilmGSTC`, hybrid runs, `design_gradient` and `roofline_report` run on one rank, and so do
> custom terms and monitors by default. Define `MagnetoPhotonic.supports_ranks(::MyTerm) = true` only
> after accounting for ownership and ghost cells. For checkpoints, entries without a `rank_layout` are
> treated as replicated. A custom term with local history needs a layout for each partitioned array.
> [The scaling benchmark](examples/scaling_benchmark.jl) has [Slurm jobs](examples/slurm) for both solvers.
> Use an MPI library compatible with the cluster launcher. The jobs verify the rank count, require a distinct physical
> GPU per rank and keep a separate CSV file per job. Set `ON=dg` for DG. Weak scaling repeats the same number
> of cells and the same metal volume per rank. The outer absorbing layer covers only the global boundary.
>
> `preflight` estimates bytes, floating-point work and arithmetic intensity per step.
> To benchmark a dedicated workspace, run
>
> ```julia
> work = step_work(ws)                         # estimate without stepping
> rr = roofline_report(ws; measure_stream = true)
> println(rr)
> ```
>
> `roofline_report` advances `ws` during warmup and measurement. By default it skips
> monitors and keeps the mesh fixed. Use `include_monitors = true` for a fixed-grid
> run with monitors. To measure STREAM alone on CUDA, call
> `stream_bandwidth(CUDABackend(), Float32)` after loading CUDA.
>
> To measure peak CUDA pool use over warmup and stepping, request `measure_peak = true`.
> This resets the active pool’s high water mark. The result includes existing allocations
> and other work in the same pool, and excludes STREAM. On CPU and when the CUDA pool
> is disabled, `device_peak_used_bytes` is `nothing`.
>
> Step times are measured. Bandwidth and FLOP/s use the work model, so comparisons
> depend on the solver, precision, geometry, and assumed reuse of DG face values.
> When the compute ceiling is unavailable, the Roofline bound is `:unknown`.
> The nominal FP64 reference uses the CUDA device’s reported precision ratio and
> typical clock. Boost and counting approximations can yield ratios over 100%.
> When comparing revisions, use the same problem, timing protocol and traffic model.
> See [the Roofline benchmark](examples/roofline_benchmark.jl).
>
> `DispersivePoles(damping_scale = …)` requires Yee.
> DG absorbing layers require nondispersive material and unit κ. Both `CPML` and
> `SphericalPML` accept a constant `alpha` in rad/s. The default `alpha = 0` keeps the
> original equations. For example, `CPML(thickness = 0.8e-6, axes = (:x,), alpha = 3e13)`
> enables a shift for an optical DG channel. Use `alpha_max` for graded Yee layers.
>
> A shift can suppress late-time growth and weaken absorption at low frequencies.
> Start with fields confined to the physical interior and keep sources outside the
> absorber. Arbitrary static fields in a layer can be strongly amplified. For a field
> already present in a single-axis Cartesian DG layer with a positive shift, use
> `set_initial_field!(ws, E; H = H, pml_initialization = :normal)` to equilibrate the
> normal memory. The default `:zero` keeps the usual zero-history startup. The
> `:normal` option leaves the specified fields intact and assumes a pre-existing
> normal component. It is unavailable for spherical or overlapping layers.
>
> For cubic grading, start with degree × thickness / largest projected element width ≥ 8.
> For orders above three, the warning scales this estimate by (order + 1) / 4.
> In 3D, fields can grow where layers overlap that are too strong for their elements, above all at
> degree 4 and 5, with or without a shift; `discretize` warns about it. Three elements across are
> enough in one medium of any index. A layer that holds several media takes the smallest of their
> indices and is stronger in the others: a silicon guide in silica needs five elements across.
> Check reflections with a thicker layer and a finer mesh, including the lowest
> frequencies and most oblique waves of interest.
>
> DG estimates the step from the curl operator, material rates and absorbing layers.
> Check both spatial and temporal convergence. The mesh must resolve all visible
> interfaces. Preflight can detect some missed regions but cannot certify a mesh.
> Choose a finite `FieldTrace` position inside the scene. A fixed grid or mesh samples the nearest
> site. An adaptive DG mesh interpolates at the requested point, which must lie in the initial mesh.
> Results include the sampled position and truncation flag, plus the element and medium on DG meshes.
> Compare samples at matching physical sites and times.
>
> The following documentation describes v0.3.0 on `main`.

A Julia package for **magneto-photonic time-domain electromagnetics**: a general,
Meep-like **1-D / 2-D / 3-D FDTD** engine *coupled* to a tunable, **dynamical magneto-optic**
material model — four-temperature electron–lattice–spin dynamics + two-sublattice
Landau–Lifshitz–Bloch magnetization + magnetization-dependent (Kerr/Faraday) gyrotropy — for
simulating **all-optical magnetization switching** in integrated photonic devices.

![Julia](https://img.shields.io/badge/julia-%E2%89%A51.12-blue.svg)
![License: GPL v3](https://img.shields.io/badge/license-GPL--3.0-blue.svg)
![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)
![Backends](https://img.shields.io/badge/backends-CPU%20%7C%20CUDA-blue.svg)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21866442.svg)](https://doi.org/10.5281/zenodo.21866442)

> `MagnetoPhotonic` is an umbrella package for magneto-photonic solvers. It ships an
> **FDTD** solver today; a **Discontinuous Galerkin Time-Domain (DGTD)** solver is planned.

📖 **Full documentation:** <https://physarief78.github.io/MagnetoPhotonic.jl> &nbsp;·&nbsp;
*Introduction → Fundamentals → Getting Started → Tutorials → Capabilities → API.*

---

## Philosophy & origin

This package grew out of an undergraduate physics thesis at **Universitas Padjadjaran (UNPAD)**
and underpins the study
*[Multiphysics simulation of all-optical switching and sequential magneto-optic readout in an integrated Si₃N₄/GdFeCo waveguide](https://arxiv.org/abs/2608.22969)*
by Muhammad Arief Mulyana, Budi Adiperdana, and Ayi Bahtiar. The study models a guided pump pulse
that writes a magnetic state through all-optical switching in a GdFeCo film, followed by a
separate magneto-optical probe that reads the relaxed state on a silicon-nitride (Si₃N₄) platform.

That study could not be done with an off-the-shelf electromagnetic solver. Established FDTD
packages (Meep, commercial tools) treat magneto-optics as a **static** input — you fix a
magnetization or bias field and they compute the Faraday/Kerr response of that frozen state.
All-optical switching is the opposite problem: the magnetization is a **dynamical unknown** that
*reverses* because the guided pulse heats the film through its Curie point. Capturing that needs
the electromagnetic field, the absorbed-power → temperature path, and the magnetization to evolve
**self-consistently, in one time loop**.

So the thesis built that loop *from scratch in Julia*, on a consumer GPU, “to ensure full
transparency and control over all numerical assumptions.” **MagnetoPhotonic.jl is that solver,
generalized** — refactored from a single-purpose research script into a modular, tested,
backend-portable library, while reproducing the thesis’s production results to ~0.1 %.

The design principles inherited from the thesis:

1. **Transparency over black-box.** Every kernel — Yee leap-frog, CFS-CPML, Drude–Lorentz ADE,
   4-temperature bath, LLB, gyrotropic coupling — is readable Julia you can audit and modify.
2. **Coupled multiphysics as a first-class citizen,** not a post-processing add-on.
3. **Runs on accessible hardware.** The reference results were produced on a 6 GB consumer
   GeForce RTX 3050; the GPU path is tuned to fit and run there.
4. **Internally validated.** A Cauchy grid-refinement convergence study, a CPU test suite, and a
   bit-level comparison against the production CUDA reference.

## Relationship to Meep

The **electromagnetic core is deliberately Meep-like**, so if you have used [Meep](https://meep.readthedocs.io/)
the mental model carries over: a Yee-grid FDTD `Simulation` you build from a cell, a resolution,
geometry, sources and a boundary, then `run!`; PML/CPML absorbers; dispersive media; sources; and
flux/DFT monitors.

**What is the same**

| Capability | Meep | MagnetoPhotonic.jl |
|---|---|---|
| Yee-grid FDTD, 1-D/2-D/3-D | ✅ | ✅ (non-uniform grid) |
| PML / CPML absorbing boundaries | ✅ | ✅ (CFS-CPML, ψ-convolution) |
| Dispersive materials | ✅ (Lorentz/Drude) | ✅ (Drude–Lorentz ADE) |
| Sources, flux & DFT monitors | ✅ | ✅ |
| Subpixel permittivity averaging | ✅ | ✅ |

**What is different — the reason this package exists**

| | Meep | MagnetoPhotonic.jl |
|---|---|---|
| Magnetization | **static** input (fixed bias / saturated gyrotropy) | **dynamical** field, evolved by 4TM + LLB |
| Thermal model | none | 4-temperature (electron / lattice / TM-spin / RE-spin) |
| All-optical switching | not modelable | **the headline use case** |
| Read-out | manual | built-in pump–probe + polarimetric T/R/A, Faraday/Kerr |
| Language / stack | C++ core, Python/Scheme front-end | pure **Julia** |
| GPU | MPI/CPU clusters | **GPU-native** (KernelAbstractions + native CUDA fast path) |

**Advantages.** It models the *write* step, not just the *read* (the gyrotropic permittivity is
recomputed every step from the *current* magnetization, which the pump can reverse); it is a
single inspectable Julia stack; it is GPU-native on a laptop-class card; and it is reproducible
and validated end-to-end against a CUDA production reference.

**Where Meep is still ahead — honestly.** Meep is far more mature, with adjoint/inverse design,
eigenmode decomposition, near-to-far transforms, cylindrical coordinates, large-scale MPI, and a
big material library and community. MagnetoPhotonic.jl is a young (v0.3), focused, single-node
solver specialized for **coupled magneto-optic switching**. Use Meep for general nanophotonics;
use this when the magnetization must *evolve*.

---

## Get started

The package targets **Julia ≥ 1.12**. It is **not yet in the General registry**, so install it
straight from the GitHub repository:

```julia
using Pkg
Pkg.add(url="https://github.com/physarief78/MagnetoPhotonic.jl")
```

or, equivalently, from the Pkg REPL (press `]`):

```
pkg> add https://github.com/physarief78/MagnetoPhotonic.jl
```

Then load it:

```julia
using MagnetoPhotonic
```

The CPU path needs nothing else. GPU, HDF5 I/O, and plotting are **optional extensions** — add the
package you want and the corresponding extension loads automatically:

```julia
Pkg.add("CUDA")        # CUDA GPU backend
Pkg.add("HDF5")        # HDF5 schema I/O
Pkg.add("CairoMakie")  # figures / field video
```

A minimal run — a Gaussian pulse launched into a 1-D domain and absorbed by a CPML boundary:

```julia
using MagnetoPhotonic
p = FDTDParams()
pulse = GaussianPulse(; amplitude=1.0, tau=4e-15, t0=16e-15, omega=2pi*p.c0/800e-9)

sim = Simulation(; cell=(4e-6,), dx=10e-9, dimension=1,
                 sources=[PointSource(pulse, :Ez, 2e-6)], boundary=PML(20))
mon = PointMonitor(:Ez, 3e-6)
run!(sim; until=120e-15, monitors=[mon])      # peak |Ez| @ probe ≈ 1.942
```

> **Working on the package itself?** Clone it and use its own project to run the test suite:
> ```
> git clone https://github.com/physarief78/MagnetoPhotonic.jl
> julia --project=MagnetoPhotonic.jl -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
> ```

### What you can compute (at a glance)

| Area | Capability |
|---|---|
| **Dimensions** | 1-D, 2-D (`:TM` / `:TE`), 3-D on a non-uniform Yee grid |
| **Boundaries** | `PML` / CFS-CPML (ψ-convolution), `PEC`, `Periodic` |
| **Materials** | by refractive index, or Drude–Lorentz **ADE** dispersion (all dimensions) |
| **Sources** | Gaussian-pulse / continuous; point, plane-wave, guided **mode** |
| **Monitors** | point probe, field-slice, signed **Poynting flux**, **DFT**, polarimetric **pump–probe** (T/R/A, Faraday/Kerr) |
| **Magneto-optics** | tunable two-sublattice GdFeCo: 4-temperature bath + **LLB** + dynamical gyrotropy → **all-optical switching** |
| **Geometry** | boxes, polygons, (tapered) waveguides, cylinders, letters; `Scene` builder; OBJ/SVG export; a device library |
| **Backends** | CPU and CUDA via KernelAbstractions, with a native `@cuda` Maxwell fast path |
| **I/O & viz** | HDF5 schema I/O, field video, device views (optional extensions) |

> For everything beyond the snippet above — the physics, step-by-step tutorials, the full
> capability matrix, and the API — read the **[documentation](https://physarief78.github.io/MagnetoPhotonic.jl)**.

---

## The marquee: all-optical magnetization switching

An ultrafast laser pulse deposits heat in a GdFeCo film, and the coupled **4-temperature + LLB**
dynamics deterministically reverse both magnetic sublattices. Because the FeCo (TM) and Gd (RE)
spin baths demagnetize on different timescales (≈100 fs vs ≈430 fs), **FeCo reverses first
(~0.9 ps) and Gd follows (~1.5 ps)**, opening a transient-ferromagnetic window.

![All-optical switching — asymmetric FeCo-first / Gd-delayed reversal + 4TM reservoirs](docs/src/assets/switching.svg)

```text
mean m_TM_x (FeCo) :  1.000  ->  -0.990     # FeCo reversed
mean m_RE_x (Gd)   : -0.998  ->   0.968     # Gd reversed
switched fraction  = 1.0                    # complete, deterministic switch
```

The full pump → relax → probe pipeline (Yee + CPML + ADE + magneto-optic gyration + 4TM + LLB)
reproduces the production CUDA reference to ~0.1 % (switch fraction 0.7823 vs 0.7831, Faraday
contrast 1.684° vs 1.690° with `mo_scheme = :v020`, the reference's magneto-optic update, which
v0.3.0 corrects by default). See the **[Magneto-Optic Switching tutorial](https://physarief78.github.io/MagnetoPhotonic.jl)**
for how to drive it.

---

## Documentation

The full site (built with [Documenter.jl](https://documenter.juliadocs.org/)) is published at
**<https://physarief78.github.io/MagnetoPhotonic.jl>** and organized as:

| Section | Contents |
|---|---|
| **Introduction** | motivation, thesis origin, where it sits next to Meep |
| **Fundamentals** | the physics & numerics: Yee FDTD, CPML, ADE dispersion, 4TM, LLB, gyrotropy, units & precision |
| **Getting Started** | install, the `Simulation` anatomy, your first run |
| **Tutorials** | worked EM-FDTD (1-D/2-D/3-D) and magneto-optic switching examples |
| **Capabilities** | the full capability matrix, backends/GPU, performance, validation |
| **API Reference** | the complete public surface |

Build it locally:

```julia
julia --project=docs -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=docs docs/make.jl          # output in docs/build/index.html
```

Pull requests build the documentation without deployment credentials. Trusted
pushes to `main` or a tag build and deploy the site to GitHub Pages with a
job-scoped token.

---

## Package layout

```
src/
  core/        constants, config structs, materials, backend, precision
  geometry/    Vec2, shapes, rasterizers (1D/2D/3D), Scene, device + reference geometry
  grid/        Axis1D, Grid1D/2D/3D, uniform/graded/propagation axes, CFL
  fdtd/        Fields, Maxwell (1D/2D/3D Yee), CPML, Boundary, Source, ModeSolver,
               Dispersion, MagnetoOptic, Kernels (KernelAbstractions), Solver
  physics/     Models (GdFeCo), Thermal (4TM), Magnetization (LLB), Coupling, Polarimetry
  sim/         Simulation, Run, Monitors, ProbeReadout, Experiment   # the Meep-like layer
  viz/         device views, field video, diagnostics
  io/          HDF5 schema I/O
  drivers/     run_pump_probe_sim, convergence_study, presets
ext/           CUDA / HDF5 / CairoMakie extensions (optional weak deps)
examples/      runnable 1D/2D/3D + device + pump-probe + perf-test scripts
docs/          Documenter site
test/          CPU test suite
```

## Status and roadmap

- **GPU is implemented and validated.** All kernels run on CPU or CUDA via KernelAbstractions;
  the two Maxwell kernels have a native `@cuda` fast path. The full pump → relax → probe pipeline
  reproduces the production CUDA reference to ~0.1 %.
- **AMD / other GPUs**: the kernels are backend-agnostic; adding an `AMDGPUBackend` is a small
  extension (a backend struct + a ~40-line AMDGPU extension mirroring the CUDA one).
- **CPU is the test-suite baseline.** CUDA / HDF5 / CairoMakie are optional weak-dependency
  extensions (device arrays, HDF5 I/O, plotting/video).
- **Planned**: a DGTD solver under the same umbrella; per-section mixed precision; broader
  device/material libraries.

## Reproducing the paper data

### Revised manuscript (v0.3.0)

The revised manuscript (J. Phys. D resubmission, December 2026) uses v0.3.0 and the scripts
below. The campaign sets its own physics in the script: the Khorsand et al. (2012) optics,
`absorption_model = :dissipation`, the sub-cell film raster (an 8 nm film) and
`tau_sub = 50 ps`. The package defaults stay at their v0.2.0 values, apart from the corrected
magneto-optic update. The pump and probe tiers need the CUDA and HDF5 weak dependencies and a
CUDA-capable GPU.

```powershell
git checkout v0.3.0
julia --project=. -e "using Pkg; Pkg.instantiate()"
julia -t 12 --project=. examples/revision_campaign.jl queue
julia --project=. examples/revision_analysis.jl
```

`REV_DEBUG=1` runs every tier with short durations into `revision_2026_12/debug`, as a plumbing
test. Products that already exist are not recomputed. The other scripts read the recorded pumps
or run on their own:

| Script | Output under `PAPER_DATA_DIR` | Purpose |
|---|---|---|
| `revision_campaign.jl` | `revision_2026_12/` | Ez and Ey pumps, offline replays, probe shots |
| `revision_analysis.jl` | `revision_2026_12/revision_summary.md`, `revision_numbers.csv` | campaign summary and the numbers the manuscript quotes from it |
| `single_cell_studies.jl` | `single_cell/` | thresholds, cooling, latch and noise studies of the switching model |
| `slab_benchmark.jl` | `slab_benchmark/` | 8 nm slab against the transfer-matrix solution |
| `probe_refinement.jl` | `revision_2026_12/probe_refinement.csv` | grid refinement of the 532 nm readout |
| `replay_traces.jl` | `revision_2026_12/traces_ez_op.csv` | time traces at the operating point |
| `replay_window.jl` | `revision_2026_12/replay_<c>_window.csv`, `.h5` | switching window below the pump scan |
| `zero_start_extra.jl` | `revision_2026_12/replay_ez_zero_extra.h5` | sixteen further zero starts |
| `written_seeds.jl` | `revision_2026_12/replay_ez_written_seeds.h5` | thermal-noise spread of the written maps |

The revised figures are rendered from these products by the scripts in
`../ManuscriptWriting/revision/figures/scripts`.

### First version (v0.2.0)

The validation campaign used for the first version of the manuscript (arXiv v1) is
implemented in [`examples/replicate_validation.jl`](examples/replicate_validation.jl). Run one
phase per Julia invocation from the repository root. Production phases require
the CUDA and HDF5 weak dependencies and a CUDA-capable GPU; P5 is a multi-hour,
full-resolution pump-relax-probe calculation.

```powershell
git checkout v0.2.0
julia --project=. -e "using Pkg; Pkg.instantiate()"
julia --project=. examples/replicate_validation.jl P1
```

The available phases are:

| Phase | Purpose |
|---|---|
| P1 | Forced-channel deterministic regression |
| P2 / P2off | Fixed-temperature Langevin noise calibration, on/off |
| P3up / P3down | Calibrated toggle from +M / -M |
| P3rawup / P3rawdown | Pure-physical toggle baselines |
| P4 | M=0 stochastic ensemble over a requested seed count |
| P5 | M=0 seed-1001 pump-relax plus three-shot gold-standard probe |
| P6 | Full-3D fluence anchors at requested pump-amplitude scales |

Examples:

```powershell
julia --project=. examples/replicate_validation.jl P4 16
julia --project=. examples/replicate_validation.jl P5
julia --project=. examples/replicate_validation.jl P6 1.00 1.15 1.40 1.55
```

After P5 completes, validate its schema, reflected-Kerr scalars, streamed frame
metadata, and frame-691 cross-polarized field maps before manuscript extraction:

```powershell
julia --project=. examples/verify_p5_output.jl
```

The verifier uses `ENGINE_GOLDSTD_H5` to override its engine-reference path.
It reports the strict pointwise `max|difference| / peak(engine)` metric against
a 1% target and applies a 2.5% hard guard, which covers the 1.5--2.0% spread
measured between the pre-release package and engine files. Both thresholds can
be overridden with `PROBE_FIELD_TARGET_RTOL` and `PROBE_FIELD_HARD_RTOL`.

Output paths can be controlled without editing source files:

- `PAPER_DATA_DIR`: default destination for all phase outputs. It defaults to
  `Lab/PaperData` relative to this repository.
- `MAG_SOURCE_H5`: optional P5 override for the frozen-magnetization source
  consumed by the switched probe shot.
- `GOLDSTD_OUT_H5`: optional P5 override for the three-shot probe HDF5 output;
  it must resolve below `PAPER_DATA_DIR` / `PACKAGE_VALIDATION_DIR`.
- `CONSIST_OUT_H5`: optional lower-level MO-consistency output; it is subject to
  the same output-root restriction.
- `ENGINE_GOLDSTD_H5`: engine reference used only by
  `examples/verify_p5_output.jl`.
- `PACKAGE_VALIDATION_DIR`: compatibility alias used by the lower-level
  production harness; `PAPER_DATA_DIR` sets it automatically when absent.

The manuscript-side extraction and rendering pipeline is in
`../ManuscriptWriting/figures/scripts`. Its pinned Julia environment converts
the large phase outputs into a compact `figdata.h5`, then renders the individual
PDF/PNG panels and combined figures. The large raw HDF5 files are regenerable
products and are not required in the source repository.

For privacy, HDF5 provenance fields and example logs record file basenames, not
host-specific absolute paths. `load_state` uses Julia's native serialization
format and must only be used with trusted files; use the HDF5 APIs for durable
or externally exchanged artifacts.

## Citing

Cite the software record of the release you used. The concept DOI
[10.5281/zenodo.21866442](https://doi.org/10.5281/zenodo.21866442) covers all versions and
resolves to the latest; the Zenodo record lists the DOI of each version. The revised manuscript
uses v0.3.0, version DOI [10.5281/zenodo.24913992](https://doi.org/10.5281/zenodo.24913992).

```bibtex
@software{Mulyana2026MagnetoPhotonicSoftware,
  author  = {Muhammad Arief Mulyana},
  title   = {MagnetoPhotonic.jl},
  version = {0.3.0},
  year    = {2026},
  doi     = {10.5281/zenodo.24913992},
  url     = {https://doi.org/10.5281/zenodo.24913992}
}
```

Results of the first version of the paper were produced with v0.2.0, version DOI
[10.5281/zenodo.21866443](https://doi.org/10.5281/zenodo.21866443).

Please also cite the related [research paper](https://arxiv.org/abs/2608.22969):

```bibtex
@misc{Mulyana2026MagnetoPhotonic,
  author        = {Muhammad Arief Mulyana and Budi Adiperdana and Ayi Bahtiar},
  title         = {Multiphysics simulation of all-optical switching and sequential
                   magneto-optic readout in an integrated {Si$_3$N$_4$/GdFeCo} waveguide},
  year          = {2026},
  eprint        = {2608.22969},
  archivePrefix = {arXiv},
  primaryClass  = {physics.optics},
  doi           = {10.48550/arXiv.2608.22969},
  url           = {https://arxiv.org/abs/2608.22969}
}
```

## License

Licensed under the [GNU General Public License v3.0 only](LICENSE)
(`GPL-3.0-only`). Copyright © 2026 Muhammad Arief Mulyana.
