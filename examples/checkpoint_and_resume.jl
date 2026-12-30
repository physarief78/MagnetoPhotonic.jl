# Persistent HDF5 checkpointing and bit-exact restart of a coupled magneto-photonic run:
# 1. Run a GdFeCo film (FourTemperatureLLB with thermal noise + VoigtGyrotropy +
#    InverseFaradayTorque + DispersivePoles) halfway with periodic atomic HDF5 checkpoints.
# 2. Inspect provenance and metadata via `checkpoint_info` without loading field arrays.
# 3. Resume into a fresh workspace with `resume_from` and confirm bit-exact (`==`) parity
#    against an uninterrupted reference solve across fields, spectra, ledger and magnet trace.
# 4. Persist and reload a standalone `MagneticState` via `save_checkpoint` / `load_checkpoint`
#    and verify bit-exact continuation of noisy dark evolution (`evolve!`).
#
#     julia --project=test/hdf5 examples/checkpoint_and_resume.jl
#   or from any environment with MagnetoPhotonic and HDF5 installed.
using MagnetoPhotonic, HDF5, Printf

gdfeco = Medium("GdFeCo"; eps_inf = 1.0,
    poles = (Drude(omega_p = 1.0e16, gamma = 2.0e15, omega_c = 1.5e14),))

scene = Scene1D(length = 2.4e-6) do s
    add!(s, Slab(gdfeco; from = 1.19e-6, to = 1.21e-6))
end

model = MaxwellModel(scene;
    terms = (LinearMaxwell(), DispersivePoles(),
             FourTemperatureLLB(gdfeco; easy_axis = :x, cell = 10e-9, every = 8,
                                noise = true, seed = 2026),
             VoigtGyrotropy(),
             InverseFaradayTorque(gdfeco; strength = 2e-16, wavelength = 800e-9)),
    sources = (PlaneWavePulse(wavelength = 800e-9, duration = 12e-15, position = 0.5e-6,
                              amplitude = 1.8e8, delay = 24e-15),),
    boundaries = (MurBoundary(),),
    monitors = (reflected   = FluxSpectrum(position = 0.35e-6, wavelengths = [750e-9, 800e-9, 850e-9],
                                           field_domain = :scattered),
                transmitted = FluxSpectrum(position = 2.05e-6, wavelengths = [750e-9, 800e-9, 850e-9]),
                magnet      = MagnetTrace(every = 8),
                ledger      = EnergyLedger(every = 20, box = ((0.25e-6,), (2.15e-6,)))))

settings = YeeFDTD(dx = 5e-9, courant = 0.95)
t_mid, t_end = 35e-15, 70e-15

# Uninterrupted reference solve.
ws_ref = discretize(model, settings; verbose = false)
res_ref = solve!(ws_ref; tstop = t_end)
f_ref = fields(ws_ref)

mktempdir() do dir
    ckpt = joinpath(dir, "gdfeco_run.h5")

    # Part 1: solve to t_mid with periodic atomic checkpointing.
    ws_part1 = discretize(model, settings; verbose = false)
    solve!(ws_part1; tstop = t_mid, checkpoint_path = ckpt, checkpoint_every = 500)

    info = checkpoint_info(ckpt)
    println("Checkpoint summary:")
    @printf("  file       : %s (%.1f KiB)\n", basename(ckpt), filesize(ckpt) / 1024)
    @printf("  schema     : %s v%d (%s, %dD)\n", info.format, info.schema_version, info.kind, info.dimension)
    @printf("  provenance : MagnetoPhotonic %s (git %s), Julia %s, %s, %s\n",
            info.package_version, info.git_sha[1:min(7, length(info.git_sha))],
            info.julia_version, info.backend, info.precision)
    @printf("  clock      : step = %d, t = %.3f fs, Δt = %.4f as\n",
            info.step, info.t * 1e15, info.dt * 1e18)
    @printf("  fingerprint: %s…\n", info.solver_fingerprint[1:16])

    # Part 2: resume into a fresh workspace and finish to t_end.
    ws_resumed = resume_from(ckpt, model, settings; verbose = false)
    res_resumed = solve!(ws_resumed; tstop = t_end)
    f_resumed = fields(ws_resumed)

    println("\nBit-exact restart verification (continuous vs. checkpointed):")
    @printf("  E fields identical         : %s\n", f_resumed.E == f_ref.E)
    @printf("  H fields identical         : %s\n", f_resumed.H == f_ref.H)
    @printf("  Flux spectra identical     : %s\n",
            res_resumed.reflected == res_ref.reflected && res_resumed.transmitted == res_ref.transmitted)
    @printf("  Energy ledger identical    : %s\n", res_resumed.ledger == res_ref.ledger)
    @printf("  Noisy MagnetTrace identical: %s (peak Te = %.1f K)\n",
            res_resumed.magnet == res_ref.magnet, maximum(res_resumed.magnet.Te))

    # Part 3: standalone MagneticState persistence and noisy dark cooling.
    mag_ckpt = joinpath(dir, "gdfeco_state.h5")
    ms_ref = magnetic_state(ws_ref)
    save_checkpoint(mag_ckpt, ms_ref; metadata = (stage = "post_pump",))
    ms_loaded = load_checkpoint(mag_ckpt)
    tr_ref = evolve!(ms_ref, 50e-15; step = 1e-16, noise = true, every = 5e-15)
    tr_loaded = evolve!(ms_loaded, 50e-15; step = 1e-16, noise = true, every = 5e-15)
    @printf("  Standalone MagneticState   : %s (Te cooled %.1f -> %.1f K)\n",
            tr_loaded == tr_ref && fields(ms_loaded) == fields(ms_ref),
            first(tr_loaded.Te), last(tr_loaded.Te))
end
