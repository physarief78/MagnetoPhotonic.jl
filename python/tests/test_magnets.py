"""Magnets that change under light: every number equals that of the same run in Julia."""

import numpy as np

import magnetophotonic as mp
from conftest import assert_same, compare, film, gdfeco

YEE = dict(dx=5e-9, courant=0.95)


def test_switching(reference):
    """A pulse heats and switches a film, whose state then cools, starts another run and turns a probe."""
    magnet = dict(easy_axis="x", cell=10e-9, noise=True, seed=2026)
    terms = [mp.FourTemperatureLLB(gdfeco(), **magnet), mp.VoigtGyrotropy(),
             mp.InverseFaradayTorque(gdfeco(), strength=2e-16, wavelength=800e-9)]
    monitors = {"whole": mp.MagnetTrace(every=16), "cell": mp.MagnetTrace(position=[1.195e-6]),
                "later": mp.MagnetSnapshot(after=2e-13)}
    ws = mp.discretize(film(terms, monitors), mp.YeeFDTD(**YEE), verbose=False)
    reference("""global const switching_ws = discretize(film(
        (FourTemperatureLLB(gdfeco; easy_axis = :x, cell = 10e-9, noise = true, seed = 2026), VoigtGyrotropy(),
         InverseFaradayTorque(gdfeco; strength = 2e-16, wavelength = 800e-9)),
        (whole = MagnetTrace(every = 16), cell = MagnetTrace(position = (1.195e-6,)), later = MagnetSnapshot(after = 2e-13))),
        YeeFDTD(dx = 5e-9, courant = 0.95); verbose = false)""")
    r = compare(reference, ws, 70e-15, "switching_ws")
    assert r.whole.Te.max() > 1000 and r.later.m.shape == (3, 2)

    state = ws.magnetic_state()
    theirs = reference("global const switched = magnetic_state(switching_ws)")
    assert isinstance(state, mp.MagneticState)
    assert_same(state.fields(), reference("fields")(theirs))
    dark = state.evolve(8e-12, step=1e-15, every=1e-12)
    assert_same(dark, reference("evolve!(switched, 8e-12; step = 1e-15, every = 1e-12)"))
    assert_same(state.fields(), reference("fields(switched)"))
    assert dark.m_TM[0] > 0 > dark.m_TM[-1]                     # switched
    assert ws.magnetic_state().fields().t < state.fields().t    # the run is not affected

    again = mp.discretize(film([mp.FourTemperatureLLB(gdfeco(), easy_axis="x", initial=state), mp.VoigtGyrotropy()],
                               {"m": mp.MagnetTrace()}), mp.YeeFDTD(**YEE), verbose=False)
    compare(reference, again, 30e-15, """discretize(film((FourTemperatureLLB(gdfeco; easy_axis = :x, initial = switched), VoigtGyrotropy()),
        (; m = MagnetTrace())), YeeFDTD(dx = 5e-9, courant = 0.95); verbose = false)""")

    trace = mp.FieldTrace(position=2e-6, component="Ez")
    probe = mp.discretize(film([mp.VoigtGyrotropy(magnetization=state)], {"z": trace}, amplitude=1.0), mp.YeeFDTD(**YEE),
                          verbose=False)
    r = compare(reference, probe, 50e-15, """discretize(film((VoigtGyrotropy(magnetization = switched),),
        (; z = FieldTrace(position = 2e-6, component = :Ez)); amplitude = 1.0), YeeFDTD(dx = 5e-9, courant = 0.95); verbose = false)""")
    assert np.abs(r.z["values"]).max() > 1e-4                   # the polarization turns


def test_precession(reference):
    """A ferromagnet precesses and radiates, and its state then relaxes alone."""
    garnet = mp.Medium("garnet", eps_inf=10.0)
    energies = [mp.Zeeman((0, 0, 2.0)), mp.UniaxialAnisotropy(1e4, axis="z"), mp.Exchange(1e-11)]
    magnet = mp.DynamicLLG(garnet, saturation=8e5, damping=0.005, cell=0.5e-6, energies=energies, initial=(0, 0.1, 1),
                           temperature=300, seed=3)
    model = mp.MaxwellModel(mp.Scene1D([mp.Slab(garnet, start=29e-6, stop=31e-6)], length=60e-6),
                            terms=[mp.LinearMaxwell(), magnet], boundaries=[mp.CPML(thickness=15e-6)],
                            monitors={"m": mp.MagnetTrace(every=50), "last": mp.MagnetSnapshot()})
    ws = mp.discretize(model, mp.YeeFDTD(dx=0.5e-6), verbose=False)
    reference("""global const garnet_ws = begin
        garnet = Medium("garnet"; eps_inf = 10.0)
        magnet = DynamicLLG(garnet; saturation = 8e5, damping = 0.005, cell = 0.5e-6, initial = (0, 0.1, 1), temperature = 300,
            seed = 3, energies = (Zeeman((0, 0, 2.0)), UniaxialAnisotropy(1e4; axis = :z), Exchange(1e-11)))
        discretize(MaxwellModel(Scene1D(s -> add!(s, Slab(garnet; from = 29e-6, to = 31e-6)); length = 60e-6);
            terms = (LinearMaxwell(), magnet), boundaries = (CPML(thickness = 15e-6),),
            monitors = (m = MagnetTrace(every = 50), last = MagnetSnapshot())), YeeFDTD(dx = 0.5e-6); verbose = false)
    end""")
    compare(reference, ws, 20e-12, "garnet_ws")
    state = ws.magnetic_state()
    assert isinstance(state, mp.SpinState)
    theirs = reference("global const garnet_state = magnetic_state(garnet_ws)")
    assert_same(state.evolve(5e-12, step=1e-14), reference("evolve!(garnet_state, 5e-12; step = 1e-14)"))
    assert_same(state.fields(), reference("fields")(theirs))
    assert np.allclose(np.linalg.norm(state.fields().m, axis=0), 1)


def test_states_without_a_simulation(reference):
    ours = mp.MagneticState(cells=3, initial="demagnetized", seed=5)
    assert_same(ours.evolve(1e-13, noise=True, smooth=True), reference("""begin
        global const alone = MagneticState(cells = 3, initial = :demagnetized, seed = 5)
        evolve!(alone, 1e-13; noise = true, smooth = true)
    end"""))
    assert_same(ours.fields(), reference("fields(alone)"))
