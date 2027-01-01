"""Restart files: a continued run equals an uninterrupted one, and both languages read each other's files."""

import numpy as np
import pytest

import magnetophotonic as mp
from conftest import assert_same, disk, film, gdfeco

pytestmark = pytest.mark.usefixtures("hdf5")


def model(seed=3):
    return film([mp.FourTemperatureLLB(gdfeco(), easy_axis="x", noise=True, seed=seed), mp.VoigtGyrotropy()],
                {"m": mp.MagnetTrace(), "r": mp.FluxSpectrum(position=0.35e-6, wavelengths=[8e-7], field_domain="scattered")})


def yee():
    return mp.YeeFDTD(dx=5e-9, courant=0.95)


JULIA = """(path) -> begin
    terms = (FourTemperatureLLB(gdfeco; easy_axis = :x, noise = true, seed = 3), VoigtGyrotropy())
    monitors = (m = MagnetTrace(), r = FluxSpectrum(position = 0.35e-6, wavelengths = [8e-7], field_domain = :scattered))
    resume_from(String(path), film(terms, monitors), YeeFDTD(dx = 5e-9, courant = 0.95))
end"""


def test_continued_run(reference, tmp_path):
    whole = mp.discretize(model(), yee(), verbose=False)
    expected = whole.solve(tstop=60e-15)

    path = tmp_path / "a run.h5"
    first = mp.discretize(model(), yee(), verbose=False)
    first.solve(tstop=30e-15, checkpoint_path=path, checkpoint_every=500)
    continued = mp.resume_from(path, model(), yee())
    assert continued.steps == first.steps
    assert_same(continued.solve(tstop=60e-15), expected)
    assert_same(continued.fields(), whole.fields())
    assert_same(continued.magnetic_state().fields(), whole.magnetic_state().fields())

    julia = reference(JULIA)(str(path))                         # the same file, continued in Julia
    assert_same(expected, reference("ws -> solve!(ws; tstop = 60e-15)")(julia))

    earlier = mp.discretize(model(), yee(), verbose=False)        # into a workspace that exists
    earlier.load_checkpoint(path)
    assert_same(earlier.fields(), first.fields())


def test_files_during_a_run(reference, tmp_path, monkeypatch):
    """Files appear at every multiple of `checkpoint_every` and at the end, as in Julia."""
    saved = []
    ws = mp.discretize(model(), yee(), verbose=False)
    monkeypatch.setattr(ws, "save_checkpoint", lambda path: saved.append(ws.steps))
    ws.step(7)
    ws.solve(tstop=50.5 * ws.time_step, checkpoint_path=tmp_path / "x.h5", checkpoint_every=20)
    assert saved == [20, 40, 51] and ws.steps == 51
    ws.solve(tstop=60 * ws.time_step, checkpoint_path=tmp_path / "x.h5", checkpoint_every=20)
    ws.solve(tstop=70 * ws.time_step, checkpoint_path=tmp_path / "x.h5")
    assert saved == [20, 40, 51, 60, 70]
    for wrong in (dict(checkpoint_every=5), dict(checkpoint_every=-1, checkpoint_path="x.h5")):
        with pytest.raises(ValueError, match="checkpoint_every"):
            ws.solve(tstop=1e-15, **wrong)


def test_description(reference, tmp_path):
    ws = mp.discretize(model(), yee(), precision="mixed", verbose=False)
    ws.step(3)
    metadata = {"purpose": "a test", "run": 5, "ready": True, "values": np.arange(3.0)}
    path = ws.save_checkpoint(tmp_path / "x.h5", metadata=metadata)
    info = mp.checkpoint_info(path)
    assert (info.kind, info.dimension, info.step, info.precision) == ("yee", 1, 3, "MixedPrecision")
    assert info.metadata.keys() == metadata.keys()
    assert info.metadata["purpose"] == "a test" and info.metadata["run"] == 5 and info.metadata["ready"]
    assert np.array_equal(info.metadata["values"], metadata["values"])
    assert_same(mp.resume_from(path, ws.model, yee()).fields(), ws.fields())     # the precision is that of the file


@pytest.mark.parametrize("kind", ["MagneticState", "SpinState"])
def test_states(reference, tmp_path, kind):
    state = mp.MagneticState(cells=2, seed=9) if kind == "MagneticState" else \
        mp.SpinState(saturation=8e5, damping=0.1, cell=5e-9, count=(2, 1, 1), initial=(1, 0, 1), energies=mp.Zeeman((0, 0, 1)))
    state.evolve(1e-14, step=1e-16)
    path = state.save_checkpoint(tmp_path / "state.h5")
    loaded = mp.load_checkpoint(path)
    assert type(loaded) is type(state)
    assert_same(loaded.fields(), state.fields())
    state.evolve(1e-14, step=1e-16)
    state.load_checkpoint(path)
    assert_same(loaded.fields(), state.fields())


def test_errors(reference, tmp_path):
    path = mp.discretize(model(), yee(), verbose=False).save_checkpoint(tmp_path / "x.h5")
    with pytest.raises(ValueError, match="model|fingerprint|mismatch"):
        mp.resume_from(path, model(seed=4), yee())
    with pytest.raises(ValueError, match="does not exist"):
        mp.checkpoint_info(tmp_path / "none.h5")
    with pytest.raises(ValueError):
        mp.load_checkpoint(path)                                # a run is not a state


def test_mesh_run(reference, gmsh, tmp_path):
    settings = mp.NodalDGTD(mesh=mp.generate_mesh(disk(), degree=2), degree=2)
    ws = mp.discretize(disk(), settings, verbose=False)
    ws.solve(tstop=4e-15, checkpoint_path=tmp_path / "x.h5")
    continued = mp.resume_from(tmp_path / "x.h5", disk(), settings)
    assert_same(continued.solve(tstop=8e-15), ws.solve(tstop=8e-15))
    assert_same(continued.fields(), ws.fields())
