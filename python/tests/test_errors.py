"""Errors and warnings reach Python as its own, with the message of Julia and without its stack trace."""

import faulthandler
import os
import warnings

import numpy as np
import pytest

import magnetophotonic as mp


def film(monitors=None, **settings):
    scene = mp.Scene([mp.Slab(mp.Medium("glass", eps_inf=2.25), start=2e-6, stop=2.5e-6)], size=4e-6)
    model = mp.MaxwellModel(scene, terms=[mp.LinearMaxwell()], boundaries=[mp.MurBoundary()], monitors=monitors,
                            sources=[mp.PlaneWavePulse(wavelength=800e-9, duration=5e-15, position=1e-6)])
    return mp.discretize(model, mp.YeeFDTD(**{"dx": 20e-9, "courant": 1.0, **settings}), verbose=False)


@pytest.mark.parametrize("call, kind, message", [
    (lambda: mp.CPML(thickness=-1e-7), ValueError, "a CPML needs a positive thickness"),
    (lambda: mp.FluxSpectrum(wavelengths=[1e-6]), ValueError, "give a FluxSpectrum one surface"),
    (lambda: mp.FluxSpectrum(position=1e-6, wavelengths=[]), ValueError, "needs at least one wavelength"),
    (lambda: mp.Slab(mp.vacuum, start=0, stop=1, axis="w"), ValueError, "w"),
    (lambda: mp.Medium("m", poles=[3]), TypeError, "no method matching"),
    (lambda: mp.GmshMesher(h_max=1e-7, curvature_grading=12.5), TypeError, "^in keyword argument curvature_grading, expected"),
    (lambda: mp.TriangleMesh([(0, 0), (1, 0), (0, 1)], [(1, 2, 3)]), ValueError, "outside 0 to 2"),
    (lambda: mp.TriangleMesh([(0, 0), (1, 0), (0, 1)], [(0.0, 1.0, 2.0)]), TypeError, "given by integers"),
    (lambda: mp.TetrahedronMesh([(0, 0), (1, 0)], [(0, 1, 2, 3)]), ValueError, r"shape \(n, 3\), got \(2, 2\)"),
    (lambda: mp.NearToFarMonitor(sphere=((0, 0), 1), wavelengths=[1], directions=[1, 2, 3, 4]), ValueError, "directions needs"),
    (lambda: film({"f": mp.FluxSpectrum(position=9e-6, wavelengths=[1e-6])}), ValueError, "inside the nonperiodic axis"),
    (lambda: film(courant=1.5), ValueError, "courant"),
    (lambda: mp.discretize(film().model, mp.YeeFDTD(dx=2e-8), backend="gpu"), ValueError, '"cpu" or "cuda"'),
    (lambda: mp.discretize(film().model, mp.YeeFDTD(dx=2e-8), precision="half"), ValueError, '"float64" or "mixed"'),
])
def test_invalid_input(call, kind, message):
    with pytest.raises(kind, match=message) as error:
        call()
    text = str(error.value)
    assert "Stacktrace" not in text and ".jl:" not in text and text
    assert error.value.__cause__ is None and error.value.__context__ is None


def test_missing_optional_package(reference, monkeypatch):
    """The message contains the command that installs the package."""
    monkeypatch.setitem(mp._julia.OPTIONAL, "gmsh", ("Gnuplot", "the generation of meshes"))
    with pytest.raises(ImportError, match="the generation of meshes requires .* `python -m magnetophotonic --add gmsh`"):
        mp._julia.require("gmsh")


def test_python_rejects_unknown_arguments():
    with pytest.raises(TypeError, match="unexpected keyword argument 'thickness'"):
        mp.Slab(mp.vacuum, thickness=1)
    with pytest.raises(TypeError, match="missing 1 required keyword-only argument: 'stop'"):
        mp.Slab(mp.vacuum, start=0)


def test_step_count_and_stop_time():
    ws = film()
    with pytest.raises(ValueError, match="count"):
        ws.step(-1)
    with pytest.raises(TypeError):
        ws.step(1.5)
    for tstop in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="tstop"):
            ws.solve(tstop=tstop)
    ws.step(0)
    assert ws.steps == 0
    ws.step(np.int64(2))
    assert ws.steps == 2


def test_unstable_run():
    ws = film()
    from juliacall import Main

    Main.seval("ws -> (ws.E[50] = NaN; nothing)")(ws._jl)
    with pytest.raises(mp.MagnetoPhotonicError, match="is NaN at x = .* the simulation is unstable"):
        ws.solve(tstop=1e-15)
    assert issubclass(mp.MagnetoPhotonicError, RuntimeError)


def test_warnings_name_the_line_of_the_user():
    from magnetophotonic._julia import warn

    with warnings.catch_warnings(record=True) as found:
        warnings.simplefilter("always")
        warn(["the mesh is coarse"])
    assert [str(w.message) for w in found] == ["the mesh is coarse"]
    assert found[0].category is mp.MagnetoPhotonicWarning and found[0].filename == __file__


def test_warnings_are_collected(reference):
    """A warning of the package becomes one of Python, and those of other modules stay with Julia."""
    bridge = mp._julia.bridge()
    bridge.seval("warns(x) = (MP.eval(:(@warn $x)); 7)")
    value, found = bridge.seval('() -> collecting(() -> warns("a coarse mesh"))')()
    assert value == 7 and list(found) == ["a coarse mesh"]


def test_adding_to_a_scene_of_other_dimensions():
    scene = mp.Scene(size=(1e-6, 1e-6))
    with pytest.raises(ValueError):
        scene.add(mp.Sphere(mp.vacuum, center=(0, 0, 0), radius=1e-7))
    assert scene.shapes == []


def test_interrupt_between_steps():
    """Ctrl-C raises KeyboardInterrupt, and the run can be continued afterwards."""
    import _thread
    import threading

    ws = film(dx=1e-9)
    ws.step(10)
    timer = threading.Timer(0.5, _thread.interrupt_main)
    timer.start()
    with pytest.raises(KeyboardInterrupt):
        ws.solve(tstop=1e-9)
    reached = ws.steps
    assert reached > 10
    ws.step(5)
    assert ws.steps == reached + 5


@pytest.mark.skipif(os.name != "nt", reason="concerns Windows")
def test_no_false_reports_of_faulthandler(reference):
    """pytest switches faulthandler on, which would report each garbage collection of Julia as a fatal error."""
    assert not faulthandler.is_enabled()


def test_summary_is_printed_by_python(capsys):
    ws = film()
    mp.discretize(ws.model, ws.settings)
    text = capsys.readouterr().out
    assert text.startswith("MagnetoPhotonic ") and "YeeFDTD 1D" in text and text.endswith("\n")
    assert np.isclose(ws.time_step, 20e-9 / 299792458)
