"""Runs on an NVIDIA card. They equal those of Julia on the same card, and agree with the processor."""

import numpy as np
import pytest

import magnetophotonic as mp
from conftest import assert_same, compare, disk, film, gdfeco

pytestmark = pytest.mark.usefixtures("cuda")


def yee():
    return mp.YeeFDTD(dx=5e-9, courant=0.95)


def magnet():
    return film([mp.FourTemperatureLLB(gdfeco(), easy_axis="x", noise=True), mp.VoigtGyrotropy()], {"m": mp.MagnetTrace()})


JULIA = """discretize(film((FourTemperatureLLB(gdfeco; easy_axis = :x, noise = true), VoigtGyrotropy()), (; m = MagnetTrace())),
    YeeFDTD(dx = 5e-9, courant = 0.95); backend = card(), precision = {}(), verbose = false)"""


@pytest.mark.parametrize("precision", ["float64", "mixed"])
def test_magnet_on_a_grid(reference, precision):
    ws = mp.discretize(magnet(), yee(), backend="cuda", precision=precision, verbose=False)
    name = {"float64": "Float64Precision", "mixed": "MixedPrecision"}[precision]
    r = compare(reference, ws, 30e-15, JULIA.format(name))
    processor = mp.discretize(magnet(), yee(), precision=precision, verbose=False).solve(tstop=30e-15)
    assert np.allclose(r.m.Te, processor.m.Te, rtol=1e-9 if precision == "float64" else 1e-3)


def test_mesh(reference, gmsh):
    ws = mp.discretize(disk(), mp.NodalDGTD(degree=3), backend="cuda", verbose=False)
    compare(reference, ws, 4e-15, "discretize(disk(), NodalDGTD(degree = 3); backend = card(), verbose = false)")


def test_state_without_light(reference):
    ours, processor = mp.MagneticState(cells=50, seed=2), mp.MagneticState(cells=50, seed=2)
    r = ours.evolve(1e-13, noise=True, backend="cuda")
    assert_same(r, reference("evolve!(MagneticState(cells = 50, seed = 2), 1e-13; noise = true, backend = card())"))
    assert np.allclose(r.m_TM, processor.evolve(1e-13, noise=True).m_TM, rtol=1e-9)


def test_restart_on_the_other_device(reference, hdf5, tmp_path):
    first = mp.discretize(magnet(), yee(), verbose=False)
    first.solve(tstop=15e-15, checkpoint_path=tmp_path / "x.h5")
    card = mp.resume_from(tmp_path / "x.h5", magnet(), yee(), backend="cuda")
    assert np.allclose(card.solve(tstop=30e-15).m.Te, first.solve(tstop=30e-15).m.Te, rtol=1e-9)


def test_speed_report(reference):
    ws = mp.discretize(magnet(), yee(), backend="cuda", verbose=False)
    report = ws.roofline_report(batches=2, batch_seconds=0.01, measure_peak=True)
    assert report.device_used_bytes > 0 and report.peak_bandwidth_gbs > 0 and report.device_peak_used_bytes > 0
    assert mp.stream_bandwidth("cuda", batches=2, batch_seconds=0.01).peak_gbs > 1
