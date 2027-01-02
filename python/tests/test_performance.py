"""Estimates and measurements of the speed."""

import magnetophotonic as mp
from conftest import assert_same, disk


def test_work_of_a_step(reference):
    ws = mp.discretize(disk(), mp.YeeFDTD(dx=2e-8), verbose=False)
    assert_same(ws.step_work(), reference("step_work(discretize(disk(), YeeFDTD(dx = 2e-8); verbose = false))"))


def test_speed_report(reference):
    ws = mp.discretize(disk(), mp.YeeFDTD(dx=2e-8), verbose=False)
    report = ws.roofline_report(batches=3, batch_seconds=0.01, warmup_seconds=0.01, include_monitors=True)
    assert isinstance(report, mp.RooflineReport)
    assert report.batches == 3 and report.step_time_s > 0 and report.precision == "Float64Precision()"
    assert report.roofline_bound in ("memory", "compute", "unknown") and report.device_peak_used_bytes is None
    assert list(report) == [str(n) for n in reference("fieldnames(RooflineReport)")]
    assert str(report).startswith("RooflineReport · YeeFDTD 2D") and ws.steps > 0


def test_bandwidth(reference):
    r = mp.stream_bandwidth(dtype="float64", n=100_000, batches=2, batch_seconds=0.01, warmup_seconds=0.01)
    assert r.length == 100_000 and r.eltype == "float64" and r.peak_gbs > 0
