"""Conversion of values. These tests do not need Julia."""

import numpy as np
import pytest

from magnetophotonic import _julia
from magnetophotonic._julia import Record, Text, ball, corners, encode, numbers, point, rows


def test_positions():
    assert point(1e-6) == 1e-6
    assert point(None) is None
    assert point("x") == "x"
    assert point([1e-6, 2e-6]) == (1e-6, 2e-6)
    assert point(np.array([1, 2, 3])) == (1, 2, 3)
    assert point((0, 1, 1j)) == (0, 1, 1j)
    with pytest.raises(ValueError, match=r"shape \(2, 2\)"):
        point(np.eye(2))


def test_regions():
    assert corners(([0, 0], [1, 2])) == ((0, 0), (1, 2))
    assert corners(np.array([[0.0, 1.0], [2.0, 3.0]])) == ((0.0, 1.0), (2.0, 3.0))
    assert corners((1e-6, 2e-6)) == (1e-6, 2e-6)
    assert ball(([0, 1], 2)) == ((0, 1), 2)
    with pytest.raises(ValueError, match="two opposite corners, got 3"):
        corners((1, 2, 3))
    with pytest.raises(ValueError, match="a centre and a radius"):
        ball((1, 2, 3))


def test_lists_and_tables():
    assert numbers(5e-7).tolist() == [5e-7]
    assert numbers(range(3)).tolist() == [0, 1, 2]
    assert numbers(None) is None
    assert rows([(0, 0), (1, 0)], "points").array.shape == (2, 2)
    with pytest.raises(ValueError, match=r"points needs an array of the shape \(n, 2\), got \(4,\)"):
        rows([1, 2, 3, 4], "points", (2,))


def test_encode_reduces_to_plain_types():
    assert type(encode(np.float64(1.5))) is float
    assert type(encode(np.int32(2))) is int
    assert type(encode(np.bool_(True))) is bool
    assert encode((np.float32(0.5), [1, None], {"a": "x"})) == (0.5, [1, None], {"a": "x"})
    assert isinstance(encode(Text("gold")), Text)
    swapped = np.array([1.0, 2.0], dtype=">f8")
    assert encode(swapped).dtype.isnative and encode(swapped).tolist() == [1.0, 2.0]
    assert encode(np.arange(6).reshape(2, 3)[:, ::2]).flags.c_contiguous


@pytest.mark.parametrize("value, message", [
    (object(), "cannot pass an object of the type object"),
    (np.array(["a"]), "an array of numbers is needed"),
    (lambda x: x, "a function or class is not accepted here"),
])
def test_encode_rejects(value, message):
    with pytest.raises(TypeError, match=message):
        encode(value)


def test_record():
    r = Record({"flux": np.arange(3), "inner": Record({"x": 1})})
    assert r.flux is r["flux"] and r.inner.x == 1
    assert list(r) == ["flux", "inner"] and len(r) == 2 and dict(r)["inner"] is r.inner
    assert "flux" in dir(r) and repr(r) == "Record(flux=[0, 1, 2], inner=Record(x=1))"
    with pytest.raises(AttributeError, match="no 'power' here, only flux, inner"):
        r.power
    with pytest.raises(AttributeError, match="cannot be changed"):
        r.flux = 1


def test_record_survives_copy_and_pickle():
    import copy
    import pickle

    r = Record({"flux": np.arange(3), "inner": Record({"x": 1})})
    for other in (copy.deepcopy(r), copy.copy(r), pickle.loads(pickle.dumps(r))):
        assert other.flux.tolist() == [0, 1, 2] and other.inner.x == 1


def test_import_does_not_start_julia():
    import subprocess
    import sys

    code = "import sys, magnetophotonic as mp; mp.__version__, mp.Medium, dir(mp); print('juliacall' in sys.modules)"
    found = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert found.stdout.strip() == "False"
    assert _julia.bridge
