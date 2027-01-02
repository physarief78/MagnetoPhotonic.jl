"""Initial fields from functions written in Python: every number equals that of the same function in Julia.

The functions consist of products and sums, which both languages round alike.
"""

import numpy as np
import pytest

import magnetophotonic as mp
from conftest import compare, cube_mesh, square_mesh


def bump(x):
    """A smooth field that vanishes outside 0.4 to 1.6 µm."""
    u = (x - 1e-6) / 0.6e-6
    return (1 - u * u) * (1 - u * u) if abs(u) < 1 else 0.0


BUMP = "bump(x) = (u = (x - 1e-6) / 0.6e-6; abs(u) < 1 ? (1 - u * u) * (1 - u * u) : 0.0)\n"


def test_initial_field_in_1d(reference):
    model = mp.MaxwellModel(mp.Scene(size=2e-6), terms=[mp.LinearMaxwell()], boundaries=[mp.MurBoundary()],
                            monitors={"e": mp.EnergyLedger(every=10, box=((0.1e-6,), (1.9e-6,)))})
    ws = mp.discretize(model, mp.YeeFDTD(dx=10e-9), verbose=False)
    assert ws.set_initial_field(lambda x: (0, bump(x), 0), H=lambda x: np.array([0, 0, bump(x) / 377])) is None
    r = compare(reference, ws, 4e-15, BUMP + """
        model = MaxwellModel(Scene(size = 2e-6); terms = (LinearMaxwell(),), boundaries = (MurBoundary(),), monitors = (; e = EnergyLedger(every = 10, box = ((0.1e-6,), (1.9e-6,)))))
        ws = discretize(model, YeeFDTD(dx = 10e-9); verbose = false)
        set_initial_field!(ws, x -> (0, bump(x), 0); H = x -> [0, 0, bump(x) / 377])""")
    assert r.e.total[0] > 0
    with pytest.raises(ValueError, match="only before the first step"):
        ws.set_initial_field(lambda x: (0, 0, 0))


@pytest.mark.parametrize("dimensions", [2, 3])
def test_initial_field_on_grids_and_meshes(reference, dimensions):
    """A field with all components on a Yee grid, and the one that a mesh in 2D holds."""
    size, D = 0.6e-6, dimensions

    def E(*r):
        return r[1] * (size - r[1]) * 1e12, r[0] * (size - r[0]) * 1e12, 0.0 if D == 2 else r[0] * (size - r[0]) * 1e12

    script = f"""
        d = {D}
        E(r...) = (r[2] * (0.6e-6 - r[2]) * 1e12, r[1] * (0.6e-6 - r[1]) * 1e12, d == 2 ? 0.0 : r[1] * (0.6e-6 - r[1]) * 1e12)
        model = MaxwellModel(Scene(size = ntuple(_ -> 0.6e-6, d)); terms = (LinearMaxwell(),))
        settings = isempty(given) ? YeeFDTD(dx = 50e-9) : NodalDGTD(mesh = (d == 2 ? triangles : tetrahedra)(given...), degree = 2)
        set_initial_field!(discretize(model, settings; verbose = false), E)"""
    model = mp.MaxwellModel(mp.Scene(size=(size,) * D), terms=[mp.LinearMaxwell()])
    points, elements = square_mesh(size, 4) if D == 2 else cube_mesh(size, 2)
    mesh = mp.TriangleMesh(points, elements) if D == 2 else mp.TetrahedronMesh(points, elements)
    for settings, given in ((mp.YeeFDTD(dx=50e-9), ()), (mp.NodalDGTD(mesh=mesh, degree=2), (points, elements))):
        ws = mp.discretize(model, settings, verbose=False)
        ws.set_initial_field(E)
        compare(reference, ws, 1e-15, script, *given)
        assert np.abs(ws.fields().E.x).max() > 1e-3


def test_complex_initial_field(reference):
    """The amplitude of a cell with a Bloch phase is complex. Without the phase, such a field is an error."""
    def model(boundaries):
        return mp.MaxwellModel(mp.Scene(size=(0.4e-6, 0.4e-6)), terms=[mp.LinearMaxwell()], boundaries=boundaries)

    def E(x, y):
        return 0, 0, complex(1e6 * x, 2e6 * y)

    periodic = [mp.BlochPeriodic(x=1e6, y=2e6)]
    ws = mp.discretize(model(periodic), mp.YeeFDTD(dx=20e-9), verbose=False)
    ws.set_initial_field(E)
    compare(reference, ws, 1e-15, """
        model = MaxwellModel(Scene(size = (0.4e-6, 0.4e-6)); terms = (LinearMaxwell(),), boundaries = (BlochPeriodic(x = 1e6, y = 2e6),))
        ws = discretize(model, YeeFDTD(dx = 20e-9); verbose = false)
        set_initial_field!(ws, (x, y) -> (0, 0, complex(1e6x, 2e6y)))""")
    real = mp.discretize(model([mp.Periodic("x", "y")]), mp.YeeFDTD(dx=20e-9), verbose=False)
    with pytest.raises(ValueError, match="InexactError"):
        real.set_initial_field(E)
