"""Helpers for the comparison of Python with Julia. Both run in the same session, so equal inputs give equal numbers."""

from collections.abc import Mapping

import numpy as np
import pytest

import magnetophotonic as mp
from magnetophotonic._julia import bridge

REFERENCE = """
module Reference
using MagnetoPhotonic
const MP = MagnetoPhotonic

"Whether two objects have the same type and the same content."
same(a, b) = a === b || (typeof(a) == typeof(b) && fieldcount(typeof(a)) > 0 &&
                         all(f -> same(getfield(a, f), getfield(b, f)), fieldnames(typeof(a))))
same(a::Number, b::Number) = typeof(a) == typeof(b) && isequal(a, b)
same(a::AbstractString, b::AbstractString) = a == b
same(a::AbstractArray, b::AbstractArray) = size(a) == size(b) && all(i -> same(a[i], b[i]), eachindex(a, b))
same(a::AbstractDict, b::AbstractDict) = keys(a) == keys(b) && all(k -> same(a[k], b[k]), keys(a))

const metal = Medium("metal"; eps_inf = 2.0, poles = (Drude(omega_p = 1.2e16, gamma = 1e14),))
const glass = Medium("glass"; eps_inf = 2.25)
const wave = PlaneWave(wavelength = 600e-9, duration = 5e-15, direction = :z, polarization = :y)

"The results with elements counted from zero, as Python returns them."
result(ws) = map(r -> haskey(r, :element) ? merge(r, (; element = r.element - 1)) : r, results(ws))

"The meshes of `square_mesh` and `cube_mesh`, with vertices counted from one. Python passes the arrays."
triangles(points, t) = TriangleMesh([Tuple(p) for p in eachrow(Array(points))], [Tuple(v .+ 1) for v in eachrow(Array(t))])
tetrahedra(points, t) = TetrahedronMesh([Tuple(p) for p in eachrow(Array(points))], [Tuple(v .+ 1) for v in eachrow(Array(t))])

keywords(name) = unique(reduce(vcat, Base.kwarg_decl.(methods(getproperty(MP, Symbol(name))))))
end
"""


@pytest.fixture(scope="session")
def reference():
    """Evaluates Julia code next to the package, without the Python layer."""
    bridge()
    from juliacall import Main

    Main.seval(REFERENCE)
    return lambda code: Main.Reference.seval(code)


@pytest.fixture(scope="session")
def metal():
    return mp.Medium("metal", eps_inf=2.0, poles=[mp.Drude(omega_p=1.2e16, gamma=1e14)])


@pytest.fixture(scope="session")
def glass():
    return mp.Medium("glass", eps_inf=2.25)


def assert_same(ours, theirs, path="result"):
    """Compare Python results with the NamedTuple, tuple, array or number that Julia returned."""
    if isinstance(ours, Mapping):
        assert list(ours) == [str(k) for k in _keys(theirs)], path
        for name in ours:
            assert_same(ours[name], getattr(theirs, name), f"{path}.{name}")
    elif isinstance(ours, np.ndarray) and ours.dtype != object:
        expected = np.asarray(theirs)
        if expected.dtype == object or expected.shape != ours.shape:
            expected = np.array([list(x) for x in theirs])
        assert ours.shape == expected.shape, path
        assert np.array_equal(ours, expected, equal_nan=True), path
        assert ours.flags.writeable and ours.flags.owndata or ours.base is not None, path
    elif isinstance(ours, (list, tuple)):
        assert len(ours) == len(theirs), path
        for i, (a, b) in enumerate(zip(ours, theirs)):
            assert_same(a, b, f"{path}[{i}]")
    else:
        assert str(ours) == str(theirs) if isinstance(ours, str) else ours == theirs, path


def _keys(named):
    from juliacall import Main

    return Main.keys(named)


def compare(reference, ws, tstop, script, *given):
    """Run a workspace and the same simulation in Julia, and compare their results and their fields at the end."""
    theirs = reference("(given...) -> begin\n" + script + "\nend")(*given)
    ours = ws.solve(tstop=tstop)
    reference("solve!")(theirs, tstop=tstop)
    assert ws.steps == theirs.n > 0
    assert_same(ours, reference("result")(theirs))
    assert_same(ws.fields(), reference("fields")(theirs), "fields")
    return ours


def square_mesh(size, n):
    """Triangles in n × n squares that cover (0, size)²."""
    x = np.linspace(0.0, size, n + 1)
    points = np.array([(a, b) for b in x for a in x])
    corner = np.array([i + (n + 1) * j for j in range(n) for i in range(n)])
    lower = np.stack([corner, corner + 1, corner + n + 2], axis=1)
    upper = np.stack([corner, corner + n + 2, corner + n + 1], axis=1)
    return points, np.vstack([lower, upper])


def cube_mesh(size, n):
    """Six tetrahedra in each of n³ cubes that cover (0, size)³."""
    x = np.linspace(0.0, size, n + 1)
    points = np.array([(a, b, c) for c in x for b in x for a in x])
    step = np.array([1, n + 1, (n + 1) ** 2])
    corner = np.array([(i * step[0] + j * step[1] + k * step[2]) for k in range(n) for j in range(n) for i in range(n)])
    paths = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    parts = [np.stack([corner, corner + step[a], corner + step[a] + step[b], corner + step.sum()], axis=1)
             for a, b, _ in paths]
    return points, np.vstack(parts)
