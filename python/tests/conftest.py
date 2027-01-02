"""Helpers for the comparison of Python with Julia. Both run in the same session, so equal inputs give equal numbers."""

from collections.abc import Mapping

import numpy as np
import pytest

import magnetophotonic as mp
from magnetophotonic._julia import bridge, require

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

card() = parentmodule(@__MODULE__).MagnetoPhotonicBridge.backend("cuda")

"The film of a magnet that switches, used by several tests."
const gdfeco = Medium("GdFeCo"; eps_inf = 1.0, poles = (Drude(omega_p = 1e16, gamma = 2e15, omega_c = 1.5e14),))
function film(terms, monitors = (;); amplitude = 1e9)
    scene = Scene1D(s -> add!(s, Slab(gdfeco; from = 1.19e-6, to = 1.21e-6)); length = 2.4e-6)
    source = PlaneWavePulse(; wavelength = 800e-9, duration = 12e-15, position = 0.5e-6, amplitude, delay = 24e-15)
    return MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), terms...), sources = (source,),
                        boundaries = (MurBoundary(),), monitors)
end

"The model `disk` of this file."
disk(radius = 0.22e-6) = MaxwellModel(
    add!(Scene(size = (1e-6, 1e-6)), Sphere(glass; center = (0.5e-6, 0.5e-6), radius));
    terms = (LinearMaxwell(),), monitors = (; e = EnergyLedger(every = 5)),
    sources = (PointDipole(position = (0.5e-6, 0.85e-6), polarization = :x, wavelength = 600e-9, duration = 3e-15, moment = 1e-20),))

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


def _optional(name):
    """A fixture for tests that require an optional Julia package, which are skipped without it."""

    @pytest.fixture(scope="session", name=name)
    def fixture(reference):
        try:
            require(name)
        except ImportError as error:
            pytest.skip(str(error))

    return fixture


hdf5, gmsh = _optional("hdf5"), _optional("gmsh")


@pytest.fixture(scope="session")
def cuda(reference):
    """Julia code finds the backend of the card under the name `card()`."""
    try:
        require("cuda")
        bridge().backend("cuda")
    except Exception as error:  # the package or the card is missing
        pytest.skip(str(error))


def assert_same(ours, theirs, path="result"):
    """Compare Python results with the NamedTuple, tuple, array or number that Julia returned."""
    if isinstance(ours, Mapping):
        assert list(ours) == [str(k) for k in _keys(theirs)], path
        for name in ours:
            other = theirs[name] if isinstance(theirs, Mapping) else getattr(theirs, name)
            assert_same(ours[name], other, f"{path}.{name}")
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


def gdfeco():
    return mp.Medium("GdFeCo", eps_inf=1.0, poles=[mp.Drude(omega_p=1e16, gamma=2e15, omega_c=1.5e14)])


def film(terms, monitors=None, amplitude=1e9):
    """The model `film` of the Julia module."""
    source = mp.PlaneWavePulse(wavelength=800e-9, duration=12e-15, position=0.5e-6, amplitude=amplitude, delay=24e-15)
    return mp.MaxwellModel(mp.Scene1D([mp.Slab(gdfeco(), start=1.19e-6, stop=1.21e-6)], length=2.4e-6),
                           terms=[mp.LinearMaxwell(), mp.DispersivePoles(), *terms], sources=[source],
                           boundaries=[mp.MurBoundary()], monitors=monitors)


def disk(radius=0.22e-6):
    """A glass disk in a square, and the same model in Julia with the name `disk(radius)`."""
    scene = mp.Scene([mp.Sphere(mp.Medium("glass", eps_inf=2.25), center=(0.5e-6, 0.5e-6), radius=radius)],
                     size=(1e-6, 1e-6))
    return mp.MaxwellModel(scene, terms=[mp.LinearMaxwell()], monitors={"e": mp.EnergyLedger(every=5)}, sources=[
        mp.PointDipole(position=(0.5e-6, 0.85e-6), polarization="x", wavelength=600e-9, duration=3e-15, moment=1e-20)])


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
