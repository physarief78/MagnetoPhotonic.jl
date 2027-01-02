"""Functions written in Python for magnets and their states: every number equals that of the same function in Julia.

The functions consist of products and sums, which both languages round alike.
"""

import math

import numpy as np
import pytest

import magnetophotonic as mp
from conftest import assert_same, compare, cube_mesh, film, gdfeco, square_mesh

GARNET_JULIA = 'Medium("garnet"; eps_inf = 5.0, poles = (Lorentz(delta_eps = 2.0, omega_0 = 4e15, gamma = 4e14, omega_c = 1.5e15),))'


def garnet():
    return mp.Medium("garnet", eps_inf=5.0, poles=[mp.Lorentz(delta_eps=2.0, omega_0=4e15, gamma=4e14, omega_c=1.5e15)])


def test_position_dependent_magnetization(reference):
    """A magnetization that varies in space, in both parts of the hybrid solver."""
    def m(x, y):
        return 0, 0, 1e6 * x

    wave = mp.PlaneWave(wavelength=600e-9, duration=3e-15, direction="x", polarization="y")
    model = mp.MaxwellModel(
        mp.Scene([mp.Box(garnet(), start=(0.8e-6, 0.8e-6), stop=(1.0e-6, 1.0e-6))], size=(1.8e-6, 1.8e-6)),
        terms=[mp.LinearMaxwell(), mp.DispersivePoles(), mp.VoigtGyrotropy(magnetization=m)],
        boundaries=[mp.CPML(thickness=0.2e-6)], sources=[mp.HuygensSurfaceSource(wave, box=((0.3e-6, 0.3e-6), (1.5e-6, 1.5e-6)))],
        monitors={"trace": mp.FieldTrace(position=(0.9e-6, 1.2e-6), component="Ex")})
    points, triangles = square_mesh(0.8e-6, 8)
    hybrid = mp.HybridFDTD_DGTD(yee=mp.YeeFDTD(dx=20e-9), box=((0.5e-6, 0.5e-6), (1.3e-6, 1.3e-6)),
                                dg=mp.NodalDGTD(mesh=mp.TriangleMesh(points, triangles), degree=3))
    script = f"""
        garnet = {GARNET_JULIA}""" + """
        wave = PlaneWave(wavelength = 600e-9, duration = 3e-15, direction = :x, polarization = :y)
        model = MaxwellModel(Scene(s -> add!(s, Box(garnet; from = (0.8e-6, 0.8e-6), to = (1.0e-6, 1.0e-6))); size = (1.8e-6, 1.8e-6));
            terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = (x, y) -> (0, 0, 1e6 * x))),
            boundaries = (CPML(thickness = 0.2e-6),), sources = (HuygensSurfaceSource(wave; box = ((0.3e-6, 0.3e-6), (1.5e-6, 1.5e-6))),),
            monitors = (trace = FieldTrace(position = (0.9e-6, 1.2e-6), component = :Ex),))
        hybrid = HybridFDTD_DGTD(yee = YeeFDTD(dx = 20e-9), box = ((0.5e-6, 0.5e-6), (1.3e-6, 1.3e-6)),
                                 dg = NodalDGTD(mesh = triangles(given...), degree = 3))
        discretize(model, hybrid; verbose = false)"""
    r = compare(reference, mp.discretize(model, hybrid, verbose=False), 12e-15, script, points, triangles)
    assert np.abs(r.trace["values"]).max() > 0


def test_magnetization_on_tetrahedra(reference):
    points, tetrahedra = cube_mesh(0.4e-6, 3)
    dipole = mp.PointDipole(position=(0.1e-6, 0.11e-6, 0.12e-6), wavelength=600e-9, duration=3e-15, moment=1e-27)
    model = mp.MaxwellModel(mp.Scene([], size=(0.4e-6,) * 3, background=garnet()), sources=[dipole],
                            terms=[mp.LinearMaxwell(), mp.DispersivePoles(),
                                   mp.VoigtGyrotropy(magnetization=lambda x, y, z: (1e6 * y, 1e6 * z, 1e6 * x))])
    ws = mp.discretize(model, mp.NodalDGTD(mesh=mp.TetrahedronMesh(points, tetrahedra), degree=2), verbose=False)
    compare(reference, ws, 1e-15, f"garnet = {GARNET_JULIA}" + """
        dipole = PointDipole(position = (0.1e-6, 0.11e-6, 0.12e-6), wavelength = 600e-9, duration = 3e-15, moment = 1e-27)
        model = MaxwellModel(Scene(size = (0.4e-6, 0.4e-6, 0.4e-6), background = garnet); sources = (dipole,),
            terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = (x, y, z) -> (1e6 * y, 1e6 * z, 1e6 * x))))
        discretize(model, NodalDGTD(mesh = tetrahedra(given...), degree = 2); verbose = false)""", points, tetrahedra)


def test_magnets_that_start_from_a_function(reference):
    """Domains of a ferrimagnet, and a spiral in a ferromagnet."""
    def domain(x):
        return "up" if x < 1.2e-6 else "down"

    ws = mp.discretize(film([mp.FourTemperatureLLB(gdfeco(), easy_axis="x", cell=5e-9, initial=domain), mp.VoigtGyrotropy()],
                            {"m": mp.MagnetTrace()}), mp.YeeFDTD(dx=5e-9, courant=0.95), verbose=False)
    compare(reference, ws, 20e-15, """
        terms = (FourTemperatureLLB(gdfeco; easy_axis = :x, cell = 5e-9, initial = x -> x < 1.2e-6 ? :up : :down), VoigtGyrotropy())
        discretize(film(terms, (; m = MagnetTrace())), YeeFDTD(dx = 5e-9, courant = 0.95); verbose = false)""")
    m = ws.magnetic_state().fields().m_TM[0]
    assert m[0] > 0 > m[-1]

    ferromagnet = mp.Medium("ferromagnet", eps_inf=10.0)
    magnet = mp.DynamicLLG(ferromagnet, saturation=8e5, damping=0.01, cell=0.5e-6, energies=mp.Exchange(1e-11),
                           initial=lambda x: (1e6 * x - 30, 1, 2))
    model = mp.MaxwellModel(mp.Scene1D([mp.Slab(ferromagnet, start=29e-6, stop=31e-6)], length=60e-6),
                            terms=[mp.LinearMaxwell(), magnet], boundaries=[mp.CPML(thickness=15e-6)])
    ws = mp.discretize(model, mp.YeeFDTD(dx=0.5e-6), verbose=False)
    compare(reference, ws, 1e-12, """
        ferromagnet = Medium("ferromagnet"; eps_inf = 10.0)
        magnet = DynamicLLG(ferromagnet; saturation = 8e5, damping = 0.01, cell = 0.5e-6, energies = (Exchange(1e-11),), initial = x -> (1e6 * x - 30, 1, 2))
        discretize(MaxwellModel(Scene1D(s -> add!(s, Slab(ferromagnet; from = 29e-6, to = 31e-6)); length = 60e-6);
            terms = (LinearMaxwell(), magnet), boundaries = (CPML(thickness = 15e-6),)), YeeFDTD(dx = 0.5e-6); verbose = false)""")

    state = mp.SpinState(saturation=8e5, damping=0.1, cell=1e-9, count=(4, 1, 1), initial=lambda x, y, z: (1e9 * x, 1, 0))
    theirs = reference("SpinState(saturation = 8e5, damping = 0.1, cell = 1e-9, count = (4, 1, 1), initial = (x, y, z) -> (1e9 * x, 1, 0))")
    assert_same(state.fields(), reference("fields")(theirs))


def test_absorbed_power(reference):
    ours, start = mp.MagneticState(cells=2), 50e-15
    history = ours.evolve(2e-13, power=lambda t: 3 * 10**22 if t < start else 0, every=1e-14)
    assert_same(history, reference("evolve!(MagneticState(cells = 2), 2e-13; power = t -> t < 50e-15 ? 3e22 : 0, every = 1e-14)"))
    assert history.Te.max() > 1000 and history.absorbed[-1] == pytest.approx(3e22 * start, rel=1e-2)
    with pytest.raises(TypeError, match="power has to be a function"):
        ours.evolve(1e-15, power=3e22)


def test_functions_written_in_julia(reference):
    """They run without the detour through Python, and mix freely with Python functions."""
    def workspace(E):
        model = mp.MaxwellModel(mp.Scene(size=(0.6e-6, 0.6e-6)), terms=[mp.LinearMaxwell()])
        ws = mp.discretize(model, mp.YeeFDTD(dx=20e-9), verbose=False)
        ws.set_initial_field(E)
        return ws.fields().E.z

    fast = workspace(reference("(x, y) -> (0, 0, 1e12 * x * y)"))
    assert np.array_equal(fast, workspace(lambda x, y: (0, 0, 1e12 * x * y))) and fast.max() > 0
    term = mp.VoigtGyrotropy(magnetization=reference("x -> (1, 0, 0)"))
    assert reference("t -> t.magnetization(0.0)")(term._jl) == (1, 0, 0)


def test_numbers_that_functions_return(reference):
    """NumPy numbers of any precision, and arrays."""
    call = reference("(t, x) -> t.magnetization(x)")
    for value in ((1, 2, 3), [1.0, 2.0, 3.0], np.array([1, 2, 3]), np.array([1, 2, 3], dtype=np.float32), (np.float32(1), np.int64(2), np.array(3))):
        result = call(mp.VoigtGyrotropy(magnetization=lambda x: value)._jl, 0.5)
        assert tuple(result) == (1.0, 2.0, 3.0) and all(isinstance(v, float) for v in result)
    result = call(mp.VoigtGyrotropy(magnetization=lambda x: (1j * x, np.complex64(2j), 0))._jl, 0.5)
    assert tuple(result) == (0.5j, 2j, 0)


def test_errors_in_functions():
    """An error in the function keeps its type and its traceback. A wrong result is described."""
    def workspace(terms):
        return mp.discretize(film(terms), mp.YeeFDTD(dx=5e-9), verbose=False)

    def broken(x):
        return math.sqrt(-1 - x), 0, 0

    with pytest.raises(ValueError) as error:
        workspace([mp.VoigtGyrotropy(magnetization=broken)])
    assert error.traceback[-1].name == "broken"
    for wrong, text in ((None, "None"), ((1, 2), r"\(1, 2\)"), (3.0, "3.0"), (("a", "b", "c"), "'a', 'b', 'c'")):
        def magnetization(x):
            return wrong

        with pytest.raises(ValueError, match="the function magnetization has to return three numbers, but returned .*" + text):
            workspace([mp.VoigtGyrotropy(magnetization=magnetization)])
    with pytest.raises(ValueError, match="sideways"):
        workspace([mp.FourTemperatureLLB(gdfeco(), easy_axis="x", initial=lambda x: "sideways"), mp.VoigtGyrotropy()])
    with pytest.raises(ValueError, match="has to return a string, but returned 1"):
        workspace([mp.FourTemperatureLLB(gdfeco(), easy_axis="x", initial=lambda x: 1), mp.VoigtGyrotropy()])
    with pytest.raises(TypeError, match="missing 1 required positional argument: 'y'"):
        workspace([mp.VoigtGyrotropy(magnetization=lambda x, y: (0, 0, 1))])
    with pytest.raises(ValueError, match="has to return a real number, but returned 1j"):
        mp.MagneticState().evolve(1e-15, power=lambda t: 1j)
    with pytest.raises(KeyboardInterrupt):
        mp.MagneticState().evolve(1e-15, power=interrupted)
    ws = workspace([mp.VoigtGyrotropy(magnetization=(1, 0, 0))])
    for wrong in (None, 3, (1, 0, 0)):
        with pytest.raises(TypeError, match="function"):
            ws.set_initial_field(wrong)
    with pytest.raises(TypeError, match="a function or class is not accepted here"):
        mp.Medium("glass", eps_inf=lambda x: 2)


def interrupted(t):
    raise KeyboardInterrupt


def test_description():
    def profile(x):
        return 1, 0, 0

    assert repr(mp.VoigtGyrotropy(magnetization=profile)) == "VoigtGyrotropy(magnetization=<function profile>)"


def test_restart_with_a_function(hdf5, tmp_path):
    """A file knows the name of a function, so a later session accepts the same script."""
    def session(name="profile"):
        def profile(x):
            return 1e6 * x, 0, 0

        profile.__name__ = name
        return film([mp.VoigtGyrotropy(magnetization=profile)], {"z": mp.FieldTrace(position=2e-6, component="Ez")}), mp.YeeFDTD(dx=5e-9)

    expected = mp.discretize(*session(), verbose=False).solve(tstop=40e-15)
    mp.discretize(*session(), verbose=False).solve(tstop=20e-15, checkpoint_path=tmp_path / "run.h5")
    assert_same(mp.resume_from(tmp_path / "run.h5", *session()).solve(tstop=40e-15), expected)
    with pytest.raises(ValueError, match="mismatch"):
        mp.resume_from(tmp_path / "run.h5", *session("another"))
