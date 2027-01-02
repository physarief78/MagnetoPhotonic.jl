"""Complete simulations on meshes: the results of Python equal those of the same script in Julia in every digit."""

import numpy as np
import pytest

import magnetophotonic as mp
from conftest import compare, cube_mesh, square_mesh


def half_space(size, dimensions):
    """A scene whose right half is glass."""
    start, stop = (size / 2,) + (0.0,) * (dimensions - 1), (size,) * dimensions
    return mp.Scene([mp.Box(mp.Medium("glass", eps_inf=2.25), start=start, stop=stop)], size=(size,) * dimensions)


MODEL_2D = """
        scene = Scene(s -> add!(s, Box(glass; from = (0.6e-6, 0.0), to = (1.2e-6, 1.2e-6))); size = (1.2e-6, 1.2e-6))
        dipole = PointDipole(position = (0.33e-6, 0.57e-6), polarization = :x, wavelength = 600e-9, duration = 3e-15, moment = 1e-20)
        model = MaxwellModel(scene; terms = (LinearMaxwell(),), sources = (dipole,),
            monitors = (trace = FieldTrace(position = (0.81e-6, 0.57e-6), component = :Hz), energy = EnergyLedger(every = 50)))
"""


def model_2d():
    dipole = mp.PointDipole(position=(0.33e-6, 0.57e-6), polarization="x", wavelength=600e-9, duration=3e-15, moment=1e-20)
    return mp.MaxwellModel(half_space(1.2e-6, 2), terms=[mp.LinearMaxwell()], sources=[dipole],
                           monitors={"trace": mp.FieldTrace(position=(0.81e-6, 0.57e-6), component="Hz"),
                                     "energy": mp.EnergyLedger(every=50)})


def test_triangles(reference):
    points, triangles = square_mesh(1.2e-6, 12)
    settings = mp.NodalDGTD(mesh=mp.TriangleMesh(points, triangles), degree=3, boundary="absorbing")
    ws = mp.discretize(model_2d(), settings, verbose=False)
    r = compare(reference, ws, 25e-15, MODEL_2D + """
        discretize(model, NodalDGTD(mesh = triangles(given...), degree = 3, boundary = :absorbing); verbose = false)""",
                points, triangles)
    f = ws.fields()
    assert f.x.shape == f.E.x.shape == f.H.z.shape == (10, 288)
    # The element of the trace counts from zero and contains the position.
    distance = np.hypot(f.x[:, r.trace.element] - r.trace.position[0], f.y[:, r.trace.element] - r.trace.position[1])
    assert distance.min() < 1e-12 and r.trace.medium == "glass" and np.abs(r.trace["values"]).max() > 0
    with pytest.raises(ValueError, match="does not change"):
        ws.refinement_history()


def test_local_steps_and_refinement(reference):
    points, triangles = square_mesh(1.2e-6, 8)
    settings = mp.NodalDGTD(mesh=mp.TriangleMesh(points, triangles), degree=3, boundary="absorbing", stepper=mp.ADER_LTS(),
                            refinement=mp.RefinementPolicy(tolerance=3e-2, halvings=1, amplitude=1.0))
    ws = mp.discretize(model_2d(), settings, verbose=False)
    compare(reference, ws, 20e-15, MODEL_2D + """
        discretize(model, NodalDGTD(mesh = triangles(given...), degree = 3, boundary = :absorbing, stepper = ADER_LTS(),
                                    refinement = RefinementPolicy(tolerance = 3e-2, halvings = 1, amplitude = 1.0)); verbose = false)""",
            points, triangles)
    history = ws.refinement_history()
    print(history)
    assert len(history[next(iter(history))]) > 0


def test_tetrahedra(reference):
    points, tetrahedra = cube_mesh(0.6e-6, 4)
    dipole = mp.PointDipole(position=(0.17e-6, 0.32e-6, 0.29e-6), wavelength=600e-9, duration=3e-15, moment=1e-27)
    model = mp.MaxwellModel(half_space(0.6e-6, 3), terms=[mp.LinearMaxwell()], sources=[dipole],
                            monitors={"trace": mp.FieldTrace(position=(0.43e-6, 0.3e-6, 0.3e-6), component="Ez")})
    settings = mp.NodalDGTD(mesh=mp.TetrahedronMesh(points, tetrahedra), degree=2, boundary="absorbing")
    ws = mp.discretize(model, settings, verbose=False)
    compare(reference, ws, 15e-15, """
        scene = Scene(s -> add!(s, Box(glass; from = (0.3e-6, 0.0, 0.0), to = (0.6e-6, 0.6e-6, 0.6e-6))); size = (0.6e-6, 0.6e-6, 0.6e-6))
        dipole = PointDipole(position = (0.17e-6, 0.32e-6, 0.29e-6), wavelength = 600e-9, duration = 3e-15, moment = 1e-27)
        model = MaxwellModel(scene; terms = (LinearMaxwell(),), sources = (dipole,),
            monitors = (trace = FieldTrace(position = (0.43e-6, 0.3e-6, 0.3e-6), component = :Ez),))
        discretize(model, NodalDGTD(mesh = tetrahedra(given...), degree = 2, boundary = :absorbing); verbose = false)""",
            points, tetrahedra)
    assert ws.fields().E.z.shape == (10, 6 * 4**3)


def test_hybrid(reference):
    points, triangles = square_mesh(0.8e-6, 8)
    scene = mp.Scene([mp.Box(mp.Medium("glass", eps_inf=2.25), start=(0.8e-6, 0.8e-6), stop=(1.0e-6, 1.0e-6))],
                     size=(1.8e-6, 1.8e-6))
    wave = mp.PlaneWave(wavelength=600e-9, duration=4e-15, direction="x", polarization="y")
    model = mp.MaxwellModel(scene, terms=[mp.LinearMaxwell()], boundaries=[mp.CPML(thickness=0.2e-6)],
                            sources=[mp.HuygensSurfaceSource(wave, box=((0.3e-6, 0.3e-6), (1.5e-6, 1.5e-6)))],
                            monitors={"trace": mp.FieldTrace(position=(1.2e-6, 0.9e-6), component="Hz")})
    settings = mp.HybridFDTD_DGTD(yee=mp.YeeFDTD(dx=20e-9), box=((0.5e-6, 0.5e-6), (1.3e-6, 1.3e-6)),
                                  dg=mp.NodalDGTD(mesh=mp.TriangleMesh(points, triangles), degree=3))
    ws = mp.discretize(model, settings, verbose=False)
    compare(reference, ws, 30e-15, """
        scene = Scene(s -> add!(s, Box(glass; from = (0.8e-6, 0.8e-6), to = (1.0e-6, 1.0e-6))); size = (1.8e-6, 1.8e-6))
        wave = PlaneWave(wavelength = 600e-9, duration = 4e-15, direction = :x, polarization = :y)
        model = MaxwellModel(scene; terms = (LinearMaxwell(),), boundaries = (CPML(thickness = 0.2e-6),),
            sources = (HuygensSurfaceSource(wave; box = ((0.3e-6, 0.3e-6), (1.5e-6, 1.5e-6))),),
            monitors = (trace = FieldTrace(position = (1.2e-6, 0.9e-6), component = :Hz),))
        discretize(model, HybridFDTD_DGTD(yee = YeeFDTD(dx = 20e-9), box = ((0.5e-6, 0.5e-6), (1.3e-6, 1.3e-6)),
                                          dg = NodalDGTD(mesh = triangles(given...), degree = 3)); verbose = false)""",
            points, triangles)
    f = ws.fields()
    assert list(f) == ["t", "yee", "dg", "box"] and f.dg.x.min() == pytest.approx(0.5e-6)
    assert ws.time == f.t
