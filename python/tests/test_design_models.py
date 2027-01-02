"""Gradients by the parameters of a model function: the shapes on a mesh, and the numbers of the light and of a magnet."""

import numpy as np
import pytest

import magnetophotonic as mp
from conftest import film, gdfeco, square_mesh
from test_design import assert_same_gradient, flat

SIZE = 1.2e-6


def block(p):
    """A block of glass beside a dipole, with its right edge and its height as parameters.

    The dipole lies within an element. On an edge, rounding would assign it to either side, which differs between meshes.
    """
    glass = mp.Medium("glass", eps_inf=2.25)
    dipole = mp.PointDipole(position=(0.17e-6, 0.62e-6), polarization="y", wavelength=600e-9, duration=3e-15, moment=1e-20)
    return mp.MaxwellModel(
        mp.Scene([mp.Box(glass, start=(0.5e-6, 0.5e-6), stop=(p["right"], 0.5e-6 + p["heights"][0]))], size=(SIZE, SIZE)),
        terms=[mp.LinearMaxwell()], sources=[dipole],
        monitors={"right": mp.FieldSpectrum(position=(1.07e-6, 0.62e-6), wavelengths=[600e-9]),
                  "above": mp.FieldSpectrum(position=(0.64e-6, 1.06e-6), wavelengths=[600e-9])})


PARAMETERS = {"right": 0.8e-6, "heights": (0.3e-6,)}


def settings(mesh=None):
    return mp.NodalDGTD(mesh=mesh or mp.TriangleMesh(*square_mesh(SIZE, 12)), degree=3, boundary="absorbing")


def brightness(r):
    return np.log(np.sum(np.abs(r.right.E) ** 2) / np.sum(np.abs(r.above.E) ** 2))


def test_gradient_of_shapes(reference):
    r = assert_same_gradient(brightness, "r -> log(sum(abs2, r.right.E) / sum(abs2, r.above.E))", block, settings(), parameters=PARAMETERS,
                             tstop=60e-15)
    assert list(r.gradient) == ["right", "heights"] and isinstance(r.gradient.heights, tuple)
    assert list(r.results) == ["right", "above"]

    # The same gradient in Julia, from the same mesh.
    theirs = reference("""(points, t) -> begin
        function model(θ)
            dipole = PointDipole(position = (0.17e-6, 0.62e-6), polarization = :y, wavelength = 600e-9, duration = 3e-15, moment = 1e-20)
            at(x, y) = FieldSpectrum(position = (x, y), wavelengths = [600e-9])
            return MaxwellModel(Scene(s -> add!(s, Box(glass; from = (0.5e-6, 0.5e-6), to = (θ.right, 0.5e-6 + θ.heights[1]))); size = (1.2e-6, 1.2e-6));
                terms = (LinearMaxwell(),), sources = (dipole,), monitors = (right = at(1.07e-6, 0.62e-6), above = at(0.64e-6, 1.06e-6)))
        end
        design_gradient(r -> log(sum(abs2, r.right.E) / sum(abs2, r.above.E)), model, (right = 0.8e-6, heights = (0.3e-6,)),
            NodalDGTD(mesh = triangles(points, t), degree = 3, boundary = :absorbing); tstop = 60e-15).gradient
    end""")(*square_mesh(SIZE, 12))
    assert flat(r.gradient) == pytest.approx([theirs.right, theirs.heights[0]], rel=1e-9)

    # Two more runs on meshes that follow the block.
    def value(shift):
        moved = {**PARAMETERS, "right": PARAMETERS["right"] + shift}
        mesh = mp.moved_mesh(mp.TriangleMesh(*square_mesh(SIZE, 12)), block, moved, parameters=PARAMETERS, degree=3)
        return brightness(mp.discretize(block(moved), settings(mesh), verbose=False).solve(tstop=60e-15))

    assert r.gradient.right == pytest.approx((value(1e-10) - value(-1e-10)) / 2e-10, rel=1e-4)


def test_moved_mesh_of_a_model_function(reference):
    mesh = mp.TriangleMesh(*square_mesh(SIZE, 12))
    moved = {"right": 0.82e-6, "heights": (0.29e-6,)}
    one = mp.moved_mesh(mesh, block, moved, parameters=PARAMETERS)
    assert np.allclose(one.points, mp.moved_mesh(mesh, block(PARAMETERS), block(moved)).points, atol=1e-18)
    two = mp.moved_mesh(mesh, lambda p: (block(p), block(p)), moved, parameters=PARAMETERS)
    assert isinstance(two, tuple) and len(two) == 2 and np.array_equal(two[1].points, one.points)
    with pytest.raises(TypeError, match="needs the parameters"):
        mp.moved_mesh(mesh, block, moved)
    with pytest.raises(ValueError, match="need the form of the parameters"):
        mp.moved_mesh(mesh, block, {"right": 0.8e-6}, parameters=PARAMETERS)


def switching(p):
    magnet = mp.FourTemperatureLLB(gdfeco(), easy_axis="x", cell=10e-9, smooth=True, magnet=mp.Ferrimagnet(damping=(p["damping"][0], 0.05)))
    return film([magnet, mp.VoigtGyrotropy()], {"trace": mp.MagnetTrace(every=16), "final": mp.MagnetSnapshot()}, amplitude=p["amplitude"])


def test_gradient_of_a_run_that_heats_a_magnet():
    """The parameters are a number and an array, and the objective uses single values of a long record."""
    calls = 0

    def objective(r):
        nonlocal calls
        calls += 1
        return r.final.m_TM[0].mean() + 1e-4 * r.trace.Te[-1]

    parameters = {"amplitude": 6e8, "damping": np.array([0.05])}
    r = assert_same_gradient(objective, "r -> sum(r.final.m_TM[1, :]) / size(r.final.m_TM, 2) + 1e-4 * r.trace.Te[end]", switching,
                             mp.YeeFDTD(dx=5e-9, courant=0.95), parameters=parameters, tstop=60e-15)
    assert isinstance(r.gradient.damping, np.ndarray) and r.gradient.damping.shape == (1,)
    # A Python objective is sampled on both sides of each real component. Bound
    # the cost per component, including the five possible extrapolation rows.
    samples = sum(np.size(a) for monitor in r.results.values() for a in monitor.values())
    assert r.results.trace.Te.size > 200
    assert 4 * r.results.trace.Te.size < calls <= 1 + 12 * samples

    def value(amplitude):
        ws = mp.discretize(switching({**parameters, "amplitude": amplitude}), mp.YeeFDTD(dx=5e-9, courant=0.95), verbose=False)
        return objective(ws.solve(tstop=60e-15))

    assert r.gradient.amplitude == pytest.approx((value(6.001e8) - value(5.999e8)) / 2e5, rel=1e-4)


def test_steps_and_forms_of_parameters():
    """A parameter with the value zero requires a step. Lists count as arrays."""
    def model(p):
        assert isinstance(p, np.ndarray) and p.dtype == float
        return switching({"amplitude": 6e8 + p[1], "damping": [p[0]]})

    given = dict(settings=mp.YeeFDTD(dx=5e-9, courant=0.95), tstop=20e-15)
    with pytest.raises(ValueError, match="is zero: give the `steps`"):
        mp.design_gradient("r -> r.final.Te[1]", model, parameters=[0.05, 0], **given)
    r = mp.design_gradient("r -> r.final.Te[1]", model, parameters=[0.05, 0], steps=[1e-7, 1e2], **given)
    assert r.gradient.shape == (2,) and r.gradient[1] > 0
    with pytest.raises(ValueError, match="need the form of the parameters"):
        mp.design_gradient("r -> r.final.Te[1]", model, parameters=[0.05, 0], steps=1e-7, **given)
    with pytest.raises(ValueError, match="uses the EnergyLedger|needs a MagnetTrace"):
        mp.design_gradient("r -> 1.0", lambda p: film([mp.FourTemperatureLLB(gdfeco(), easy_axis="x", smooth=True), mp.VoigtGyrotropy()],
                                                      amplitude=p), parameters=6e8, **given)


def test_errors_in_a_model_function():
    def model(p):
        return block({"right": p["wrong"]})

    with pytest.raises(KeyError, match="wrong") as error:
        mp.design_gradient(brightness, model, settings(), parameters=PARAMETERS, tstop=1e-15)
    assert error.traceback[-1].name == "model"
    with pytest.raises(ValueError, match="center|from|to|corner|empty|before"):       # raised by Julia within the function
        mp.design_gradient(brightness, lambda p: block({"right": 0.1e-6, "heights": (0.1e-6,)}), settings(), parameters=PARAMETERS, tstop=1e-15)
