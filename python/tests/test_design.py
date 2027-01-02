"""Gradients of patterns. The reference is the same objective in Julia, which the package differentiates exactly."""

import warnings

import numpy as np
import pytest

import magnetophotonic as mp

WAVELENGTHS = np.array([700e-9, 800e-9])
SCALE = 1e-31                                   # the order of magnitude of the spectra


def glass():
    return mp.Medium("glass", eps_inf=4.0)


def yee():
    return mp.YeeFDTD(dx=10e-9)


def density(n=10):
    return 0.5 + 0.4 * np.sin(1.1624 * np.arange(1, n + 1))


def layers(*patterns, wavelength=800e-9, source=0.8e-6, monitors=None):
    """Light that crosses one pattern of layers after the other."""
    regions = [mp.DesignRegion(glass(), start=(1.2 + 0.7 * i) * 1e-6, stop=(1.8 + 0.7 * i) * 1e-6, density=p) for i, p in enumerate(patterns)]
    length = 3.0e-6 + 0.7e-6 * (len(patterns) - 1)
    return mp.MaxwellModel(
        mp.Scene(regions, size=length), terms=[mp.LinearMaxwell()], boundaries=[mp.CPML(thickness=0.4e-6)],
        sources=[mp.PlaneWavePulse(wavelength=wavelength, duration=8e-15, position=source)],
        monitors=monitors or {
            "ahead": mp.FluxSpectrum(position=length - 0.8e-6, wavelengths=WAVELENGTHS),
            "point": mp.FieldSpectrum(position=length - 0.7e-6, wavelengths=WAVELENGTHS),
            "trace": mp.FieldTrace(position=length - 0.7e-6, component="Ey")})


def assert_same_gradient(objective, julia, model, settings, rtol=1e-9, **given):
    """The gradient of an objective in Python and that of the same objective in Julia."""
    ours = mp.design_gradient(objective, model, settings, **given)
    exact = mp.design_gradient(julia, model, settings, **given)
    assert ours.value == pytest.approx(exact.value, rel=1e-12)
    a, b = flat(ours.gradient), flat(exact.gradient)
    assert np.linalg.norm(b) > 0 and np.linalg.norm(a - b) <= rtol * np.linalg.norm(b)
    return ours


def flat(x):
    if hasattr(x, "values"):
        return flat(list(x.values()))
    if isinstance(x, (list, tuple)):
        return np.concatenate([flat(v) for v in x])
    return np.ravel(x).astype(float)


def test_monitor_derivatives(reference):
    """Two simultaneous perturbations can both miss this linear contrast on a flat spectrum."""
    slopes = reference("""
        let B = Main.MagnetoPhotonicBridge
            contrast(a) = (a[4] - a[1]) - (a[8] - a[5])
            first(B.array_slopes(contrast, ones(8)))
        end
    """)
    np.testing.assert_allclose(slopes, [-1, 0, 0, 1, 1, 0, 0, -1], atol=1e-12)


def test_monitor_derivative_near_domain_boundary(reference):
    """The first three distances cross the boundary. Smaller centred differences are valid."""
    slope = reference("""
        let B = Main.MagnetoPhotonicBridge
            root(x) = x <= 0.002 ? sqrt(0.002 - x) : NaN
            first(B.differences(root, 0.01))
        end
    """)
    assert slope == pytest.approx(-0.5 / np.sqrt(0.002), rel=1e-9)


def test_monitor_derivatives_of_a_maximum(reference):
    """Neighbours that are lower by less than 1 % have no influence on a maximum. Objectives that round remain in doubt."""
    slopes, weight, doubt = reference("""
        let B = Main.MagnetoPhotonicBridge
            B.array_slopes(maximum, exp.(-((1:60) .- 27.3) .^ 2 ./ 600))
        end
    """)
    np.testing.assert_allclose(slopes, np.arange(60) == 26, atol=1e-7)
    assert doubt <= 1e-9 * weight
    for rounded in ("Float64(sum(Float32.(a)))", "round(sum(a); digits = 6)"):
        slopes, weight, doubt = reference(f"Main.MagnetoPhotonicBridge.array_slopes(a -> {rounded}, [0.3141593, 0.7182818, 0.4142136])")
        np.testing.assert_allclose(slopes, 1, rtol=0.1)
        assert doubt > 1e-6 * weight


def test_gradient_of_the_peak_of_a_spectrum():
    model = layers(density(), monitors={"ahead": mp.FluxSpectrum(position=2.2e-6, wavelengths=np.linspace(700e-9, 900e-9, 41))})
    with warnings.catch_warnings():
        warnings.simplefilter("error", mp.MagnetoPhotonicWarning)
        r = assert_same_gradient(lambda r: np.max(r.ahead.flux) / SCALE, f"r -> maximum(r.ahead.flux) / {SCALE}", model, yee(), tstop=250e-15)
    flux = np.sort(r.results.ahead.flux)
    assert flux[-2] > 0.99 * flux[-1]


def test_gradient_of_a_pattern(reference):
    """An objective with NumPy functions and a condition, against the exact derivatives and against two more runs."""
    def objective(r):
        flux = r.ahead.flux / SCALE
        field = np.sum(np.abs(r["point"]["E"]) ** 2)
        phase = np.angle(r.point.E[1, 0] / r.point.E[1, 1])
        return (flux[1] if flux[1] > 0 else 0) + 0.1 * np.log(field) + 0.3 * phase

    julia = f"r -> r.ahead.flux[2] / {SCALE} + 0.1log(sum(abs2, r.point.E)) + 0.3angle(r.point.E[2, 1] / r.point.E[2, 2])"
    r = assert_same_gradient(objective, julia, layers(density()), yee(), tstop=250e-15)
    assert isinstance(r.value, float) and r.gradient.shape == (10,) and r.unsettled < 1e-6
    assert list(r.results) == ["ahead", "point", "trace"] and r.results.trace["values"].size > 0
    assert r.results.ahead.flux.flags.writeable                 # only the objective receives protected arrays

    def value(shift):
        pattern = density()
        pattern[3] += shift
        return objective(mp.discretize(layers(pattern), yee(), verbose=False).solve(tstop=250e-15))

    assert r.gradient[3] == pytest.approx((value(1e-4) - value(-1e-4)) / 2e-4, rel=1e-5)


def test_same_numbers_as_julia(reference):
    """An objective in Julia passes through Python unchanged, as a text and as a function."""
    theirs = reference("""begin
        scene = Scene(s -> add!(s, DesignRegion(Medium("glass"; eps_inf = 4.0); from = 1.2e-6, to = 1.8e-6, density = fill(0.4, 6))); size = 3e-6)
        model = MaxwellModel(scene; terms = (LinearMaxwell(),), boundaries = (CPML(thickness = 0.4e-6),),
            sources = (PlaneWavePulse(wavelength = 800e-9, duration = 8e-15, position = 0.8e-6),),
            monitors = (; ahead = FluxSpectrum(position = 2.2e-6, wavelengths = [700e-9, 800e-9])))
        design_gradient(r -> 1e31 * r.ahead.flux[2], model, YeeFDTD(dx = 10e-9); tstop = 200e-15)
    end""")
    model = layers(np.full(6, 0.4), monitors={"ahead": mp.FluxSpectrum(position=2.2e-6, wavelengths=WAVELENGTHS)})
    for objective in ("r -> 1e31 * r.ahead.flux[2]", reference("r -> 1e31 * r.ahead.flux[2]")):
        ours = mp.design_gradient(objective, model, yee(), tstop=200e-15)
        assert ours.value == theirs.value and np.array_equal(ours.gradient, np.asarray(theirs.gradient))


def test_several_models_and_regions():
    """Two colours cross two patterns. The objective receives the results of both runs."""
    patterns = density(6), density(5)[::-1]
    models = [layers(*patterns), layers(*patterns, wavelength=700e-9)]
    r = assert_same_gradient(lambda a, b: (a.ahead.flux[1] - 2 * b.ahead.flux[0]) / SCALE,
                             f"(a, b) -> (a.ahead.flux[2] - 2b.ahead.flux[1]) / {SCALE}", models, yee(), tstop=250e-15)
    assert [g.shape for g in r.gradient] == [(6,), (5,)] and isinstance(r.results, tuple) and len(r.results) == 2


def test_ports():
    """A pattern in 2D beside a guide: amplitudes of guided modes and the field above it."""
    silicon = mp.Medium("silicon", eps_inf=12.0)
    ports = {"left": mp.ModePort(position=0.8e-6), "right": mp.ModePort(position=2.4e-6, direction=-1)}
    rho = 0.5 + 0.3 * np.sin(1.1624 * np.arange(1, 7)).reshape(3, 2)
    model = mp.MaxwellModel(
        mp.Scene([mp.Box(silicon, start=(-1e-6, 0.9e-6), stop=(4e-6, 1.1e-6)),
                  mp.DesignRegion(silicon, start=(1.3e-6, 1.1e-6), stop=(1.9e-6, 1.3e-6), density=rho)], size=(3.2e-6, 2e-6)),
        terms=[mp.LinearMaxwell()], boundaries=[mp.CPML(thickness=0.3e-6)],
        sources=[mp.ModeSource(ports["left"], wavelength=1.55e-6, duration=15e-15)],
        monitors={"S": mp.SParameterMonitor(ports, wavelengths=[1.5e-6, 1.6e-6]),
                  "point": mp.FieldSpectrum(position=(1.6e-6, 1.5e-6), wavelengths=[1.55e-6])})
    assert_same_gradient(
        lambda r: abs(r.S.S.right[0]) ** 2 + 0.2 * np.angle(r.S.S.left[1]) + 0.1 * np.log(np.linalg.norm(r.point.E)),
        "r -> abs2(r.S.S.right[1]) + 0.2angle(r.S.S.left[2]) + 0.05log(sum(abs2, r.point.E))",
        model, mp.YeeFDTD(dx=50e-9), tstop=250e-15)


def test_far_field():
    """The part of the light from a dipole that a pattern sends into one direction."""
    rho = 0.5 + 0.3 * np.sin(1.1624 * np.arange(1, 17)).reshape(4, 4)
    model = mp.MaxwellModel(
        mp.Scene([mp.DesignRegion(glass(), start=(0.9e-6, 0.8e-6), stop=(1.3e-6, 1.2e-6), density=rho)], size=(2e-6, 2e-6)),
        terms=[mp.LinearMaxwell()], boundaries=[mp.CPML(thickness=0.3e-6)],
        sources=[mp.PointDipole(position=(0.7e-6, 1e-6), polarization="z", wavelength=800e-9, duration=5e-15, moment=1e-20)],
        monitors={"far": mp.NearToFarMonitor(box=((0.5e-6, 0.5e-6), (1.5e-6, 1.5e-6)), wavelengths=[800e-9], directions=[(1, 0), (0, 1)])})
    assert_same_gradient(lambda r: np.log(np.sum(np.abs(r.far.E[:, 0]) ** 2) / r.far.flux[0]),
                         "r -> log(sum(abs2, r.far.E[:, 1]) / r.far.flux[1])", model, mp.YeeFDTD(dx=50e-9), tstop=80e-15)


@pytest.fixture(scope="module")
def short():
    """A model, and a function that evaluates its gradient for a run that is too short to be meaningful."""
    model = layers(density(4))
    return lambda objective, **given: mp.design_gradient(objective, model, yee(), tstop=20e-15, **given)


@pytest.mark.filterwarnings("ignore:There is light left")
def test_objectives_that_raise_errors(short):
    def broken(r):
        return r.ahead.flux[0] / 0 if r is None else [][1]

    with pytest.raises(IndexError) as error:
        short(broken)
    assert error.traceback[-1].name == "broken"

    def changes_its_input(r):
        r.ahead.flux[0] = 0

    with pytest.raises(ValueError, match="read-only"):
        short(changes_its_input)
    with pytest.raises(ValueError, match="uses the FieldTrace :trace, which design_gradient cannot differentiate by"):
        short(lambda r: r.trace.t[0])
    with pytest.raises(ValueError, match="has to return a real number, but returned None"):
        short(lambda r: None)
    with pytest.raises(ValueError, match="has to return a real number, but returned 1j"):
        short(lambda r: 1j)
    with pytest.raises(ValueError, match="must be finite, got NaN"):
        short(lambda r: float("nan"))
    with pytest.raises(TypeError, match="the objective has to be a function, got 3"):
        short(3)
    with pytest.raises(TypeError, match="needs an objective"):
        short(None)
    with pytest.raises(ValueError, match="premature end of input"):
        short("r -> ")
    with pytest.raises(ValueError, match="has to be a function in Julia"):
        short("1 + 1")
    with pytest.raises(mp.MagnetoPhotonicError, match="`nothing_here` not defined"):
        short("r -> nothing_here(r)")


@pytest.mark.filterwarnings("ignore:There is light left")
def test_objectives_without_derivatives(short):
    """A constant has the gradient zero. Random numbers and steps lead to a warning."""
    assert np.array_equal(short(lambda r: 2.0).gradient, np.zeros(4))
    random = np.random.default_rng(1)
    with pytest.warns(mp.MagnetoPhotonicWarning, match="not smooth"):
        short(lambda r: r.ahead.flux[0] / SCALE + 1e-3 * random.random())


def test_arguments(short):
    model, settings = layers(density(4)), yee()
    with pytest.raises(TypeError, match="takes parameters together with a function"):
        short(lambda r: 1.0, parameters=2.0)
    with pytest.raises(TypeError, match="needs the parameters of a model function"):
        mp.design_gradient(lambda r: 1.0, lambda p: model, settings, tstop=1e-15)
    with pytest.raises(TypeError, match="needs the settings of YeeFDTD or NodalDGTD"):
        mp.design_gradient(lambda r: 1.0, model, "yee", tstop=1e-15)
    with pytest.raises(ValueError, match="needs a DesignRegion"):
        mp.design_gradient(lambda r: 1.0, layers(monitors={"a": mp.FluxSpectrum(position=1e-6, wavelengths=WAVELENGTHS)}), settings, tstop=1e-15)
    with pytest.raises(TypeError, match="returned None"):
        mp.design_gradient(lambda r: 1.0, lambda p: None, settings, parameters=1.0, tstop=1e-15)


@pytest.mark.filterwarnings("ignore:There is light left")
def test_printed_summary(short, capsys):
    short("r -> 1e31 * r.ahead.flux[1]", verbose=True)
    assert "YeeFDTD" in capsys.readouterr().out
    short("r -> 1e31 * r.ahead.flux[1]")
    assert capsys.readouterr().out == ""


def test_gradient_on_a_card(cuda):
    objective, model = (lambda r: r.ahead.flux[1] / SCALE), layers(density())
    ours = mp.design_gradient(objective, model, yee(), tstop=250e-15, backend="cuda")
    expected = mp.design_gradient(objective, model, yee(), tstop=250e-15)
    assert np.allclose(ours.gradient, expected.gradient, rtol=1e-8)
