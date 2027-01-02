"""Complete simulations on Yee grids: the results of Python equal those of the same script in Julia in every digit."""

import numpy as np
import pytest

import magnetophotonic as mp
from conftest import assert_same, compare

LAMBDA = np.array([500e-9, 600e-9, 700e-9])


@pytest.mark.parametrize("precision, name", [("float64", "Float64Precision"), ("mixed", "MixedPrecision")])
def test_gold_film(reference, precision, name):
    gold = mp.Medium("Au", eps_inf=1.1431, poles=[mp.Drude(omega_p=1.3202e16, gamma=1.0805e14)])
    scene = mp.Scene([mp.Slab(gold, start=2.0e-6, stop=2.02e-6)], size=4e-6)
    pulse = mp.PlaneWavePulse(wavelength=800e-9, duration=5e-15, position=1e-6)
    wavelengths = np.array([700e-9, 800e-9, 900e-9])
    model = mp.MaxwellModel(scene, terms=[mp.LinearMaxwell(), mp.DispersivePoles()], sources=[pulse],
                            boundaries=[mp.MurBoundary()],
                            monitors={"ahead": mp.FluxSpectrum(position=3.2e-6, wavelengths=wavelengths)})
    ws = mp.discretize(model, mp.YeeFDTD(dx=2e-9, courant=1.0), precision=precision, verbose=False)
    r = compare(reference, ws, 100e-15, f"""
        gold = Medium("Au"; eps_inf = 1.1431, poles = (Drude(omega_p = 1.3202e16, gamma = 1.0805e14),))
        scene = Scene(s -> add!(s, Slab(gold; from = 2.0e-6, to = 2.02e-6)); size = 4e-6)
        model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles()),
            sources = (PlaneWavePulse(wavelength = 800e-9, duration = 5e-15, position = 1e-6),), boundaries = (MurBoundary(),),
            monitors = (ahead = FluxSpectrum(position = 3.2e-6, wavelengths = [700e-9, 800e-9, 900e-9]),))
        discretize(model, YeeFDTD(dx = 2e-9, courant = 1.0); precision = {name}(), verbose = false)""")
    # The exact transmittance of 20 nm of this metal (see the guide of the package).
    transmittance = r["ahead"].flux / mp.incident_spectrum(pulse, wavelengths)
    assert np.allclose(transmittance, [0.14125, 0.11138, 0.08986], rtol=3e-3)


def test_yee_2d_scattering(reference):
    glass = mp.Medium("glass", eps_inf=2.25)
    scene = mp.Scene([mp.Sphere(glass, center=(0.8e-6, 0.8e-6), radius=0.2e-6)], size=(1.6e-6, 1.6e-6))
    wave = mp.PlaneWave(wavelength=600e-9, duration=4e-15, direction=(np.sqrt(0.5), np.sqrt(0.5)), polarization="z")
    box = ((0.5e-6, 0.5e-6), (1.1e-6, 1.1e-6))
    outer = ((0.4e-6, 0.4e-6), (1.2e-6, 1.2e-6))
    directions = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)]
    monitors = {
        "scattered": mp.FluxSpectrum(box=outer, wavelengths=LAMBDA, field_domain="scattered"),
        "far": mp.NearToFarMonitor(box=outer, wavelengths=LAMBDA, directions=directions, field_domain="scattered"),
        "trace": mp.FieldTrace(position=(0.8e-6, 0.8e-6), component="Ez", every=2),
        "spectrum": mp.FieldSpectrum(position=(0.8e-6, 0.85e-6), wavelengths=LAMBDA),
        "energy": mp.EnergyLedger(every=20, box=((0.3e-6, 0.3e-6), (1.3e-6, 1.3e-6))),
    }
    model = mp.MaxwellModel(scene, terms=[mp.LinearMaxwell()], sources=[mp.HuygensSurfaceSource(wave, box=box)],
                            boundaries=[mp.CPML(thickness=0.2e-6)], monitors=monitors)
    ws = mp.discretize(model, mp.YeeFDTD(dx=20e-9, subpixel=mp.AnisotropicSubpixel()), verbose=False)
    r = compare(reference, ws, 50e-15, """
        glass = Medium("glass"; eps_inf = 2.25)
        scene = Scene(s -> add!(s, Sphere(glass; center = (0.8e-6, 0.8e-6), radius = 0.2e-6)); size = (1.6e-6, 1.6e-6))
        wave = PlaneWave(wavelength = 600e-9, duration = 4e-15, direction = (sqrt(0.5), sqrt(0.5)), polarization = :z)
        outer = ((0.4e-6, 0.4e-6), (1.2e-6, 1.2e-6))
        λ = [500e-9, 600e-9, 700e-9]
        model = MaxwellModel(scene; terms = (LinearMaxwell(),),
            sources = (HuygensSurfaceSource(wave; box = ((0.5e-6, 0.5e-6), (1.1e-6, 1.1e-6))),), boundaries = (CPML(thickness = 0.2e-6),),
            monitors = (scattered = FluxSpectrum(box = outer, wavelengths = λ, field_domain = :scattered),
                        far = NearToFarMonitor(box = outer, wavelengths = λ, directions = [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0)], field_domain = :scattered),
                        trace = FieldTrace(position = (0.8e-6, 0.8e-6), component = :Ez, every = 2),
                        spectrum = FieldSpectrum(position = (0.8e-6, 0.85e-6), wavelengths = λ),
                        energy = EnergyLedger(every = 20, box = ((0.3e-6, 0.3e-6), (1.3e-6, 1.3e-6)))))
        discretize(model, YeeFDTD(dx = 20e-9, subpixel = AnisotropicSubpixel()); verbose = false)""")
    assert r.far.E.shape == (3, 3, 3) and np.iscomplexobj(r.far.E) and r.far.intensity.shape == (3, 3)
    assert r.trace.position == pytest.approx((0.8e-6, 0.8e-6), abs=1e-8) and r.trace.truncated is False
    assert r.energy.terms[0] == "LinearMaxwell" and r.energy.stored.shape[0] == len(r.energy.t)
    assert np.ptp(r.energy.total) < 1e-10 * np.abs(r.energy.stored).max()
    f = ws.fields()
    assert f.E.z.shape == (len(f.nodes.x), len(f.nodes.y))


def test_yee_3d_faraday(reference):
    garnet = mp.Medium("garnet", eps_inf=3.0, poles=[mp.Lorentz(delta_eps=1.5, omega_0=6e15, gamma=1e14, omega_c=2e14)])
    scene = mp.Scene([mp.Slab(garnet, start=0.6e-6, stop=0.9e-6, axis="z")], size=(60e-9, 40e-9, 1.5e-6))
    model = mp.MaxwellModel(
        scene, terms=[mp.LinearMaxwell(), mp.DispersivePoles(), mp.VoigtGyrotropy(magnetization=(0, 0, 1))],
        sources=[mp.PlaneWavePulse(wavelength=600e-9, duration=4e-15, position=0.4e-6, axis="z", polarization="x")],
        boundaries=[mp.Periodic("x", "y"), mp.CPML(thickness=0.2e-6, axes=["z"])],
        monitors={"orders": mp.NearToFarMonitor(position=1.1e-6, axis="z", wavelengths=LAMBDA, orders=[(0, 0)])})
    ws = mp.discretize(model, mp.YeeFDTD(dx=20e-9), verbose=False)
    r = compare(reference, ws, 50e-15, """
        garnet = Medium("garnet"; eps_inf = 3.0, poles = (Lorentz(delta_eps = 1.5, omega_0 = 6e15, gamma = 1e14, omega_c = 2e14),))
        scene = Scene(s -> add!(s, Slab(garnet; from = 0.6e-6, to = 0.9e-6, axis = :z)); size = (60e-9, 40e-9, 1.5e-6))
        model = MaxwellModel(scene; terms = (LinearMaxwell(), DispersivePoles(), VoigtGyrotropy(magnetization = (0, 0, 1))),
            sources = (PlaneWavePulse(wavelength = 600e-9, duration = 4e-15, position = 0.4e-6, axis = :z, polarization = :x),),
            boundaries = (Periodic(:x, :y), CPML(thickness = 0.2e-6, axes = (:z,))),
            monitors = (orders = NearToFarMonitor(position = 1.1e-6, axis = :z, wavelengths = [500e-9, 600e-9, 700e-9], orders = [(0, 0)]),))
        discretize(model, YeeFDTD(dx = 20e-9); verbose = false)""")
    forward = r.orders.forward.E[:, 0, :]
    assert np.all(np.abs(forward[1]) > 1e-3 * np.abs(forward[0]))        # the polarization has turned
    assert r.orders.orders.tolist() == [[0, 0]]


def test_yee_bloch(reference):
    scene = mp.Scene(size=(0.3e-6, 1.6e-6))
    wave = mp.PlaneWave(wavelength=600e-9, duration=8e-15, direction=(0.5, 0.75), polarization="z")
    model = mp.MaxwellModel(
        scene, terms=[mp.LinearMaxwell()], sources=[mp.HuygensSurfaceSource(wave, position=0.5e-6, axis="y")],
        boundaries=[mp.BlochPeriodic(wave, "x"), mp.CPML(thickness=0.3e-6, axes=("y",))],
        monitors={"flux": mp.FluxSpectrum(position=1e-6, axis="y", wavelengths=LAMBDA)})
    ws = mp.discretize(model, mp.YeeFDTD(dx=(20e-9, np.arange(81) * 1.6e-6 / 80)), verbose=False)
    compare(reference, ws, 40e-15, """
        wave = PlaneWave(wavelength = 600e-9, duration = 8e-15, direction = (0.5, 0.75), polarization = :z)
        model = MaxwellModel(Scene(size = (0.3e-6, 1.6e-6)); terms = (LinearMaxwell(),),
            sources = (HuygensSurfaceSource(wave; position = 0.5e-6, axis = :y),),
            boundaries = (BlochPeriodic(wave, :x), CPML(thickness = 0.3e-6, axes = (:y,))),
            monitors = (flux = FluxSpectrum(position = 1e-6, axis = :y, wavelengths = [500e-9, 600e-9, 700e-9]),))
        discretize(model, YeeFDTD(dx = (20e-9, collect(0:80) .* 1.6e-6 ./ 80)); verbose = false)""")
    assert np.iscomplexobj(ws.fields().E.z)


def test_design_region(reference):
    density = np.linspace(0, 1, 32).reshape(8, 4)
    region = mp.DesignRegion(mp.Medium("glass", eps_inf=2.25), start=(0.4e-6, 0.4e-6), stop=(0.8e-6, 0.6e-6),
                             density=density, radius=0.06e-6, steepness=4.0)
    theirs = reference("DesignRegion")(reference("glass"), **{"from": (0.4e-6, 0.4e-6), "to": (0.8e-6, 0.6e-6)},
                                       density=reference("x -> Array(x)")(density), radius=0.06e-6, steepness=4.0)
    assert np.array_equal(region.fraction, np.asarray(theirs.fraction)) and region.fraction.shape == (8, 4)


def test_waveguide(reference):
    nitride = mp.Medium("nitride", eps_inf=4.0)
    scene = mp.Scene([mp.Box(nitride, start=(0, 0.8e-6), stop=(3e-6, 1.2e-6))], size=(3e-6, 2e-6))
    ports = {"left": mp.ModePort(position=0.7e-6), "right": mp.ModePort(position=2.3e-6, direction=-1)}
    wavelengths = [1.0e-6, 1.1e-6]
    model = mp.MaxwellModel(scene, terms=[mp.LinearMaxwell()], boundaries=[mp.CPML(thickness=0.4e-6)],
                            sources=[mp.ModeSource(ports["left"], wavelength=1.05e-6, duration=10e-15)],
                            monitors={"s": mp.SParameterMonitor(ports, wavelengths=wavelengths)})
    with pytest.warns(mp.MagnetoPhotonicWarning, match="Give it more room"):
        ws = mp.discretize(model, mp.YeeFDTD(dx=50e-9), verbose=False)
    script = """
        nitride = Medium("nitride"; eps_inf = 4.0)
        scene = Scene(s -> add!(s, Box(nitride; from = (0, 0.8e-6), to = (3e-6, 1.2e-6))); size = (3e-6, 2e-6))
        left, right = ModePort(position = 0.7e-6), ModePort(position = 2.3e-6, direction = -1)
        model = MaxwellModel(scene; terms = (LinearMaxwell(),), boundaries = (CPML(thickness = 0.4e-6),),
            sources = (ModeSource(left; wavelength = 1.05e-6, duration = 10e-15),),
            monitors = (s = SParameterMonitor((left = left, right = right); wavelengths = [1.0e-6, 1.1e-6]),))
        ws = discretize(model, YeeFDTD(dx = 50e-9); verbose = false)"""
    modes = mp.guided_modes(ws, ports["left"], wavelength=1.05e-6)
    theirs = reference("() -> begin\n" + script + "\nguided_modes(ws, left; wavelength = 1.05e-6)\nend")()
    assert_same(modes, theirs, "modes")
    assert 1.0 < modes[0].index.real < 2.0 and modes[0].E.ndim == 3
    r = compare(reference, ws, 120e-15, script)
    assert np.allclose(np.abs(r.s.S.right), 1, atol=0.02) and np.all(np.abs(r.s.S.left) < 0.02)
