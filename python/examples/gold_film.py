"""Reflectance and transmittance of a gold film of 20 nm, compared with the exact solution.

Run it with `python gold_film.py`. After the start of Julia, it takes some seconds.
"""

import numpy as np

import magnetophotonic as mp

WAVELENGTHS = np.array([700e-9, 800e-9, 900e-9])
THICKNESS = 20e-9

gold = mp.Medium("Au", eps_inf=1.1431, poles=[mp.Drude(omega_p=1.3202e16, gamma=1.0805e14)])
film = mp.Slab(gold, start=2e-6, stop=2e-6 + THICKNESS)


def run(shapes, verbose=False):
    """Simulate a line of 4 µm with the given shapes."""
    model = mp.MaxwellModel(
        mp.Scene(shapes, size=4e-6),
        terms=[mp.LinearMaxwell(), mp.DispersivePoles()],
        sources=[mp.PlaneWavePulse(wavelength=800e-9, duration=5e-15, position=1e-6)],
        boundaries=[mp.MurBoundary()],
        monitors={
            "back": mp.FluxSpectrum(position=0.8e-6, wavelengths=WAVELENGTHS, field_domain="scattered"),
            "ahead": mp.FluxSpectrum(position=3.2e-6, wavelengths=WAVELENGTHS),
        },
    )
    ws = mp.discretize(model, mp.YeeFDTD(dx=1e-9, courant=1.0), verbose=verbose)
    return ws.solve(tstop=100e-15)


def exact(wavelength):
    """Reflectance and transmittance of a film in vacuum at normal incidence."""
    n = np.sqrt(mp.permittivity(gold, 2 * np.pi * 299792458 / wavelength))
    r, phase = (1 - n) / (1 + n), np.exp(2j * np.pi * n * THICKNESS / wavelength)
    return abs(r * (1 - phase**2) / (1 - r**2 * phase**2)) ** 2, abs((1 - r**2) * phase / (1 - r**2 * phase**2)) ** 2


with_film, empty = run([film], verbose=True), run([])
reflectance = -with_film.back.flux / empty.ahead.flux  # the reflected light travels towards smaller x
transmittance = with_film.ahead.flux / empty.ahead.flux

print()
for wavelength, r, t, r0, t0 in zip(WAVELENGTHS, reflectance, transmittance, *exact(WAVELENGTHS)):
    print(f"{1e9 * wavelength:3.0f} nm   R = {r:.4f} (exact {r0:.4f})   T = {t:.4f} (exact {t0:.4f})")
