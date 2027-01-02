"""Light scattered and absorbed by a gold cylinder, on a mesh that Gmsh generates.

The results are compared with the exact series. The script requires the Julia package Gmsh, which the command
`python -m magnetophotonic --add gmsh` installs. Run it with `python gold_cylinder.py`. It takes about a minute.
"""

import numpy as np
from scipy.special import h1vp, hankel1, jv, jvp

import magnetophotonic as mp

# Vial and Laroche, Appl. Phys. B 93, 139 (2008).
GOLD = mp.Medium("Au", eps_inf=1.1431, poles=[
    mp.Drude(omega_p=1.3202e16, gamma=1.0805e14),
    mp.CriticalPoint(amplitude=0.26698, phase=-1.2371, omega=3.8711e15, gamma=4.4642e14),
    mp.CriticalPoint(amplitude=3.0834, phase=-1.0968, omega=4.1684e15, gamma=2.3555e15),
])
WAVELENGTHS = np.linspace(500e-9, 700e-9, 21)
RADIUS = 80e-9
SIZE = 1.6e-6


def centred_box(half):
    """The corners of a square of the half width `half` around the centre of the scene."""
    return ((SIZE / 2 - half,) * 2, (SIZE / 2 + half,) * 2)


def simulate():
    wave = mp.PlaneWave(wavelength=600e-9, duration=5e-15, direction="x", polarization="y")
    model = mp.MaxwellModel(
        mp.Scene([mp.Sphere(GOLD, center=(SIZE / 2, SIZE / 2), radius=RADIUS)], size=(SIZE, SIZE)),
        terms=[mp.LinearMaxwell(), mp.DispersivePoles()],
        sources=[mp.HuygensSurfaceSource(wave, box=centred_box(0.3e-6))],
        boundaries=[mp.CPML(thickness=0.3e-6)],
        monitors={
            "scattered": mp.FluxSpectrum(box=centred_box(0.4e-6), wavelengths=WAVELENGTHS, field_domain="scattered"),
            "total": mp.FluxSpectrum(box=centred_box(0.2e-6), wavelengths=WAVELENGTHS, field_domain="total"),
        },
    )
    ws = mp.discretize(model, mp.NodalDGTD(mesh=mp.GmshMesher(h_media={GOLD: 30e-9}), degree=3))
    r = ws.solve(tstop=70e-15)
    incident = mp.incident_spectrum(wave, WAVELENGTHS)
    return r.scattered.flux / incident, -r.total.flux / incident


def exact():
    """The same quantities from the series of the cylinder for a magnetic field along its axis."""
    k = 2 * np.pi / WAVELENGTHS
    x = k * RADIUS
    index = np.sqrt([mp.permittivity(GOLD, 2 * np.pi * 299792458 / w) for w in WAVELENGTHS])
    orders = np.arange(-12, 13)[:, None]
    ratio = jvp(orders, index * x) / (index * jv(orders, index * x))
    a = (jvp(orders, x) - ratio * jv(orders, x)) / (h1vp(orders, x) - ratio * hankel1(orders, x))
    scattering = 4 / k * np.sum(abs(a) ** 2, axis=0)
    return scattering, 4 / k * np.sum(a.real, axis=0) - scattering


widths = simulate()
print()
for name, width, reference in zip(("scattering", "absorption"), widths, exact()):
    error = np.max(abs(width - reference)) / np.max(reference)
    print(f"{name} width at 600 nm: {1e9 * width[10]:.2f} nm (exact {1e9 * reference[10]:.2f} nm), "
          f"largest error from 500 to 700 nm: {error:.1e} of the maximum")
