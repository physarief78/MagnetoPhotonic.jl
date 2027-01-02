"""Light scattered by a glass rod in two dimensions: the scattering width and the angular distribution.

The results are compared with the exact series for a cylinder. Run it with `python glass_rod.py`. It takes about half a
minute and, if Matplotlib is installed, saves the figure `glass_rod.png`.
"""

import numpy as np
from scipy.special import h1vp, hankel1, jv, jvp

import magnetophotonic as mp

WAVELENGTHS = np.linspace(500e-9, 700e-9, 21)
ANGLES = np.deg2rad(np.arange(0, 360, 5))
RADIUS = 0.3e-6
INDEX = 1.5
SIZE = 2.4e-6


def centred_box(half):
    """The corners of a square of the half width `half` around the centre of the scene."""
    return ((SIZE / 2 - half,) * 2, (SIZE / 2 + half,) * 2)


def simulate():
    rod = mp.Sphere(mp.Medium("glass", eps_inf=INDEX**2), center=(SIZE / 2, SIZE / 2), radius=RADIUS)
    wave = mp.PlaneWave(wavelength=600e-9, duration=5e-15, direction="x", polarization="z")
    surface = dict(box=centred_box(0.6e-6), wavelengths=WAVELENGTHS, field_domain="scattered")
    model = mp.MaxwellModel(
        mp.Scene([rod], size=(SIZE, SIZE)),
        terms=[mp.LinearMaxwell()],
        sources=[mp.HuygensSurfaceSource(wave, box=centred_box(0.45e-6))],
        boundaries=[mp.CPML(thickness=0.3e-6)],
        monitors={
            "flux": mp.FluxSpectrum(**surface),
            "far": mp.NearToFarMonitor(**surface, directions=np.column_stack([np.cos(ANGLES), np.sin(ANGLES)])),
        },
    )
    ws = mp.discretize(model, mp.YeeFDTD(dx=10e-9, subpixel=mp.AnisotropicSubpixel()))
    r = ws.solve(tstop=100e-15)
    incident = mp.incident_spectrum(wave, WAVELENGTHS)
    return r.flux.flux / incident, r.far.intensity / incident


def exact():
    """The same quantities from the series of the cylinder for an electric field along its axis."""
    k = 2 * np.pi / WAVELENGTHS
    x = k * RADIUS
    orders = np.arange(-25, 26)[:, None]
    j, dj = jv(orders, INDEX * x), jvp(orders, INDEX * x)
    a = (j * jvp(orders, x) - INDEX * dj * jv(orders, x)) / (j * h1vp(orders, x) - INDEX * dj * hankel1(orders, x))
    amplitude = np.exp(1j * np.outer(ANGLES, orders)) @ a
    return 4 / k * np.sum(abs(a) ** 2, axis=0), 2 / (np.pi * k) * abs(amplitude) ** 2


width, pattern = simulate()
exact_width, exact_pattern = exact()
middle = len(WAVELENGTHS) // 2

print(f"\nscattering width at 600 nm: {1e6 * width[middle]:.4f} µm (exact {1e6 * exact_width[middle]:.4f} µm)")
print(f"largest relative error of the width from 500 to 700 nm: {np.max(abs(width / exact_width - 1)):.1e}")
error = np.max(abs(pattern - exact_pattern), axis=0) / np.max(exact_pattern, axis=0)
print(f"largest error of the angular distribution, relative to its maximum: {error.max():.1e}")

try:
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit from None

figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
left.plot(1e9 * WAVELENGTHS, 1e6 * exact_width, color="#3b3b38", linewidth=1.2, label="exact series")
left.plot(1e9 * WAVELENGTHS, 1e6 * width, "o", color="#2a78d6", markersize=5, label="simulation")
left.set(xlabel="wavelength (nm)", ylabel="scattering width (µm)", title="Scattered light", ylim=(0, 2.9))
left.legend(frameon=False)
degrees = np.rad2deg(ANGLES)
shown = degrees <= 180
right.semilogy(degrees[shown], 1e6 * exact_pattern[shown, middle], color="#3b3b38", linewidth=1.2)
right.semilogy(degrees[shown], 1e6 * pattern[shown, middle], "o", color="#2a78d6", markersize=5)
right.set(xlabel="angle to the incident light (degrees)", ylabel="width per angle (µm/rad)",
          title="Angular distribution at 600 nm", xticks=range(0, 181, 45))
for axes in (left, right):
    axes.spines[["top", "right"]].set_visible(False)
    axes.grid(color="#e6e5e0", linewidth=0.6)
    axes.set_axisbelow(True)
figure.savefig("glass_rod.png", dpi=160)
print("saved glass_rod.png")
