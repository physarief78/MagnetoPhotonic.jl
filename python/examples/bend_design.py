"""Design of a pattern that guides light around a corner.

Two silicon guides in glass meet at a right angle in a square of 2 µm. Its 2500 cells contain silicon or glass, and
`design_gradient` returns the derivatives of the transmission by all of them from two runs. A few lines of NumPy then
improve the pattern step by step. Run the script with `python bend_design.py`. It takes about three minutes.
"""

import numpy as np

import magnetophotonic as mp

GLASS, SILICON = mp.Medium("SiO2", eps_inf=2.085), mp.Medium("Si", eps_inf=12.1)
WAVELENGTHS = np.array([1.53e-6, 1.55e-6, 1.57e-6])
SIZE, START, STOP = 4.24e-6, 1.12e-6, 3.12e-6       # of the scene, and the edges of the square
HALF_WIDTH = 0.12e-6
MIDDLE = (START + STOP) / 2
PORTS = {"input": mp.ModePort(position=0.8e-6, axis="x"), "output": mp.ModePort(position=3.44e-6, axis="y", direction=-1)}
SETTINGS, TSTOP = mp.YeeFDTD(dx=40e-9), 800e-15


def device(density, steepness=0.0):
    """The model with a pattern. A larger steepness moves the densities towards 0 and 1."""
    guides = [mp.Box(SILICON, start=(-1e-6, MIDDLE - HALF_WIDTH), stop=(START, MIDDLE + HALF_WIDTH)),
              mp.Box(SILICON, start=(MIDDLE - HALF_WIDTH, STOP), stop=(MIDDLE + HALF_WIDTH, SIZE + 1e-6))]
    pattern = mp.DesignRegion(SILICON, start=(START, START), stop=(STOP, STOP), density=density, radius=0.1e-6, steepness=steepness)
    return mp.MaxwellModel(
        mp.Scene([*guides, pattern], size=(SIZE, SIZE), background=GLASS), terms=[mp.LinearMaxwell()],
        sources=[mp.ModeSource(PORTS["input"], wavelength=1.55e-6, duration=40e-15)],
        boundaries=[mp.CPML(thickness=0.5e-6)], monitors={"S": mp.SParameterMonitor(PORTS, wavelengths=WAVELENGTHS)})


def transmission(r):
    """The part of the light that arrives in the output, as the mean over the wavelengths."""
    return np.mean(np.abs(r.S.S.output) ** 2)


def transmitted(density, steepness=0.0):
    return transmission(mp.discretize(device(density, steepness), SETTINGS, verbose=False).solve(tstop=TSTOP))


def search(density, steps=40, rate=0.08):
    """Climb along the gradient with a step of its own for each density (Adam), while the steepness rises."""
    mean, square, history = np.zeros_like(density), np.zeros_like(density), []
    for n in range(1, steps + 1):
        steepness = 3 * (40 / 3) ** ((n - 1) / (steps - 1))
        r = mp.design_gradient(transmission, device(density, steepness), SETTINGS, tstop=TSTOP)
        history.append(r.value)
        if n % 10 == 1:
            print(f"step {n:2d}   steepness {steepness:4.1f}   transmission {r.value:.3f}", flush=True)
        mean = 0.8 * mean + 0.2 * r.gradient
        square = 0.95 * square + 0.05 * r.gradient**2
        typical = np.sqrt(square / (1 - 0.95**n)) + 1e-3 * np.abs(r.gradient).max()
        density = np.clip(density + rate * mean / (1 - 0.8**n) / typical, 0, 1)
    return density, history


start = np.full((50, 50), 0.5)
i, j = np.indices(start.shape)
direction = np.cos(1.1 * i - 0.4 * j)
gradient = mp.design_gradient(transmission, device(start), SETTINGS, tstop=TSTOP).gradient
difference = (transmitted(start + 1e-4 * direction) - transmitted(start - 1e-4 * direction)) / 2e-4
print(f"derivative along one direction {np.sum(gradient * direction):.8f}, from two more runs {difference:.8f}")

density, history = search(start)
final = transmitted(density, steepness=1000)
print(f"transmission of the final pattern of silicon and glass: {final:.3f}")

try:
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit from None

ws = mp.discretize(device(density, steepness=1000), SETTINGS, verbose=False)
ws.solve(tstop=240e-15)                             # the pulse is on its way through the square
f = ws.fields()
silicon = np.zeros((106, 106))                      # the cells of the scene that contain silicon
silicon[28:78, 28:78] = ws.model.scene.shapes[-1].fraction
silicon[:28, 50:56] = silicon[50:56, 78:] = 1
figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.9), layout="constrained")
left.plot(np.arange(1, len(history) + 1), history, color="#2a78d6", linewidth=2)
left.set(xlabel="step", ylabel="transmission", title="Search along the gradient", ylim=(0, 1))
left.spines[["top", "right"]].set_visible(False)
left.grid(color="#e6e5e0", linewidth=0.6)
largest = np.abs(f.E.z).max()
right.pcolormesh(1e6 * f.nodes.x, 1e6 * f.nodes.y, f.E.z.T, cmap="RdBu_r", vmin=-largest, vmax=largest)
centres = 1e6 * SIZE * (np.arange(106) + 0.5) / 106
right.contour(centres, centres, silicon.T, levels=[0.5], colors="#3b3b38", linewidths=0.8)
right.set_aspect("equal")
right.set(xlabel="x (µm)", ylabel="y (µm)", title="Field in the final pattern")
figure.savefig("bend_design.png", dpi=160)
print("saved bend_design.png")
