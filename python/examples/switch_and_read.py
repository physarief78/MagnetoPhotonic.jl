"""All-optical switching of a GdFeCo film with a thickness of 8 nm, and its optical read-out.

A strong pulse at 800 nm heats the film, and its magnetization reverses within picoseconds. The film then turns the
polarization of a weak pulse at 532 nm in the opposite sense. Run it with `python switch_and_read.py`. It takes about half
a minute and, if Matplotlib is installed, saves the figure `switch_and_read.png`.
"""

import numpy as np

import magnetophotonic as mp

# A fit to the index of Gd26Fe65Co9 at 800 and 532 nm. The magnetization turns the currents of the poles with an omega_c.
GDFECO = mp.Medium("GdFeCo", eps_inf=4.545, poles=[
    mp.Drude(omega_p=1.006e16, gamma=1e15, omega_c=-5.1e13),
    mp.Lorentz(delta_eps=8.458, omega_0=2.5e15, gamma=2e15, omega_c=-5.3e13),
    mp.Lorentz(delta_eps=3.228, omega_0=5e15, gamma=4e15),
])
PROBE = 532e-9


def simulate(terms, pulse, monitors, tstop):
    model = mp.MaxwellModel(
        mp.Scene1D([mp.Slab(GDFECO, start=1.1e-6, stop=1.108e-6)], length=2.2e-6),
        terms=[mp.LinearMaxwell(), mp.DispersivePoles(), *terms],
        sources=[pulse],
        boundaries=[mp.MurBoundary()],
        monitors=monitors,
    )
    ws = mp.discretize(model, mp.YeeFDTD(dx=2e-9), verbose=False)
    return ws, ws.solve(tstop=tstop)


def rotation(magnetization):
    """The angle (degrees) by which the film turns the polarization of the light behind it."""
    pulse = mp.PlaneWavePulse(wavelength=PROBE, duration=5e-15, position=0.8e-6)
    traces = {c: mp.FieldTrace(position=1.6e-6, component=c) for c in ("Ey", "Ez")}
    _, r = simulate([mp.VoigtGyrotropy(magnetization=magnetization)], pulse, traces, tstop=70e-15)
    y, z = (np.sum(r[c]["values"] * np.exp(2j * np.pi * 299792458 / PROBE * r[c].t)) for c in traces)
    return np.rad2deg(np.arctan2(2 * (y.conj() * z).real, abs(y) ** 2 - abs(z) ** 2) / 2)


# Without a magnetization of its own, VoigtGyrotropy follows that of the FourTemperatureLLB.
magnet = mp.FourTemperatureLLB(GDFECO, easy_axis="x", cell=50e-9)
pump = mp.PlaneWavePulse(wavelength=800e-9, duration=10e-15, position=0.8e-6, amplitude=6.5e8)
ws, light = simulate([magnet, mp.VoigtGyrotropy()], pump, {"magnet": mp.MagnetTrace()}, tstop=80e-15)
state = ws.magnetic_state()
dark = state.evolve(20e-12, every=0.02e-12)     # after the pulse, without light

history = {k: np.concatenate([light.magnet[k], dark[k]]) for k in ("t", "Te", "Tl", "m_TM", "m_RE")}
print(f"the electrons reach {history['Te'].max():.0f} K")
for name in ("m_TM", "m_RE"):
    print(f"{name} changes from {history[name][0]:+.3f} to {history[name][-1]:+.3f}")
print(f"rotation of the polarization before the pulse: {rotation((1, 0, 0)):+.4f} degrees")
print(f"rotation of the polarization after the pulse:  {rotation(state):+.4f} degrees")

try:
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit from None

figure, (left, right) = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
t = 1e12 * history["t"]
left.plot(t, history["Te"], color="#2a78d6", label="electrons")
left.plot(t, history["Tl"], color="#eb6834", label="lattice")
left.set(ylabel="temperature (K)", title="Temperatures", ylim=(0, None))
right.axhline(0, color="#a9a8a2", linewidth=0.8)
right.plot(t, history["m_TM"], color="#2a78d6", label="iron and cobalt")
right.plot(t, history["m_RE"], color="#eb6834", label="gadolinium")
right.set(ylabel="magnetization / saturation", title="Magnetization of the two sublattices", ylim=(-1.1, 1.1))
for axes in (left, right):
    axes.set(xlabel="time (ps)", xlim=(0, 5))
    axes.legend(frameon=False)
    axes.spines[["top", "right"]].set_visible(False)
    axes.grid(color="#e6e5e0", linewidth=0.6)
    axes.set_axisbelow(True)
figure.savefig("switch_and_read.png", dpi=160)
print("saved switch_and_read.png")
