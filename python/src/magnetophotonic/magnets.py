"""Magnets that change under light: the terms that describe them, their energies, and their states."""

from ._julia import JuliaObject, compute, evaluate, function, point, several, several_or_none, vector
from .checkpoints import Saved

__all__ = ["DynamicLLG", "Exchange", "Ferrimagnet", "FourTemperatureLLB", "InverseFaradayTorque", "MagneticState",
           "SpinState", "UniaxialAnisotropy", "Zeeman"]


class Ferrimagnet(JuliaObject):
    """The magnetic and thermal parameters of a ferrimagnet for `FourTemperatureLLB`.

    A ferrimagnet has two sublattices with antiparallel magnetizations, the transition metal (TM) and the rare earth
    (RE). A pair of values belongs to (TM, RE). The defaults describe GdFeCo.

    Parameters
    ----------
    curie_temperature, ambient_temperature : float, optional
        (K), by default 540 and 300. The substrate has the ambient temperature, and so does the magnet at the start.
    electron_heat : float, optional
        γ of the heat γ T²/2 of the electrons (J/(m³ K²), default 300).
    lattice_heat : float, optional
        (J/(m³ K), default 2.3e6)
    spin_heat : pair of floats, optional
        (J/(m³ K), default (5e4, 2e4))
    electron_lattice : float, optional
        Coupling between electrons and lattice (W/(m³ K), default 6e17).
    demagnetization_time, recovery_time : pair of floats, optional
        (s), by default (100e-15, 430e-15) and (2.8e-12, 3.2e-12).
    cooling_time : float, optional
        Of the lattice into the substrate (s, default 50e-12).
    saturation : pair of floats, optional
        (A/m, default (1.10e6, 0.55e6))
    moment : pair of floats, optional
        Of one atom, in Bohr magnetons (default (1.92, 7.63)).
    spin : pair of floats, optional
        (default (1, 3.5))
    damping : pair of floats, optional
        (default (0.05, 0.05))
    exchange : three floats, optional
        Between TM and TM, RE and RE, TM and RE (J per neighbour, default (3.46e-21, 1.389e-21, -4.77e-21)).
    anisotropy : pair of floats, optional
        Along the easy axis (J/m³, default (1.9e4, 1.9e4)).
    optical_weight : pair of floats, optional
        Shares of the sublattices in the magneto-optic response (default (1, 0.3)).
    switching : bool, optional
        Whether the calibrated rule for all-optical switching applies (default True). It reproduces the measured
        sequence of switching in GdFeCo and does not follow from a microscopic theory.
    """

    def __init__(self, *, curie_temperature=None, ambient_temperature=None, electron_heat=None, lattice_heat=None,
                 spin_heat=None, electron_lattice=None, demagnetization_time=None, recovery_time=None,
                 cooling_time=None, saturation=None, moment=None, spin=None, damping=None, exchange=None,
                 anisotropy=None, optical_weight=None, switching=None):
        self._create(curie_temperature=curie_temperature, ambient_temperature=ambient_temperature,
                     electron_heat=electron_heat, lattice_heat=lattice_heat, spin_heat=point(spin_heat, "spin_heat"),
                     electron_lattice=electron_lattice,
                     demagnetization_time=point(demagnetization_time, "demagnetization_time"),
                     recovery_time=point(recovery_time, "recovery_time"), cooling_time=cooling_time,
                     saturation=point(saturation, "saturation"), moment=point(moment, "moment"),
                     spin=point(spin, "spin"), damping=point(damping, "damping"), exchange=point(exchange, "exchange"),
                     anisotropy=point(anisotropy, "anisotropy"),
                     optical_weight=point(optical_weight, "optical_weight"), switching=switching)


class FourTemperatureLLB(JuliaObject):
    """Heat and magnetization of a ferrimagnet under light, a term of `MaxwellModel`.

    The light absorbed by `medium` heats the electrons. Electrons, lattice and the spins of both sublattices have
    their own temperatures, and the Landau–Lifshitz–Bloch equation describes how the magnetizations respond.
    `VoigtGyrotropy()` in the same model returns the changing magnetization to the light, `Workspace.magnetic_state`
    yields the state of the magnet, and the monitor `MagnetTrace` records its history.

    Parameters
    ----------
    medium : Medium
    easy_axis : {"x", "y", "z"}
        Normal of the film for perpendicular anisotropy.
    magnet : Ferrimagnet, optional
    cell : float or three floats, optional
        Size of the boxes that divide the magnet (m, default 10e-9).
    every : int, optional
        Steps of the light between two updates of the magnet (default 8).
    step : float, optional
        Largest step of the magnet (s, default 1e-16).
    initial : {"up", "down", "demagnetized"}, function or MagneticState, optional
        With "up", the default, the TM sublattice points along the easy axis. A function of the position (m, one
        argument for each axis of the scene) returns one of the three names for each cell.
    noise : bool, optional
        Whether the heat bath of the spins also acts at random (default False).
    seed : int, optional
        Determines the random numbers (default 1).
    smooth : bool, optional
        Whether thresholds take effect within a step, which derivatives require (default False).
    """

    def __init__(self, medium, *, easy_axis, magnet=None, cell=None, every=None, step=None, initial=None, noise=None,
                 seed=None, smooth=None):
        self._create(medium, easy_axis=easy_axis, magnet=magnet, cell=point(cell, "cell"), every=every, step=step,
                     initial=function(initial, "name", "initial") if callable(initial) else initial, noise=noise,
                     seed=seed, smooth=smooth)


class DynamicLLG(JuliaObject):
    """The precession of a ferromagnet, a term of `MaxwellModel`.

    The magnetization obeys the Landau–Lifshitz–Gilbert equation in the field of the simulation and acts back on it.
    The term is available on Yee grids and on meshes in 3D.

    Parameters
    ----------
    medium : Medium
    saturation : float
        Saturation magnetization (A/m).
    damping : float
    cell : float or three floats
        Size of the boxes that divide the magnet (m).
    energies : sequence of energies, optional
        Any of `Zeeman`, `UniaxialAnisotropy` and `Exchange`.
    initial : three floats, function or SpinState, optional
        Direction of the magnetization at the start (default (0, 0, 1)), which may be given by a function of the
        position (m, one argument for each axis of the scene).
    demagnetization : three floats, optional
        Demagnetizing factors, which add the stray field of the initial magnetization (default (0, 0, 0)).
    temperature : float, optional
        Above zero, a random field leads to thermal equilibrium (K, default 0).
    gyromagnetic_ratio : float, optional
        (rad/(s T), default 1.76085963023e11)
    seed : int, optional
        Determines the random field (default 1).
    """

    def __init__(self, medium, *, saturation, damping, cell, energies=None, initial=None, demagnetization=None,
                 temperature=None, gyromagnetic_ratio=None, seed=None):
        self._create(medium, saturation=saturation, damping=damping, cell=point(cell, "cell"),
                     energies=several_or_none(energies), initial=vector(initial, "initial"),
                     demagnetization=point(demagnetization, "demagnetization"), temperature=temperature,
                     gyromagnetic_ratio=gyromagnetic_ratio, seed=seed)


class Zeeman(JuliaObject):
    """The energy of a magnet in a constant external field `B` of three components (T)."""

    def __init__(self, B):
        self._create(point(B, "B"))


class UniaxialAnisotropy(JuliaObject):
    """The energy K [1 − (m · u)²] with `K` in J/m³.

    The `axis` u is "x", "y", "z" or a vector. It is the easy axis for K > 0 and the hard one for K < 0.
    """

    def __init__(self, K, *, axis):
        self._create(K, axis=point(axis, "axis"))


class Exchange(JuliaObject):
    """The energy A |∇m|² with the exchange stiffness `A` in J/m."""

    def __init__(self, A):
        self._create(A)


class InverseFaradayTorque(JuliaObject):
    """Circularly polarized light acts on a magnet like a magnetic field along its spin, a term of `MaxwellModel`.

    The field acts on the magnet of the `FourTemperatureLLB` or the `DynamicLLG` of the same medium.

    Parameters
    ----------
    medium : Medium
    strength : float
        Field that a circularly polarized wave with an intensity of 1 W/m² in vacuum would produce (T m²/W).
    wavelength : float
        Of the light, in vacuum (m).
    """

    def __init__(self, medium, *, strength, wavelength):
        self._create(medium, strength=strength, wavelength=wavelength)


class _State(JuliaObject, Saved):
    """What the states of both kinds of magnets have in common."""

    def fields(self):
        """The values in the cells of the magnet, as a `Record` of NumPy arrays."""
        return evaluate("fields", self)

    def __repr__(self):
        return f"<{self._describe()}>"


class MagneticState(_State):
    """Temperatures and magnetizations of the cells of a ferrimagnet.

    `Workspace.magnetic_state` extracts such a state from a run with a `FourTemperatureLLB`. This constructor creates
    `cells` separate cells. A state can be advanced without the light of a simulation (`evolve`), start another run
    (`FourTemperatureLLB(..., initial=state)`) or serve as a fixed magnetization
    (`VoigtGyrotropy(magnetization=state)`).

    The values returned by `fields` are the centres `x`, `y`, `z` of the cells (m) and their `volume` (m³), the
    temperatures `Te`, `Tl`, `Ts_TM` and `Ts_RE` (K), the magnetizations `m_TM`, `m_RE` and `m` of the shape
    (3, cells), the heat `absorbed` and `lost` (J/m³), and the time `t` (s).

    Parameters
    ----------
    magnet : Ferrimagnet, optional
    cells : int, optional
        (default 1)
    volume : float, optional
        Of each cell (m³, default 1e-24).
    initial : {"up", "down", "demagnetized"}, optional
    seed : int, optional
    """

    def __init__(self, magnet=None, *, cells=None, volume=None, initial=None, seed=None):
        self._create(*(() if magnet is None else (magnet,)), cells=cells, volume=volume, initial=initial, seed=seed)

    def evolve(self, duration, *, power=None, step=None, noise=None, smooth=None, every=None, backend="cpu"):
        """Advance the cells by `duration` (s) without the light of a simulation, and return their history.

        The history contains the means over the magnet at every multiple of `every` (s): the time `t`, the
        temperatures `Te`, `Tl`, `Ts_TM` and `Ts_RE` (K), the components `m_TM` and `m_RE` along the easy axis, and the
        heat `absorbed` and `lost` (J/m³). Ctrl-C takes effect at the end of the call.

        Parameters
        ----------
        duration : float
        power : function, optional
            The absorbed power (W/m³) in every cell as a function of the time (s), counted from the start of the call.
        step : float, optional
            Largest step (s, default 1e-16). While a magnet cools, 1e-15 to 4e-15 are sufficient.
        noise, smooth : bool, optional
            As in `FourTemperatureLLB`.
        every : float, optional
            (s), by default 1/200 of the duration.
        backend : {"cpu", "cuda"}, optional
        """
        return compute("evolve!", self, duration, power=function(power, "number", "power"), step=step, noise=noise,
                       smooth=smooth, every=every, backend=backend)


class SpinState(_State):
    """The magnetization of the cells of a ferromagnet.

    `Workspace.magnetic_state` extracts such a state from a run with a `DynamicLLG`. This constructor creates a block of
    `count` cells with its corner at the origin. Its other parameters are those of `DynamicLLG`, where a function for
    `initial` always receives three coordinates. A state can be advanced without light (`evolve`), start another run
    (`DynamicLLG(..., initial=state)`) or serve as a fixed magnetization (`VoigtGyrotropy(magnetization=state)`).

    The values returned by `fields` are the centres `x`, `y`, `z` of the cells (m) and their `volume` (m³), the unit
    vectors `m` of the shape (3, cells), the total `energy` (J) and the time `t` (s).

    Parameters
    ----------
    count : three ints, optional
        Number of cells along each axis (default (1, 1, 1)).
    periodic : three bools, optional
        Axes along which the block repeats (default none).
    """

    def __init__(self, *, saturation, damping, cell, count=None, periodic=None, energies=None, initial=None,
                 demagnetization=None, temperature=None, gyromagnetic_ratio=None, seed=None):
        self._create(saturation=saturation, damping=damping, cell=point(cell, "cell"), count=point(count, "count"),
                     periodic=point(periodic, "periodic"), energies=several_or_none(energies),
                     initial=vector(initial, "initial"), demagnetization=point(demagnetization, "demagnetization"),
                     temperature=temperature, gyromagnetic_ratio=gyromagnetic_ratio, seed=seed)

    def evolve(self, duration, *, step, every=None, backend="cpu"):
        """Advance the cells by `duration` (s) without light, and return their history.

        The history contains the means over the magnet at every multiple of `every` (s): the time `t`, the components
        `mx`, `my` and `mz`, and the energy `lost` to the damping (J/m³). Ctrl-C takes effect at the end of the call.

        Parameters
        ----------
        duration : float
        step : float
            Largest step (s).
        every : float, optional
            (s), by default 1/200 of the duration.
        backend : {"cpu", "cuda"}, optional
        """
        return compute("evolve!", self, duration, step=step, every=every, backend=backend)
