"""Media: an instantaneous permittivity and the poles of the dispersive response."""

import numpy as np

from ._julia import JuliaObject, Text, evaluate, point, several

__all__ = ["CriticalPoint", "Drude", "Lorentz", "Medium", "permittivity"]


class Medium(JuliaObject):
    """A material with the instantaneous permittivity `eps_inf` and any number of poles.

    The name identifies the medium. Two media with the same name have to be identical.

    Parameters
    ----------
    name : str
    eps_inf : float, optional
        Permittivity at frequencies far above all poles (default 1).
    poles : sequence of Drude, Lorentz and CriticalPoint, optional
    """

    def __init__(self, name, *, eps_inf=None, poles=()):
        self.name = str(name)
        self._create(Text(name), eps_inf=eps_inf, poles=several(poles))


class Drude(JuliaObject):
    """Free electrons, with the susceptibility χ(ω) = −ωₚ² / (ω² + iγω) for fields ∝ exp(−iωt).

    Parameters
    ----------
    omega_p, gamma : float
        Plasma frequency and damping rate (rad/s).
    omega_c : float, optional
        Cyclotron frequency (rad/s), which acts together with a `VoigtGyrotropy` term only.
    """

    def __init__(self, *, omega_p, gamma, omega_c=None):
        self._create(omega_p=omega_p, gamma=gamma, omega_c=omega_c)


class Lorentz(JuliaObject):
    """Bound electrons, with the susceptibility χ(ω) = Δε ω₀² / (ω₀² − ω² − iγω).

    Parameters
    ----------
    delta_eps : float
        Contribution to the static permittivity.
    omega_0, gamma : float
        Resonance frequency and damping rate (rad/s).
    omega_c : float, optional
        Cyclotron frequency (rad/s), which acts together with a `VoigtGyrotropy` term only.
    """

    def __init__(self, *, delta_eps, omega_0, gamma, omega_c=None):
        self._create(delta_eps=delta_eps, omega_0=omega_0, gamma=gamma, omega_c=omega_c)


class CriticalPoint(JuliaObject):
    """An interband transition (Etchegoin et al. 2006; Vial and Laroche 2008).

    χ(ω) = A Ω [exp(iφ)/(Ω − ω − iΓ) + exp(−iφ)/(Ω + ω + iΓ)]

    Parameters
    ----------
    amplitude : float
        A, without a unit.
    phase : float
        φ (rad).
    omega, gamma : float
        Ω and Γ (rad/s).
    """

    def __init__(self, *, amplitude, phase, omega, gamma):
        self._create(amplitude=amplitude, phase=phase, omega=omega, gamma=gamma)


def permittivity(medium, omega, magnetization=None):
    """The complex relative permittivity of a medium at the angular frequency `omega` (rad/s).

    `omega` is a number or an array, and the result has its shape. With a `magnetization` (three components, in
    units of the one to which `omega_c` refers), the result is the 3 × 3 tensor of the magnetized medium, in the
    last two dimensions. The imaginary part is positive in an absorbing medium.
    """
    omega = np.asarray(omega, dtype=float)
    direction = () if magnetization is None else (point(magnetization, "magnetization"),)
    values = np.array([evaluate("permittivity", medium, w, *direction) for w in omega.ravel()])
    values = values.reshape(omega.shape + values.shape[1:])
    return values if values.ndim else complex(values)
