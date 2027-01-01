"""Light sources, and the spectra that serve to normalize results.

`duration` is the full width at half maximum of the intensity (s), and `delay` is the time at which the peak of the
pulse passes its reference point (s). By default, the peak arrives six durations after the start.
"""

from ._julia import JuliaObject, ball, corners, evaluate, numbers, point

__all__ = ["GaussianBeam", "HuygensSurfaceSource", "ModePort", "ModeSource", "PlaneWave", "PlaneWavePulse",
           "PointDipole", "dipole_spectrum", "incident_spectrum"]


class PlaneWavePulse(JuliaObject):
    """A Gaussian plane-wave pulse that travels towards the positive end of `axis` in vacuum.

    The total field is present in a region of the scene, and only the scattered field outside it. The region begins
    at the plane `position`, or consists of a `box` or a `sphere`.

    Parameters
    ----------
    wavelength, duration : float
        Central wavelength (m) and duration (s).
    position : float
        Plane that the peak passes at the time `delay` (m).
    axis, polarization : str, optional
        Direction of propagation (default "x") and of the electric field (default "y").
    amplitude : float, optional
        Peak electric field (V/m, default 1).
    delay : float, optional
    box : pair of corners, optional
        Total-field region `((x0, ...), (x1, ...))` (m).
    sphere : (center, radius), optional
        Total-field region of a 3D scene with `NodalDGTD` (m).
    """

    def __init__(self, *, wavelength, duration, position, axis=None, polarization=None, amplitude=None, delay=None,
                 box=None, sphere=None):
        self._create(wavelength=wavelength, duration=duration, position=position, axis=axis, polarization=polarization,
                     amplitude=amplitude, delay=delay, box=corners(box), sphere=ball(sphere))


class PointDipole(JuliaObject):
    """A point electric dipole with a Gaussian pulse of its moment.

    Parameters
    ----------
    position : float or sequence of floats
        Location (m).
    polarization : str, optional
        Axis of the moment (default "z").
    wavelength, duration : float
        Central wavelength (m) and duration (s).
    moment : float
        Peak moment (C m in 3D, C in 2D, C/m in 1D).
    delay : float, optional

    The radiated power should be obtained from a `FluxSpectrum` around the dipole. `dipole_spectrum` returns the
    corresponding value in a uniform medium.
    """

    def __init__(self, *, position, polarization=None, wavelength, duration, moment, delay=None):
        self._create(position=point(position, "position"), polarization=polarization, wavelength=wavelength,
                     duration=duration, moment=moment, delay=delay)


class PlaneWave(JuliaObject):
    """A plane-wave pulse in any direction, for a `HuygensSurfaceSource`.

    Parameters
    ----------
    wavelength, duration : float
        Central wavelength in vacuum (m) and duration (s).
    direction : str or sequence of floats
        An axis, or a vector of any length.
    polarization : str or sequence of numbers
        An axis, or a vector, of which the component across `direction` is used. A complex vector produces
        elliptically polarized light, for example `(0, 1, 1j)` for propagation along x.
    amplitude : float, optional
        Peak electric field (V/m, default 1).
    delay : float, optional
    origin : sequence of floats, optional
        Point that the peak passes at the time `delay` (m), by default the point of the region that the wave
        reaches first.
    """

    def __init__(self, *, wavelength, duration, direction, polarization, amplitude=None, delay=None, origin=None):
        self._create(wavelength=wavelength, duration=duration, direction=point(direction, "direction"),
                     polarization=point(polarization, "polarization"), amplitude=amplitude, delay=delay,
                     origin=point(origin, "origin"))


class GaussianBeam(JuliaObject):
    """A focused pulse for a `HuygensSurfaceSource`, which satisfies Maxwell's equations for any degree of focusing.

    Parameters
    ----------
    wavelength, duration, direction, polarization
        As for a `PlaneWave`.
    waist : float
        Radius at the focus at which the electric field has decreased to 1/e (m).
    focus : sequence of floats
        Position of the focus (m).
    amplitude : float, optional
        Peak electric field at the focus (V/m, default 1).
    delay : float, optional
        Time at which the peak passes the focus (s). By default, the beam enters the region six durations after the
        start.
    """

    def __init__(self, *, wavelength, duration, direction, polarization, waist, focus, amplitude=None, delay=None):
        self._create(wavelength=wavelength, duration=duration, direction=point(direction, "direction"),
                     polarization=point(polarization, "polarization"), waist=waist, focus=point(focus, "focus"),
                     amplitude=amplitude, delay=delay)


class HuygensSurfaceSource(JuliaObject):
    """Introduces a `PlaneWave` or a `GaussianBeam` into one region of the scene.

    The region contains the total field, and the rest of the scene contains only the scattered field. Give one of
    `box`, `sphere` and `position`. The surface has to lie in one medium without poles and outside absorbing layers.

    Parameters
    ----------
    wave : PlaneWave or GaussianBeam
    box : pair of corners
        `((x0, ...), (x1, ...))` (m).
    sphere : (center, radius)
        A sphere, or a circle in 2D, with `NodalDGTD` (m).
    position : float
        Plane through which the wave enters (m). The other axes have to be periodic.
    axis : str, optional
        Normal of that plane (default "x").
    """

    def __init__(self, wave, *, box=None, sphere=None, position=None, axis=None):
        self._create(wave, box=corners(box), sphere=ball(sphere), position=position, axis=axis)


class ModePort(JuliaObject):
    """The cross-section of a waveguide, for a `ModeSource` and an `SParameterMonitor`.

    Parameters
    ----------
    position : float
        Plane of the port (m).
    axis : str, optional
        Direction of the guide (default "x").
    direction : {1, -1}, optional
        1 if the device lies at larger coordinates (default), −1 if it lies at smaller ones.
    modes : int, optional
        Number of modes (default 1).
    window : pair, optional
        Part of the plane that belongs to the port: two numbers in 2D, two corners in 3D (m).
    index : float, optional
        Effective index around which the modes are selected, by default the largest index of a transparent medium in
        the port.
    """

    def __init__(self, *, position, axis=None, direction=None, modes=None, window=None, index=None):
        self._create(position=position, axis=axis, direction=direction, modes=modes, window=corners(window, "window"),
                     index=index)


class ModeSource(JuliaObject):
    """Launches a pulse of one guided mode at a `ModePort`, towards the device.

    Parameters
    ----------
    port : ModePort
    wavelength, duration : float
        Central wavelength (m) and duration (s).
    mode : int, optional
        Number of the mode, counted from 1 (default).
    power : float, optional
        Mean power at the peak of the pulse (W, or W/m in 2D; default 1).
    delay : float, optional
    """

    def __init__(self, port, *, wavelength, duration, mode=None, power=None, delay=None):
        self._create(port, wavelength=wavelength, duration=duration, mode=mode, power=power, delay=delay)


def incident_spectrum(wave, wavelengths, *, index=None):
    """The energy of a wave through a unit area across its direction, at each of the `wavelengths` (m).

    The unit is that of a `FluxSpectrum` per m², so a flux divided by this value is a cross-section. `index` is the
    refractive index of the surrounding medium (default 1).
    """
    return evaluate("incident_spectrum", wave, numbers(wavelengths), index=index)


def dipole_spectrum(dipole, wavelengths, *, index=None):
    """The energy that a `PointDipole` radiates in a uniform medium, at each of the `wavelengths` (m).

    The unit is that of a `FluxSpectrum`, so a flux divided by this value is a Purcell factor. `index` is the
    refractive index of the medium (default 1).
    """
    return evaluate("dipole_spectrum", dipole, numbers(wavelengths), index=index)
