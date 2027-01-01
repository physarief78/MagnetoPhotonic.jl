"""Monitors, which record quantities during a run.

Spectra are integrals over the pulse, Ẽ(ω) = ∫ E(t) exp(iωt) dt, for fields ∝ exp(−iωt). A surface is one of the
following: a plane at `position` on `axis`, a `box` given by two opposite corners, or, with `NodalDGTD`, a `sphere`
given by its centre and radius (a circle in 2D). `field_domain` is "total" or "scattered", depending on the region of
the source in which the surface lies.
"""

import numpy as np

from ._julia import JuliaObject, Rows, ball, corners, numbers, point

__all__ = ["EnergyLedger", "FieldSpectrum", "FieldTrace", "FluxSpectrum", "NearToFarMonitor", "SParameterMonitor"]


class FluxSpectrum(JuliaObject):
    """The energy that passes through a surface at each wavelength.

    Results: `wavelength` (m) and `flux` (V A s² in 3D, per m in 2D, per m² in 1D), which is positive towards the
    positive end of `axis` or out of a closed surface. Division by `incident_spectrum` yields a cross-section or, for
    a plane in 1D, a transmittance or reflectance.

    Parameters
    ----------
    position, box, sphere
        One surface (m).
    wavelengths : sequence of floats
        (m)
    axis : str, optional
        Normal of the plane (default "x").
    field_domain : {"total", "scattered"}, optional
    include_layers : bool, optional
        Whether a plane extends into the absorbing layers at its sides (default False).
    """

    def __init__(self, *, position=None, box=None, sphere=None, wavelengths, axis=None, field_domain=None,
                 include_layers=None):
        self._create(position=position, box=corners(box), sphere=ball(sphere), wavelengths=numbers(wavelengths),
                     axis=axis, field_domain=field_domain, include_layers=include_layers)


class NearToFarMonitor(JuliaObject):
    """The far field of the light that leaves a structure, obtained from the fields on a surface around it.

    With a closed surface (`box` or `sphere`) and `directions`, the results are `wavelength`, `directions`, the
    amplitude `E` of the shape (3, directions, wavelengths), the `intensity` per unit solid angle (per unit angle in
    2D), and the total `flux`. With a plane (`position`) across a periodic cell, they are the `orders` of diffraction
    and, for the waves in the two directions along the axis, the records `forward` and `backward` with `E`, `flux` and
    `directions`.

    Parameters
    ----------
    position, box, sphere
        One surface (m).
    wavelengths : sequence of floats
        (m)
    directions : array of the shape (n, 2) or (n, 3), optional
        Vectors of any length towards the observer.
    orders : sequence of int or array of the shape (n, 2), optional
        Orders of diffraction, by default all that propagate.
    axis, field_domain
        As for a `FluxSpectrum`.
    """

    def __init__(self, *, position=None, box=None, sphere=None, wavelengths, directions=None, orders=None, axis=None,
                 field_domain=None):
        self._create(position=position, box=corners(box), sphere=ball(sphere), wavelengths=numbers(wavelengths),
                     directions=_vectors(directions, "directions"), orders=_orders(orders), axis=axis,
                     field_domain=field_domain)


class FieldTrace(JuliaObject):
    """One field component at a point as a function of time.

    Results: the times `t` (s), the `values` (V/m or A/m), the `position` of the sampled site (m), and `truncated`,
    which is true if the capacity did not suffice. On DG meshes, `element` is the index of the element in the arrays
    of `Workspace.fields`, and `medium` its medium.

    Parameters
    ----------
    position : float or sequence of floats
        (m)
    component : {"Ex", "Ey", "Ez", "Hx", "Hy", "Hz"}
    every : int, optional
        Number of steps between samples (default 1).
    capacity : int, optional
        Largest number of samples (default 131072).
    """

    def __init__(self, *, position, component, every=None, capacity=None):
        self._create(position=point(position, "position"), component=component, every=every, capacity=capacity)


class FieldSpectrum(JuliaObject):
    """The spectrum of the electric field at a point.

    Results: `wavelength` (m) and `E` of the shape (3, wavelengths) (V s/m).
    """

    def __init__(self, *, position, wavelengths):
        self._create(position=point(position, "position"), wavelengths=numbers(wavelengths))


class EnergyLedger(JuliaObject):
    """The energy balance of the scene, or of a region in it.

    Results: the times `t` (s), the energies `stored` and `dissipated` by each of the `terms` (times × terms), the
    energy `outflow` through the surface, and the `total`, which remains constant (J in 3D, J/m in 2D, J/m² in 1D).
    The energy supplied by a source counts as negative dissipation. Absorbing layers have to lie outside the region.

    Parameters
    ----------
    every : int, optional
        Number of steps between samples (default 10).
    box, sphere : optional
        The region (m), by default the whole scene.
    """

    def __init__(self, *, every=None, box=None, sphere=None):
        self._create(every=every, box=corners(box), sphere=ball(sphere))


class SParameterMonitor(JuliaObject):
    """The scattering parameters between the ports of a device that a `ModeSource` drives.

    Results: `wavelength` (m), and the records `S`, `index_in` and `index_out` with one complex array for each port.
    |S|² is the fraction of the power that leaves through the port.

    Parameters
    ----------
    ports : dict of ModePort
        The ports under freely chosen names.
    wavelengths : sequence of floats
        (m)
    """

    def __init__(self, ports, *, wavelengths):
        self._create(dict(ports), wavelengths=numbers(wavelengths))


def _vectors(value, name):
    if value is None or isinstance(value, str):
        return value
    array = np.atleast_2d(np.asarray(value, dtype=float))
    if array.ndim != 2 or array.shape[1] not in (2, 3):
        raise ValueError(f"{name} needs an array of the shape (n, 2) or (n, 3), got {array.shape}")
    return Rows(array)


def _orders(value):
    if value is None:
        return None
    array = np.atleast_1d(np.asarray(value))
    return Rows(array) if array.ndim == 2 else array
