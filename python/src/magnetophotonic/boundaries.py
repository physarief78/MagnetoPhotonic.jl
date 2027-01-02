"""Boundaries of the scene. Axes without a boundary end on perfect conductors."""

from ._julia import JuliaObject, point

__all__ = ["BlochPeriodic", "CPML", "MurBoundary", "Periodic", "SphericalPML"]


class CPML(JuliaObject):
    """Absorbing layers at both ends of the given axes (convolutional perfectly matched layers).

    Parameters
    ----------
    thickness : float
        Thickness of each layer (m), inside the scene.
    axes : str or sequence of str, optional
        Axes with layers, by default every axis that is not periodic.
    reflection : float, optional
        Theoretical reflection at normal incidence (default 1e-8).
    order : float, optional
        Exponent with which the absorption increases into the layer (default 3).
    kappa_max, alpha_max : float, optional
        Further parameters of the layers on Yee grids; `alpha_max` is in rad/s.
    alpha : float, optional
        Constant frequency shift of the layers on DG meshes (rad/s, default 0).
    """

    def __init__(self, *, thickness, axes=(), reflection=None, order=None, kappa_max=None, alpha_max=None, alpha=None):
        self._create(thickness=thickness, axes=tuple(axes), reflection=reflection, order=order, kappa_max=kappa_max,
                     alpha_max=alpha_max, alpha=alpha)


class SphericalPML(JuliaObject):
    """A spherical absorbing layer for 3D scenes with `NodalDGTD`.

    Parameters
    ----------
    center : sequence of 3 floats
    inner_radius, outer_radius : float
        Extent of the layer (m).
    reflection, order, alpha : float, optional
        As for a `CPML`; the default reflection is 1e-6.
    """

    def __init__(self, *, center, inner_radius, outer_radius, reflection=None, order=None, alpha=None):
        self._create(center=point(center, "center"), inner_radius=inner_radius, outer_radius=outer_radius,
                     reflection=reflection, order=order, alpha=alpha)


class Periodic(JuliaObject):
    """Periodic boundaries along the given axes, for example `Periodic("x", "y")`."""

    def __init__(self, *axes):
        self._create(*axes)


class BlochPeriodic(JuliaObject):
    """Periodic boundaries with a phase between neighbouring cells, for waves at an angle to the axis.

    The components of the wavevector are either given directly, as in `BlochPeriodic(x=2e6)`, or obtained from a
    `PlaneWave`, as in `BlochPeriodic(wave, "x")`. The fields are complex in this case, and their real part is the
    physical field.

    Parameters
    ----------
    wave : PlaneWave, optional
    *axes : str
        Axes that the wave crosses at an angle.
    x, y, z : float, optional
        Components of the wavevector (rad/m).
    index : float, optional
        Refractive index of the medium around the wave (default 1).
    """

    def __init__(self, wave=None, *axes, x=None, y=None, z=None, index=None):
        given = () if wave is None else (wave,)
        self._create(*given, *axes, x=x, y=y, z=z, index=index)


class MurBoundary(JuliaObject):
    """First-order absorbing boundaries at both ends of a 1D Yee grid, which has to end in vacuum."""

    def __init__(self):
        self._create()
