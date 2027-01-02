"""The model of a simulation: the scene together with its terms, sources, boundaries and monitors."""

from ._julia import Function, JuliaObject, encode, from_julia, several, vector

__all__ = ["DispersivePoles", "LinearMaxwell", "MaxwellModel", "VoigtGyrotropy"]


class MaxwellModel(JuliaObject):
    """The physics of a simulation in SI units, independent of any grid or mesh.

    Parameters
    ----------
    scene : Scene
    terms : sequence of terms
        The equations to be solved. They have to include one `LinearMaxwell()`, and dispersive media additionally
        require `DispersivePoles()`.
    sources, boundaries : sequence, optional
    monitors : dict, optional
        The monitors under freely chosen names, for example `{"transmitted": FluxSpectrum(...)}`. The results of a run
        appear under the same names.
    """

    def __init__(self, scene, *, terms, sources=(), boundaries=(), monitors=None):
        self.scene = scene
        self.monitors = dict(monitors or {})
        self._create(scene, terms=several(terms), sources=several(sources), boundaries=several(boundaries),
                     monitors=self.monitors)


def model_function(model):
    """A function that returns the model for given parameters, or a tuple of models, as Julia can call it."""

    def models(parameters):
        given = model(parameters)
        models = (given,) if isinstance(given, MaxwellModel) else given
        if not isinstance(models, (tuple, list)) or not all(isinstance(m, MaxwellModel) for m in models):
            raise TypeError(f"the model function has to return a MaxwellModel or a tuple of them, but returned {given!r}")
        return encode(tuple(models))

    return model if from_julia(model) else Function(models, "models")


class LinearMaxwell(JuliaObject):
    """Maxwell's curl equations with the instantaneous permittivity of each medium."""

    def __init__(self):
        self._create()


class DispersivePoles(JuliaObject):
    """The pole currents of every dispersive medium in the scene.

    `damping_scale` names a quantity of another term that multiplies the damping of the poles. This coupling is
    available on Yee grids.
    """

    def __init__(self, *, damping_scale=None):
        self._create(damping_scale=damping_scale)


class VoigtGyrotropy(JuliaObject):
    """The magneto-optic response of media whose poles have a cyclotron frequency `omega_c`.

    The magnetization rotates the current of each pole about itself, without doing work.

    Parameters
    ----------
    magnetization : three floats, function, MagneticState or SpinState, optional
        A magnetization that remains fixed, in units of the one to which `omega_c` refers: uniform, a function of the
        position (m, one argument for each axis of the scene) that returns three numbers, or the state of a magnet. On a
        mesh in 2D, it has to point along z. By default, the magnetization is that of the `FourTemperatureLLB` or
        `DynamicLLG` in the same model, and follows its changes.
    """

    def __init__(self, *, magnetization=None):
        self._create(magnetization=vector(magnetization, "magnetization"))
