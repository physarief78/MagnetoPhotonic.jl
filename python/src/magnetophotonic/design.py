"""Inverse design: the derivatives of a result by the parameters of a model."""

from ._julia import Record, _Request, bridge, check_backend, function, require, run, warn
from .model import MaxwellModel, model_function
from .solvers import NodalDGTD, YeeFDTD
from .workspace import _precision, _show

__all__ = ["design_gradient"]


def design_gradient(objective, model, settings, *, tstop, parameters=None, steps=None, backend="cpu",
                    precision="float64", units=None, tolerance=None, verbose=False):
    """The value of an objective together with its derivatives by all parameters of a design, at the cost of a few runs.

    There are three kinds of parameters:

    - The `density` of each `DesignRegion` in a model on a Yee grid. `model` is a `MaxwellModel`.
    - The sizes and positions of shapes on a mesh. `model` is a function that returns the `MaxwellModel` for given
      `parameters`.
    - The numbers of the light and of the magnet in a run in which light changes the magnet, on a Yee grid or a mesh.
      `model` is such a function as well.

    Several models can contribute to one objective, for example light from both sides of an isolator. They are given or
    returned as a tuple.

    Parameters
    ----------
    objective : function or str
        Receives the results of each model, as `Workspace.solve` returns them, and returns a real number. It can use the
        monitors `FluxSpectrum`, `FieldSpectrum`, `SParameterMonitor` and `NearToFarMonitor`, or `MagnetTrace` and
        `MagnetSnapshot` if light changes the magnet. A function in Python may use NumPy and other libraries. It is
        called several times for each number of these monitors, and its arrays are read-only. A text is a function in
        Julia, such as `"r -> abs2(r.S.S.out[1, 1])"`, whose indices count from 1. It suits results with more than some
        thousand numbers.
    model : MaxwellModel, sequence of them, or function
    settings : YeeFDTD or NodalDGTD
    tstop : float
        End of the run (s). The light has to leave the scene before.
    parameters : float, array, tuple or dict
        The parameters at which a model function is evaluated. Tuples and dictionaries may contain further ones.
    steps : in the form of the parameters, optional
        Distances for the derivatives of the model by the numbers of the light and the magnet. A parameter with the
        value zero requires them.
    backend, precision, units, verbose
        As in `discretize`.
    tolerance : float, optional
        Relative accuracy of the spectra that the second run sends back (default 1e-6).

    Returns
    -------
    Record
        `value`; `gradient`, in the form of the density or of the parameters, and as a list for several regions;
        `unsettled`, the relative change of the gradient during the last tenth of the runs; and the `results` of the
        run, as a tuple for several models. Ctrl-C takes effect at the end of the call.
    """
    if not isinstance(settings, (YeeFDTD, NodalDGTD)):
        raise TypeError(f"design_gradient needs the settings of YeeFDTD or NodalDGTD, got {settings!r}")
    if callable(model) != (parameters is not None):
        raise TypeError("design_gradient needs the parameters of a model function" if parameters is None else
                        "design_gradient takes parameters together with a function that returns the model for them")
    check_backend(backend)
    if settings._uses_gmsh:
        require("gmsh")
    if callable(model):
        given = model_function(model), parameters
    else:
        given = (model if isinstance(model, MaxwellModel) else tuple(model),)
    request = _Request("design_gradient", (_objective(objective), *given, settings), {
        "tstop": tstop, "steps": steps, "precision": _precision(precision), "units": units, "tolerance": tolerance})
    r, text, found = run(bridge().design_gradient, request, bool(verbose), backend)
    if text:
        _show(text)
    warn(found)
    one = isinstance(r.results, tuple) and len(r.results) == 1
    return Record({**r, "results": r.results[0]}) if one else r


def _objective(objective):
    if isinstance(objective, str):
        return run(bridge().julia_function, objective)
    if objective is None:
        raise TypeError("design_gradient needs an objective")
    return function(objective, "objective", "the objective")
