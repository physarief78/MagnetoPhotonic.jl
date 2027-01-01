"""Placing a model on a grid or mesh, and running it."""

import sys

from ._julia import JuliaObject, _Request, bridge, run, warn

__all__ = ["Float64Precision", "MixedPrecision", "OpticalUnits", "Workspace", "discretize", "guided_modes"]


class Float64Precision(JuliaObject):
    """Double precision for all quantities. This is the default."""

    def __init__(self):
        self._create()


class MixedPrecision(JuliaObject):
    """Single precision for the fields, which halves their memory, and double precision for sums and spectra."""

    def __init__(self):
        self._create()


class OpticalUnits(JuliaObject):
    """The internal units of a run, given by a length `L0` (m, default 1e-6) and a field `E0` (V/m, default 1).

    All inputs and results are in SI units irrespective of this choice.
    """

    _renamed = {"L0": "L₀", "E0": "E₀"}

    def __init__(self, *, L0=None, E0=None):
        self._create(L0=L0, E0=E0)


_PRECISIONS = {"float64": Float64Precision, "mixed": MixedPrecision}


def discretize(model, settings, *, backend="cpu", precision="float64", units=None, verbose=True):
    """Place a model on the grid or mesh of a solver, and return a `Workspace` that is ready to run.

    The model is checked during this step, and errors refer to the input that caused them.

    Parameters
    ----------
    model : MaxwellModel
    settings : YeeFDTD, NodalDGTD or HybridFDTD_DGTD
    backend : {"cpu"}, optional
        The processor. Graphics cards are not available from Python yet.
    precision : {"float64", "mixed"}, optional
        "mixed" stores the fields in single precision.
    units : OpticalUnits, optional
    verbose : bool, optional
        Whether to print a summary of the grid, the time step and the memory (default True).
    """
    if backend != "cpu":
        raise ValueError(f'the backend "cpu" is available from Python, got {backend!r}')
    if precision in _PRECISIONS:
        precision = _PRECISIONS[precision]()
    elif not isinstance(precision, tuple(_PRECISIONS.values())):
        raise ValueError(f'the precision is "float64" or "mixed", got {precision!r}')
    request = _Request("discretize", (model, settings), {"precision": precision, "units": units})
    ws, text, found = run(bridge().discretize, request, bool(verbose))
    if text:
        _show(text)
    warn(found)
    return Workspace(ws, model, settings)


def _show(text):
    """Print a text, also where the encoding of the output lacks letters such as Δ and ε."""
    try:
        print(text, end="", flush=True)
    except UnicodeEncodeError:
        print(text.encode(sys.stdout.encoding, "replace").decode(sys.stdout.encoding), end="", flush=True)


def guided_modes(ws, port, *, wavelength, direction=None):
    """The guided modes of a `ModePort` at one wavelength (m), as a list with one record for each mode.

    Each record contains the effective `index` (complex), the fields `E` (V/m) and `H` (A/m) of the shape
    (points, 3, faces) for a power of 1 W (1 W/m in 2D), and the `position` of the points (m). `direction` is 1 or −1
    along the axis of the port, by default that of the port.
    """
    return run(bridge().guided_modes, ws._jl, port._jl, float(wavelength), direction)


class Workspace:
    """A model on a grid or mesh, with its fields. `discretize` creates it."""

    def __init__(self, handle, model, settings):
        self._jl = handle
        self.model = model
        self.settings = settings

    @property
    def steps(self):
        """Number of steps taken so far."""
        return bridge().clock(self._jl)[0]

    @property
    def time(self):
        """Time reached (s)."""
        return bridge().clock(self._jl)[1]

    @property
    def time_step(self):
        """Duration of one step (s)."""
        return bridge().clock(self._jl)[2]

    def step(self, count=1):
        """Advance by `count` steps."""
        self._advance(count)

    def solve(self, *, tstop):
        """Advance until the time reaches `tstop` (s), and return the results of all monitors.

        Every 1024 steps and at the end, the fields are checked, and a `MagnetoPhotonicError` is raised if the
        simulation has become unstable. Ctrl-C interrupts the run between two steps, after which it can be continued.
        """
        self._advance(run(bridge().steps_until, self._jl, float(tstop)))
        return self.results()

    def _advance(self, count):
        done = 0
        while done < count:
            taken, found = run(bridge().advance, self._jl, count - done, done, 0.2)
            done += taken
            warn(found)

    def results(self):
        """The results of the monitors so far, as a `Record` under the names given in the model."""
        return run(bridge().results, self._jl)

    def fields(self):
        """The present fields in SI units, as a `Record` of NumPy arrays.

        On a Yee grid, it contains the time `t`, the components `E.x`, `E.y`, `E.z`, `H.x`, `H.y` and `H.z` with one
        index for each axis, and the positions `nodes` and `half_nodes` along each axis. The component of E along an
        axis lies at the half nodes of that axis and at the nodes of the others, and the component of H along an axis
        lies at its nodes and at the half nodes of the others. H is half a step behind E.

        On a DG mesh, it contains `t`, the coordinates `x`, `y` (and `z`) and the components of E and H, each of the
        shape (nodes of an element, elements). The hybrid solver returns both as `yee` and `dg`, and its `box`.
        """
        return run(bridge().fields, self._jl)

    def refinement_history(self):
        """The changes of a mesh with a `RefinementPolicy`: step, time and numbers of elements."""
        return run(bridge().refinement_history, self._jl)

    def __repr__(self):
        steps, time, _ = bridge().clock(self._jl)
        return f"<Workspace of {type(self.settings).__name__} after {steps} steps, t = {time:.4g} s>"
