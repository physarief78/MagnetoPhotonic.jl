"""Placing a model on a grid or mesh, and running it."""

import math
import operator
import sys
from itertools import chain

from ._julia import (
    Held, JuliaObject, Record, _Request, bridge, check_backend, evaluate, function, hold, require, run, warn,
)
from .checkpoints import Saved, file
from .magnets import _State

__all__ = ["Float64Precision", "MixedPrecision", "OpticalUnits", "RooflineReport", "Workspace", "discretize",
           "guided_modes", "resume_from", "stream_bandwidth"]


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
    backend : {"cpu", "cuda"}, optional
        The processor (default) or an NVIDIA graphics card.
    precision : {"float64", "mixed"}, optional
        "mixed" stores the fields in single precision, which is considerably faster on most graphics cards.
    units : OpticalUnits, optional
    verbose : bool, optional
        Whether to print a summary of the grid, the time step and the memory (default True).
    """
    request = _Request("discretize", (model, settings), {"precision": _precision(precision), "units": units})
    return _workspace(request, model, settings, backend, verbose)


def resume_from(path, model, settings, *, backend="cpu", precision=None, units=None, verbose=False, check_model=None):
    """Place a model on a grid or mesh, and continue from the restart file that a run has written.

    The other parameters are those of `discretize`. `precision` and `units` are by default those of the file. The
    backend may differ from that of the first run. On the same backend, the continued run returns the same numbers as
    an uninterrupted one. `check_model=False` omits the comparison of the model with that of the file.
    """
    require("hdf5")
    given = {"precision": None if precision is None else _precision(precision), "units": units, "check_model": check_model}
    return _workspace(_Request("resume_from", (file(path), model, settings), given), model, settings, backend, verbose)


def _precision(value):
    if isinstance(value, str) and value in _PRECISIONS:
        return _PRECISIONS[value]()
    if isinstance(value, tuple(_PRECISIONS.values())):
        return value
    raise ValueError(f'the precision is "float64" or "mixed", got {value!r}')


def _workspace(request, model, settings, backend, verbose):
    check_backend(backend)
    if getattr(settings, "_uses_gmsh", False):
        require("gmsh")
    ws, text, found = run(bridge().workspace, request, bool(verbose), backend)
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


class Workspace(Held, Saved):
    """A model on a grid or mesh, with its fields. `discretize` and `resume_from` create it."""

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

    def set_initial_field(self, E, *, H=None, pml_initialization=None):
        """Set the fields before the first step.

        `E` and `H` are functions of the position (m) with one argument for each axis of the scene. They return the
        three components in V/m and A/m, which are complex only for a model with `BlochPeriodic`. By default, H is
        zero. The functions are called for one position after the other, so they receive numbers rather than arrays.

        A Yee grid evaluates each component at its own position, and H half a time step before E. On a mesh in 2D, only
        Ex, Ey and Hz exist, and the other components have to be zero.

        Parameters
        ----------
        E : function
        H : function, optional
        pml_initialization : {"zero", "normal"}, optional
            On a mesh, the start of the memory in the absorbing layers. "normal" suits a field that extends into a
            `CPML` along a single axis with `alpha` above zero (default "zero").
        """
        if E is None:
            raise TypeError("set_initial_field needs a function for E")
        hold("set_initial_field!", self, function(E, "vector", "E"), H=function(H, "vector", "H"),
             pml_initialization=pml_initialization)

    def step(self, count=1):
        """Advance by `count` steps, where `count` is a non-negative integer."""
        count = operator.index(count)
        if count < 0:
            raise ValueError("count must be non-negative")
        self._advance(count)

    def solve(self, *, tstop, checkpoint_path=None, checkpoint_every=0):
        """Advance until the time reaches `tstop` (s), and return the results of all monitors.

        Every 1024 steps and at the end, the fields are checked, and a `MagnetoPhotonicError` is raised if the
        simulation has become unstable. Ctrl-C interrupts the run between two steps, after which it can be continued.

        With a `checkpoint_path`, the run writes a restart file at the end, and additionally whenever the number of
        steps is a multiple of `checkpoint_every`.
        """
        tstop = float(tstop)
        if not math.isfinite(tstop):
            raise ValueError("tstop must be finite")
        every = operator.index(checkpoint_every)
        if every < 0 or every > 0 and checkpoint_path is None:
            raise ValueError("checkpoint_every is a number of steps and requires a checkpoint_path")
        if checkpoint_path is not None:
            require("hdf5")
        now = self.steps
        end = now + run(bridge().steps_until, self._jl, tstop)
        stops = range((now // every + 1) * every, end, every) if every else ()
        for stop in chain(stops, (end,)):
            self._advance(stop - self.steps)
            if checkpoint_path is not None:
                self.save_checkpoint(checkpoint_path)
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

    def magnetic_state(self):
        """A copy of the state of the magnet: a `MagneticState` from a `FourTemperatureLLB`, which includes all the
        light absorbed so far, or a `SpinState` from a `DynamicLLG`.
        """
        return _State._wrap(hold("magnetic_state", self))

    def step_work(self):
        """An estimate of the work of one step, as a `Record`.

        It contains, among others, the `bytes` moved, the floating-point operations `flops`, and the number of
        unknowns `dofs`. The counts are derived from a model of the kernels.
        """
        return evaluate("step_work", self)

    def roofline_report(self, *, warmup_seconds=None, batch_seconds=None, batches=None, include_monitors=None,
                        measure_stream=None, measure_peak=None):
        """Measure the speed of the steps, and compare it with the limits of the hardware.

        The measurement advances the simulation, so it should use a workspace of its own.

        Parameters
        ----------
        warmup_seconds, batch_seconds : float, optional
            Durations of the preparation and of one measurement (s).
        batches : int, optional
            Number of measurements (default 5).
        include_monitors : bool, optional
            Whether the monitors record during the steps (default False).
        measure_stream : bool, optional
            Whether the bandwidth of the memory is measured as well (default False).
        measure_peak : bool, optional
            Whether the largest use of memory on the card is determined (default False).
        """
        request = _Request("roofline_report", (self,), {
            "warmup_seconds": warmup_seconds, "batch_seconds": batch_seconds, "batches": batches,
            "include_monitors": include_monitors, "measure_stream": measure_stream, "measure_peak": measure_peak})
        values, text, found = run(bridge().roofline_report, request)
        warn(found)
        return RooflineReport(values, text)

    def refinement_history(self):
        """The changes of a mesh with a `RefinementPolicy`: step, time and numbers of elements."""
        return run(bridge().refinement_history, self._jl)

    def __repr__(self):
        steps, time, _ = bridge().clock(self._jl)
        return f"<Workspace of {type(self.settings).__name__} after {steps} steps, t = {time:.4g} s>"


class RooflineReport(Record):
    """The result of `Workspace.roofline_report`. `print` shows a summary, and the values are its attributes.

    Among them are the median `step_time_s` of a step (s), the `effective_bandwidth_gbs` (GB/s), the
    `effective_gflops`, the `dofs_per_second` and the memory in use, `device_used_bytes`.
    """

    def __init__(self, values, text):
        super().__init__(values)
        object.__setattr__(self, "_text", text)

    def __str__(self):
        return self._text


def stream_bandwidth(backend="cpu", dtype="float32", *, n=None, warmup_seconds=None, batch_seconds=None, batches=None):
    """Measure the bandwidth of the memory with the operations Copy and Triad of the STREAM benchmark.

    The result contains `copy_gbs`, `triad_gbs` and `peak_gbs` (GB/s). `n` is the length of the arrays, and `dtype` is
    "float32" or "float64".
    """
    if dtype not in ("float32", "float64"):
        raise ValueError(f'the dtype is "float32" or "float64", got {dtype!r}')
    given = {"n": n, "warmup_seconds": warmup_seconds, "batch_seconds": batch_seconds, "batches": batches}
    return run(bridge().stream_bandwidth, _Request("stream_bandwidth", (dtype,), given), check_backend(backend))
