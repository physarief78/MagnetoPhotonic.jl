"""The connection to Julia: starting it, calling MagnetoPhotonic.jl, and converting values, warnings and errors."""

import faulthandler
import os
import signal
import sys
import threading
import warnings
from collections.abc import Mapping
from pathlib import Path

import numpy as np

_session = None
_starting = threading.Lock()


class MagnetoPhotonicError(RuntimeError):
    """A simulation failed while it was running, for example because it became unstable."""


class MagnetoPhotonicWarning(UserWarning):
    """A warning of MagnetoPhotonic.jl."""


def bridge():
    """The Julia module in `_bridge.jl`. The first call starts Julia, which takes some seconds."""
    global _session
    if _session is None:
        with _starting:
            if _session is None:
                _session = _start()
    return _session


def _start():
    started_here = "juliacall" not in sys.modules
    if started_here:
        from ._environment import locate

        os.environ["PYTHON_JULIACALL_EXE"], os.environ["PYTHON_JULIACALL_PROJECT"] = locate()
        # The kernels run on the threads of Julia. With more than one of them, Julia has to handle signals itself.
        _default("juliacall-threads", "PYTHON_JULIACALL_THREADS", os.environ.get("JULIA_NUM_THREADS", "auto"))
        _default("juliacall-handle-signals", "PYTHON_JULIACALL_HANDLE_SIGNALS", "yes")
        if "IPython" in sys.modules:
            _default("juliacall-autoload-ipython-extension", "PYTHON_JULIACALL_AUTOLOAD_IPYTHON_EXTENSION", "yes")
    if os.name == "nt":
        # hashlib can load Python's libcrypto by itself. Load its matching libssl
        # before Julia adds its own DLLs, or Gmsh may try to mix the two builds.
        import ssl  # noqa: F401

        # The garbage collector of Julia pauses threads by access violations, which Julia handles itself. On Windows,
        # faulthandler would report each of them as a fatal error.
        faulthandler.disable()
    from juliacall import Main

    if started_here:
        _restore_interrupts()
    elif Main.seval('Base.identify_package("MagnetoPhotonic") === nothing'):
        raise ImportError("juliacall already runs with a Julia environment that does not contain MagnetoPhotonic.jl. "
                          "Create an object of magnetophotonic before other packages start Julia.")
    session = Main.include(str(Path(__file__).with_name("_bridge.jl")))
    session.use_classes(Record._build, _Unavailable)
    return session


def _default(option, variable, value):
    if option not in sys._xoptions:
        os.environ.setdefault(variable, value)


#: Julia packages that are loaded on first use, and what requires them.
OPTIONAL = {
    "cuda": ("CUDA", 'backend="cuda"'),
    "gmsh": ("Gmsh", "the generation of meshes"),
    "hdf5": ("HDF5", "a restart file"),
}


def require(option):
    """Load an optional Julia package."""
    name, purpose = OPTIONAL[option]
    if bridge().is_loaded(name):
        return
    if run(bridge().load, name):
        _restore_interrupts()  # a library may have replaced the handler
    else:
        raise ImportError(f"{purpose} requires the Julia package {name}. Install it once with the command "
                          f"`python -m magnetophotonic --add {option}`, and start Python again.")


def check_backend(name):
    """Check the name of a backend, and load what it requires."""
    if name not in ("cpu", "cuda"):
        raise ValueError(f'the backend is "cpu" or "cuda", got {name!r}')
    if name != "cpu":
        require(name)
    return name


_console_handler = None


def _restore_interrupts():
    """Let Ctrl-C raise KeyboardInterrupt again. Julia has replaced the handler and blocked the signal."""
    global _console_handler
    if threading.current_thread() is not threading.main_thread():
        return
    handler = signal.getsignal(signal.SIGINT)
    if handler is not None:
        signal.signal(signal.SIGINT, handler)
    if os.name == "posix":
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {signal.SIGINT})
        return
    if _console_handler is not None:
        return

    import ctypes
    from ctypes import wintypes

    def interrupted(event):
        if event != 0:  # anything but Ctrl-C goes to the next handler
            return False
        signal.raise_signal(signal.SIGINT)
        return True

    # Windows calls the handler installed last first. The reference keeps it alive.
    _console_handler = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)(interrupted)
    ctypes.windll.kernel32.SetConsoleCtrlHandler(_console_handler, True)


# --------------------------------------------------------------------------------------
# Values for Julia


class Text:
    """A text that stays a String in Julia, where other strings become Symbols."""

    def __init__(self, value):
        self.value = str(value)


class Rows:
    """An array whose rows become tuples in Julia: points, or the vertices of elements."""

    def __init__(self, array):
        self.array = array


class Table:
    """A dictionary that stays one in Julia, where other dictionaries become NamedTuples."""

    def __init__(self, items):
        self.items = list(items.items())


class Function:
    """A Python function for Julia, and what it returns: "vector", "number", "name", "models" or "objective"."""

    def __init__(self, call, returns):
        self.call = call
        self.name = getattr(call, "__name__", type(call).__name__)
        self.returns = returns


def from_julia(value):
    """Whether a value belongs to `juliacall`, such as a function written in Julia."""
    juliacall = sys.modules.get("juliacall")
    return juliacall is not None and isinstance(value, juliacall.AnyValue)


def function(value, returns, name):
    """A function as an argument. One that is written in Julia stays as it is."""
    if value is None or from_julia(value):
        return value
    if not callable(value):
        raise TypeError(f"{name} has to be a function, got {value!r}")
    return Function(value, returns)


def vector(value, name):
    """Three numbers, a function of the position that returns them, or the state of a magnet."""
    return function(value, "vector", name) if callable(value) else point(value, name)


def point(value, name="point"):
    """A position: a number stays one, and a sequence becomes a tuple."""
    if value is None or isinstance(value, str) or np.ndim(value) == 0:
        return value
    if np.ndim(value) != 1:
        raise ValueError(f"{name} needs one number for each axis, got an array of the shape {np.shape(value)}")
    return tuple(np.asarray(value).tolist())


def corners(value, name="box"):
    """Two opposite corners, as in `box=((x0, y0), (x1, y1))`."""
    if value is None:
        return None
    if len(value) != 2:
        raise ValueError(f"{name} needs two opposite corners, got {len(value)} values")
    return tuple(point(corner, name) for corner in value)


def ball(value, name="sphere"):
    """A centre and a radius, as in `sphere=((x, y, z), r)`."""
    if value is None:
        return None
    if len(value) != 2:
        raise ValueError(f"{name} needs a centre and a radius, got {len(value)} values")
    return (point(value[0], name), value[1])


def numbers(value):
    """A list of numbers, such as wavelengths. A single number becomes a list of one."""
    return None if value is None else np.atleast_1d(np.asarray(value))


def rows(value, name, widths=(2, 3)):
    """Points or vertices, one in each row."""
    array = np.asarray(value)
    if array.ndim != 2 or array.shape[1] not in widths:
        expected = " or ".join(f"(n, {w})" for w in widths)
        raise ValueError(f"{name} needs an array of the shape {expected}, got {array.shape}")
    return Rows(array)


def several(value):
    """The items of a sequence as a tuple. A single object becomes a tuple of one."""
    return (value,) if isinstance(value, JuliaObject) else tuple(value)


def several_or_none(value):
    return None if value is None else several(value)


def encode(value):
    """Reduce a value to the types that the bridge knows."""
    if isinstance(value, Held):
        return value._jl
    if isinstance(value, Table):
        return _encoded_table(value)
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (bool, int, float, complex, str, Text, Function)) or from_julia(value):
        return value
    if isinstance(value, Rows):
        return Rows(_native(value.array))
    if isinstance(value, np.ndarray):
        return _native(value) if value.ndim else value.item()
    if isinstance(value, tuple):
        return tuple(encode(v) for v in value)
    if isinstance(value, (list, range)):
        return [encode(v) for v in value]
    if isinstance(value, Mapping):
        return {str(k): encode(v) for k, v in value.items()}
    if callable(value):
        raise TypeError(f"a function or class is not accepted here, got {value!r}")
    raise TypeError(f"cannot pass an object of the type {type(value).__name__} to MagnetoPhotonic.jl")


def _encoded_table(table):
    copy = Table({})
    copy.items = [(encode(k), encode(v)) for k, v in table.items]
    return copy


def _native(array):
    if array.dtype.kind not in "biufc":
        raise TypeError(f"an array of numbers is needed, got one of the type {array.dtype}")
    return np.ascontiguousarray(array, dtype=array.dtype.newbyteorder("="))


# --------------------------------------------------------------------------------------
# Calls


class _Request:
    """The name and the arguments of a call. As an object of Python it reaches the bridge unchanged."""

    def __init__(self, name, args, kwargs):
        self.name = name
        self.args = encode(tuple(args))
        self.kwargs = encode({k: v for k, v in kwargs.items() if v is not None})


def hold(name, *args, **kwargs):
    """Call a function or constructor of MagnetoPhotonic.jl and keep its result in Julia."""
    request = _Request(name, args, kwargs)
    value, found = run(bridge().hold, request)
    warn(found)
    return value


def evaluate(name, *args, **kwargs):
    """Call a function of MagnetoPhotonic.jl and return its result as Python values."""
    request = _Request(name, args, kwargs)
    value, found = run(bridge().evaluate, request)
    warn(found)
    return value


def compute(name, *args, backend, **kwargs):
    """Like `evaluate`, for a function that runs on the processor or a card."""
    value, found = run(bridge().compute, _Request(name, args, kwargs), check_backend(backend))
    warn(found)
    return value


def run(function, *args):
    """Call a function of the bridge and turn a Julia error into the matching Python exception."""
    from juliacall import JuliaError

    try:
        return function(*args)
    except JuliaError as error:
        kind, message = bridge().explain(error.exception)
    if kind == "interrupt":
        raise KeyboardInterrupt
    raise {"value": ValueError, "type": TypeError, "memory": MemoryError}.get(kind, MagnetoPhotonicError)(message)


def warn(messages):
    """Issue the warnings of Julia at the line of the user's code."""
    package = os.path.dirname(__file__)
    level, frame = 2, sys._getframe(1)
    while frame.f_back is not None and os.path.dirname(frame.f_code.co_filename) == package:
        level, frame = level + 1, frame.f_back
    for message in messages:
        warnings.warn(str(message), MagnetoPhotonicWarning, stacklevel=level)


# --------------------------------------------------------------------------------------
# Objects and results


class Held:
    """Something that lives in Julia under the handle `_jl`."""

    _jl = None

    def _describe(self):
        return bridge().describe(self._jl)


class JuliaObject(Held):
    """An object of MagnetoPhotonic.jl. Its class has the name of the Julia constructor that creates it."""

    #: Names that differ between the two languages, because `from` is reserved in Python.
    _renamed = {"start": "from", "stop": "to"}

    def __init_subclass__(cls):
        if cls.__module__.startswith(__package__ + "."):
            cls._constructor = cls.__name__  # a class derived by a user keeps this one

    def _create(self, *args, **kwargs):
        self._given = (args, {k: v for k, v in kwargs.items() if v is not None})
        self._jl = hold(self._constructor, *args, **{self._renamed.get(k, k): v for k, v in kwargs.items()})

    @classmethod
    def _wrap(cls, handle):
        """The Python object for a result of Julia, whose class is the subclass with the name of the Julia type."""
        name = bridge().kind(handle)
        found = next(c for c in cls.__subclasses__() if c.__name__ == name)
        item = found.__new__(found)
        item._jl, item._given = handle, ((), {})
        return item

    def __repr__(self):
        args, kwargs = self._given
        parts = [_brief(a) for a in args] + [f"{k}={_brief(v)}" for k, v in kwargs.items()]
        return f"{type(self).__name__}({', '.join(parts)})"


def _brief(value):
    if isinstance(value, Text):
        return repr(value.value)
    if isinstance(value, Function):
        return f"<function {value.name}>"
    if isinstance(value, Rows):
        value = value.array
    if isinstance(value, np.ndarray) and value.size > 6:
        return f"<array of the shape {value.shape}>"
    if isinstance(value, np.ndarray):
        return repr(value.tolist())
    return repr(value)


class Record(Mapping):
    """Named values, such as the results of a monitor. `r.flux` and `r["flux"]` are the same."""

    def __init__(self, values):
        object.__setattr__(self, "_values", dict(values))

    @classmethod
    def _build(cls, names, values):
        return cls(zip(names, values))

    def __getitem__(self, name):
        return self._values[name]

    def __getattr__(self, name):
        try:
            return object.__getattribute__(self, "_values")[name]
        except KeyError:
            raise AttributeError(f"there is no {name!r} here, only {', '.join(self._values)}") from None

    def __setattr__(self, name, value):
        raise AttributeError("results cannot be changed; copy the array instead")

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)

    def __dir__(self):
        return [*super().__dir__(), *self._values]

    def __repr__(self):
        return f"Record({', '.join(f'{k}={_brief(v)}' for k, v in self._values.items())})"


class _Unavailable:
    """In the place of a result that cannot be used. Any access raises an error."""

    def __init__(self, message):
        object.__setattr__(self, "_message", message)

    def __getattr__(self, name):
        raise ValueError(self._message)

    def __getitem__(self, name):
        raise ValueError(self._message)
