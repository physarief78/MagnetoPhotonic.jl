"""Simulation of light in nanostructures and magnetic media: the Python interface of MagnetoPhotonic.jl.

A simulation consists of a `Scene` with shapes, a `MaxwellModel` with its equations, sources, boundaries and monitors,
and the settings of a solver. `discretize` combines them into a `Workspace`, and `Workspace.solve` returns the results
as NumPy arrays. All quantities are in SI units.

Julia runs in the background. It starts when the first object is created, which takes some seconds.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("magnetophotonic")
except PackageNotFoundError:  # a source folder that is not installed
    __version__ = "unknown"

from . import (  # noqa: E402
    boundaries, checkpoints, design, geometry, magnets, materials, meshes, model, monitors, solvers, sources, workspace,
)
from ._julia import MagnetoPhotonicError, MagnetoPhotonicWarning, Record
from .boundaries import *  # noqa: F403
from .checkpoints import *  # noqa: F403
from .design import *  # noqa: F403
from .geometry import *  # noqa: F403
from .magnets import *  # noqa: F403
from .materials import *  # noqa: F403
from .meshes import *  # noqa: F403
from .model import *  # noqa: F403
from .monitors import *  # noqa: F403
from .solvers import *  # noqa: F403
from .sources import *  # noqa: F403
from .workspace import *  # noqa: F403

__all__ = ["MagnetoPhotonicError", "MagnetoPhotonicWarning", "Record", "vacuum"]
for _module in (materials, geometry, model, magnets, sources, boundaries, monitors, meshes, solvers, workspace,
                checkpoints, design):
    __all__ += _module.__all__
del _module


def __getattr__(name):
    """`vacuum` is created on first use, because this starts Julia."""
    if name == "vacuum":
        globals()["vacuum"] = Medium("vacuum")  # noqa: F405
        return globals()["vacuum"]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted({*globals(), *__all__})
