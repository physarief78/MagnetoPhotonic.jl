"""Restart files in the format HDF5, which contain everything that a run or a magnet requires to continue."""

import os

from ._julia import Text, evaluate, hold, require

__all__ = ["checkpoint_info", "load_checkpoint"]


class Saved:
    """Writing an object to a restart file, and reading it back."""

    def save_checkpoint(self, path, *, metadata=None):
        """Write the present state to a restart file (HDF5), and return its full path.

        An existing file is replaced only after the new one is complete. `metadata` is a dict of texts, numbers,
        truth values or arrays of numbers, which `checkpoint_info` returns.
        """
        require("hdf5")
        if metadata is not None:
            metadata = {k: Text(v) if isinstance(v, str) else v for k, v in metadata.items()}
        return evaluate("save_checkpoint", file(path), self, metadata=metadata)

    def load_checkpoint(self, path, *, check_model=None):
        """Replace the present state by that of a restart file.

        By default, the file has to belong to the same model, precision and grid or mesh. The processor and a graphics
        card can exchange files. `check_model=False` omits the comparison of the model.
        """
        require("hdf5")
        hold("load_checkpoint!", self, file(path), check_model=check_model)


def file(path):
    """The path of a file as a text."""
    return Text(os.fspath(path))


def load_checkpoint(path):
    """Read the `MagneticState` or `SpinState` that `save_checkpoint` has written.

    For the file of a run, use `resume_from` or `Workspace.load_checkpoint`.
    """
    from . import magnets

    require("hdf5")
    return magnets._State._wrap(hold("load_checkpoint", file(path)))


def checkpoint_info(path):
    """Describe a restart file without reading its fields, as a `Record`.

    It contains, among others, the kind of the solver, the versions, the precision, the number of steps, the time (s),
    the terms and monitors, and the `metadata` given to `save_checkpoint`.
    """
    require("hdf5")
    return evaluate("checkpoint_info", file(path))
