"""`python -m magnetophotonic` prepares Julia if necessary and describes the installation."""

import argparse
import platform

from . import __version__, _environment
from ._julia import OPTIONAL, bridge


def main():
    parser = argparse.ArgumentParser(
        prog="python -m magnetophotonic",
        description="Prepare Julia if necessary, and describe the installation.")
    parser.add_argument("--update", action="store_true", help="repeat the installation of MagnetoPhotonic.jl")
    parser.add_argument("--add", nargs="+", choices=sorted(OPTIONAL), default=[], metavar="PACKAGE",
                        help="install optional Julia packages: cuda for NVIDIA cards, gmsh for automatic meshes, "
                             "hdf5 for restart files")
    given = parser.parse_args()
    if given.update:
        _environment.forget()
    program, project = _environment.locate()
    if given.add:
        _environment.add([OPTIONAL[name][0] for name in given.add])
    julia, package, threads = bridge().versions()
    print(f"magnetophotonic      {__version__}")
    print(f"MagnetoPhotonic.jl   {package}")
    print(f"Python               {platform.python_version()}")
    print(f"Julia                {julia} with {threads} threads, {program}")
    print(f"Julia environment    {project}")
    for name, (julia_name, _) in OPTIONAL.items():
        print(f"{name:<20} {'installed' if bridge().is_available(julia_name) else 'not installed'}")


main()
