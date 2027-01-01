"""`python -m magnetophotonic` prepares Julia if necessary and describes the installation.

With `--update`, the installation of the Julia packages is repeated first.
"""

import argparse
import platform

from . import __version__, _environment
from ._julia import bridge


def main():
    parser = argparse.ArgumentParser(prog="python -m magnetophotonic", description=__doc__.splitlines()[0])
    parser.add_argument("--update", action="store_true", help="repeat the installation of the Julia packages")
    if parser.parse_args().update:
        _environment.forget()
    program, project = _environment.locate()
    julia, package, threads = bridge().versions()
    print(f"magnetophotonic      {__version__}")
    print(f"MagnetoPhotonic.jl   {package}")
    print(f"Python               {platform.python_version()}")
    print(f"Julia                {julia} with {threads} threads, {program}")
    print(f"Julia environment    {project}")


main()
