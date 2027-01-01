"""The Julia program and the Julia environment behind the Python package. Both are prepared once, on first use.

`juliacall` could prepare an environment itself. It then accepts Julia 1.12 or later only if Python contains
OpenSSL 3.5, which many installations of Python do not. That rule protects network connections that Python and Julia
open in the same process. Here, the downloads take place in a process of their own, so the rule is not required.
"""

import hashlib
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

from . import __version__

JULIA = "^1.12"
SOURCE = ("https://github.com/physarief78/MagnetoPhotonic.jl", "v1-dev")

PREPARE = """
using Pkg
source, revision, pythoncall = ARGS
Pkg.OFFLINE_MODE[] || Pkg.Registry.update()
Pkg.add(PackageSpec(name = "PythonCall", uuid = "6099a3de-0909-46bc-b1f4-468b9a2dfc0d", version = pythoncall))
isempty(revision) ? Pkg.develop(path = source) : Pkg.add(url = source, rev = revision)
"""


def locate():
    """The Julia program and the environment. Two environment variables of `juliacall` take precedence."""
    given = [os.environ.get(name) for name in ("PYTHON_JULIACALL_EXE", "PYTHON_JULIACALL_PROJECT")]
    if all(given):
        return tuple(given)
    if any(given):
        raise ValueError("PYTHON_JULIACALL_EXE and PYTHON_JULIACALL_PROJECT have to be set together")
    folder = _folder()
    program = _prepared(folder)
    return (program or prepare()), str(folder)


def prepare():
    """Install the Julia packages into the environment, and return the Julia program."""
    from filelock import FileLock
    from juliapkg.compat import Compat
    from juliapkg.find_julia import find_julia
    from juliapkg.state import STATE

    folder = _folder()
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(folder / "prepare.lock"):
        program = _prepared(folder)
        if program:  # another process was faster
            return program
        print(f"magnetophotonic: preparing Julia in {folder}. This happens once and takes some minutes.",
              file=sys.stderr, flush=True)
        program, _ = find_julia(Compat.parse(JULIA), prefix=STATE["install"], install=True)
        source, revision = (str(checkout()), "") if checkout() else SOURCE
        command = [program, "--startup-file=no", f"--project={folder}", "-e", PREPARE, source, revision, version("juliacall")]
        settings = {**os.environ, "JULIA_CONDAPKG_BACKEND": "Null", "JULIA_PYTHONCALL_EXE": sys.executable}
        if subprocess.run(command, env=settings).returncode != 0:
            raise RuntimeError("Julia could not install MagnetoPhotonic.jl. The command `python -m magnetophotonic` "
                               "repeats the installation and prints the reason.")
        (folder / "julia.txt").write_text(str(program), encoding="utf-8")
    return str(program)


def forget():
    """Let the next start repeat the installation."""
    (_folder() / "julia.txt").unlink(missing_ok=True)


def checkout():
    """The clone of the repository in which this file lies, whose Julia code is then used, or None."""
    root = Path(__file__).resolve().parents[3]
    project = root / "Project.toml"
    return root if project.is_file() and 'name = "MagnetoPhotonic"' in project.read_text(encoding="utf-8") else None


def _folder():
    """One environment for each version of the package, of `juliacall` and of the source."""
    depot = os.environ.get("JULIA_DEPOT_PATH", "").split(os.pathsep)[0] or Path.home() / ".julia"
    source = hashlib.sha256(str(checkout() or SOURCE).encode()).hexdigest()[:8]
    return Path(depot) / "environments" / f"magnetophotonic-{__version__}-{version('juliacall')}-{source}"


def _prepared(folder):
    """The Julia program of an environment that is ready, or None."""
    note = folder / "julia.txt"
    program = note.read_text(encoding="utf-8") if note.is_file() else ""
    return program if program and Path(program).is_file() else None
