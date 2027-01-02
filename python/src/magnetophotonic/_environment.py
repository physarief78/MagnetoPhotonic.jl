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
SOURCE = ("https://github.com/physarief78/MagnetoPhotonic.jl", "v1.0.0-rc1")

PREPARE = """
using Pkg
source, revision, pythoncall = ARGS
Pkg.OFFLINE_MODE[] || Pkg.Registry.update()
Pkg.add(PackageSpec(name = "PythonCall", uuid = "6099a3de-0909-46bc-b1f4-468b9a2dfc0d", version = pythoncall))
isempty(revision) ? Pkg.develop(path = source) : Pkg.add(url = source, rev = revision)
"""

# Loading a package once completes its installation, such as the download of the libraries of CUDA.
ADD = """
using Pkg
Pkg.add(ARGS)
for name in ARGS
    @eval using $(Symbol(name))
end
using MagnetoPhotonic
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
        if not _julia(program, folder, PREPARE, source, revision, version("juliacall")):
            raise RuntimeError("Julia could not install MagnetoPhotonic.jl. The command `python -m magnetophotonic` "
                               "repeats the installation and prints the reason.")
        # Readers check this marker before taking the lock. Publish it in one step.
        marker = folder / "julia.tmp"
        marker.write_text(str(program), encoding="utf-8")
        marker.replace(folder / "julia.txt")
    return str(program)


def add(packages):
    """Install optional Julia packages, such as CUDA, into the environment."""
    if os.environ.get("PYTHON_JULIACALL_PROJECT"):
        raise RuntimeError("PYTHON_JULIACALL_PROJECT selects an environment of your own. "
                           f"Add {', '.join(packages)} to it in Julia, with `Pkg.add`.")
    from filelock import FileLock

    program, folder = locate()
    with FileLock(Path(folder) / "prepare.lock"):
        installed = _julia(program, folder, ADD, *packages)
    if not installed:
        raise RuntimeError(f"Julia could not install {', '.join(packages)}. The reason is printed above.")


def _julia(program, folder, code, *arguments):
    """Run Julia code in a process of its own, and return whether it succeeded."""
    settings = {**os.environ, "JULIA_CONDAPKG_BACKEND": "Null", "JULIA_PYTHONCALL_EXE": sys.executable}
    command = [program, "--startup-file=no", f"--project={folder}", "-e", code, *arguments]
    return subprocess.run(command, env=settings).returncode == 0


def forget():
    """Let the next start repeat the installation."""
    (_folder() / "julia.txt").unlink(missing_ok=True)


def checkout():
    """The clone of the repository in which this file lies, whose Julia code is then used, or None."""
    package = Path(__file__).resolve().parent
    if package.parent.name != "src" or package.parent.parent.name != "python":
        return None
    root = package.parent.parent.parent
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
    try:
        program = note.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    if not (folder / "Project.toml").is_file() or not (folder / "Manifest.toml").is_file():
        return None
    return program if program and Path(program).is_file() else None
