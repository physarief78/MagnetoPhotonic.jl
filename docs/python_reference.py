"""Writes `src/python_reference.md`, the reference of the Python package, from its docstrings.

    python docs/python_reference.py

Run it after every change of a docstring or a signature. The Python tests compare the file with the package. Julia is not
required.
"""

import inspect
import re
from pathlib import Path

import magnetophotonic as mp

PAGE = Path(__file__).with_name("src") / "python_reference.md"

INTRODUCTION = """\
# Python reference

This page lists the classes and functions of the Python package `magnetophotonic`, which is described in [Python](@ref). In an interactive session,
`help(mp.FluxSpectrum)` shows the same text. All quantities are in SI units. A parameter without a stated default that is marked as optional uses the
default of the Julia package.
"""

# Headings have to be unique on the whole site, because links refer to them.
SECTIONS = {
    "Media in Python": mp.materials,
    "Scenes and shapes in Python": mp.geometry,
    "Models and terms in Python": mp.model,
    "Light in Python": mp.sources,
    "Boundaries in Python": mp.boundaries,
    "Monitors in Python": mp.monitors,
    "Magnets in Python": mp.magnets,
    "Solver settings in Python": mp.solvers,
    "Meshes in Python": mp.meshes,
    "Runs in Python": mp.workspace,
    "Design gradients in Python": mp.design,
    "Restart files in Python": mp.checkpoints,
}
GENERAL = ["Record", "vacuum", "MagnetoPhotonicError", "MagnetoPhotonicWarning"]
VACUUM = "The medium of every point outside the shapes of a scene."


def page():
    """The text of the page."""
    parts = [INTRODUCTION]
    for title, module in SECTIONS.items():
        parts.append(f"## {title}\n")
        parts += [entry(name, getattr(mp, name)) for name in module.__all__]
    parts.append("## Results and errors in Python\n")
    parts += [f"### `{name}`\n\n{VACUUM}\n" if name == "vacuum" else entry(name, getattr(mp, name)) for name in GENERAL]
    return "\n".join(parts)


def entry(name, item):
    text = [f"### `{name}`\n"]
    if inspect.isclass(item):
        if "__init__" in vars(item) and name not in ("Workspace", "RooflineReport", "Record"):
            text.append(call(f"mp.{name}", item.__init__, bound=True))
        text.append(prose(inspect.getdoc(item)))
        for method, value in methods(item):
            if isinstance(value, property):
                text.append(f"`{name}.{method}` (attribute): {prose(inspect.getdoc(value))}")
            else:
                text += [call(f"{name}.{method}", value, bound=True), prose(inspect.getdoc(value))]
    else:
        text += [call(f"mp.{name}", item), prose(inspect.getdoc(item))]
    return "\n".join(text)


def methods(item):
    """The public methods and attributes of a class, those of its base classes in this package included."""
    found = {}
    for base in item.__mro__:
        if base.__module__.startswith("magnetophotonic"):
            for name, value in vars(base).items():
                if not name.startswith("_") and (callable(value) or isinstance(value, property)) and inspect.getdoc(value):
                    found.setdefault(name, value)
    return found.items()


def call(name, function, bound=False):
    """A block of code with the signature, broken into lines if it is long."""
    given, star = [], False
    for p in list(inspect.signature(function).parameters.values())[bound:]:
        if p.kind is p.KEYWORD_ONLY and not star:
            given.append("*")
        star = star or p.kind in (p.KEYWORD_ONLY, p.VAR_POSITIONAL)
        given.append(str(p))
    line = f"{name}({', '.join(given)})"
    if len(line) > 110:
        rows = [""]
        for argument in given:
            if len(rows[-1]) + len(argument) > 100:
                rows.append("")
            rows[-1] += argument + ", "
        line = f"{name}(\n" + "\n".join("    " + row.strip() for row in rows).rstrip(",") + "\n)"
    return f"```python\n{line}\n```\n"


def prose(text):
    """Markdown of a docstring. The parameters become a list."""
    description, *sections = re.split(r"(?m)^(Parameters|Returns)\n-+\n", text)
    result = [escape(description.strip()) + "\n"]
    for title, body in zip(sections[::2], sections[1::2]):
        result.append(f"{title}:\n")
        items = re.split(r"(?m)^(?=\S)", body.strip())
        result.append("\n".join(parameter(item) for item in items if item.strip()) + "\n")
    return "\n".join(result)


def parameter(item):
    head, *lines = item.strip().split("\n")
    name, _, kind = head.partition(" : ")
    names = ", ".join(f"`{n.strip()}`" for n in name.split(","))
    details = escape(" ".join(line.strip() for line in lines))
    return f"- {names}" + (f" ({escape(kind)})" if kind else "") + (f": {details}" if details else "")


def escape(text):
    """Keep signs that Markdown would interpret, outside code."""
    parts = re.split(r"(`[^`]*`)", text)
    return "".join(part if part.startswith("`") else re.sub(r"([*_$\[\]])", r"\\\1", part) for part in parts)


if __name__ == "__main__":
    PAGE.write_text(page(), encoding="utf-8", newline="\n")
    print(f"{PAGE}: {len(mp.__all__)} names")
