"""The code of the guide and of the README runs and returns the numbers printed there."""

import re
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("path", ["docs/src/python.md", "python/README.md"])
def test_first_simulation(path, capsys):
    text = (ROOT / path).read_text(encoding="utf-8")
    code = re.search(r"```python\n(import numpy.*?)```", text, re.S).group(1)
    *lines, last = code.strip().splitlines()
    expression, expected = last.split("#")
    names = {}
    exec("\n".join(lines), names)
    assert np.round(eval(expression, names), 4).tolist() == eval(expected, {"array": np.array}).tolist()
    assert "YeeFDTD 1D" in capsys.readouterr().out


def test_versions_agree():
    """Both packages are released together and carry the same version."""
    julia = re.search(r'^version = "(.*)"', (ROOT / "Project.toml").read_text(encoding="utf-8"), re.M).group(1)
    python = re.search(r'^version = "(.*)"', (ROOT / "python/pyproject.toml").read_text(encoding="utf-8"), re.M).group(1)
    assert julia.replace("-rc", "rc") == python
