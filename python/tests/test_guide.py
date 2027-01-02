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


def test_all_code_of_the_guide(tmp_path, monkeypatch, capsys, gmsh, hdf5):
    """The examples run in their order, each with the names that the previous ones have defined."""
    from magnetophotonic._julia import bridge, require

    monkeypatch.chdir(tmp_path)
    text = (ROOT / "docs/src/python.md").read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(.*?)```", text, re.S)
    assert len(blocks) == 10
    names = {}
    for block in blocks:
        if 'backend="cuda"' in block:
            try:
                require("cuda")
                bridge().backend("cuda")
            except Exception:                   # without a card
                continue
        exec(block, names)
        if "generate_mesh" in block:
            names |= {"points": names["mesh"].points, "triangles": names["mesh"].elements}
    assert names["dark"].m_TM[0] > 0 > names["dark"].m_TM[-1]       # the film of the guide switches
    assert names["r"].magnet.t[-1] > 79e-15 and (tmp_path / "disk.msh").exists()
    assert names["heated"].Te.max() > 1000 and names["design"].gradient.radius != 0
    capsys.readouterr()


def test_versions_agree():
    """Both packages are released together and carry the same version."""
    julia = re.search(r'^version = "(.*)"', (ROOT / "Project.toml").read_text(encoding="utf-8"), re.M).group(1)
    python = re.search(r'^version = "(.*)"', (ROOT / "python/pyproject.toml").read_text(encoding="utf-8"), re.M).group(1)
    assert julia.replace("-rc", "rc") == python
