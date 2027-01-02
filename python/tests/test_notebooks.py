"""The code of the notebooks runs in the order of its cells, and reaches the results that the stored outputs show."""

import json
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).resolve().parents[1] / "notebooks"


def first_simulation(names):
    assert abs(names["reflectance"] - names["exact"](30e-9, names["wavelengths"])[0]).max() < 1e-4
    errors, spacings = np.array(names["errors"]), names["spacings"]
    assert np.polyfit(np.log(spacings), np.log(errors), 1)[0] == pytest.approx(2, abs=0.2)


def magnetic_switching(names):
    fluence, switched = names["fluence"], names["switched"]
    assert not switched[0] and switched[-1] and np.count_nonzero(np.diff(switched)) == 1
    first = np.argmax(switched)
    assert names["history"]["Tl"].max() < 540
    assert np.array_equal(np.ma.getmaskarray(names["valid"]), names["lattice"] > 540)
    shortest = names["valid"][:, 0]
    switched_short = np.flatnonzero((shortest < 0).filled(False))
    assert switched_short.size and switched_short[0] > 0
    assert names["short"] == pytest.approx(names["energies"][switched_short[0]] * names["THICKNESS"] / 10)
    step = np.diff(names["energies"])[0] * names["THICKNESS"] / 10
    assert fluence[first - 1] - step < names["short"] < fluence[first] + step       # with light, and from the map


def flat_lens(names):
    assert names["gain"](names["r"]) > 10
    assert names["brightness"](names["with_lens"]) / names["brightness"](names["without"]) > 10


CHECKS = [first_simulation, magnetic_switching, flat_lens]


@pytest.mark.parametrize("check", CHECKS, ids=lambda check: check.__name__)
def test_notebook(check, tmp_path, monkeypatch, capsys):
    matplotlib = pytest.importorskip("matplotlib")
    pytest.importorskip("scipy")
    matplotlib.use("Agg")
    monkeypatch.chdir(tmp_path)
    notebook = json.loads((FOLDER / f"{check.__name__}.ipynb").read_text(encoding="utf-8"))
    names = {"__name__": "__main__"}
    with matplotlib.rc_context():
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                exec(compile("".join(cell["source"]), cell["id"], "exec"), names)
    matplotlib.pyplot.close("all")
    check(names)


def test_stored_outputs():
    """Each notebook was stored after a complete run from its first to its last cell, without an error."""
    files = sorted(FOLDER.glob("*.ipynb"))
    assert [file.stem for file in files] == sorted(check.__name__ for check in CHECKS)
    for file in files:
        cells = [cell for cell in json.loads(file.read_text(encoding="utf-8"))["cells"] if cell["cell_type"] == "code"]
        assert [cell["execution_count"] for cell in cells] == list(range(1, len(cells) + 1))
        outputs = [output for cell in cells for output in cell["outputs"]]
        assert any("image/png" in output.get("data", {}) for output in outputs)
        assert all(output["output_type"] != "error" and output.get("name") != "stderr" for output in outputs)
