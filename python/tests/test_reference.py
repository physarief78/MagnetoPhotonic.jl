"""The page with the reference of the Python package agrees with its docstrings."""

import runpy
from pathlib import Path

import magnetophotonic as mp

DOCS = Path(__file__).resolve().parents[2] / "docs"


def test_reference_is_up_to_date():
    script = runpy.run_path(str(DOCS / "python_reference.py"))
    text = script["page"]()
    assert script["PAGE"].read_text(encoding="utf-8") == text, "run `python docs/python_reference.py`"
    assert all(f"### `{name}`\n" in text for name in mp.__all__)
    headings = [line for line in text.splitlines() if line.startswith("#")]
    assert len(headings) == len(set(headings))
