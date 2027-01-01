"""Every public name of the Julia package is available in Python, or there is a reason why it is not."""

import inspect
from pathlib import Path

import pytest

import magnetophotonic as mp

#: Julia functions that are methods in Python, since their first argument is the object on which they act.
METHODS = {
    "add!": ["Scene.add"],
    "evolve!": ["MagneticState.evolve", "SpinState.evolve"],
    "fields": ["Workspace.fields", "MagneticState.fields", "SpinState.fields"],
    "load_checkpoint!": ["Workspace.load_checkpoint", "MagneticState.load_checkpoint", "SpinState.load_checkpoint"],
    "magnetic_state": ["Workspace.magnetic_state"],
    "results": ["Workspace.results"],
    "roofline_report": ["Workspace.roofline_report"],
    "save_checkpoint": ["Workspace.save_checkpoint", "MagneticState.save_checkpoint", "SpinState.save_checkpoint"],
    "solve!": ["Workspace.solve"],
    "step!": ["Workspace.step"],
    "step_work": ["Workspace.step_work"],
}

ABSENT = {
    "design_gradient": "requires objectives as input, which follow in the next stage",
    "set_initial_field!": "requires functions as input, which follow in the next stage",
    "mpi_ranks": "runs on several processes start from a Julia script",
    "PrecisionPolicy": "the abstract type of Float64Precision and MixedPrecision, which Python accepts by name as well",
}

#: Keywords of Julia functions that Python does not have, with the reason.
ABSENT_KEYWORDS = {
    "discretize": {"ranks", "split"},           # of runs on several processes
    "resume_from": {"ranks", "split"},
    "evolve!": {"power"},                       # a function of the time, which follows in the next stage
    "roofline_report": {"io"},                  # Python returns the text
    "stream_bandwidth": set(),
}

CLASSES_ELSEWHERE = {"RooflineReport"}          # has no constructor for users


def exported(reference):
    names = reference("[String(n) for n in names(MP) if Base.isexported(MP, n) && n != :MagnetoPhotonic]")
    return {str(n) for n in names}


def find(path):
    item = mp
    for name in path.split("."):
        item = getattr(item, name)
    return item


def test_every_exported_name(reference):
    names = exported(reference)
    same = names & set(mp.__all__)
    assert names - same == METHODS.keys() | ABSENT.keys()
    assert not same & (METHODS.keys() | ABSENT.keys())
    for paths in METHODS.values():
        for path in paths:
            assert callable(find(path)) and inspect.getdoc(find(path)), path


def test_additional_names(reference):
    """Names without a counterpart in Julia are few and intended."""
    assert set(mp.__all__) - exported(reference) == {"MagnetoPhotonicError", "MagnetoPhotonicWarning", "Record", "Workspace"}
    assert len(mp.__all__) == len(set(mp.__all__))


def test_every_name_has_a_description(reference):
    for name in mp.__all__:
        assert name == "vacuum" or inspect.getdoc(getattr(mp, name)), name


FUNCTIONS = {
    **{name: [name] for name in mp.__all__ if inspect.isfunction(getattr(mp, name, None) if name != "vacuum" else None)},
    **METHODS,
}


@pytest.mark.parametrize("name", FUNCTIONS)
def test_same_keywords_of_functions(reference, name):
    theirs = {k for k in map(str, reference("keywords")(name)) if not k.endswith("...")}
    theirs -= {"count", "near", "least"} if name == "guided_modes" else set()     # of an internal method
    theirs |= {"degree", "film", "save"} if name == "generate_mesh" else set()    # passed on as `kw...`
    ours = set()
    for path in FUNCTIONS[name]:
        ours |= {k for k, p in inspect.signature(find(path)).parameters.items() if p.default is not p.empty or p.kind is p.KEYWORD_ONLY}
    renamed = {"start": "from", "stop": "to"}
    ours = {renamed.get(k, k) for k in ours}
    positional = {"stream_bandwidth": {"backend", "dtype"}, "generate_mesh": {"options"}, "step!": {"count"},
                  "permittivity": {"magnetization"}, "cosine_bend": set(), "circular_bend": set()}.get(name, set())
    assert ours - positional == theirs - ABSENT_KEYWORDS.get(name, set())


def test_guide_lists_what_is_absent():
    guide = (Path(__file__).resolve().parents[2] / "docs/src/python.md").read_text(encoding="utf-8")
    for name in ABSENT:
        assert f"`{name}`" in guide, name
