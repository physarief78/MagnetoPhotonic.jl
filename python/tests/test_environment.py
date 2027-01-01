"""The choice of the Julia program and of the environment, without installing anything."""

import pytest

from magnetophotonic import _environment as env


@pytest.fixture
def depot(tmp_path, monkeypatch):
    monkeypatch.setenv("JULIA_DEPOT_PATH", str(tmp_path))
    monkeypatch.delenv("PYTHON_JULIACALL_EXE", raising=False)
    monkeypatch.delenv("PYTHON_JULIACALL_PROJECT", raising=False)
    return tmp_path


def test_given_environment(depot, monkeypatch):
    monkeypatch.setenv("PYTHON_JULIACALL_EXE", "julia")
    with pytest.raises(ValueError, match="set together"):
        env.locate()
    monkeypatch.setenv("PYTHON_JULIACALL_PROJECT", "folder")
    assert env.locate() == ("julia", "folder")


def test_prepared_once(depot, monkeypatch):
    calls = []
    program = depot / "julia"
    program.touch()

    def prepare():
        calls.append(1)
        folder = env._folder()
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "julia.txt").write_text(str(program), encoding="utf-8")
        return str(program)

    monkeypatch.setattr(env, "prepare", prepare)
    expected = (str(program), str(env._folder()))
    assert env.locate() == env.locate() == expected and len(calls) == 1
    assert env._folder().parent == depot / "environments"
    env.forget()
    assert env.locate() == expected and len(calls) == 2
    program.unlink()  # Julia has been replaced by another version
    env.locate()
    assert len(calls) == 3


def test_clone_and_release_have_their_own_environments(depot, monkeypatch):
    assert (env.checkout() / "src" / "MagnetoPhotonic.jl").is_file()
    clone = env._folder()
    monkeypatch.setattr(env, "checkout", lambda: None)
    assert env._folder() != clone


def test_failed_installation(depot, monkeypatch):
    from juliapkg import find_julia

    monkeypatch.setattr(find_julia, "find_julia", lambda *a, **k: ("python", None))
    monkeypatch.setattr(env.subprocess, "run", lambda *a, **k: type("Result", (), {"returncode": 1}))
    with pytest.raises(RuntimeError, match="python -m magnetophotonic"):
        env.prepare()
    assert env._prepared(env._folder()) is None
