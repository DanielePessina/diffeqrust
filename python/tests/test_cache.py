"""Compiled code in the folder that the user names: found again, never for another model, and nowhere without a folder."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from diffeqrust import Model, cache
from diffeqrust.compile import functions, ways

TIMES = np.linspace(0, 3, 7)


def decay(folder=None, rate=0.3, **more):
    return Model(lambda t, y, p: {"a": -rate * p.k * y["a"] + np.exp(-y["a"])}, {"a": 1.0}, {"k": 2.0}, compilation_cache=folder, **more)


def solved(*given, **more):
    """In a model that finds nothing in memory."""
    cache.recent.clear()
    r = decay(*given, **more).solve(TIMES, sensitivities=True)
    return np.append(r.y.a, r.sensitivities.y.a.k)


def files(folder):
    return {file.name: file.stat().st_ino for file in folder.iterdir()}


@pytest.fixture
def made(monkeypatch):
    """One entry for each function that was compiled."""
    made, by_loops, by_formulas = [], functions.Machine.__init__, functions.Machine.of_formulas
    monkeypatch.setattr(functions.Machine, "__init__", lambda *given, **more: made.append(1) or by_loops(*given, **more))
    monkeypatch.setattr(functions.Machine, "of_formulas", lambda *given: made.append(1) or by_formulas(*given))
    return made


@pytest.mark.parametrize("small", [ways.SMALL, 0], ids=["formulas", "notes"])
def test_the_second_time_it_is_loaded_and_gives_the_same_bits(tmp_path, made, monkeypatch, small):
    monkeypatch.setattr(ways, "SMALL", small)
    folder = tmp_path / "compiled" / "decay"  # Neither of them is there yet.
    first, saved = solved(folder), files(folder)
    assert made and saved
    made.clear()
    np.testing.assert_array_equal(solved(str(folder)), first)
    assert not made and files(folder) == saved


def test_another_session_finds_it(tmp_path):
    program = "import sys, test_cache as t; from diffeqrust.compile.machine import Machine; t.decay(sys.argv[1]).solve(t.TIMES)"
    for seed in "12":
        subprocess.run([sys.executable, "-c", program, tmp_path / "saved"], cwd=Path(__file__).parent, env=os.environ | {"PYTHONHASHSEED": seed}, check=True)
        found = files(tmp_path / "saved")
        assert found == (first := found if seed == "1" else first)


@pytest.mark.parametrize("other", [dict(rate=0.30000000000000004), dict(rate=0.31), dict(compile="quick")])
def test_another_model_or_option_is_compiled(tmp_path, made, other):
    solved(tmp_path)
    made.clear()
    solved(tmp_path, **other)
    assert made


def test_code_in_memory_is_saved_too(tmp_path, made):
    """Models share it, also those with another folder or none."""
    decay().solve(TIMES, sensitivities=True)
    made.clear()
    for name in ("one", "two"):
        decay(tmp_path / name).solve(TIMES, sensitivities=True)
    assert not made and files(tmp_path / "one").keys() == files(tmp_path / "two").keys()
    solved(tmp_path / "one")
    assert not made


def test_nothing_is_saved_without_a_folder(tmp_path, monkeypatch):
    for name in ("HOME", "XDG_CACHE_HOME", "DIFFEQRUST_CACHE"):
        monkeypatch.setenv(name, str(tmp_path))
    monkeypatch.chdir(tmp_path)
    solved()
    assert not files(tmp_path)


def test_a_relative_folder_stays_where_it_was(tmp_path, monkeypatch):
    """Code is compiled later than the model is made."""
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path)
    model = decay("compiled")
    before = files(tmp_path / "compiled")
    monkeypatch.chdir("elsewhere")
    model.solve(TIMES, sensitivities=True)
    assert files(tmp_path / "compiled").keys() > before.keys() and not files(tmp_path / "elsewhere")
    monkeypatch.setenv("HOME", str(tmp_path))
    decay("~/home")
    assert files(tmp_path / "home")


@pytest.mark.parametrize("wrong", ["", True, False, 3, b"compiled"])
def test_what_is_no_folder(wrong):
    with pytest.raises(ValueError, match="compilation_cache is a folder"):
        decay(wrong)


def test_a_damaged_file_is_compiled_again_and_replaced(tmp_path, made):
    right = solved(tmp_path)
    for file in tmp_path.iterdir():
        file.write_bytes(file.read_bytes()[:-20])
    np.testing.assert_array_equal(solved(tmp_path), right)
    made.clear()
    np.testing.assert_array_equal(solved(tmp_path), right)
    assert not made


@pytest.mark.skipif(os.getuid() == 0, reason="root writes everywhere")
def test_a_folder_that_cannot_be_written_to(tmp_path, made):
    """It is an error only if something has to be saved."""
    right = solved(tmp_path)
    tmp_path.chmod(0o500)
    made.clear()
    try:
        np.testing.assert_array_equal(solved(tmp_path), right)
        assert not made
        with pytest.raises(PermissionError, match=f"cannot save compiled code in {tmp_path}"):
            decay(tmp_path, rate=0.5)
        with pytest.raises(PermissionError, match=str(tmp_path / "below")):
            decay(tmp_path / "below")
    finally:
        tmp_path.chmod(0o700)


def test_a_file_in_its_place(tmp_path):
    (tmp_path / "file").write_text("")
    with pytest.raises(FileExistsError, match=str(tmp_path / "file")):
        decay(tmp_path / "file")


def test_a_folder_of_someone_else(tmp_path, monkeypatch):
    me = os.getuid()
    monkeypatch.setattr(os, "getuid", lambda: me + 1)
    with pytest.raises(PermissionError, match=f"{tmp_path} belongs to another user"):
        decay(tmp_path)
