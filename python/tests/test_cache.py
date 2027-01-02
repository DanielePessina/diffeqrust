"""Compiled models on disk: found again, never for another model, and never in the way."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import diffeqrust
from diffeqrust import Model, cache
from diffeqrust.compile import ways


@pytest.fixture
def disk(tmp_path, monkeypatch):
    """A cache of its own, which keeps everything."""
    monkeypatch.setenv("DIFFEQRUST_CACHE", str(tmp_path / "saved"))
    monkeypatch.setattr(cache, "WORTH", 0.0)
    cache.loaded.clear()
    return tmp_path / "saved"


def decay(rate=0.3, **more):
    cache.recent.clear()  # These tests are about the files. Those of the code in memory are in test_memory.py.
    return Model(lambda t, y, p: {"a": -rate * p.k * y["a"] + np.exp(-y["a"])}, {"a": 1.0}, {"k": 2.0}, **more)


TIMES = np.linspace(0, 3, 7)


def test_the_second_time_it_is_loaded_and_gives_the_same_bits(disk):
    first = decay().solve(TIMES, sensitivities=True)
    saved = {file.name: file.stat().st_ino for file in disk.glob("*.code")}
    cache.loaded.clear()  # Two functions of one model can be equal, such as two that are zero.
    second = decay().solve(TIMES, sensitivities=True)
    assert len(cache.loaded) >= len(saved) > 0
    assert saved == {file.name: file.stat().st_ino for file in disk.glob("*.code")}  # Nothing was written again.
    assert np.array_equal(first.y.a, second.y.a) and np.array_equal(first.sensitivities.y.a.k, second.sensitivities.y.a.k)


def test_another_session_finds_it(disk):
    program = "import test_cache as t; from diffeqrust import cache; cache.WORTH = 0; t.decay().solve(t.TIMES); print(len(cache.loaded))"
    counts = [int(subprocess.run([sys.executable, "-c", program], cwd=Path(__file__).parent, env=os.environ | {"PYTHONHASHSEED": seed}, capture_output=True, text=True, check=True).stdout) for seed in "12"]
    assert counts[0] == 0 and counts[1] > 0


@pytest.mark.parametrize("other", [dict(rate=0.30000000000000004), dict(rate=0.31), dict(compile="quick")])
def test_another_model_or_option_is_compiled(disk, other):
    keys = {cache._key(m._inputs, m.f.formulas, m._levels[0]) for m in (decay(), decay(**other))}
    assert len(keys) == 2


def test_a_model_of_medium_size_without_loops_is_saved(disk, monkeypatch):
    """The size decides how it is compiled, and that is part of the key."""
    monkeypatch.setattr(ways, "SMALL", 0)
    right = decay().solve(TIMES).y.a
    assert list(disk.glob("*.code")) and not cache.loaded
    assert np.array_equal(decay().solve(TIMES).y.a, right) and cache.loaded


def test_a_damaged_file_is_compiled_again(disk):
    right = decay().solve(TIMES).y.a
    for file in disk.glob("*.code"):
        file.write_bytes(file.read_bytes()[:-20])
    assert np.array_equal(decay().solve(TIMES).y.a, right) and not cache.loaded


def test_off_and_a_folder_that_cannot_be_written(disk, monkeypatch, tmp_path):
    (tmp_path / "file").write_text("")
    for place in ("off", str(tmp_path / "file" / "below")):
        monkeypatch.setenv("DIFFEQRUST_CACHE", place)
        assert decay().solve(TIMES).y.a[-1] > 0
    assert not disk.exists()


def test_the_oldest_go_first_and_clear_removes_all(disk, monkeypatch):
    decay().f.code
    old = list(disk.glob("*.code"))
    for file in old:
        os.utime(file, (1, 1))
    monkeypatch.setattr(cache, "LIMIT", sum(f.stat().st_size for f in old) + 100)  # The time and the code in a file can be a few bytes longer.
    decay(rate=0.5).f.code
    left = set(disk.glob("*.code"))
    assert left and sum(f.stat().st_size for f in left) <= cache.LIMIT and not set(old) <= left
    diffeqrust.cache.clear()
    assert not list(disk.iterdir())
