"""A library for newer processors of x86-64 is not loaded on an older one, where the first solve would end Python."""
import ctypes
from types import SimpleNamespace

import pytest

from diffeqrust import _core

NEW = "flags\t\t: fpu sse2 abm avx avx2 bmi1 bmi2 f16c fma movbe\n"


def test_what_a_processor_lacks(tmp_path):
    info = tmp_path / "cpuinfo"
    info.write_text("processor\t: 0\n" + NEW + "\nprocessor\t: 1\n" + NEW)
    assert _core._missing(info) == []
    info.write_text("flags\t\t: fpu sse2 avx abm fma4 bmi1 f16c movbe\n")  # `fma4` is another instruction.
    assert _core._missing(info) == ["avx2", "fma", "bmi2"]
    info.write_text("Features\t: fp asimd\n")
    assert _core._missing(info) == [] == _core._missing(tmp_path / "none")


@pytest.mark.parametrize("needs", [0, 1])
def test_an_older_processor_gets_an_error_at_import(needs, monkeypatch):
    monkeypatch.setattr(ctypes, "CDLL", lambda path: SimpleNamespace(bde_needs_v3=lambda: needs))
    monkeypatch.setattr(_core, "_missing", lambda info: ["avx2", "fma"])
    if needs:
        with pytest.raises(ImportError, match="built for a newer processor: this one has no avx2, fma"):
            _core._library()
    else:
        _core._library()
