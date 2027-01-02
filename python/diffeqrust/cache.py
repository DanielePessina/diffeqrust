"""Machine code of models in memory, and in the folder that the user names with `compilation_cache`, so that a model is compiled once: not each time it
is made, and not in every session.

A file is found by everything that the code depends on: the formulas, how they were compiled, the versions and the processor. So a changed
model never gets old code. The files hold machine code that is run as it is, so the folder has to belong to the user.
"""
import ctypes
import hashlib
import json
import os
import pickle
import platform
import sys
import threading
import time
from collections import OrderedDict
from contextlib import suppress
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path

import numpy as np
from symengine.lib.symengine_wrapper import RealDouble

from .compile.machine import Loaded

FORM = 2             # Another number when the files change.
MEMORY = 100_000_000  # Bytes of the code in memory, about. A small function takes 0.1 MB, nearly all of it for LLVM.
PER_LETTER = 10      # About how many bytes SymEngine needs for a formula, for each letter of its text.

recent = OrderedDict()  # The code in memory, by its key. What was used last is at the end.
_remembering = threading.RLock()  # Held while something is compiled. LLVM does one thing at a time anyway.


def folder(given):
    """The folder that the user named, as a full path, as the program may be in another one when it compiles. Made if it is not there. Or None."""
    if given is None:
        return None
    if not isinstance(given, (str, os.PathLike)) or given == "":
        raise ValueError(f"compilation_cache is a folder, such as 'compiled', or None: not {given!r}")
    path = Path(given).expanduser().absolute()
    path.mkdir(parents=True, exist_ok=True)
    if path.stat().st_uid != os.getuid():
        raise PermissionError(f"compilation_cache: {path} belongs to another user. The code in it is run as it is, so take a folder of your own")
    return path


def recall(key, folder, name=None, more=0):
    """The `Loaded` under this key, from memory or else from the folder, or None. It is then in both. `name`: that of its file, if not the key.
    `more`: bytes that the key takes."""
    with _remembering:
        made = recent.get(key)
        if made is not None:
            recent.move_to_end(key)
            if folder and not _file(folder, name or key).exists():
                _save(folder, name or key, made.saved)
        elif folder and (found := _load(folder, name or key)):
            made = _remember(key, found, more)
        return made


def remembered(key, compile, folder, name=None, more=0):
    """The same, and if it is in neither, then of the `Machine` and the pattern that `compile()` returns."""
    with _remembering:
        made = recall(key, folder, name, more)
        if made is None:
            found = compile()
            if folder:
                _save(folder, name or key, found)
            made = _remember(key, found, more)
        return made


def _remember(key, found, more):
    """It stays in memory until newer code needs the room. A model keeps its own code alive, also when that is no longer here."""
    made = recent[key] = Loaded(*found)
    made.bytes += more
    total = sum(code.bytes for code in recent.values())
    while total > MEMORY:
        total -= recent.popitem(last=False)[1].bytes
    return made


def of_formulas(inputs, formulas, how, compile, folder):
    """The code that `compile()` makes of these formulas, or the same from before. `how`: what else it depends on, such as the level."""
    texts = tuple(map(str, formulas))
    # Equal formulas have the same numbers to the last digit, but 0.0 and -0.0 count as equal. Their texts differ there.
    key = how, tuple(map(str, inputs)), texts, tuple(formulas)
    return remembered(key, lambda: (compile(), None), folder, folder and _key(inputs, formulas, how), PER_LETTER * sum(map(len, texts)))


def _after_fork():
    """Another thread may have held the lock, and that thread is not in the new process."""
    global _remembering
    _remembering = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def kept(folder, name, compile):
    """What `compile()` returns, from the folder if it is there."""
    found = _load(folder, name)
    if found is None:
        found = compile()
        _save(folder, name, found)
    return found


def key_of_steps(trace, what):
    """The key of the code for the steps in `trace`. `what`: the values or which derivatives, and with loops or not."""
    h = hashlib.sha256(json.dumps([FORM, machine(), _makers(), what]).encode())
    for column in (trace.op, trace.a, trace.b, trace.c, trace.value, trace.out, trace.first, trace.term):
        h.update(f"{column.dtype} {column.shape}".encode())
        h.update(np.ascontiguousarray(column))
    return h.hexdigest()


@lru_cache
def _makers():
    """What turns steps and formulas into code: our own files, and LLVM. With another one of these, the code is another too."""
    ours = [hashlib.sha256((Path(__file__).parent / "compile" / name).read_bytes()).hexdigest() for name in ("notes.py", "along.py", "loops.py", "fusing.py", "formulas.py", "functions.py", "machine.py", "ordering.py", "arithmetic.py", "neighbours.py", "together.py", "written.py")]
    return [version("llvmlite"), *ours]


def _key(inputs, formulas, how):
    """SymEngine writes a formula the same way in every session, but rounds its numbers. So those are added with all their digits."""
    h = hashlib.sha256(json.dumps([FORM, machine(), _makers(), how, [str(s) for s in inputs]]).encode())
    for f in formulas:
        numbers = sorted(float(x).hex() for x in f.atoms(RealDouble))
        h.update(f"\n{f} {numbers}".encode())
    return h.hexdigest()


@lru_cache
def machine():
    """The code uses all that this processor can do, so it is not for another one."""
    if sys.platform == "darwin":
        name, size = ctypes.create_string_buffer(256), ctypes.c_size_t(256)
        ctypes.CDLL(None).sysctlbyname(b"machdep.cpu.brand_string", name, ctypes.byref(size), None, ctypes.c_size_t(0))
        processor = name.value.decode()
    else:
        lines = Path("/proc/cpuinfo").read_text().splitlines()
        processor = sorted({x for x in lines if x.startswith(("model name", "flags", "CPU part", "Features"))})
    return [platform.machine(), sys.platform, processor, sys.version, version("symengine")]


def _file(folder, name):
    return folder / f"{name}.code"


def _load(folder, name):
    """None if there is no such file, or if it is damaged."""
    try:
        digest, code = _file(folder, name).read_bytes().split(b"\n", 1)
    except (OSError, ValueError):
        return None
    return pickle.loads(code) if hashlib.sha256(code).hexdigest().encode() == digest else None


def _save(folder, name, found):
    """First under another name, so that nobody reads half a file."""
    code, half = pickle.dumps(found), folder / f"{name}.{os.getpid()}.{time.monotonic_ns()}"
    try:
        folder.mkdir(parents=True, exist_ok=True)  # The user may have deleted it since.
        half.write_bytes(hashlib.sha256(code).hexdigest().encode() + b"\n" + code)
        half.replace(_file(folder, name))
    except OSError as e:
        with suppress(OSError):
            half.unlink()
        raise OSError(e.errno, f"cannot save compiled code in {folder}: {e.strerror}") from e
