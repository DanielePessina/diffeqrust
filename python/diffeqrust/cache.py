"""Machine code of models in memory and on disk, so that a model is compiled once: not each time it is made, and not in every session.

In memory it is ready to run, whatever it took to compile: see `remembered`. On disk it is in the user's cache folder, or in the one that
DIFFEQRUST_CACHE names; "off" keeps nothing there. `clear()` empties both.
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

FORM = 1             # Another number when the files change.
LIMIT = 1_000_000_000  # Bytes. Beyond it, what was not used for the longest time goes.
WORTH = 0.01         # Seconds. What compiles faster is not saved, as loading takes 2 ms or 3.
MEMORY = 100_000_000  # Bytes of the code in memory, about. A small function takes 0.1 MB, nearly all of it for LLVM.

recent = OrderedDict()  # The code in memory, by its key. What was used last is at the end.
_remembering = threading.RLock()  # Held while something is compiled. LLVM does one thing at a time anyway.
loaded = []  # What this session took from the disk: how long each one had taken to compile, and the day.


def folder():
    """Where the files are, or None."""
    chosen = os.environ.get("DIFFEQRUST_CACHE")
    if chosen:
        return None if chosen == "off" else Path(chosen).expanduser()
    usual = Path.home() / "Library/Caches" if sys.platform == "darwin" else Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return usual / "diffeqrust"


def recall(key):
    """The code in memory under this key, or None."""
    with _remembering:
        if key not in recent:
            return None
        recent.move_to_end(key)
        return recent[key]


def remembered(key, make):
    """The `Loaded` that `make()` returns, from memory if it is there under this key. Otherwise it stays there, until newer code needs the room. A model
    keeps its own code alive, also when that is no longer here."""
    with _remembering:
        made = recall(key)
        if made is None:
            made = make()
            recent[key] = made
            total = sum(code.bytes for code in recent.values())
            while total > MEMORY:
                total -= recent.popitem(last=False)[1].bytes
        return made


def _after_fork():
    """Another thread may have held the lock, and that thread is not in the new process."""
    global _remembering
    _remembering = threading.RLock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)


def clear():
    """Deletes all saved code, in memory and on disk. Models that are in use keep theirs."""
    with _remembering:
        recent.clear()
    for file in _files():
        file.unlink(missing_ok=True)


def compiled(inputs, formulas, level, compile):
    """What `compile()` makes of the formulas, from the disk if it is there. `level`: see `Code`."""
    return compile() if folder() is None else kept(_key(inputs, formulas, level), compile)


def find(key):
    """What is on the disk under this key, or None."""
    where = folder()
    return None if where is None else _load(where / f"{key}.code")


def kept(key, compile, took=0.0):
    """What `compile()` returns, from the disk if it is there under this key. `took`: how many seconds went into it before."""
    where = folder()
    if where is None:
        return compile()
    file = where / f"{key}.code"
    found = _load(file)
    if found is None:
        begin = time.perf_counter()
        found = compile()
        took += time.perf_counter() - begin
        if took > WORTH:
            _save(file, found, took)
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
    ours = [hashlib.sha256((Path(__file__).parent / "compile" / name).read_bytes()).hexdigest() for name in ("notes.py", "along.py", "loops.py", "fusing.py", "formulas.py", "functions.py", "machine.py", "arithmetic.py", "neighbours.py", "together.py", "written.py")]
    return [version("llvmlite"), *ours]


def _key(inputs, formulas, level):
    """SymEngine writes a formula the same way in every session, but rounds its numbers. So those are added with all their digits."""
    h = hashlib.sha256(json.dumps([FORM, machine(), _makers(), level, [str(s) for s in inputs]]).encode())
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


def _load(file):
    """A file that is damaged, or not the user's, counts as none."""
    try:
        if file.parent.stat().st_uid != os.getuid():
            return None
        digest, about, code = file.read_bytes().split(b"\n", 2)
        if hashlib.sha256(about + code).hexdigest().encode() != digest:
            return None
        os.utime(file)  # Used just now.
        found = pickle.loads(code)
        loaded.append(json.loads(about))
        return found
    except (OSError, ValueError, pickle.UnpicklingError):
        return None


def _save(file, compiled, took):
    """First under another name, so that nobody reads half a file. A disk that is full or read-only is no reason to stop."""
    about, code = json.dumps({"seconds": took, "day": time.strftime("%Y-%m-%d")}).encode(), pickle.dumps(compiled)
    half = file.with_suffix(f".{os.getpid()}.{time.monotonic_ns()}")
    try:
        file.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        half.write_bytes(hashlib.sha256(about + code).hexdigest().encode() + b"\n" + about + b"\n" + code)
        half.replace(file)
        _trim()
    except OSError:
        with suppress(OSError):
            half.unlink()


def _files():
    where = folder()
    return list(where.glob("*.code")) if where and where.is_dir() else []


def _trim():
    """The oldest go until the rest is below the limit."""
    known = []
    for file in _files():
        try:
            known.append((file.stat().st_mtime, file.stat().st_size, file))
        except FileNotFoundError:  # Another session was faster.
            pass
    total = sum(size for _, size, _ in known)
    for _, size, file in sorted(known):
        if total <= LIMIT:
            break
        file.unlink(missing_ok=True)
        total -= size
