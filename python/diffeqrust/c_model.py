"""`Model.from_c`: a model whose equations are C functions. Everything else, such as events and outputs, is as in `Model`."""
import ctypes
import hashlib
import json
import os
import platform
import shutil
import subprocess
import tempfile
from functools import cached_property
from pathlib import Path

import numpy as np

from . import cache
from .model import Model

# All functions of the solver have the form `f(out, x, data)`, with time, state and parameters in `x`. This calls one of the user's.
_BETWEEN = """
struct diffeqrust_data { void (*f)(double, const double *, const double *, double *); long states; };
void diffeqrust_call(double *out, const double *x, void *data) {
    struct diffeqrust_data *d = data;
    d->f(x[0], x + 1, x + 1 + d->states, out);
}
"""


# clang on Linux otherwise leaves `exp` in a loop that needs it once, and takes one root at a time, since each call may set `errno`.
_OPTIONS = ("-O3", "-fPIC", "-fno-math-errno")
# Behind the source: many linkers only take from a library what something before it has asked for.
_LIBRARIES = ("-lm",)


class _Data(ctypes.Structure):
    _fields_ = [("f", ctypes.c_void_p), ("states", ctypes.c_long)]


class _Code:
    """One function of the C file, in the place of a `Loaded`. Without a function its address is 0."""

    def __init__(self, library, name, states, size):
        self.size, found = size, getattr(library, name, None)
        self._call = library.diffeqrust_call
        self._call.restype, self._call.argtypes = None, [ctypes.c_void_p] * 3
        self._data = _Data(ctypes.cast(found, ctypes.c_void_p).value if found else None, states)
        self.address = ctypes.cast(self._call, ctypes.c_void_p).value if found else 0
        self.data = ctypes.addressof(self._data) if found else 0

    def __call__(self, x):
        rows = np.ascontiguousarray(np.atleast_2d(x), dtype=np.float64)
        out = np.full((len(rows), self.size), 0.0 if self.address else np.nan)
        if self.address:
            for row, own in zip(rows, out):
                self._call(own.ctypes.data, row.ctypes.data, self.data)
        return out if np.ndim(x) == 2 else out[0]


class _Function:
    """As `model.Function`, with derivatives that are C functions too."""

    formulas = ()
    work = 0.0  # Not known.

    def __init__(self, model, code, pattern=None, **derivatives):
        self._model, self.code, self.pattern, self._diagonal = model, code, pattern, ()
        self.__dict__.update(derivatives)

    def __call__(self, t, y, p, amount=0.0):
        return self.code(self._model._pack(t, y, p, amount))


class CModel(Model):
    """See `Model.from_c`."""

    def __init__(self, file, start, parameters, events, outputs, pattern, parameter_pattern, constraints, compilation_cache):
        # The equations are `y` for now: this makes everything but them.
        super().__init__(lambda t, y, p: y, start, parameters, events=events, outputs=outputs, compilation_cache=compilation_cache)
        library = _library(Path(file).expanduser().resolve(), self._folder)
        n, m = self.shape.size, len(self._parameters)
        if len(self._y) > n:
            raise ValueError("a model from C has no `integral` in its outputs yet: write the integral as one more state")
        self.constrained = self._expand(constraints, self._states, "constraints") if constraints else {}
        moving = [i for i in range(n) if i not in self.constrained.values()] if constraints else []
        by_y = _pattern(pattern, (n, n), "pattern", moving)
        by_p = _pattern(parameter_pattern, (n, m), "parameter_pattern")
        one = lambda name, size: _Code(library, name, n, size)
        self.f = _Function(self, one("rhs", n), by_y=_Function(self, one("jacobian", by_y[1].size), by_y), by_p=_Function(self, one("param_jac", by_p[1].size), by_p))
        self.f._diagonal = moving
        by_t = one("by_time", n)
        if not by_t.address:
            by_t.data = 1  # For the solver: f may depend on t, so it has to try.
        self._functions[:3] = [self.f, self.f.by_y, _Function(self, by_t)]
        self._matters[:] = True
        self._timed = True  # Maybe.

    def _handle(self, with_derivatives, with_curves=False, with_jacobian=True, recorded=False):
        missing = [name for name, f in (("jacobian", self.f.by_y), ("param_jac", self.f.by_p)) if not f.code.address]
        if with_derivatives and missing:
            raise ValueError(f"derivatives of a model from C need its functions {' and '.join(missing)}: see Model.from_c")
        if with_curves:
            raise ValueError("Rosenbrock methods need second derivatives here, which a model from C does not have: use another method, such as BDF")
        return super()._handle(with_derivatives, False, with_jacobian)

    @cached_property
    def _curve(self):
        raise AttributeError("a model from C has no second derivatives")

    def _diagnose(self, t, y, p, wanted, with_columns=True, with_curves=False):
        """Names the equations that are not finite."""
        return ["".join(f"\n  d{name}/dt is {v}" for name, v in zip(self._states, self.f(*one)) if not np.isfinite(v)) for one in zip(t, y[:, :len(self._y)], p)]


def _pattern(matrix, size, what, always=()):
    """Where a sparse matrix has entries, by columns: the starts and the rows. None: everywhere."""
    if matrix is None:
        return np.arange(size[1] + 1, dtype=np.uint64) * np.uint64(size[0]), np.tile(np.arange(size[0], dtype=np.uint64), size[1])
    from scipy import sparse

    a = sparse.csc_matrix(matrix)
    if a.shape != size or not a.has_canonical_format:
        raise ValueError(f"{what} is a sparse matrix of {size[0]} by {size[1]}, with sorted rows and no entry twice")
    if missing := set(always) - set(a.indices[a.indices == np.repeat(np.arange(size[1]), np.diff(a.indptr))].tolist()):
        raise ValueError(f"with constraints, {what} needs the entry on the diagonal of every other state, also where it is always zero: state {min(missing)} has none")
    return a.indptr.astype(np.uint64), a.indices.astype(np.uint64)


def _library(file, folder):
    """The compiled file, loaded. Its compiled form is saved in the folder, like other code of models."""
    compiler = os.environ.get("CC") or shutil.which("clang") or shutil.which("cc")
    if not compiler:
        raise RuntimeError("Model.from_c needs a C compiler: on a Mac, `xcode-select --install`; on Linux, gcc or clang. Or name one in CC")
    if not file.is_file():
        raise FileNotFoundError(f"there is no file {file}")
    command = [*compiler.split(), "-x", "c", *_OPTIONS, "-mcpu=native" if platform.machine() in ("arm64", "aarch64") else "-march=native", "-I", str(file.parent)]
    source = f'#include "{file}"\n{_BETWEEN}'

    def run(*more, libraries=()):
        done = subprocess.run([*command, *more, "-", *libraries], input=source.encode(), capture_output=True)
        if done.returncode:
            raise ValueError(f"{file.name} does not compile:\n{done.stderr.decode(errors='replace')[:4000]}")
        return done.stdout

    with tempfile.TemporaryDirectory(prefix="diffeqrust-") as own:
        made = Path(own) / "model.so"

        def compile():
            run("-shared", "-o", str(made), libraries=_LIBRARIES)
            return made.read_bytes()

        if folder is None:
            compile()
        else:
            # With all headers in it, this text says everything about the code. Of the command, only the folder is left out.
            key = [cache.FORM, cache.machine(), command[:-2], _LIBRARIES, subprocess.run([*compiler.split(), "--version"], capture_output=True, text=True).stdout, run("-E", "-P").decode(errors="replace")]
            made.write_bytes(cache.kept(folder, hashlib.sha256(json.dumps(key).encode()).hexdigest(), compile))
        library = ctypes.CDLL(str(made))  # Stays loaded when the file is gone.
    if not hasattr(library, "rhs"):
        raise ValueError(f"{file.name} has no function `void rhs(double t, const double *y, const double *p, double *dy)`")
    return library
