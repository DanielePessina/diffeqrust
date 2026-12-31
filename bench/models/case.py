"""One model in all the forms that the engines need."""
import hashlib
import os
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BUILD = HERE.parents[1] / "build/compare/models"


@dataclass(kw_only=True)
class Case:
    """The states and parameters are rows of numbers, in the same order in all forms.

    model       As a user of diffeqrust writes it.
    parameters  By name, with their values.
    times       The 20 times to save. The solve starts at `t0`.
    size        A typical size of the states. The absolute tolerance is the relative one times this, for all engines.
    c           The C code, after model.h, or a function that returns it.
    doses       (time, number of the state, what is added), in order of time. The engine stops there. One at `t0` is part of the start.
    stops       Other times where the equations jump. No model has any now: a jump of the equations is written as a dose to a state of its own.
    gradient    The names of the parameters for gradients.
    rhs_jax     `f(t, y, p)` in jax.numpy, or None.
    rhs_jax_terms  The same in another form, for explicit methods, or None.
    diffsl      A function that returns the text for pydiffsol, or None. Its inputs are the parameters. Doses are not in it.
    diffsl_order  The state `i` of DiffSL is the state `diffsl_order[i]` here.
    python      A function that returns the text of a Python module for diffeqpy, or None: see `python_code` in formulas.py.
    sbml        A function that returns the text for AMICI, or None. The states are s0, s1, ... and the parameters p0, p1, ...
    """
    name: str
    model: object
    parameters: dict
    times: np.ndarray
    size: float
    c: object
    t0: float = 0.0
    doses: list = field(default_factory=list)
    stops: list = field(default_factory=list)
    gradient: list = None
    rhs_jax: object = None
    rhs_jax_terms: object = None
    diffsl: object = None
    diffsl_order: np.ndarray = None
    sbml: object = None
    python: object = None

    def __post_init__(self):
        if self.gradient is None:
            self.gradient = list(self.parameters)
        if self.diffsl_order is None:
            self.diffsl_order = np.arange(self.model.shape.size)

    @property
    def p(self):
        return np.array(list(self.parameters.values()), float)

    @property
    def start(self):
        """The first state, without a dose at `t0`."""
        return np.array(self.model.start(self.t0, np.zeros(self.model.shape.size), self.p))

    @property
    def schedule(self):
        """The doses, as `schedule=` of diffeqrust. The model has the event `dose`."""
        return {"dose": [(t, amount) for t, _, amount in self.doses]} if self.doses else None

    def library(self):
        """Compiles the C code, once, and returns the path of the library. How long that took is next to it, in `.seconds`. $BENCH_CC is another compiler than clang."""
        code = f'#include "model.h"\n#include <math.h>\n#include <string.h>\n{self.c() if callable(self.c) else self.c}'
        compiler = os.environ.get("BENCH_CC", "clang")
        command = [compiler, "-O3", "-mcpu=native", "-shared", "-fPIC", f"-I{HERE}"]
        key = hashlib.sha256("\0".join([code, (HERE / "model.h").read_text(), *command]).encode()).hexdigest()[:12]
        source, library = BUILD / f"{self.name}-{key}.c", BUILD / f"{self.name}-{key}.so"
        if not library.exists():
            BUILD.mkdir(parents=True, exist_ok=True)
            source.write_text(code)
            part = library.with_suffix(f".{os.getpid()}")  # Two processes may compile at once.
            began = time.perf_counter()
            subprocess.run([*command, "-o", part, source, "-lm"], check=True)
            library.with_suffix(".seconds").write_text(f"{time.perf_counter() - began:.3g}")
            part.rename(library)
        return library
