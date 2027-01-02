"""Python front end of the solver written in Rust: `Model(rhs, start, parameters).solve(t)`. See docs/python.md."""
from . import cache
from ._core import SolveError
from .events import Event, add
from .model import Model
from .simulator import Experiment
from .solution import Solution
from .steady import steady
from .solvers import (Auto, BDF, Bs3, Dopri5, KenCarp4, KenCarp5, Kvaerno3, Kvaerno4, Kvaerno5, Radau5, Rodas3P, Rodas4, Rodas4P, Rodas4P2, Rodas5, Rodas5P, Rodas6P,
                      Rosenbrock23, TRBDF2, Tsit5)
from .compile.symbols import constraint, integral, safe_where, sparse_dot
