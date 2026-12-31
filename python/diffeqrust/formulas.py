"""Exact sparse derivatives of formulas, and machine code for them, both by SymEngine."""
import ctypes
from collections import defaultdict
from functools import cached_property

import numpy as np
import symengine as se

from . import cache


class Derivatives:
    """Differentiates by a list of symbols. What was worked out once is kept."""

    def __init__(self, by):
        self.position = {s: i for i, s in enumerate(by)}
        self.known = {}

    def sparse(self, formulas, always=()):
        """The entries of the matrix d formula / d symbol, by columns with sorted rows: starts, rows, formulas.

        Every added term is differentiated once, by the symbols in it. A rate that occurs in many equations is so
        derived once, and pairs of equation and symbol that have nothing to do with each other cost nothing.
        The entries (row, row) of the rows in `always` are there even if they are zero.
        """
        entries = defaultdict(list, {(row, row): [se.Integer(0)] for row in always})
        for row, f in enumerate(formulas):
            for column, d in self._terms(f):
                entries[column, row].append(d)
        keys = sorted(entries)
        starts = np.searchsorted([c for c, _ in keys], np.arange(len(self.position) + 1))
        return starts.astype(np.uint64), np.array([r for _, r in keys], np.uint64), [se.Add(*entries[k]) for k in keys]

    def _terms(self, f):
        """The derivatives of each added term of `f`, with their columns. A column can come several times."""
        for term in f.args if isinstance(f, se.Add) else (f,):
            factor, core = _factor(term)
            if core not in self.known:
                self.known[core] = self._of(core)
            for column, d in self.known[core]:
                yield column, factor * d

    def _of(self, core):
        if isinstance(core, se.Mul) and any(isinstance(f, se.Add) for f in core.args):
            return self._product(core.args)
        by = [s for s in core.free_symbols if s in self.position]
        found = [(self.position[s], d) for s, d in zip(by, gradient(core, by))]
        return [(i, d) for i, d in found if d != 0]

    def _product(self, factors):
        """The product rule. A sum in it is differentiated term by term: `diff` would read all of it again for each symbol."""
        entries = defaultdict(list)
        for i, f in enumerate(factors):
            others = se.Mul(*factors[:i], *factors[i + 1:])
            slopes = defaultdict(list)
            for column, d in self._terms(f):
                slopes[column].append(d)
            for column, some in slopes.items():
                entries[column].append(others * se.Add(*some))
        found = [(column, se.Add(*some)) for column, some in entries.items()]
        return [(i, d) for i, d in found if d != 0]


def _factor(term):
    """`-2*x*y` as -2 and `x*y`."""
    if isinstance(term, se.Mul) and term.args[0].is_Number:
        return term.args[0], se.Mul(*term.args[1:])
    return se.Integer(1), term


def gradient(f, by):
    """The derivative of `f` by each symbol, finite where it exists.

    For a power `b^e`, SymEngine's own rule for d/de has `b^e log(b)`, which is NaN at `b = 0`. The limit for `e > 0` is 0.
    So powers with symbols in base and exponent are replaced by new symbols, and the chain rule puts them back.
    """
    powers = {}
    outer = _pull(f, powers, {})
    if not powers:
        return [f.diff(s) for s in by]
    parts = [(outer.diff(symbol), base, exponent) for symbol, base, exponent in powers.values()]
    back = {symbol: base ** exponent for symbol, base, exponent in powers.values()}
    total = [outer.diff(s).subs(back) for s in by]
    for slope, base, exponent in parts:
        slope = slope.subs(back)
        for i, (db, de) in enumerate(zip(gradient(base, by), gradient(exponent, by))):
            if db != 0:
                total[i] += slope * exponent * base ** (exponent - 1) * db
            if de != 0:
                total[i] += slope * se.Piecewise((base ** exponent * se.log(base), base > 0), (0, True)) * de
    return total


def _pull(f, powers, done):
    """`f` with a new symbol for each outermost power that has symbols in base and exponent. Conditions stay as they are."""
    if not f.args or f.is_Relational:
        return f
    if f not in done:
        if isinstance(f, se.Pow) and f.args[0].free_symbols and f.args[1].free_symbols:
            powers[f] = (se.Dummy("power"), *f.args)
            done[f] = powers[f][0]
        else:
            before = len(powers)
            args = [_pull(a, powers, done) for a in f.args]
            done[f] = f.func(*args) if len(powers) > before or args != list(f.args) else f
    return done[f]


def roots(formulas):
    """The same formulas, but with powers such as `r^(-3/2)` as `1 / (r sqrt(r))`: a square root takes a tenth of the time of a general power."""
    done = {}

    def half(e):
        """`n`, if the exponent `e` is the number `n + 1/2` and not large."""
        n = float(e) - 0.5 if e.is_Number and e.is_real else 0.5
        return int(n) if n == int(n) and -5 <= n <= 4 else None

    def new(f):
        if not f.args:
            return f
        if f not in done:
            args = [new(a) for a in f.args]
            n = half(args[1]) if isinstance(f, se.Pow) else None
            if n is not None:
                # Unevaluated, as SymEngine would join the two powers again.
                done[f] = se.UnevaluatedExpr(se.sqrt(args[0])) * args[0] ** n if n >= 0 else 1 / (se.UnevaluatedExpr(se.sqrt(args[0])) * args[0] ** (-n - 1))
            else:
                done[f] = f if args == list(f.args) else f.func(*args)
        return done[f]

    return [new(f) if any(half(p.args[1]) not in (None, 0) for p in f.atoms(se.Pow)) else f for f in formulas]


class Numbers:
    """In place of machine code for a function whose values are all numbers, such as most starts, or that has none. Python takes the numbers as they are.
    `compile()` only makes machine code if the solver needs the `address`."""

    def __init__(self, values, compile):
        self.size, self._values, self._compile = len(values), np.array(values, np.float64), compile

    @cached_property
    def _code(self):
        return self._compile()

    address = property(lambda self: self._code.address)
    data = property(lambda self: self._code.data)

    def __call__(self, x):
        return np.tile(self._values, (len(x), 1)) if x.ndim == 2 else self._values.copy()


def code(inputs, formulas, optimise):
    """`Code` for these formulas, or their `Numbers`."""
    compile = lambda: Code(inputs, formulas, optimise)
    return Numbers([float(f) for f in formulas], compile) if all(isinstance(f, (se.Integer, se.RealDouble)) for f in formulas) else compile()


class Code:
    """Machine code for some formulas: `void f(double *out, const double *x, void *data)`, with `x` in the order of `inputs`.

    It keeps no memory of its own, so many threads can run it at once.
    """

    def __init__(self, inputs, formulas, optimise=False):
        self.size = len(formulas)
        # SymEngine refuses an empty list. Its search for shared parts (cse) takes time with the square of the size, and
        # LLVM's level 2 as well. In the networks we tried, solves were not clearly faster with it.
        formulas = roots(formulas) or [se.Integer(0)]
        self._call = cache.compiled(inputs, formulas, optimise, lambda: se.Lambdify(inputs, formulas, backend="llvm", cse=optimise, opt_level=2 if optimise else 0))
        self._function, self._data = self._call.as_ctypes()
        self.address = ctypes.cast(self._function, ctypes.c_void_p).value
        self.data = self._data.value

    def __call__(self, x):
        """`x` is one input, or a matrix with one in each row."""
        if x.ndim == 2:
            return np.reshape(self._call(x), (len(x), -1))[:, :self.size]
        out = np.empty(max(self.size, 1))
        self._call.unsafe_real(np.ascontiguousarray(x, dtype=np.float64), out)
        return out[:self.size]
