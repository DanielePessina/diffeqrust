"""Exact sparse derivatives of formulas, by SymEngine, and machine code for them."""
from collections import defaultdict
from functools import cached_property

import numpy as np
import symengine as se

from .. import cache
from .machine import Loaded, Machine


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
    powers, parts_of_f = {}, {}
    outer = _pull(f, powers, parts_of_f)
    done = {} if any(isinstance(part, se.Piecewise) for part in parts_of_f) else None
    clean = lambda slope: slope if done is None else _without_empty_choices(slope, done)
    if not powers:
        return [clean(f.diff(s)) for s in by]
    parts = [(outer.diff(symbol), base, exponent) for symbol, base, exponent in powers.values()]
    back = {symbol: base ** exponent for symbol, base, exponent in powers.values()}
    total = [outer.diff(s).subs(back) for s in by]
    for slope, base, exponent in parts:
        slope, by_base = slope.subs(back), base ** (exponent - 1)
        if done is not None:  # The power may be chosen only where its base is not 0: see `_power` in symbols.py. Out of that choice, its slope would be infinite.
            by_base = se.Piecewise((by_base, se.Or(base < 0, 0 < base)), (0, True))
        for i, (db, de) in enumerate(zip(gradient(base, by), gradient(exponent, by))):
            if db != 0:
                total[i] += slope * exponent * by_base * db
            if de != 0:
                total[i] += slope * se.Piecewise((base ** exponent * se.log(base), base > 0), (0, True)) * de
    return [clean(slope) for slope in total]


def _without_empty_choices(f, done):
    """The derivative of `max(x, 0)` by another symbol is `0 if x > 0 else 0` in SymEngine. Here it is 0, and with it all that it multiplies. `done` has what
    was looked at already: derivatives share most of their parts, and SymEngine's `atoms` would go through each of them wherever it occurs."""
    if not f.args or f.is_Relational:
        return f
    if f not in done:
        args = [_without_empty_choices(a, done) for a in f.args]
        if isinstance(f, se.Piecewise):
            done[f] = se.Piecewise(*zip(args[::2], args[1::2])) if any(value != 0 for value in args[::2]) else se.Integer(0)
        else:
            done[f] = f.func(*args) if args != list(f.args) else f
    return done[f]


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


PER_LETTER = 10  # About how many bytes SymEngine needs for a formula, for each letter of its text.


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
        return self._values[None].repeat(len(x), axis=0) if x.ndim == 2 else self._values.copy()


def code(inputs, formulas, level):
    """`Code` for these formulas, or their `Numbers`. The same formulas get the same code again, also in another model."""
    def compile():
        # Equal formulas have the same numbers to the last digit, but 0.0 and -0.0 count as equal. Their texts differ there.
        key = level, tuple(map(str, inputs)), tuple(map(str, formulas)), tuple(formulas)
        return cache.remembered(key, lambda: Code(inputs, formulas, level))

    return Numbers([float(f) for f in formulas], compile) if all(isinstance(f, (se.Integer, se.RealDouble)) for f in formulas) else compile()


class Code(Loaded):
    """Machine code for some formulas: `void f(double *out, const double *x, void *data)`, with `x` in the order of `inputs`.

    level  How much is done to make it fast, from 0 to 2: see `_compiled` in machine.py. From 1 on, SymEngine also looks for parts that several
           formulas share, which takes time with the square of the size.
    """

    def __init__(self, inputs, formulas, level=0):
        super().__init__(cache.compiled(inputs, formulas, level, lambda: Machine.of_formulas(inputs, formulas, level)))
        self.bytes += PER_LETTER * sum(len(str(f)) for f in formulas)  # They are in the key of the code in memory.
