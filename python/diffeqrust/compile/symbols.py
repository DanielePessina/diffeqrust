"""Runs a model function once with symbols instead of numbers, so that its formulas are known.

An `Expr` stands for a number that is not known yet. NumPy asks it what `np.exp(x)` or `x * 2` should be
(https://numpy.org/doc/stable/user/basics.interoperability.html), and it answers with a SymEngine formula.
"""
import numbers
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
import symengine as se
from symengine.lib.symengine_wrapper import Boolean


def _larger(a, b):
    return se.Piecewise((a, a >= b), (b, True))


def _smaller(a, b):
    return se.Piecewise((a, a <= b), (b, True))


def _power(a, b):
    """`a ** b`. The slope of a root is infinite at 0. In `sqrt(maximum(x, 0))` that would be infinity times 0 for every `x` below 0, where nothing
    changes. So if `a` has a choice in it, its root at 0 is the number 0, which has no slope."""
    if b.is_Integer or not _has_choice(a):
        return a ** b
    apart = [a < 0, 0 < a] if b.is_Number else [a < 0, 0 < a, b <= 0]
    return a ** b if b.is_Number and not float(b) > 0 else se.Piecewise((a ** b, se.Or(*apart)), (0, True))


def _has_choice(f):
    return isinstance(f, se.Piecewise) or isinstance(f, (se.Add, se.Mul)) and any(map(_has_choice, f.args))


# What each NumPy function becomes. SymEngine cannot differentiate its own `Max`, `Min` and `Abs`, but it can a choice.
_FORMULAS = {
    np.add: lambda a, b: a + b, np.subtract: lambda a, b: a - b, np.multiply: lambda a, b: a * b,
    np.true_divide: lambda a, b: a / b, np.power: _power, np.float_power: _power,
    np.negative: lambda a: -a, np.positive: lambda a: a,
    np.square: lambda a: a ** 2, np.reciprocal: lambda a: 1 / a, np.sqrt: lambda a: _power(a, se.Rational(1, 2)), np.cbrt: lambda a: _power(a, se.Rational(1, 3)),
    np.exp: se.exp, np.exp2: lambda a: 2 ** a, np.expm1: lambda a: se.exp(a) - 1,
    np.log: se.log, np.log1p: lambda a: se.log(1 + a), np.log2: lambda a: se.log(a) / se.log(2), np.log10: lambda a: se.log(a) / se.log(10),
    np.sin: se.sin, np.cos: se.cos, np.tan: se.tan, np.arcsin: se.asin, np.arccos: se.acos, np.arctan: se.atan,
    np.sinh: se.sinh, np.cosh: se.cosh, np.tanh: se.tanh,
    np.maximum: _larger, np.minimum: _smaller, np.fmax: _larger, np.fmin: _smaller, np.absolute: lambda a: _larger(a, -a), np.fabs: lambda a: _larger(a, -a),
}
_CONDITIONS = {
    np.less: lambda a, b: a < b, np.less_equal: lambda a, b: a <= b, np.greater: lambda a, b: a > b, np.greater_equal: lambda a, b: a >= b,
    np.logical_and: se.And, np.logical_or: se.Or, np.logical_not: se.Not, np.bitwise_and: se.And, np.bitwise_or: se.Or, np.invert: se.Not,
}
_LOGIC = {np.logical_and, np.logical_or, np.logical_not, np.bitwise_and, np.bitwise_or, np.invert}


def formula(value):
    """The SymEngine formula of a number or an `Expr`."""
    if isinstance(value, Expr):
        value = value.formula
    elif isinstance(value, np.ndarray) and value.ndim == 0:
        return formula(value.item())
    elif isinstance(value, (bool, np.bool_)):
        return se.true if value else se.false
    elif isinstance(value, numbers.Integral):
        return se.Integer(int(value))
    elif isinstance(value, numbers.Real):
        return se.RealDouble(float(value))
    elif not isinstance(value, se.Basic):
        raise TypeError(f"a model needs numbers and symbols, not {type(value).__name__}")
    return value


def _number(value):
    e = formula(value)
    if isinstance(e, Boolean):
        raise TypeError("a condition is not a number: write np.where(condition, 1.0, 0.0)")
    return e


def _apply(function, *values):
    """One NumPy function of single values."""
    if function in _CONDITIONS:
        convert = formula if function in _LOGIC else _number
        return Expr(_CONDITIONS[function](*map(convert, values)))
    if function not in _FORMULAS:
        hint = ": two numbers are hardly ever exactly equal, use < or >" if function in (np.equal, np.not_equal) else ""
        raise TypeError(f"{function.__name__} is not possible in a model{hint}")
    args = [_number(v) for v in values]
    if function in (np.power, np.float_power) and isinstance(args[1], se.RealDouble) and float(args[1]).is_integer():
        args[1] = se.Integer(int(float(args[1])))  # `x**2.0` is `x*x`, which is faster.
    return Expr(_FORMULAS[function](*args))


class Switches:
    """The comparisons of time and states in the `np.where` of a model, each with a flag that stands for its answer."""

    def __init__(self, changing):
        self.changing = set(changing)  # The symbols that change during a solve.
        self.tables = []  # The points of each `np.interp` of the time: the solver stops at them.
        self.flags = {}  # (left, right, whether it also holds at equality) of `left < right`: the symbol of its flag.

    def replace(self, condition):
        if condition in (se.true, se.false):
            return condition
        if all(isinstance(a, Boolean) for a in condition.args):  # and, or, not
            return condition.func(*map(self.replace, condition.args))
        left, right = condition.args
        if not condition.free_symbols & self.changing:
            return condition  # The same for the whole solve.
        flag = self.flags.setdefault((left, right, isinstance(condition, se.LessThan)), se.Symbol(f"s{len(self.flags)}"))
        self.changing.add(flag)
        return se.Rational(1, 2) < flag

    def add_table(self, x, points):
        """Notes the points of a table, if it is read by the time itself and they are the same for the whole solve."""
        if not isinstance(x, Expr) or x.formula != se.Symbol("t0"):
            return False
        found = [formula(v) for v in points]
        if any(f.free_symbols & self.changing for f in found):
            return False
        self.tables.append(found)
        return True

    def keep(self, count, formulas):
        """Forgets the comparisons after the first `count` that these formulas do not need."""
        flags, read = list(self.flags.items()), set().union(*(f.free_symbols for f in formulas))
        for (left, right, _), flag in reversed(flags[count:]):  # One can depend on those before it.
            if flag in read:
                read |= left.free_symbols | right.free_symbols
        self.flags = {key: flag for i, (key, flag) in enumerate(flags) if i < count or flag in read}

    def functions(self):
        """Above zero where the comparison holds."""
        return [right - left for left, right, _ in self.flags]


_switches = ContextVar("switches", default=None)


@contextmanager
def noting(switches):
    """In this block, every `np.where` puts its comparisons in `switches`. None: it stays as written."""
    token = _switches.set(switches)
    try:
        yield switches
    finally:
        _switches.reset(token)


def stops():
    """Whether the solver has to stop where an `np.where` of now changes."""
    return _switches.get() is not None


def _notes(*values):
    """The `Recorder` of these values, if they are written on one. See arrays.py."""
    return next((v.notes for v in values if hasattr(v, "notes")), None)


def safe_where(condition, a, b):
    """As `np.where`, for protecting a formula, as in `safe_where(y.x > 0, np.log(y.x), 0.0)`. The solver never stops there."""
    with noting(None), np.errstate(all="ignore"):
        return np.where(condition, a, b)


class Constraint:
    """In place of a rate of change: an equation that always holds. `off` is how far its two sides are from each other."""
    __slots__ = ("off",)

    def __init__(self, off):
        self.off = off


def constraint(a, b):
    """For a state without a rate of change: the solver finds it so that `a` equals `b` at every time.

    `{"free": constraint(y.total, y.free + bound)}`. Both sides may be arrays. The start of such a state is a first guess.
    """
    if notes := _notes(a, b):
        return notes.constraint(a - b)
    return _each(lambda a, b: Constraint(a - b), a, b)


class Integrals:
    """The integrals in `outputs`. Each is one more state, behind those of the user: it starts at 0, and its rate is what stands in the integral."""

    def __init__(self, first):
        self.first, self.states, self.rates = first, [], []

    def state(self, rate):
        self.rates.append(_number(rate))
        if len(self.rates) > len(self.states):
            self.states.append(se.Symbol(f"y{self.first + len(self.states)}"))
        return Expr(self.states[len(self.rates) - 1])

    def of(self, rate):
        return _each(self.state, rate)

    def find(self, outputs, switches):
        """What `outputs()` returns. It is called again if there are integrals: the solver has to stop where a comparison inside one changes, but not for
        the others, as they do not matter to it."""
        token = _integrals.set(self)
        try:
            with noting(None):
                given = outputs()
            if self.states:
                count, self.rates = len(switches.flags), []
                switches.changing.update(self.states)
                with noting(switches):
                    outputs()
                switches.keep(count, self.rates)
        finally:
            _integrals.reset(token)
        return given


_integrals = ContextVar("integrals", default=None)


def integral(rate):
    """In `outputs`: the integral of `rate` over time, from the start of the solve to each saved time. An array gives one for each element.

    `{"auc": integral(y.blood)}`. It is exact to the tolerances, also across events and where an `np.where` in it changes.
    """
    if _integrals.get() is None:
        raise ValueError("integral(...) is only for `outputs` of a Model. Elsewhere, write one more state with this rate, such as {'auc': y.blood}")
    return _integrals.get().of(rate)


def sparse_dot(matrix, y):
    """`matrix @ y` for a sparse matrix of SciPy, which cannot multiply symbols itself. `y` has one axis."""
    if not isinstance(y, Symbols) and not _notes(y):
        return matrix @ y
    if y.shape != matrix.shape[1:]:
        raise ValueError(f"sparse_dot: a matrix of shape {matrix.shape} and an array of shape {y.shape}")
    if notes := _notes(y):
        return notes.sparse_dot(matrix, y)
    entries = matrix.tocoo()
    terms = [[] for _ in range(matrix.shape[0])]
    for row, column, value in zip(entries.row.tolist(), entries.col.tolist(), entries.data.tolist()):
        terms[row].append(formula(value) * _number(y[column]))
    out = np.empty(len(terms), dtype=object)
    out[:] = [Expr(se.Add(*t)) for t in terms]
    return out.view(Symbols)


def _where(condition, a, b):
    c = formula(condition)
    if not isinstance(c, Boolean):
        raise TypeError("np.where needs a comparison, such as np.where(x > 0, a, b)")
    if _switches.get() is not None:
        c = _switches.get().replace(c)
    return Expr(se.Piecewise((_number(a), c), (_number(b), True)))


def _each(function, *values):
    """`function` for every element. Arrays of different shapes are matched as NumPy does."""
    arrays = np.broadcast_arrays(*[np.asarray(v, dtype=object) for v in values])
    out = np.empty(arrays[0].shape, dtype=object)
    for i in np.ndindex(out.shape):
        out[i] = function(*[a[i] for a in arrays])
    return out[()] if out.ndim == 0 else out.view(Symbols)


class _Recorded:
    """Answers NumPy for single symbols and for arrays of them."""

    def __array_function__(self, function, types, args, kwargs):
        if function is np.where and len(args) == 3:
            return _each(_where, *args)
        if function is np.interp:
            from .tables import interp
            return interp(*args, **kwargs)
        plain = lambda v: v.view(np.ndarray) if isinstance(v, Symbols) else [plain(x) for x in v] if isinstance(v, (list, tuple)) else np.asarray(v, dtype=object) if isinstance(v, Expr) else v
        out = function(*map(plain, args), **{k: plain(v) for k, v in kwargs.items()})
        return out.view(Symbols) if isinstance(out, np.ndarray) and out.dtype == object else out


class Expr(_Recorded, np.lib.mixins.NDArrayOperatorsMixin):
    """A number that is not known yet."""
    __slots__ = ("formula",)

    def __init__(self, formula):
        self.formula = formula

    def __array_ufunc__(self, function, method, *values, **kwargs):
        if method != "__call__" or kwargs:
            return NotImplemented
        if not any(isinstance(v, np.ndarray) for v in values):
            return _apply(function, *values)
        return _each(lambda *v: _apply(function, *v), *values)

    def __bool__(self):
        raise TypeError("a model is written once for all values, so `if`, `and`, `or` and `max` cannot depend on them: use np.where(condition, a, b), &, | and np.maximum")

    def __float__(self):
        raise TypeError("the value is not known yet: use NumPy functions, such as np.exp instead of math.exp, and np.zeros_like(y) for an array to fill in, instead of np.zeros")

    def __repr__(self):
        return str(self.formula)


class Symbols(_Recorded, np.ndarray):
    """An array of `Expr`."""

    def __array_ufunc__(self, function, method, *values, out=None, **kwargs):
        if out is not None:  # As in `a *= 2`, and inside `a.mean()`.
            out[0][...] = getattr(function, method)(*values, **kwargs)
            return out[0]
        if method == "__call__" and not kwargs and (function in _FORMULAS or function in _CONDITIONS):
            return _each(lambda *v: _apply(function, *v), *values)
        # Sums, matrix products and the like add and multiply the elements themselves.
        plain = [v.view(np.ndarray) if isinstance(v, Symbols) else v for v in values]
        if function not in _FORMULAS and function is not np.matmul:
            raise TypeError(f"{function.__name__} is not possible in a model")
        found = getattr(function, method)(*plain, **kwargs)
        return found.view(Symbols) if isinstance(found, np.ndarray) else found


class Named:
    """States or parameters, by name (`y.gut`) or by position (`y[0]`, `y[2:5]`).

    `names` has the position of each number. For a part with more in it, it has the range of positions and a `Shape`.
    """
    __slots__ = ("_names", "_values")

    def __init__(self, names, values):
        self._names, self._values = names, values

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(f"there is no {name!r}, only {', '.join(list(self._names)[:20])}") from None

    def __getitem__(self, i):
        if not isinstance(i, str):
            return self._values[i]
        at, inner = self._names[i] if isinstance(self._names[i], tuple) else (self._names[i], None)
        found = self._values[at] if self._values.ndim == 1 else self._values[..., at]  # In a matrix, of every row.
        return found if inner is None else inner.split(found)

    def __len__(self):
        return len(self._values)

    def __iter__(self):
        return iter(self._values)

    def __array__(self, dtype=None, copy=None):
        return np.array(self._values, dtype=dtype)


def symbols(count, letter):
    """SymEngine symbols, and the array of them that a model function gets to see. It cannot be written to."""
    inner = [se.Symbol(f"{letter}{i}") for i in range(count)]
    seen = np.empty(count, dtype=object)
    seen[:] = [Expr(s) for s in inner]
    seen.flags.writeable = False
    return inner, seen.view(Symbols)
