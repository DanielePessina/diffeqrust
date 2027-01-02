"""What a model function sees instead of numbers, when its steps are noted in `Notes`: single values and arrays of them.

An array of values is an array of rows of the notes. What only moves numbers, such as `np.roll` or a slice, is done by NumPy on these rows,
and is no step at all.
"""
import numbers

import numpy as np

from . import notes as N
from .notes import NoLoops

_STEPS = {np.add: N.ADD, np.subtract: N.SUB, np.multiply: N.MUL, np.true_divide: N.DIV, np.power: N.POW, np.float_power: N.POW, np.negative: N.NEG,
          np.exp: N.EXP, np.log: N.LOG, np.sin: N.SIN, np.cos: N.COS, np.tan: N.TAN, np.arcsin: N.ASIN, np.arccos: N.ACOS, np.arctan: N.ATAN,
          np.sinh: N.SINH, np.cosh: N.COSH, np.tanh: N.TANH, np.less: N.LESS, np.less_equal: N.LESS_EQUAL}
_LOGIC = {np.logical_and: N.AND, np.bitwise_and: N.AND, np.logical_or: N.OR, np.bitwise_or: N.OR, np.logical_not: N.NOT, np.invert: N.NOT}


def _choice(condition, a, b):
    """As `np.where`, but the solver does not stop there."""
    notes = condition.notes
    return notes.values(notes.apply(N.WHERE, condition.rows, notes.rows(a), notes.rows(b)))


def _larger(a, b):
    return _choice(np.less_equal(b, a), a, b)


def _power(notes, a, b):
    """As `_power` in symbols.py: a root of a choice has no slope at 0."""
    found = notes.values(notes.apply(N.POW, notes.rows(a), notes.rows(b)))
    known = not isinstance(b, Traced)
    if known and (np.ndim(b) or float(b).is_integer() or b < 0) or not _has_choice(notes, notes.rows(a)):
        return found
    apart = np.logical_or(np.less(a, 0.0), np.less(0.0, a))
    return _choice(apart if known else np.logical_or(apart, np.less_equal(b, 0.0)), found, 0.0)


def _has_choice(notes, rows):
    """Whether one of these values is a choice, or a sum, a product or the like of one."""
    rows = np.unique(rows)
    while len(rows):
        kinds, a, b = notes.look(rows)
        if (kinds == N.WHERE).any():
            return True
        rows = np.unique(np.concatenate([a[np.isin(kinds, _SIMPLE)], b[np.isin(kinds, _SIMPLE[1:])]]))
    return False


_SIMPLE = N.NEG, N.ADD, N.SUB, N.MUL, N.DIV

# Functions that are a few steps.
_WRITTEN_OUT = {
    np.positive: lambda a: a, np.square: lambda a: a ** 2, np.reciprocal: lambda a: 1 / a, np.sqrt: lambda a: a ** 0.5, np.cbrt: lambda a: a ** (1 / 3),
    np.exp2: lambda a: 2 ** a, np.expm1: lambda a: np.exp(a) - 1, np.log1p: lambda a: np.log(1 + a), np.log2: lambda a: np.log(a) / np.log(2.0),
    np.log10: lambda a: np.log(a) / np.log(10.0), np.greater: lambda a, b: np.less(b, a), np.greater_equal: lambda a, b: np.less_equal(b, a),
    np.maximum: _larger, np.fmax: _larger, np.minimum: lambda a, b: _choice(np.less_equal(a, b), a, b), np.fmin: lambda a, b: _choice(np.less_equal(a, b), a, b),
    np.absolute: lambda a: _larger(a, -a), np.fabs: lambda a: _larger(a, -a),
}


def _binary(function, turned=False):
    return (lambda self, other: self._step(function, other, self)) if turned else lambda self, other: self._step(function, self, other)


class Traced:
    """What single values and arrays have in common: operators, and the answers to NumPy's calls
    (https://numpy.org/doc/stable/user/basics.interoperability.html)."""
    __slots__ = ("notes", "rows")

    def __init__(self, notes, rows):
        self.notes, self.rows = notes, rows

    __add__, __radd__ = _binary(np.add), _binary(np.add, True)
    __sub__, __rsub__ = _binary(np.subtract), _binary(np.subtract, True)
    __mul__, __rmul__ = _binary(np.multiply), _binary(np.multiply, True)
    __truediv__, __rtruediv__ = _binary(np.true_divide), _binary(np.true_divide, True)
    __pow__, __rpow__ = _binary(np.power), _binary(np.power, True)
    __matmul__, __rmatmul__ = _binary(np.matmul), _binary(np.matmul, True)
    __lt__, __le__, __gt__, __ge__ = _binary(np.less), _binary(np.less_equal), _binary(np.greater), _binary(np.greater_equal)
    __eq__, __ne__ = _binary(np.equal), _binary(np.not_equal)
    __and__, __rand__ = _binary(np.logical_and), _binary(np.logical_and, True)
    __or__, __ror__ = _binary(np.logical_or), _binary(np.logical_or, True)
    __neg__ = lambda self: self._step(np.negative, self)
    __pos__ = lambda self: self
    __abs__ = lambda self: self._step(np.absolute, self)
    __invert__ = lambda self: self._step(np.logical_not, self)
    __hash__ = None

    def _step(self, function, *values):
        notes = self.notes
        if function in (np.power, np.float_power):
            return _power(notes, *values)
        if function in _STEPS:
            return notes.values(notes.apply(_STEPS[function], *map(notes.rows, values)))
        if function in _WRITTEN_OUT:
            return _WRITTEN_OUT[function](*values)
        if function in _LOGIC:
            return notes.values(notes.apply(_LOGIC[function], *map(notes.conditions, values)))
        if function is np.matmul:
            return _matmul(*values)
        raise NoLoops(f"np.{function.__name__}")

    def __array_ufunc__(self, function, method, *values, **more):
        if method == "reduce" and function is np.add:
            return _sum(*values, **more)
        if method != "__call__" or more:
            raise NoLoops(f"np.{function.__name__}" + ("" if method == "__call__" else f".{method}"))
        return self._step(function, *values)

    def __array_function__(self, function, types, args, more):
        if function in _MOVES:
            return _move(self.notes, function, *args, **more)
        if function in _FUNCTIONS:
            try:
                return _FUNCTIONS[function](*args, **more)
            except TypeError as e:
                if "argument" in str(e):  # One that we do not know.
                    raise NoLoops(f"np.{function.__name__} with these arguments") from e
                raise
        raise NoLoops(f"np.{function.__name__}")

    def __bool__(self):
        raise TypeError("a value that is not known yet cannot decide an `if`: use np.where")

    def __float__(self):
        raise TypeError("the value is not known yet")

    shape = property(lambda self: np.shape(self.rows))
    ndim = property(lambda self: np.ndim(self.rows))
    size = property(lambda self: np.size(self.rows))


class Value(Traced):
    """One number that is not known yet."""
    __slots__ = ()

    def __getitem__(self, i):
        if i != ():  # `x[()]` is `x`, as for the numbers of NumPy.
            raise TypeError("this is one number, not an array")
        return self


class Values(Traced):
    """An array of them."""
    __slots__ = ()
    T = property(lambda self: Values(self.notes, self.rows.T))

    def __len__(self):
        return len(self.rows)

    def __iter__(self):
        return (self.notes.values(rows) for rows in self.rows)

    def __getitem__(self, i):
        return self.notes.values(self.rows[i])

    def __setitem__(self, i, new):
        self.rows[i] = self.notes.rows(new)

    def __array__(self, dtype=None, copy=None):
        """Single values, one by one."""
        out = np.empty(self.rows.size, dtype=object)
        out[:] = [Value(self.notes, row) for row in self.rows.ravel().tolist()]
        return out.reshape(self.rows.shape)

    def __getattr__(self, name):
        """Methods that are also functions of NumPy, such as `y.sum()`."""
        if name in _METHODS:
            return lambda *args, **more: getattr(np, name)(self, *args, **more)
        raise AttributeError(name) if name.startswith("__") or not hasattr(np.ndarray, name) else NoLoops(f"the method `{name}` of an array")

    def reshape(self, *shape, **more):
        return self.notes.values(self.rows.reshape(*shape, **more))

    def transpose(self, *axes):
        return self.notes.values(self.rows.transpose(*axes))

    def flatten(self):
        return self.notes.values(self.rows.flatten())


_METHODS = {"sum", "dot", "mean", "cumsum", "prod", "ravel", "repeat", "take", "squeeze", "swapaxes", "diagonal", "copy", "trace"}


def _in_place(function):
    """`a += b` changes the array itself, and so everything that is a view of it."""
    def change(self, other):
        self.rows[...] = self.notes.rows(self._step(function, self, other))
        return self
    return change


for _name, _function in (("add", np.add), ("sub", np.subtract), ("mul", np.multiply), ("truediv", np.true_divide), ("pow", np.power)):
    setattr(Values, f"__i{_name}__", _in_place(_function))


class Recorder(N.Notes):
    """Notes that take and give what a model function works with."""

    def values(self, rows):
        if type(rows) is int:  # Most often, and the quickest to see.
            return Value(self, rows)
        return Values(self, rows) if np.ndim(rows) else Value(self, int(rows))

    def rows(self, given):
        """The rows of values and numbers, single ones or arrays."""
        if isinstance(given, Traced):
            return given.rows
        if isinstance(given, numbers.Real):
            return self.number(given)
        given = np.asarray(given)
        if given.dtype == object:
            each = np.array([self.rows(v) for v in given.ravel()], np.int64).reshape(given.shape)
            return each if each.ndim else int(each)
        if given.dtype.kind not in "biuf":
            raise TypeError(f"a model needs numbers, not {given.dtype}")
        return self.constants(given) if given.ndim else self.number(given)

    def conditions(self, given):
        """The rows of conditions. True and False are written as a comparison of numbers."""
        return given.rows if isinstance(given, Traced) else self.apply(N.LESS, N.ZERO, self.rows(np.asarray(given, bool).astype(float)))

    def flags(self, rows):
        """These conditions, with a FLAG around each comparison in them: the solver will stop where it changes."""
        found, inverse = np.unique(rows, return_inverse=True)
        (kinds, a, b), new = self.look(found), found.copy()
        for kind in np.unique(kinds):
            at = kinds == kind
            if kind in (N.LESS, N.LESS_EQUAL):
                new[at] = self.many(N.FLAG, found[at])
            elif kind in (N.AND, N.OR):
                new[at] = self.many(kind, self.flags(a[at]), self.flags(b[at]))
            elif kind == N.NOT:
                new[at] = self.many(kind, self.flags(a[at]))
        return new[inverse].reshape(np.shape(rows))

    def constraint(self, off):
        return self.values(self.apply(N.CONSTRAINT, off.rows))

    def sparse_dot(self, matrix, y):
        entries = matrix.tocoo()
        return self.values(self.products(self.constants(entries.data), y.rows[entries.col], entries.row.astype(np.int64), matrix.shape[0]))


# ---- What only moves values. The number says how many arguments are arrays of values, from the first on.
_MOVES = {f: 1 for f in (np.roll, np.concatenate, np.stack, np.vstack, np.hstack, np.dstack, np.column_stack, np.block, np.reshape, np.transpose, np.ravel, np.broadcast_to,
                         np.repeat, np.tile, np.flip, np.fliplr, np.flipud, np.rot90, np.squeeze, np.expand_dims, np.moveaxis, np.swapaxes, np.rollaxis, np.take, np.split, np.array_split,
                         np.atleast_1d, np.atleast_2d, np.atleast_3d, np.diag, np.diagflat, np.diagonal, np.tril, np.triu, np.delete, np.copy, np.take_along_axis, np.zeros_like, np.compress)}
_MOVES |= {np.append: 2}


def _move(notes, function, *args, **more):
    count = _MOVES[function]
    if any(_has_values(v) for v in [*args[count:], *more.values()]):
        raise NoLoops(f"np.{function.__name__} with these arguments")
    of = lambda given: type(given)(map(of, given)) if isinstance(given, (list, tuple)) and any(map(_has_values, given)) else np.asarray(notes.rows(given))
    more.pop("subok", None)
    return _wrapped(notes, function(*map(of, args[:count]), *args[count:], **more))


def _has_values(given):
    return isinstance(given, Traced) or isinstance(given, (list, tuple)) and any(map(_has_values, given))


def _wrapped(notes, out):
    return type(out)(_wrapped(notes, part) for part in out) if isinstance(out, (list, tuple)) else notes.values(out)


# ---- What is made of sums and other steps.
def _notes(*values):
    return next(v.notes for v in values if isinstance(v, Traced))


def _arrays(notes, *values):
    return [np.asarray(notes.rows(v)) for v in values]


def _sum(a, axis=None, dtype=None, out=None, keepdims=False):
    if out is not None and out != (None,) or dtype is not None:
        raise NoLoops("np.sum with these arguments")
    notes, (rows,) = _notes(a), _arrays(_notes(a), a)
    axes = tuple(range(rows.ndim)) if axis is None else tuple(np.atleast_1d(np.arange(rows.ndim)[np.asarray(axis)]).tolist())
    kept = [i for i in range(rows.ndim) if i not in axes]
    shape = [rows.shape[i] for i in kept]
    lines = rows.transpose(*kept, *axes).reshape(int(np.prod(shape)), -1)
    found = notes.sums(lines.ravel(), np.repeat(np.arange(len(lines)), lines.shape[1]), len(lines))
    found = found.reshape([1 if i in axes else rows.shape[i] for i in range(rows.ndim)] if keepdims else shape)
    return notes.values(found)


def _mean(a, axis=None, **more):
    total = _sum(a, axis, **more)
    return total * (total.size / a.size)


def _einsum(formula, *values, **more):
    """Sums of products, such as `ij,j->i`. Every product is a row, so `ij,jk->ik` of large matrices is too much for this."""
    if more or not isinstance(formula, str) or "." in formula or len(values) > 2:
        raise NoLoops("np.einsum with these arguments")
    notes = _notes(*values)
    left, _, right = formula.replace(" ", "").partition("->")
    letters = left.split(",")
    if "->" not in formula:
        right = "".join(sorted(s for s in set(left) - {","} if left.count(s) == 1))
    arrays = _arrays(notes, *values)
    sizes = {s: n for word, a in zip(letters, arrays) for s, n in zip(word, a.shape)}
    order = right + "".join(sorted(set(sizes) - set(right)))
    count = int(np.prod([sizes[s] for s in order]))
    if count > N.ROWS:
        raise N.TooMuch(f"a product with {count:,} terms", [notes.count - 1])
    grid = dict(zip(order, np.indices([sizes[s] for s in order]).reshape(len(order), -1)))
    factors = [a[tuple(grid[s] for s in word)] for word, a in zip(letters, arrays)]
    shape = [sizes[s] for s in right]
    owners = np.arange(count) // max(count // max(int(np.prod(shape)), 1), 1)
    size = int(np.prod(shape))
    found = notes.products(*factors, owners, size) if len(factors) == 2 else notes.sums(factors[0], owners, size)
    found = found.reshape(shape)
    return notes.values(found)


def _matmul(a, b):
    """As `a @ b`, for arrays with one or two axes."""
    forms = {(1, 1): "i,i->", (2, 1): "ij,j->i", (1, 2): "i,ij->j", (2, 2): "ij,jk->ik"}
    if (np.ndim(a), np.ndim(b)) not in forms:
        raise NoLoops("a product of arrays with more than two axes")
    if np.shape(a)[-1] != np.shape(b)[0]:
        raise ValueError(f"a product of arrays of shapes {np.shape(a)} and {np.shape(b)}")
    return _einsum(forms[np.ndim(a), np.ndim(b)], a, b)


def _dot(a, b):
    return a * b if 0 in (np.ndim(a), np.ndim(b)) else _matmul(a, b)


def _convolve(a, b, mode="full"):
    notes = _notes(a, b)
    if len(a) < len(b):
        a, b = b, a
    a, b = _arrays(notes, a, b)
    n, m = len(a), len(b)
    if n * m > N.ROWS:
        raise N.TooMuch(f"a convolution with {n * m:,} terms", [notes.count - 1])
    i, j = np.repeat(np.arange(n), m), np.tile(np.arange(m), n)
    first, count = {"full": (0, n + m - 1), "same": ((m - 1) // 2, n), "valid": (m - 1, n - m + 1)}[mode]
    there = (i + j >= first) & (i + j < first + count)
    i, j = i[there], j[there]
    return notes.values(notes.products(a[i], b[j], i + j - first, count))


def _cumsum(a, axis=None):
    """Element `k` is the sum of the first `k + 1`: with loops that is no slower than it sounds, but there is a limit."""
    a = np.ravel(a) if axis is None else np.moveaxis(a, axis, -1)
    n = a.shape[-1]
    if a.size * (n + 1) // 2 > N.ROWS:
        raise N.TooMuch("np.cumsum of so many numbers", [a.notes.count - 1])
    lines = a.rows.reshape(-1, n)
    k, i = np.tril_indices(n)
    found = a.notes.sums(lines[:, i].ravel(), (np.arange(len(lines))[:, None] * n + k).ravel(), a.size)
    out = a.notes.values(found.reshape(a.shape))
    return out if axis is None else np.moveaxis(out, -1, axis)


def _prod(a, axis=None):
    a = np.ravel(a) if axis is None else np.moveaxis(a, axis, 0)
    out = a[0]
    for factor in a[1:]:
        out = out * factor
    return out


def _diff(a, n=1, axis=-1):
    for _ in range(n):
        a = np.moveaxis(a, axis, 0)
        a = np.moveaxis(a[1:] - a[:-1], 0, axis)
    return a


def _where(condition, *sides):
    if len(sides) != 2:
        raise NoLoops("np.where without values")
    notes = _notes(condition, *sides)
    if not isinstance(condition, Traced):  # Known already.
        a, b = _arrays(notes, *sides)
        rows = np.where(np.asarray(condition, bool), a, b)
        return notes.values(rows)
    from .symbols import stops
    rows = condition.rows
    if stops():
        rows = notes.flags(np.asarray(rows))
        rows = rows if rows.ndim else int(rows)
    return notes.values(notes.apply(N.WHERE, rows, *map(notes.rows, sides)))


def _interp(*args, **more):
    from .tables import interp
    return interp(*args, **more)


def _pad(a, width, mode="constant", constant_values=0, **more):
    if mode not in ("constant", "edge", "wrap", "reflect", "symmetric") or more:
        raise NoLoops(f"np.pad with mode={mode!r}")
    if mode == "constant":
        if _has_values(constant_values) or np.ndim(constant_values):
            raise NoLoops("np.pad with these arguments")
        return a.notes.values(np.pad(a.rows, width, constant_values=a.notes.number(constant_values)))
    return a.notes.values(np.pad(a.rows, width, mode))


def _full_like(a, value):
    return a.notes.values(np.broadcast_to(a.notes.rows(value), a.shape).copy())


def _outer(a, b):
    return np.ravel(a)[:, None] * np.ravel(b)[None, :]


def _trapezoid(y, x=None, dx=1.0, axis=-1):
    y = np.moveaxis(y, axis, -1) if isinstance(y, Traced) else np.moveaxis(np.asarray(y), axis, -1)
    return ((dx if x is None else np.diff(x)) * (y[..., 1:] + y[..., :-1])).sum(axis=-1) / 2


_FUNCTIONS = {np.sum: _sum, np.mean: _mean, np.einsum: _einsum, np.dot: _dot, np.vdot: _dot, np.inner: lambda a, b: _dot(a, np.transpose(b)), np.outer: _outer, np.convolve: _convolve,
              np.cumsum: _cumsum, np.prod: _prod, np.diff: _diff, np.where: _where, np.interp: _interp, np.pad: _pad, np.trace: lambda a: np.diagonal(a).sum(),
              np.ones_like: lambda a: _full_like(a, 1.0), np.full_like: _full_like, np.shape: lambda a: a.shape, np.ndim: lambda a: a.ndim, np.size: lambda a: a.size}
if hasattr(np, "trapezoid"):  # From NumPy 2.
    _FUNCTIONS[np.trapezoid] = _trapezoid
