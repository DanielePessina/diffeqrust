"""Derivatives as more steps in the notes: along a direction, for second derivatives and recorded solves, and by each input, for a matrix.

Both go forwards through the steps with the chain rule (Griewank and Walther, Evaluating Derivatives, 2nd ed., 2008, chapter 3)."""
import numpy as np

from . import notes as N
from .arrays import _choice

# How a step changes, from its value `v`, its arguments and their changes.
RULES = {
    N.NEG: lambda v, a, da: -da,
    N.EXP: lambda v, a, da: v * da, N.LOG: lambda v, a, da: da / a, N.SIN: lambda v, a, da: np.cos(a) * da, N.COS: lambda v, a, da: -np.sin(a) * da,
    N.TAN: lambda v, a, da: (1 + v ** 2) * da, N.ASIN: lambda v, a, da: da / (1 - a ** 2) ** 0.5, N.ACOS: lambda v, a, da: -da / (1 - a ** 2) ** 0.5,
    N.ATAN: lambda v, a, da: da / (1 + a ** 2), N.SINH: lambda v, a, da: np.cosh(a) * da, N.COSH: lambda v, a, da: np.sinh(a) * da, N.TANH: lambda v, a, da: (1 - v ** 2) * da,
    N.ADD: lambda v, a, b, da, db: da + db, N.SUB: lambda v, a, b, da, db: da - db, N.MUL: lambda v, a, b, da, db: da * b + a * db,
    N.DIV: lambda v, a, b, da, db: (da - v * db) / b,
    # At a = 0 the derivative by the exponent is 0, see `gradient` in formulas.py.
    N.POW: lambda v, a, b, da, db: b * a ** (b - 1) * da + _choice(np.less(0.0, a), v * np.log(a), np.zeros_like(a)) * db,
}


def along(notes, trace, moving, where):
    """The rows of how fast the results of `trace` change if its inputs move. `moving` says for each kind of them that does, of which kind its speeds are: new
    inputs. `where` is as in `Trace`."""
    change = np.zeros(len(trace.op) + 1, np.int64)  # For each step, the row of its change. N.ZERO: it has none.
    assert N.ZERO == 0
    for kind, speed in moving.items():
        if len(own := np.flatnonzero((trace.op == N.INPUT) & (trace.value == kind))):
            place = trace.a[own] - where[kind]
            change[own] = notes.inputs(speed, int(place.max()) + 1)[place]
    value = lambda rows: notes.values(trace.origin[rows])
    for rows in trace.levels[1:]:
        for op in np.unique(trace.op[rows]):
            own = rows[trace.op[rows] == op]
            if op == N.SUM:
                terms, which = trace.terms_of(own)
                change[own] = notes.sums(change[terms], which, len(own))
            elif op == N.WHERE:
                a, b = change[trace.b[own]], change[trace.c[own]]
                change[own] = np.where((a == N.ZERO) & (b == N.ZERO), N.ZERO, notes.apply(N.WHERE, trace.origin[trace.a[own]], a, b))
            elif op in RULES:
                args = [side[own] for side in (trace.a, trace.b) if side[own[0]] >= 0]
                moved = [notes.values(change[a]) for a in args]
                change[own] = notes.rows(RULES[op](value(own), *map(value, args), *moved))
    return change[trace.out]


def by_each(notes, trace, first, count):
    """The derivatives of the results of `trace` by `count` inputs, from place `first` on, that are not always zero: the row of each in the notes, its result
    and its input, one input after another.

    Each step gets its derivative by each input that it depends on, from those of the steps that it reads. So the work is at most that of the steps times
    `count`, also where a formula that is written out would be far longer, as in a recurrence."""
    if (len(trace.op) + 1) * count > N.ROWS * 10:
        raise N.TooMuch("too many steps for so many inputs", trace.origin[trace.out])
    change = np.zeros((len(trace.op) + 1, count), np.int64)
    inputs = np.flatnonzero((trace.op == N.INPUT) & (trace.a >= first) & (trace.a < first + count))
    change[inputs, trace.a[inputs] - first] = N.ONE
    for rows in trace.levels[1:]:
        for op in np.unique(trace.op[rows]):
            own = rows[trace.op[rows] == op]
            if op == N.SUM:
                terms, which = trace.terms_of(own)
                k, column = np.nonzero(change[terms])
                sums, place = np.unique(which[k] * count + column, return_inverse=True)
                change[own[sums // count], sums % count] = notes.sums(change[terms[k], column], place, len(sums))
            elif op == N.WHERE:
                a, b = change[trace.b[own]], change[trace.c[own]]
                k, column = np.nonzero(a | b)
                change[own[k], column] = notes.apply(N.WHERE, trace.origin[trace.a[own[k]]], a[k, column], b[k, column])
            elif op in RULES:
                args = [side[own] for side in (trace.a, trace.b) if side[own[0]] >= 0]
                changes = [change[a] for a in args]
                k, column = np.nonzero(np.bitwise_or.reduce(changes))
                if len(k):
                    change[own[k], column] = _chain(notes, op, trace.origin[own], [trace.origin[a] for a in args], k, [c[k, column] for c in changes])
    column, result = np.nonzero(change[trace.out].T)
    return change[trace.out[result], column], result, column


def _chain(notes, op, value, args, k, changes):
    """How steps of one kind change, if the arguments of step `k[i]` change by `changes[...][i]`."""
    if op in (N.NEG, N.ADD, N.SUB):
        return notes.rows(RULES[op](None, *[None] * len(args), *map(notes.values, changes)))
    total = np.zeros(len(k), np.int64)
    for i, change in enumerate(changes):
        if change.any():
            # The derivative by this argument alone. All inputs share it, so an `exp` in it is worked out once.
            one = [notes.values(np.full(len(value), N.ONE if j == i else N.ZERO)) for j in range(len(args))]
            slope = notes.rows(RULES[op](notes.values(value), *map(notes.values, args), *one))
            total = notes.apply(N.ADD, total, notes.apply(N.MUL, slope[k], change))
    return total
