"""The derivative of a model with loops along a direction, as more steps in the notes: for second derivatives, and for recorded solves."""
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
