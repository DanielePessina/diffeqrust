"""The derivative of a model with loops along a direction, as more steps on the tape: for second derivatives, and for recorded solves."""
import numpy as np

from . import tape as T
from .arrays import _choice

# How a step changes, from its value `v`, its arguments and their changes.
RULES = {
    T.NEG: lambda v, a, da: -da,
    T.EXP: lambda v, a, da: v * da, T.LOG: lambda v, a, da: da / a, T.SIN: lambda v, a, da: np.cos(a) * da, T.COS: lambda v, a, da: -np.sin(a) * da,
    T.TAN: lambda v, a, da: (1 + v ** 2) * da, T.ASIN: lambda v, a, da: da / (1 - a ** 2) ** 0.5, T.ACOS: lambda v, a, da: -da / (1 - a ** 2) ** 0.5,
    T.ATAN: lambda v, a, da: da / (1 + a ** 2), T.SINH: lambda v, a, da: np.cosh(a) * da, T.COSH: lambda v, a, da: np.sinh(a) * da, T.TANH: lambda v, a, da: (1 - v ** 2) * da,
    T.ADD: lambda v, a, b, da, db: da + db, T.SUB: lambda v, a, b, da, db: da - db, T.MUL: lambda v, a, b, da, db: da * b + a * db,
    T.DIV: lambda v, a, b, da, db: (da - v * db) / b,
    # At a = 0 the derivative by the exponent is 0, see `gradient` in formulas.py.
    T.POW: lambda v, a, b, da, db: b * a ** (b - 1) * da + _choice(np.less(0.0, a), v * np.log(a), np.zeros_like(a)) * db,
}


def along(tape, trace, moving, where):
    """The rows of how fast the results of `trace` change if its inputs move. `moving` says for each kind of them that does, of which kind its speeds are: new
    inputs. `where` is as in `Trace`."""
    change = np.zeros(len(trace.op) + 1, np.int64)  # For each step, the row of its change. T.ZERO: it has none.
    assert T.ZERO == 0
    for kind, speed in moving.items():
        if len(own := np.flatnonzero((trace.op == T.INPUT) & (trace.value == kind))):
            place = trace.a[own] - where[kind]
            change[own] = tape.inputs(speed, int(place.max()) + 1)[place]
    value = lambda rows: tape.values(trace.origin[rows])
    for rows in trace.levels[1:]:
        for op in np.unique(trace.op[rows]):
            own = rows[trace.op[rows] == op]
            if op == T.SUM:
                terms, which = trace.terms_of(own)
                change[own] = tape.sums(change[terms], which, len(own))
            elif op == T.WHERE:
                a, b = change[trace.b[own]], change[trace.c[own]]
                change[own] = np.where((a == T.ZERO) & (b == T.ZERO), T.ZERO, tape.apply(T.WHERE, trace.origin[trace.a[own]], a, b))
            elif op in RULES:
                args = [side[own] for side in (trace.a, trace.b) if side[own[0]] >= 0]
                moved = [tape.values(change[a]) for a in args]
                change[own] = tape.rows(RULES[op](value(own), *map(value, args), *moved))
    return change[trace.out]
