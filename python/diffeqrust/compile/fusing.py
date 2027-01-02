"""Fewer loops over large arrays: what one pass can do alone is one pass, and stays in registers.

`values` in loops.py stores what several formulas read. In a grid these are many arrays, larger than the nearest memory of the processor, and most of their
numbers are read in one place only. Two steps, as in G. R. Gao, R. Olsen, V. Sarkar and R. Thekkath, Collective loop fusion for array contraction, Languages
and Compilers for Parallel Computing, LNCS 757 (1993), 10.1007/3-540-57502-2_53:

1. Loops with the same passes become one.
2. A value that only one pass reads is worked out in that pass, and not stored.

What several passes read, such as a flux between two cells, is still worked out once and stored. Two kinds of loops stay as they are, and what they read is
stored: sums, which neighbours.py needs in their simple form, and loops that call a function such as `exp`. That costs far more than a load, and only loops
that read neighbours get the quick ones of arithmetic.py.
"""
from itertools import compress

import numpy as np
import symengine as se

from .loops import Loop, Slots
from .machine import FUNCTIONS

NOBODY, SEVERAL = -1, -2
PASSES = 1 << 32  # More than a loop has. Pass `i` of loop `k` has the number `k * PASSES + i`.


def fused(loops, count):
    """These loops, as fewer. `count`: how many rows the trace has."""
    loops = _joined(loops, count)
    reader, place = np.full(count, NOBODY), np.empty(count, np.int64)  # For each stored value, the pass that reads it, and its place among others.
    for k in reversed(range(len(loops))):  # So that all loops that read a value are seen before the one that makes it.
        loop = loops[k]
        if loop.base == "stored" and loop.own:
            kept = [not _moved(loops, loop.slots, target, part, reader, place) for (target, _), part in zip(loop.statements, loop.own)]
            loop.statements, loop.own = list(compress(loop.statements, kept)), list(compress(loop.own, kept))
        if loop.statements:
            _note_reads(loop, k, reader)
    return [loop for loop in loops if loop.statements]


def _joined(loops, count):
    """Step 1. A loop joins one before it if no loop from there on makes what it reads. Each formula becomes one of `own`, so a statement is only its symbol.
    A loop without `own` stays as it is."""
    joined, maker = [], np.full(count, -1)
    for loop in loops:
        stays = loop.add or any(_calls(se.sympify(f)) for _, f in loop.statements)
        last = max((maker[column].max() for array, column in loop.slots.columns.values() if array == "stored"), default=-1)
        k = None if stays else next((k for k in range(len(joined) - 1, last, -1) if joined[k].own and _alike(joined[k], loop)), None)
        if k is None:
            k = len(joined)
            joined.append(loop if stays else Loop(Slots(), [], loop.base, False))
        for target, f in loop.statements:
            if not stays:
                value = se.Symbol(f"value{len(joined[k].own)}")
                joined[k].statements.append((target, value))
                joined[k].own.append((value, f, _names(joined[k].slots, loop.slots, {s: s for s in loop.slots.columns if s in f.free_symbols})))
            if loop.base == "stored":
                maker[target] = k
    return joined


def _names(slots, other, names, pick=slice(None)):
    """`names` says which symbol of `other` each symbol of a formula is. Returns the same for `slots`. The formula stays as it is: with new symbols in it,
    SymEngine would add up its terms in another order. `pick`: which passes of the other loop these are."""
    return {s: slots.symbol(other.columns[old][0], other.columns[old][1][pick]) for s, old in names.items()}


def _calls(f):
    """Whether the formula calls a function. `exp` is a power of e for SymEngine. A root or another power is none here."""
    return type(f).__name__.lower() in FUNCTIONS or f.is_Pow is True and f.args[0] == se.E or any(map(_calls, f.args))


def _alike(a, b):
    """Whether two loops have the same passes: as many, and in each of them both read some number that is another one in other passes."""
    if a.base != b.base or len(a) != len(b):
        return False
    moving = lambda loop: {(array, column.tobytes()) for array, column in loop.slots.columns.values() if (column != column[0]).any()}
    return bool(moving(a) & moving(b))


def _note_reads(loop, k, reader):
    """Notes which pass reads each value."""
    own = k * PASSES + np.arange(len(loop))
    for array, column in loop.slots.columns.values():
        if array == "stored":
            before = reader[column]
            reader[column] = own if loop.own else SEVERAL
            reader[column[(before != NOBODY) & (before != own) | (reader[column] != own)]] = SEVERAL


def _moved(loops, slots, target, part, reader, place):
    """Step 2, for the values that go to `target`: puts their `part` of `own` into the loops that read them, if only one pass reads each."""
    if (reader[target] < 0).any():
        return False
    place[:] = -1
    place[target] = np.arange(len(target))
    readers = np.unique(reader[target] // PASSES).tolist()
    found = [(k, s, place[column]) for k in readers for s, (array, column) in loops[k].slots.columns.items() if array == "stored" and (place[column] >= 0).any()]
    if any((pick < 0).any() for _, _, pick in found):  # In other passes, the symbol is a value of another formula.
        return False
    for k, s, pick in found:
        to, (_, f, names) = loops[k], part
        del to.slots.columns[s]
        to.own.insert(0, (s, f, _names(to.slots, slots, names, pick)))
    for k in readers:
        _note_reads(loops[k], k, reader)
    return True
