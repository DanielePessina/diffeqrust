"""The steps of a model's functions as one table, for models with loops. See docs/loops.md.

Each number that is worked out is a row: which step made it, and the rows that it was made from. A step on an array of 4,096 numbers adds
4,096 rows at once. So a grid is as quick to read as a model with one cell, and equal formulas can be found with NumPy.
"""
import sys
from hashlib import sha1
from pathlib import Path

import numpy as np

from .ordering import order_of, starts_of

# The steps. An INPUT is the time, a state, a parameter and so on. A SUM has its terms in a list of its own.
(CONST, INPUT, FLAG, SAME, CONSTRAINT, SUM, LESS, LESS_EQUAL, AND, OR, NOT, WHERE, NEG, ADD, SUB, MUL, DIV, POW,
 EXP, LOG, SIN, COS, TAN, ASIN, ACOS, ATAN, SINH, COSH, TANH) = range(29)
CONDITIONS = (LESS, LESS_EQUAL, AND, OR, NOT, FLAG, SAME)  # SAME: a flag at which the solver does not stop, as it stays as it is.
# The kinds of inputs, in the order in which a compiled function finds them.
TIME, STATE, PARAMETER, SWITCH, AMOUNT, ALONG, ALONG_TIME, ALONG_PARAMETER = range(8)

ZERO, ONE = 0, 1    # The rows of the numbers 0 and 1. So arrays that NumPy fills with zeros, as `np.tril` does, are right as they are.
LINE = 8            # Numbers that the processor loads together.
ROWS = 5_000_000    # A model with more steps than this is too large to be written out.


class NoLoops(Exception):
    """This model has to go the slow way. `rows`: the steps that are the reason, if they are known."""

    def __init__(self, why, rows=()):
        super().__init__(why)
        self.rows = rows


class TooMuch(NoLoops):
    """A limit was passed. Without loops this model will be slow however few states it has, so the user is told in any case."""


class Notes:
    """The table, in pieces: `pieces` has (single, op, a, b, c, value) for each step on an array, and for steps on single numbers that came
    one after another. `a`, `b` and `c` are rows, or -1. An INPUT has its number in `a` and its kind in `value`."""

    def __init__(self, notes_lines=False):
        self.count, self.pieces, self.starts, self._whole = 0, [], [], None
        self._single = []                  # Steps on single numbers that are not a piece yet: (op, a, b, c, value).
        self.owners, self.terms = [], []   # Term `terms[k]` belongs to the sum `owners[k]`.
        self.added = 0                     # How many terms that are.
        # `_known`: steps that were made before. The same step gives the same row.
        self.lines = [] if notes_lines else None  # For each step: its first row, and the line of the user's code.
        self.forget()

    def forget(self):
        """Forgets which steps were made, to save memory."""
        self._known = {(CONST, -1, -1, -1, 0.0): ZERO, (CONST, -1, -1, -1, 1.0): ONE} if self.count else {}
        self.number(0.0), self.number(1.0)

    def number(self, value):
        """The row of a number."""
        return self.one(CONST, -1, value=float(value))

    def one(self, op, a, b=-1, c=-1, value=0.0):
        """A step on single numbers. Returns its row."""
        step = op, a, b, c, value
        key = step if value == value else (op, a, b, c, "nan")
        row = self._known.get(key)
        if row is None:
            row = self._known[key] = self.count
            if self.lines is not None:
                self.lines.append((row, _line()))
            if not self._single:
                self.starts.append(row)
            self._single.append(step)
            self._grow(1)
        return row

    def many(self, op, *args, value=None):
        """A step on arrays of rows with one shape. Returns the new rows in that shape."""
        size = args[0].size
        if not size:
            return np.empty(args[0].shape, np.int64)
        axes = _nearest_last(args)
        args = [a.transpose(axes) for a in args]
        shape, back = args[0].shape, np.argsort(axes)
        args = [np.array(a).ravel() for a in args]  # Copies, as the user may write into these arrays later.
        key = None
        if op != SUM:
            digest = sha1(np.array([op, *shape]))
            for column in [*args, *([] if value is None else [value])]:
                digest.update(np.ascontiguousarray(column))
            key = digest.digest()
            if key in self._known:
                return self._known[key].reshape(shape).transpose(back).copy()
        if self.lines is not None:
            self.lines.append((self.count, _line()))
        self._close()
        none = np.full(size, -1)
        self.starts.append(self.count)
        self.pieces.append((False, np.full(size, op), *args, *[none] * (3 - len(args)), np.zeros(size) if value is None else value))
        rows = np.arange(self.count, self.count + size)
        self._grow(size)
        if key:
            self._known[key] = rows
        return rows.reshape(shape).transpose(back).copy()

    def _grow(self, size):
        self.count += size
        if self.count > ROWS:
            raise TooMuch(f"more than {ROWS:,} steps", [self.count - 1])

    def _close(self):
        """The steps on single numbers so far become a piece."""
        if self._single:
            self.pieces.append((True, *(np.array(v, float if i == 4 else np.int64) for i, v in enumerate(zip(*self._single)))))
            self._single = []

    def constants(self, values):
        """The rows of an array of numbers. All zeros are one row, and so are all ones."""
        values = np.asarray(values, float)
        rows = self.many(CONST, np.full(values.shape, -1), value=values.flatten())
        return np.where(values == 0, ZERO, np.where(values == 1, ONE, rows))

    def inputs(self, kind, count, first=0):
        return self.many(INPUT, np.arange(first, first + count), value=np.full(count, float(kind)))

    def apply(self, op, *args):
        """A step on rows, single ones or arrays. Where it changes nothing, as `1 * x` or `x + 0`, there is no new row."""
        if all([type(a) is int for a in args]):
            if min(args) <= ONE:  # Only the numbers 0 and 1 can leave nothing to do.
                for there, result in self._nothing_to_do(op, *args):
                    if there:
                        return result
            return self.one(op, *args)
        args = np.broadcast_arrays(*args)
        rows = self.many(op, *args)
        for there, result in reversed(self._nothing_to_do(op, *args)):
            if there.any():
                rows = np.where(there, result, rows)
        return rows

    def _nothing_to_do(self, op, a, b=None, _=None):
        """Where a step has a result that is there already: pairs of where, and the row of the result. The first one that holds counts."""
        if op == MUL:
            return [((a == ZERO) | (b == ZERO), ZERO), (self._ones(a), b), (self._ones(b), a)]
        if op == DIV:
            return [(a == ZERO, ZERO), (self._ones(b), a)]
        if op == ADD:
            return [(a == ZERO, b), (b == ZERO, a)]
        if op == SUB:
            return [(b == ZERO, a)]
        if op == POW:
            return [(b == ZERO, ONE), (b == ONE, a)]
        return [(a == ZERO, ZERO)] if op == NEG else []

    def _ones(self, rows):
        """Where these are the number 1. Not among other numbers, as in the weights 1, 2, 3: without the first one, their loop would fall in two."""
        there = rows == ONE
        if np.ndim(there) and there.any():
            rest = rows[~there & (rows != ZERO)]
            if len(rest) and (self.look(rest)[0] == CONST).any():
                return np.zeros_like(there)
        return there

    def sums(self, terms, owners, count):
        """`count` sums, where term `k` belongs to sum `owners[k]`."""
        there = terms != ZERO
        self.added += terms.size
        if self.added > ROWS:
            raise TooMuch(f"sums with more than {ROWS:,} terms", [self.count - 1])
        rows = self.many(SUM, np.full(count, -1))
        self.owners.append(rows[owners[there]])
        self.terms.append(terms[there])
        return np.where(np.bincount(owners[there], minlength=count) == 0, ZERO, rows)

    def products(self, a, b, owners, count):
        """Sums of the products `a[k] * b[k]`."""
        there = (a != ZERO) & (b != ZERO)
        return self.sums(self.apply(MUL, a[there], b[there]), owners[there], count)

    def look(self, rows):
        """The steps `op`, `a` and `b` of some rows, while the function still runs."""
        out = np.empty((3, len(rows)), np.int64)
        piece = np.searchsorted(self.starts, rows, side="right") - 1
        # Together those of one piece: there may be as many pieces as rows.
        order = np.argsort(piece, kind="stable")
        found, first = np.unique(piece[order], return_index=True)
        for i, begin, end in zip(found.tolist(), first.tolist(), [*first[1:].tolist(), len(rows)]):
            at = order[begin:end]
            inside = rows[at] - self.starts[i]
            if i < len(self.pieces):
                for k, column in enumerate(self.pieces[i][1:4]):
                    out[k, at] = column[inside]
            else:
                out[:, at] = np.array([self._single[row][:3] for row in inside.tolist()]).T
        return out

    def flag(self, rows, op, numbers):
        """Changes the steps `rows`, which are flags, now that it is known which of them are switches, and their numbers."""
        self._close()
        for row, number in zip(rows.tolist(), numbers):
            i = np.searchsorted(self.starts, row, side="right") - 1
            _, ops, _, _, _, values = self.pieces[i]
            ops[row - self.starts[i]], values[row - self.starts[i]] = op, number
        self._whole = None

    def table(self):
        """The columns op, a, b, c and value of all rows. After it, the terms of the sum `i` are `term[first[i]:first[i + 1]]`."""
        self._close()
        if self._whole is None or len(self._whole[0]) != self.count:
            self._whole = tuple(np.concatenate([p[i] for p in self.pieces]) for i in range(1, 6))
            owner, term = (np.concatenate([np.empty(0, np.int64), *some]) for some in (self.owners, self.terms))
            order = order_of(owner)
            self.owner, self.term = owner[order], term[order]
            self.first = starts_of(self.owner, self.count)
        return self._whole

    def line_of(self, rows):
        """The file and line of the user's code that made most of these rows."""
        rows = np.asarray(rows)
        if not len(rows) or not self.lines:
            return None
        steps = np.searchsorted([first for first, _ in self.lines], rows, side="right") - 1
        return self.lines[np.bincount(np.maximum(steps, 0)).argmax()][1]


def _nearest_last(args):
    """The axes of these arrays of rows, in the order in which a loop goes through them. It is the usual one, unless neighbours along the last axis are far
    apart, as in `h.T`: then the axis with the nearest ones is last. What is worked out next to each other is also stored so. NumPy's own loops order
    their axes by distance too (`order="K"` of `np.nditer`)."""
    axes = list(range(args[0].ndim))
    if len(axes) < 2:
        return axes
    middle = [n // 2 for n in args[0].shape]
    line = lambda a, k: a[(*middle[:k], slice(None), *middle[k + 1:])]
    far = [sum(float(np.median(np.abs(np.diff(line(a, k))))) for a in args) if args[0].shape[k] >= LINE else np.inf for k in axes]
    nearest = int(np.argmin(far))
    if far[-1] > LINE * len(args) and far[nearest] < far[-1]:
        axes.append(axes.pop(nearest))
    return axes


_OWN = str(Path(__file__).parents[1])


def is_ours(file):
    """Whether this is code of this package or of NumPy, and not of the user."""
    return file.startswith((_OWN, str(Path(np.__file__).parent))) or file.startswith("<__array")


def _line():
    """Where the user's code is now."""
    frame = sys._getframe(2)
    while frame.f_back and is_ours(frame.f_code.co_filename):
        frame = frame.f_back
    return frame.f_code.co_filename, frame.f_lineno
