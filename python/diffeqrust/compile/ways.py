"""The two ways from a user's functions to machine code, and the choice between them.

`BySymbols`: a formula for each value. The code has no loops. That is best for small models, but takes long for large ones.
`ByNotes`: the steps of the model in a table. Equal formulas become one loop, or for networks long code without loops. If few are equal, each step is
written once. See docs/loops.md.
"""
import warnings

import numpy as np
from symengine.lib.symengine_wrapper import Boolean

from . import notes as N
from .along import along, by_each
from .arrays import Recorder, Traced, Value
from .functions import Function, TracedFunction
from .loops import Trace, _needed, values, written_out, written_sizes
from .reading import Reading
from .symbols import Constraint, Integrals, Switches, _integrals, formula, noting, symbols

# ---- The choice, all in one place.
COMPILE = ("auto", "quick", "optimized")
# Both sizes are in steps, such as a product or an `exp`, with the formula of each state written out.
SMALL = 2000     # Up to here a formula for each value is ready in about 0.3 s, and as fast as loops or faster. Measured with models of 3 to 1,000 states.
ALIKE = 8        # A loop has to have as many passes on average, or there is little that is equal.
FEW = 50         # If a condition reads more states than this, the solver is not told what they read: there is little to gain.
# The levels of `code`, for `f` and for all other functions. `f` is called most, and careful code makes it up to a third faster. The Jacobian takes most
# of the time to compile, and a solve is hardly faster if that is done with care. The others are small and rarely called.
QUICK, SOON, OPTIMIZED = (0, 0), (1, 0), (2, 2)
MANY_STATES = 200  # From here on, the user is told if there are no loops.


def read(compile, rhs, start, p_shape, events, outputs):
    """The `Reading` of a model. `compile` is "quick" or "optimized", which have no loops, or "auto": `SOON` for small models, and for large ones loops, or
    each step once if few formulas are equal."""
    by_symbols = lambda levels: Reading(BySymbols(levels), rhs, start, p_shape, events, outputs)
    if compile != "auto":
        return by_symbols(OPTIMIZED if compile == "optimized" else QUICK)
    by_notes = lambda **more: Reading(ByNotes(**more), rhs, start, p_shape, events, outputs)
    try:
        found = by_notes()
        found.way.again = lambda: by_notes(notes_lines=True).way
        if found.way.size(found.equations) <= SMALL:
            return by_symbols(SOON)
        found.way.look_for_loops(found.equations)
        found.way.notes.forget()
        return found
    except Exception as e:  # noqa: BLE001  Also a mistake in the user's function: then the other way finds it too, and explains it.
        why = e
    found = by_symbols(QUICK)
    large = len(found.states) >= MANY_STATES
    if not large and not isinstance(why, N.TooMuch):
        found.way.levels = SOON
    if large or isinstance(why, N.TooMuch):
        _warn(why, _line_in(why))
    return found


def _warn(why, line):
    message = f"this model is prepared and solved without loops, which can be slow: {why if isinstance(why, N.NoLoops) else f'{type(why).__name__}: {why}'}"
    if line:
        warnings.warn_explicit(message, UserWarning, *line)
    else:
        warnings.warn(message, UserWarning, stacklevel=2)


def _line_in(error):
    """The last line of the user's code on the way to this error."""
    found, step = None, error.__traceback__
    while step:
        file = step.tb_frame.f_code.co_filename
        if not N.is_ours(file):
            found = file, step.tb_lineno
        step = step.tb_next
    return found


class BySymbols:
    """Formulas are those of SymEngine."""

    def __init__(self, levels):
        self.levels, self._own = levels, {}

    def inputs(self, letter, count):
        """What the user's functions see for the time, the states, the parameters or the amount of an event."""
        self._own[letter], seen = symbols(count, letter)
        return seen

    def switches(self):
        self._switches = Switches(self._own["t"] + self._own["y"])
        return self._switches

    tables = property(lambda self: self._switches.tables)

    def found_switches(self, equations):
        flags = self._switches.flags
        return self._switches.functions(), [at_equal for _, _, at_equal in flags]

    def constraints(self, values):
        """Which of these values are a constraint, and the values with what has to be zero in place of each constraint."""
        return [isinstance(v, Constraint) for v in values], [v.off if isinstance(v, Constraint) else v for v in values]

    def formulas(self, values):
        """The formulas of these values, and which of them are conditions."""
        found = [formula(v) for v in values]
        return found, [isinstance(f, Boolean) for f in found]

    def integrals(self, first):
        return Integrals(first)

    def function(self, model, formulas, diagonal=(), often=False):
        return Function(model, formulas, diagonal=diagonal, often=often)

    def changed(self, model, states):
        """For each of these new states, the formulas of the values that are not the old ones, by place."""
        return [{i: f for i, (f, old) in enumerate(zip(new, model._y)) if f != old} for new in states]

    def reads(self, formulas, letter):
        """Which of the inputs with this letter the formulas read."""
        read = set().union(*(f.free_symbols for f in formulas))
        return np.array([s in read for s in self._own[letter]], bool)

    def reads_of_each(self, formulas, moving):
        """For each formula, which of `moving` it reads, by number: the first inputs of a compiled function, its only way to see the time and the states.
        None if one reads more than `FEW`."""
        place = {s: i for i, s in enumerate(moving)}
        found = [[place[s] for s in f.free_symbols if s in place] for f in formulas]
        return None if any(len(own) > FEW for own in found) else found


class _LoopIntegrals(Integrals):
    """`Integrals` in the notes."""

    def __init__(self, first, notes):
        super().__init__(first)
        self._notes = notes

    def of(self, rate):
        rows = self._notes.rows(rate)
        if np.isin(self._notes.look(np.ravel(rows))[0], N.CONDITIONS).any():
            raise TypeError("a condition is not a number")
        size, done = np.size(rows), len(self.rates)
        self.rates += np.ravel(rows).tolist()
        if done == len(self.states):
            self.states += self._notes.inputs(N.STATE, size, self.first + done).tolist()
        return self._notes.values(np.reshape(self.states[done:done + size], np.shape(rows)))

    def find(self, outputs, switches):
        token = _integrals.set(self)
        try:
            with noting(None):
                given = outputs()
            if self.states:  # Once more, as the solver has to stop where a comparison inside an integral changes.
                self.rates = []
                with noting(switches):
                    outputs()
        finally:
            _integrals.reset(token)
        return given


class ByNotes:
    """Formulas are rows of the notes."""
    KINDS = {"t": N.TIME, "y": N.STATE, "p": N.PARAMETER, "amount": N.AMOUNT}

    def __init__(self, notes_lines=False):
        self.notes, self.levels = Recorder(notes_lines), QUICK  # For what cannot be done with loops.
        self._count, self._traces = {}, {}
        self.tables = []  # As in `Switches`.
        self.again = None  # Reads the model once more, with the line of each step.
        self.loops = True  # False: few formulas are equal, so each step is written once.

    def inputs(self, letter, count):
        self._count[letter] = count
        rows = self.notes.inputs(self.KINDS[letter], count)
        rows.flags.writeable = False
        return self.notes.values(rows)

    def switches(self):
        return self

    def add_table(self, x, points):
        """As that of `Switches`."""
        if not isinstance(x, Value) or x.rows != self.notes.inputs(N.TIME, 1)[0]:
            return False
        rows = np.asarray(self.notes.rows(points))
        if _moving(self.notes)[rows].any():
            return False
        self.tables.append(rows.tolist())
        return True

    def constraints(self, values):
        """Which of these values are a constraint, and the values with what has to be zero in place of each constraint."""
        there, values = [False] * len(values), list(values)
        traced = [i for i, v in enumerate(values) if isinstance(v, Traced)]
        kinds, offs, _ = self.notes.look(np.array([values[i].rows for i in traced], np.int64))
        for k in np.flatnonzero(kinds == N.CONSTRAINT).tolist():
            there[traced[k]], values[traced[k]] = True, self.notes.values(int(offs[k]))
        return there, values

    def formulas(self, values):
        """The rows of these values, and which of them are conditions."""
        rows = [v.rows if type(v) is Value else self.notes.rows(v) for v in values]
        if any([type(row) is not int for row in rows]):
            raise TypeError("a model needs numbers")
        # All are looked up at once: a model can have very many equations.
        kinds = self.notes.look(np.array(rows, np.int64))[0].tolist()
        if N.CONSTRAINT in kinds:
            raise TypeError("a model needs numbers and symbols, not Constraint")
        return rows, [kind in N.CONDITIONS for kind in kinds]

    def integrals(self, first):
        return _LoopIntegrals(first, self.notes)

    def found_switches(self, equations):
        """Gives each comparison at which the solver stops its number. One that stays the same for the whole solve is no switch."""
        notes = self.notes
        op, a, b, *_ = notes.table()
        flags = self._flags(equations) if (op == N.FLAG).any() else np.empty(0, np.int64)
        moves = _moving(notes)[flags] if len(flags) else np.empty(0, bool)
        found, which = np.unique(a[flags[moves]], return_inverse=True)
        notes.flag(flags[~moves], N.SAME, [0] * len(flags))
        notes.flag(flags[moves], N.FLAG, which)
        count = len(found)
        self.where = np.cumsum([0, 1, len(equations), self._count["p"], count, 1, len(equations)]).tolist()  # In the order of the kinds.
        self.where.append(self.where[N.ALONG_TIME])  # No function reads both of the last two.
        return [int(r) for r in notes.apply(N.SUB, b[found], a[found])] if count else [], (op[found] == N.LESS_EQUAL).tolist()

    def _flags(self, equations):
        """The flags that the equations read, also through the comparisons of other flags."""
        op, a, *_ = self.notes.table()
        found = np.empty(0, np.int64)
        while True:
            used = _needed(self.notes, np.concatenate([np.asarray(equations, np.int64), a[found]]))
            more = np.flatnonzero(used & (op == N.FLAG))
            if len(more) == len(found):
                return found
            found = more

    def trace(self, out):
        """The steps for these results. The equations are asked for several times, but worked out once."""
        key = tuple(out)
        if key not in self._traces:
            self._traces[key] = Trace(self.notes, out, self.where)
        return self._traces[key]

    def size(self, equations):
        """How many steps these equations have if each is written out."""
        _check(self.notes)
        return written_sizes(self.trace(equations)).sum()

    def look_for_loops(self, equations):
        """Finds out whether loops are any use for these equations."""
        try:
            trace = self.trace(equations)
            trace.loops = values(trace)
            passes = [len(loop) for loop in trace.loops]
            if sum(passes) >= ALIKE * len(passes):
                return
            why = N.NoLoops("few of its formulas are equal")
        except N.NoLoops as e:
            why = e
        except RecursionError:
            why = N.NoLoops("a formula has too many steps that need each other")
        self.loops = False
        self.warn(why, slow=False)

    def function(self, model, rows, diagonal=(), often=False):
        return TracedFunction(model, self, rows, diagonal)

    def changed(self, model, states):
        """As that of `BySymbols`. None for a state with more than `SMALL` steps, which loops may suit better."""
        if not states:
            return []
        rows = np.array(states, np.int64)
        op, a, _, _, kind = self.notes.table()
        new = (op[rows] != N.INPUT) | (kind[rows] != N.STATE) | (a[rows] != np.arange(rows.shape[1]))
        which, _ = np.nonzero(new)
        small = np.bincount(which, written_sizes(self.trace(rows[new].tolist())), len(rows)) <= SMALL
        which, places = np.nonzero(new & small[:, None])
        found = [{} if own else None for own in small.tolist()]
        for k, i, f in zip(which.tolist(), places.tolist(), written_out(self.trace(rows[which, places].tolist()), model._inputs)):
            found[k][i] = f
        return found

    def along(self, trace):
        return along(self.notes, trace, {N.STATE: N.ALONG, N.TIME: N.ALONG_TIME}, self.where)

    def moved(self, trace):
        return along(self.notes, trace, {N.STATE: N.ALONG, N.PARAMETER: N.ALONG_PARAMETER}, self.where)

    def slopes(self, trace, first, count, always):
        """The derivatives of its results by `count` inputs, the first of which is at `first`, as another trace, and their pattern. Entries at the places
        `always`, `column * height + row`, are there also if they are zero."""
        out, rows, columns = by_each(self.notes, trace, first, count)
        height = len(trace.out)
        entries = dict(zip((columns * height + rows).tolist(), out.tolist()))
        for place in always:
            entries.setdefault(place, N.ZERO)
        places = np.array(sorted(entries), np.int64)
        pattern = np.searchsorted(places, np.arange(count + 1) * height).astype(np.uint64), (places % max(height, 1)).astype(np.uint64)
        return Trace(self.notes, [entries[k] for k in places.tolist()], self.where), pattern

    def reads(self, rows, letter):
        op, number, _, _, kind = self.notes.table()
        found = np.zeros(self._count[letter], bool)
        found[number[_needed(self.notes, np.array(rows, np.int64)) & (op == N.INPUT) & (kind == self.KINDS[letter])]] = True
        return found

    def reads_of_each(self, rows, moving):
        """As that of `BySymbols`, from the steps that the compiled function is written from."""
        if not rows:
            return []
        t = self.trace(rows)
        found = [frozenset()] * (len(t.op) + 1)  # The last one is for -1, no argument.
        for i in np.flatnonzero((t.op == N.INPUT) & (t.a < len(moving))).tolist():
            found[i] = frozenset([int(t.a[i])])
        for i in np.concatenate([[], *t.levels[1:]]).astype(int).tolist():
            found[i] = found[t.a[i]].union(found[t.b[i]], found[t.c[i]], *(found[k] for k in t.term[t.first[i]:t.first[i + 1]].tolist()))
            if len(found[i]) > FEW:
                return None
        return [found[i] for i in t.out.tolist()]

    def warn(self, why, slow=True):
        """Says that something is done without loops, and which line of the user's code is the reason. `slow`: it is done with formulas, so that a limit that
        was passed counts for a small model too."""
        if self._count["y"] < MANY_STATES and not (slow and isinstance(why, N.TooMuch)):
            return
        line = self.again().notes.line_of(why.rows) if self.again and len(why.rows) else None
        _warn(why, line)


def _moving(notes):
    """Which values change during a solve: those that depend on the time or a state."""
    moves = np.zeros(notes.count + 1, bool)
    op, _, _, _, kind = notes.table()
    moves[:-1] = (op == N.INPUT) & ((kind == N.TIME) | (kind == N.STATE))
    for (single, op, a, b, c, _), start in zip(notes.pieces, notes.starts):
        if single:
            for i, (step, *args) in enumerate(zip(op.tolist(), a.tolist(), b.tolist(), c.tolist())):
                if step > N.INPUT:
                    moves[start + i] = moves[args].any()
        elif op[0] == N.SUM:
            own = slice(notes.first[start], notes.first[start + len(op)])
            moves[notes.owner[own][moves[notes.term[own]]]] = True
        elif op[0] > N.INPUT:
            moves[start:start + len(op)] = moves[a] | moves[b] | moves[c]
    return moves[:-1]


def _check(notes):
    """Raises an error if a condition or a constraint is used as a number, or a number as a condition."""
    op, a, b, c, _ = notes.table()
    kinds = np.append(np.isin(op, N.CONDITIONS), False)
    numbers = (op >= N.NEG) | (op == N.LESS) | (op == N.LESS_EQUAL)
    wrong = numbers & (kinds[a] | kinds[b]) | (op == N.WHERE) & (~kinds[a] | kinds[b] | kinds[c]) | np.isin(op, (N.AND, N.OR, N.NOT, N.FLAG)) & ~kinds[a]
    constraints = np.append(op == N.CONSTRAINT, False)
    if wrong.any() or (constraints[a] | constraints[b] | constraints[c])[op > N.INPUT].any() or kinds[notes.term].any() or constraints[notes.term].any():
        raise TypeError("a condition or a constraint is not a number")
