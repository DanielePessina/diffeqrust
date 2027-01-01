"""The two ways from a user's functions to machine code, and the choice between them.

`BySymbols`: a formula for each value. The code has no loops. That is best for small models, but takes long for large ones.
`ByLoops`: equal formulas become one loop, or for networks long code without loops. See docs/loops.md.
"""
import warnings

import numpy as np
from symengine.lib.symengine_wrapper import Boolean

from . import notes as N
from .along import along
from .arrays import Recorder, Traced, Value
from .functions import Function, LoopFunction
from .loops import Trace, _needed, values, written_size
from .reading import Reading
from .symbols import Balance, Integrals, Switches, _integrals, formula, noting, symbols

# ---- The choice, all in one place.
COMPILE = ("auto", "quick", "optimized")
# Both sizes are in steps, such as a product or an `exp`, with the formula of each state written out.
SMALL = 2000     # Up to here a formula for each value is ready in about 0.3 s, and as fast as loops or faster. Measured with models of 3 to 1,000 states.
MEDIUM = 5000    # Up to here `SOON` is still worth its time if there are no loops.
ALIKE = 8        # A loop has to have as many passes on average, or there is little that is equal.
FEW = 50         # If a condition reads more states than this, the solver is not told what they read: there is little to gain.
# The levels of `Code`, for `f` and for all other functions. `f` is called most, and careful code makes it up to a third faster. The Jacobian takes most
# of the time to compile, and a solve is hardly faster if that is done with care. The others are small and rarely called.
QUICK, SOON, OPTIMIZED = (0, 0), (1, 0), (2, 2)
MANY_STATES = 200  # From here on, the user is told if there are no loops.


def read(compile, rhs, start, p_shape, events, outputs):
    """The `Reading` of a model. `compile` is "quick" or "optimized", which have no loops, or "auto": loops for large models that have equal formulas,
    and `SOON` for small ones."""
    by_symbols = lambda levels: Reading(BySymbols(levels), rhs, start, p_shape, events, outputs)
    if compile != "auto":
        return by_symbols(OPTIMIZED if compile == "optimized" else QUICK)
    by_loops = lambda **more: Reading(ByLoops(**more), rhs, start, p_shape, events, outputs)
    why, size = None, 0
    try:
        found = by_loops()
        found.way.again = lambda: by_loops(notes_lines=True).way
        size, passes = found.way.size(found.equations)
        if size <= SMALL:
            return by_symbols(SOON)
        if sum(passes) >= ALIKE * len(passes):
            found.way.notes.forget()
            return found
        why = N.NoLoops("few of its formulas are equal")
    except Exception as e:  # noqa: BLE001  Also a mistake in the user's function: then the other way finds it too, and explains it.
        why = e
    found = by_symbols(QUICK)
    large = len(found.states) >= MANY_STATES
    if 0 < size <= MEDIUM or not large and not isinstance(why, N.TooMuch):
        found.way.levels = SOON
    if large or isinstance(why, N.TooMuch):
        line = _line_in(why)
        if line is None and len(getattr(why, "rows", ())):  # Found when the model was read already: once more, with the line of each step.
            line = by_loops(notes_lines=True).way.notes.line_of(why.rows)
        _warn(why, line)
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

    def found_switches(self, equations):
        flags = self._switches.flags
        return self._switches.functions(), [at_equal for _, _, at_equal in flags]

    def balances(self, values):
        """Which of these values are a balance, and the values with what has to be zero in place of each balance."""
        return [isinstance(v, Balance) for v in values], [v.off if isinstance(v, Balance) else v for v in values]

    def formulas(self, values):
        """The formulas of these values, and which of them are conditions."""
        found = [formula(v) for v in values]
        return found, [isinstance(f, Boolean) for f in found]

    def integrals(self, first):
        return Integrals(first)

    def function(self, model, formulas, diagonal=(), often=False):
        return Function(model, formulas, diagonal=diagonal, often=often)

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


class ByLoops:
    """Formulas are rows of the notes."""
    KINDS = {"t": N.TIME, "y": N.STATE, "p": N.PARAMETER, "amount": N.AMOUNT}

    def __init__(self, notes_lines=False):
        self.notes, self.levels = Recorder(notes_lines), QUICK  # For what cannot be done with loops.
        self._count, self._traces = {}, {}
        self.again = None  # Reads the model once more, with the line of each step.

    def inputs(self, letter, count):
        self._count[letter] = count
        rows = self.notes.inputs(self.KINDS[letter], count)
        rows.flags.writeable = False
        return self.notes.values(rows)

    def switches(self):
        return self

    def balances(self, values):
        """Which of these values are a balance, and the values with what has to be zero in place of each balance."""
        there, values = [False] * len(values), list(values)
        traced = [i for i, v in enumerate(values) if isinstance(v, Traced)]
        kinds, offs, _ = self.notes.look(np.array([values[i].rows for i in traced], np.int64))
        for k in np.flatnonzero(kinds == N.BALANCE).tolist():
            there[traced[k]], values[traced[k]] = True, self.notes.values(int(offs[k]))
        return there, values

    def formulas(self, values):
        """The rows of these values, and which of them are conditions."""
        rows = [v.rows if type(v) is Value else self.notes.rows(v) for v in values]
        if any([type(row) is not int for row in rows]):
            raise TypeError("a model needs numbers")
        # All are looked up at once: a model can have very many equations.
        kinds = self.notes.look(np.array(rows, np.int64))[0].tolist()
        if N.BALANCE in kinds:
            raise TypeError("a model needs numbers and symbols, not Balance")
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
        """How many steps these equations have if each is written out, and how many passes each loop of them has."""
        _check(self.notes)
        trace = self.trace(equations)
        size = written_size(trace)
        return size, [len(loop) for loop in values(trace)] if size > SMALL else []

    def function(self, model, rows, diagonal=(), often=False):
        return LoopFunction(model, self, rows, diagonal)

    def along(self, trace):
        return along(self.notes, trace, {N.STATE: N.ALONG, N.TIME: N.ALONG_TIME}, self.where)

    def moved(self, trace):
        return along(self.notes, trace, {N.STATE: N.ALONG, N.PARAMETER: N.ALONG_PARAMETER}, self.where)

    def reads(self, rows, letter):
        trace, found = self.trace(rows), np.zeros(self._count[letter], bool)
        kind = self.KINDS[letter]
        found[trace.a[(trace.op == N.INPUT) & (trace.value == kind)] - self.where[kind]] = True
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

    def warn(self, why):
        """Says that something is done without loops, and which line of the user's code is the reason."""
        if self._count["y"] < MANY_STATES and not isinstance(why, N.TooMuch):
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
    """Raises an error if a condition or a balance is used as a number, or a number as a condition."""
    op, a, b, c, _ = notes.table()
    kinds = np.append(np.isin(op, N.CONDITIONS), False)
    numbers = (op >= N.NEG) | (op == N.LESS) | (op == N.LESS_EQUAL)
    wrong = numbers & (kinds[a] | kinds[b]) | (op == N.WHERE) & (~kinds[a] | kinds[b] | kinds[c]) | np.isin(op, (N.AND, N.OR, N.NOT, N.FLAG)) & ~kinds[a]
    balances = np.append(op == N.BALANCE, False)
    if wrong.any() or (balances[a] | balances[b] | balances[c])[op > N.INPUT].any() or kinds[notes.term].any() or balances[notes.term].any():
        raise TypeError("a condition or a balance is not a number")
