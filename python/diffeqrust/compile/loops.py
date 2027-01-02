"""From the table of steps to loops: values with the same formula become one loop, and so do their derivatives. See docs/loops.md.

SymEngine sees each formula once, for all the values that have it. Which numbers each value reads is in columns of numbers, next to it.
"""
import numpy as np
import symengine as se

from . import notes as N
from .formulas import gradient
from .notes import NoLoops, TooMuch
from .ordering import Known, distinct, groups_of, kinds_of, order_of, starts_of

FORMULAS = {
    N.SAME: lambda a: a, N.NEG: lambda a: -a, N.ADD: lambda a, b: a + b, N.SUB: lambda a, b: a - b, N.MUL: lambda a, b: a * b, N.DIV: lambda a, b: a / b, N.POW: lambda a, b: a ** b,
    N.EXP: se.exp, N.LOG: se.log, N.SIN: se.sin, N.COS: se.cos, N.TAN: se.tan, N.ASIN: se.asin, N.ACOS: se.acos, N.ATAN: se.atan, N.SINH: se.sinh, N.COSH: se.cosh, N.TANH: se.tanh,
    N.LESS: lambda a, b: a < b, N.LESS_EQUAL: lambda a, b: a <= b, N.AND: se.And, N.OR: se.Or, N.NOT: se.Not, N.WHERE: lambda c, a, b: se.Piecewise((a, c), (b, True)),
}
MOST_LOOPS = 300  # In one function.
MOST_DERIVATIVES = 1000  # The same for derivatives, of which one loop can have several.
MOST_FORMS = 1 << 17  # So many different formulas, stored values left out. Twice as many fit into the 18 bits that `View` has for each.
LONG = 100       # A formula with more steps than this is not written into others.


class Trace:
    """The steps that some results need, and nothing else, in the order of the notes: `op`, `a`, `b`, `c`, `value` and `out`, the rows of the results.
    `first` and `term` have the terms of the sums. `where` says for each kind of input at which place of the array `x` it begins. `loops`: those for the
    results, if they were found already and nobody took them yet."""
    loops = None

    def __init__(self, notes, out, where):
        table = notes.table()
        out = np.asarray(out, np.int64)
        owner, term = notes.owner, notes.term
        used = _needed(notes, out)
        self.origin = np.flatnonzero(used)
        new = np.append(np.cumsum(used) - 1, -1)  # The last one is for -1, no argument.
        self.op, a, b, c, self.value = (column[self.origin] for column in table)
        there = used[owner]
        self.owner, self.term, self.out = new[owner[there]], new[term[there]], new[out]
        inputs = self.op == N.INPUT
        self.a, self.b, self.c = np.where(inputs, a, new[a]), new[b], new[c]
        self.a[inputs] += np.asarray(where)[self.value[inputs].astype(int)]
        # A flag is an input too. Its number is in `value`.
        flags = self.op == N.FLAG
        self.op[flags], self.a[flags], self.value[flags] = N.INPUT, where[N.SWITCH] + self.value[flags].astype(int), N.SWITCH
        piece = np.searchsorted(notes.starts, self.origin, side="right") - 1
        self.single = np.array([p[0] for p in notes.pieces], bool)[piece]
        self.piece = np.where(self.single, -1, piece)
        self._chains()
        self.first = starts_of(self.owner, len(self.op))
        self.levels = self._levels()

    def _chains(self):
        """Additions that were written one number at a time, such as `sum(terms)`, become sums if they have more than two terms."""
        op, a, b = self.op, self.a, self.b
        adds = self.single & ((op == N.ADD) | (op == N.SUB))
        chain = np.flatnonzero(adds)
        uses = np.bincount(np.concatenate([a[op > N.INPUT], b, self.c, self.term, self.out]) + 1, minlength=len(op) + 1)[1:]
        sides = [(a[chain], np.ones(len(chain))), (b[chain], np.where(op[chain] == N.SUB, -1.0, 1.0))]
        # `up`: the addition that a row is a part of, in the end the last one of its chain. `sign`: whether it is subtracted there.
        up, sign = np.arange(len(op)), np.ones(len(op))
        for part, s in sides:
            inner = adds[part] & (uses[part] == 1)
            up[part[inner]], sign[part[inner]] = chain[inner], s[inner]
        while (up[up] != up).any():
            sign, up = np.where(up[up] != up, sign * sign[up], sign), up[up]
        ends = [up[part] == part for part, _ in sides]
        term = np.concatenate([part[end] for (part, _), end in zip(sides, ends)])
        owner = np.concatenate([up[chain[end]] for end in ends])
        minus = np.concatenate([(s * sign[chain])[end] for (_, s), end in zip(sides, ends)]) < 0
        long = np.bincount(owner, minlength=len(op))[owner] > 2
        term, owner, minus = term[long], owner[long], minus[long]
        op[owner] = N.SUM
        # What is subtracted becomes a term with a minus, which is a row of its own.
        self.inner = np.append((up != np.arange(len(op))) & (op[up] == N.SUM), np.zeros(int(minus.sum()), bool))  # No longer needed.
        count, turned = len(op), term[minus]
        term[minus] = np.arange(count, count + len(turned))
        more = lambda column, values: np.append(column, np.broadcast_to(values, len(turned)))
        self.op, self.a, self.b, self.c, self.value = more(op, N.NEG), more(a, turned), more(b, -1), more(self.c, -1), more(self.value, 0.0)
        self.origin, self.single, self.piece = more(self.origin, self.origin[turned]), more(self.single, True), more(self.piece, -1)
        owner, term = np.append(self.owner, owner), np.append(self.term, term)
        order = np.lexsort((term, owner)) if len(chain) else order_of(owner)
        self.owner, self.term = owner[order], term[order]

    def _levels(self):
        """All rows, in groups that need only the groups before them. Each step is looked at once, when the last one that it reads is there."""
        known = self.op <= N.INPUT
        rest = np.flatnonzero((self.op > N.SUM) & ~self.inner)
        read = np.concatenate([self.a[rest], self.b[rest], self.c[rest], self.term])
        user = np.concatenate([rest, rest, rest, self.owner])
        there = (read >= 0) & ~self.inner[user]
        read, user = read[there], user[there]
        waits = np.bincount(user, minlength=len(known))  # For how many reads each row still waits.
        user, first = user[order_of(read)], starts_of(read, len(known))
        place = np.empty(len(known), np.int64)
        levels, now = [np.flatnonzero(known)], np.flatnonzero(known)
        nothing = np.flatnonzero(~known & ~self.inner & (waits == 0))  # Sums without terms.
        while True:
            counts = first[now + 1] - first[now]
            found = user[np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts) + np.repeat(first[now], counts)]
            np.subtract.at(waits, found, 1)
            found = found[waits[found] == 0]
            place[found] = np.arange(len(found))
            found = found[place[found] == np.arange(len(found))]  # Each once, although it may read several of `now`.
            now = np.append(nothing, found[order_of(found)])
            nothing = nothing[:0]
            if not len(now):
                return levels
            levels.append(now)

    def extend(self, steps, owner, term):
        """Puts new rows behind the others, (op, a, b, value) for each, and gives all sums new terms. What nobody needs then is `inner`."""
        op, a, b, value = zip(*steps)
        none = np.full(len(steps), -1)
        add = lambda column, more: np.append(column, np.array(more, column.dtype))
        self.op, self.a, self.b, self.c, self.value = add(self.op, op), add(self.a, a), add(self.b, b), add(self.c, none), add(self.value, value)
        self.origin, self.piece, self.single = add(self.origin, none), add(self.piece, none), add(self.single, none == -1)
        order = np.lexsort((term, owner))
        self.owner, self.term = owner[order], term[order]
        self.first = starts_of(self.owner, len(self.op))
        self.inner = ~self._reached()
        kept = ~self.inner[self.owner]
        self.owner, self.term = self.owner[kept], self.term[kept]
        self.first = starts_of(self.owner, len(self.op))
        self.levels = self._levels()

    def _reached(self):
        """The rows that the results need."""
        reached, now = np.zeros(len(self.op) + 1, bool), np.unique(self.out)
        while len(now):
            reached[now] = True
            sums, rest = now[self.op[now] == N.SUM], now[self.op[now] > N.SUM]
            read = np.concatenate([self.terms_of(sums)[0], self.a[rest], self.b[rest], self.c[rest]])
            now = np.unique(read[(read >= 0) & ~reached[read]])
        return reached[:-1]

    def work(self):
        """About how many operations the steps take: one for an addition or a product, 5 for a division, and 15 for a function such as `exp`. In a long
        sum, a product and its addition are one. The solver chooses by this how it solves its linear equations: see docs/gmres.md."""
        op = np.where(self.inner, N.CONST, self.op)  # Those that nobody needs do not count.
        exponent = self.b[op == N.POW]
        hard = np.count_nonzero(op >= N.EXP) + np.count_nonzero((op[exponent] != N.CONST) | (self.value[exponent] % 1 != 0))
        terms = np.diff(self.first)
        return float(np.count_nonzero(op > N.SUM) + terms[terms < 64].sum() + 4 * np.count_nonzero(op == N.DIV) + 14 * hard)

    def terms_of(self, rows):
        """All terms of these sums, one sum after another, and the place in `rows` that each belongs to."""
        counts = self.first[rows + 1] - self.first[rows]
        which = np.repeat(np.arange(len(rows)), counts)
        return self.term[np.arange(len(which)) - np.repeat(np.cumsum(counts) - counts, counts) + self.first[rows][which]], which

    def parts_of(self, rows):
        """The same for values that are stored: one that is no sum has one term, itself."""
        sums = self.op[rows[0]] == N.SUM
        return self.terms_of(rows) if sums else (rows, np.arange(len(rows)))


def _needed(notes, out):
    """Which rows `out` needs. Backwards through the pieces, as a step only reads what came before it."""
    first, term = notes.first, notes.term
    used = np.zeros(notes.count + 1, bool)  # The last one is for -1, no argument.
    used[out] = True
    for (single, op, a, b, c, _), start in zip(reversed(notes.pieces), reversed(notes.starts)):
        own = used[start:start + len(op)]
        if not own.any():
            continue
        if single:
            mark, reads = own.tolist(), (op > N.FLAG).tolist()
            args = a.tolist(), b.tolist(), c.tolist()
            outside = []
            for i in range(len(mark) - 1, -1, -1):
                if mark[i] and reads[i]:
                    for column in args:
                        if column[i] >= start:
                            mark[column[i] - start] = True
                        else:
                            outside.append(column[i])
            used[start:start + len(op)] = mark
            used[outside] = True
        elif op[0] == N.SUM:
            rows = start + np.flatnonzero(own)
            counts = first[rows + 1] - first[rows]
            used[term[np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts) + np.repeat(first[rows], counts)]] = True
        elif op[0] > N.FLAG:
            for column in (a, b, c):
                used[column[own]] = True
    used[-1] = False
    return used[:-1]


class Loop:
    """`for k: base[target[k]] = formula`, or `+=` with `add`, for each (target, formula) in `statements`. `base` is "out" or "stored".
    `slots` says for every `k` which number each symbol of the formulas is. `own`: more symbols, which each pass works out first
    and keeps for itself: (symbol, formula, which symbol of the loop each one in the formula is)."""

    def __init__(self, slots, statements, base, add):
        self.slots, self.statements, self.base, self.add, self.own = slots, statements, base, add, []

    def __len__(self):
        return len(self.statements[0][0])


class Slots:
    """The symbols of a loop. `columns` has for each its array, "x", "const" or "stored", and the place in it for every pass of the loop.
    Two that always read the same number are one symbol, so SymEngine can simplify."""

    def __init__(self):
        self.columns, self._known, self._count = {}, Known(), 0

    def symbol(self, array, column):
        s = self._known.find(array, column)
        if s is None:
            s, self._count = self._known.add(array, column, se.Symbol(f"u{self._count}")), self._count + 1
            self.columns[s] = array, column
        return s

    def take(self, other, f, pick=slice(None)):
        """The formula `f` of other slots, in these. `pick`: which passes of the other loop these are."""
        new = {s: self.symbol(other.columns[s][0], other.columns[s][1][pick]) for s in f.free_symbols}
        return f.xreplace(new) if new else f


class View:
    """A choice of what is `stored`. All other values are formulas of these, of the inputs and of numbers.

    `form` numbers the formulas: values with the same number have the same one. `stage` of a stored value: how many others have to be
    worked out before it."""
    NUMBER, STORED, NOTHING, FIRST_INPUT, FIRST_FORMULA = 0, 1, 2, 3, 3 + 7

    def __init__(self, trace, stored):
        self.t, self.stored = trace, stored
        op, count = trace.op, len(trace.op)
        self.form, self.stage = np.full(count + 1, self.NOTHING), np.zeros(count + 1, np.int64)
        inputs = op == N.INPUT
        self.form[:-1][op == N.CONST] = self.NUMBER
        self.form[:-1][inputs] = self.FIRST_INPUT + trace.value[inputs].astype(int)
        known, exponent = {}, self._exponents()
        for rows in trace.levels[1:]:
            sums, rest = rows[op[rows] == N.SUM], rows[op[rows] != N.SUM]
            terms, which = trace.terms_of(sums)
            last = np.zeros(len(sums), np.int64)
            np.maximum.at(last, which, self.stage[terms])
            self.stage[sums] = last + 1
            a, b, c = (side[rest] for side in (trace.a, trace.b, trace.c))
            # The smaller and the larger of two numbers are two formulas: one gives what its condition has on the left, the other what it has on the right.
            left = (op[rest] == N.WHERE) & (trace.a[a] == b)
            keys, inverse = kinds_of((left.astype(np.int64) << 60) + (op[rest] << 54) + (self.kind(a) << 36) + (np.where(exponent[b], exponent[b], self.kind(b)) << 18) + self.kind(c))
            if len(known) + len(keys) > MOST_FORMS:
                raise NoLoops("hardly any formula occurs twice", trace.origin[rest])
            self.form[rest] = np.array([known.setdefault(k, len(known) + self.FIRST_FORMULA) for k in keys.tolist()], np.int64)[inverse]
            self.stage[rest] = np.maximum(np.maximum(self.stage[a], self.stage[b]), self.stage[c]) + stored[rest]

    def _exponents(self):
        """For each number that is an exponent, a number of its own above all others, so that `x^2` and `x^3` are two formulas. 0: all other rows."""
        t, found = self.t, np.zeros(len(self.t.op) + 1, np.int64)
        rows = t.b[t.op == N.POW]
        rows = rows[t.op[rows] == N.CONST]
        values, which = np.unique(t.value[rows], return_inverse=True)
        if len(values) < MOST_LOOPS:
            found[rows] = MOST_FORMS + 1 + which
        return found

    def kind(self, rows):
        """What a value is for those that read it."""
        return np.where((rows >= 0) & self.stored[rows], self.STORED, self.form[rows])

    def groups(self, rows):
        """The places in `rows`, by what they are for those that read them."""
        kinds = self.kind(rows)
        # Stored sums and other stored values are apart, as derivatives treat them differently.
        kinds = np.where((kinds == self.STORED) & (self.t.op[rows] == N.SUM), -1, kinds)
        return groups_of(kinds)

    def first_read(self, rows):
        """What the formula of these values reads first, if that is not the same for all of them."""
        t = self.t
        while not self.stored[rows[0]] and t.op[rows[0]] > N.SUM:
            a, b = t.a[rows], t.b[rows]
            rows = b if b[0] >= 0 and (a == a[0]).all() else a
        return rows

    def formula(self, rows, slots, inside=False, known=None):
        """The formula of values that all have the same one. `inside`: how they are worked out, although they are stored. `known`: the formulas of what was
        read already, as a formula can read the same values in many places."""
        t, one = self.t, rows[0]
        op = t.op[one]
        if self.stored[one] and not inside:
            return slots.symbol("stored", rows)
        if op == N.CONST:
            all = t.value[rows]
            if (all == all[0]).all():
                return se.Integer(int(all[0])) if float(all[0]).is_integer() else se.RealDouble(float(all[0]))
            return slots.symbol("const", rows)
        if op == N.INPUT:
            s = slots.symbol("x", t.a[rows])
            return se.Rational(1, 2) < s if t.value[one] == N.SWITCH else s
        known = known or Known()
        f = known.find(None, rows)
        return known.add(None, rows, FORMULAS[op](*(self.formula(side[rows], slots, known=known) for side in (t.a, t.b, t.c) if side[one] >= 0))) if f is None else f


def _storing(view, needed, most=MOST_LOOPS):
    """The loops that work out the stored values `needed`, in an order that is possible. `most`: how many there may be."""
    t, loops = view.t, []
    for stage in np.unique(view.stage[needed]):
        now = needed[view.stage[needed] == stage]
        sums, rest = now[t.op[now] == N.SUM], now[t.op[now] != N.SUM]
        for form in np.unique(view.form[rest]):
            rows, slots = rest[view.form[rest] == form], Slots()
            loops.append(Loop(slots, [(rows, view.formula(rows, slots, inside=True))], "stored", False))
        terms, which = t.terms_of(sums)
        for at in view.groups(terms):
            slots = Slots()
            loops.append(Loop(slots, [(sums[which[at]], view.formula(terms[at], slots))], "stored", True))
        if len(loops) > most:
            raise TooMuch(f"more than {most} different steps", t.origin[needed])
    return loops


def _whole_steps(t, rows):
    """The rows in the mask `rows`, and all others of the same step on arrays. Otherwise a loop would fall into pieces."""
    steps = np.zeros(t.piece.max(initial=0) + 2, bool)
    steps[t.piece[rows]] = True
    steps[-1] = False  # Those on single numbers, with the piece -1.
    return rows | steps[t.piece]


def _uses(t):
    """How often each value is read."""
    plain = (t.op > N.SUM) & ~t.inner
    own = np.concatenate([side[plain] for side in (t.a, t.b, t.c)])
    return np.bincount(np.concatenate([own, t.term, t.out]) + 1, minlength=len(t.op) + 1)[1:]


def values(t, written=False):
    """The loops for the results themselves. What is read more than once is stored. For code that is written out, `-x` is not, but then `x` is:
    a sum can subtract it. Such code may have any number of loops."""
    numbers, uses = (t.op > N.SUM) & ~np.isin(t.op, N.CONDITIONS), _uses(t)
    often = uses > 1
    if written:
        minus = t.op == N.NEG
        uses[t.a[minus & (uses > 1)]] += 1
        stored = (t.op == N.SUM) | numbers & ~minus & (uses > 1)
    else:
        stored = (t.op == N.SUM) | numbers & _whole_steps(t, numbers & (uses > 1))
    stored |= _long(t, often, always=written)
    view = View(t, stored)
    needed = np.concatenate([np.empty(0, np.int64), *(rows[stored[rows]] for rows in t.levels[1:])])
    loops = _storing(view, np.sort(needed), np.inf if written else MOST_LOOPS)
    for at in view.groups(t.out):
        at, slots = at[np.argsort(view.first_read(t.out[at]), kind="stable")], Slots()  # In the order in which the values that it reads are stored.
        loops.append(Loop(slots, [(at, view.formula(t.out[at], slots))], "out", False))
    return loops


def written_sizes(t):
    """How many steps each result has if it is written out as one formula."""
    size = np.append(np.ones(len(t.op)), 0)
    for rows in t.levels[1:]:
        sums, rest = rows[t.op[rows] == N.SUM], rows[t.op[rows] != N.SUM]
        size[rest] = 1 + size[t.a[rest]] + size[t.b[rest]] + size[t.c[rest]]
        terms, which = t.terms_of(sums)
        size[sums] = 1 + np.bincount(which, size[terms], len(sums))
    return size[t.out]


def _long(t, often, always=False):
    """What is stored for derivatives besides sums: values with a long formula that several others read, as `often` says. `always`: all with a long formula."""
    size = np.ones(len(t.op) + 1)
    size[-1] = 0
    barrier = np.zeros(len(t.op), bool)
    for rows in t.levels[1:]:
        rows = rows[t.op[rows] != N.SUM]
        size[rows] = 1 + size[t.a[rows]] + size[t.b[rows]] + size[t.c[rows]]
        long = rows[(size[rows] > LONG) & (always | often[rows] | (size[rows] > 10 * LONG)) & ~np.isin(t.op[rows], N.CONDITIONS)]
        barrier[long], size[long] = True, 1
    return _whole_steps(t, barrier) & (t.op > N.SUM) if barrier.any() else barrier


class Slopes:
    """The derivatives of the results of `t` by `n` inputs, from place `first` of `x` on: `loops`, and `pattern`, the starts of the
    columns and the rows of the entries.

    The chain rule goes from a result to what its formula reads, and through stored values on into their terms, until only inputs are left.
    So each loop adds the product of some derivatives to the entries of the matrix. A target is `column * height + row`.
    `always`: the rows whose diagonal entry is in the pattern in any case. `dense`: there is an entry for every row, and one column.
    """

    def __init__(self, t, first, n, always=(), dense=False):
        self.t, self.first, self.n, self.height = t, first, n, len(t.out)
        self.view = View(t, (t.op == N.SUM) | _long(t, _uses(t) > 1))
        self._direct, self._terms, self._passes, self._count = [], [], 0, 0
        for at in self.view.groups(t.out):
            self._follow(t.out[at], at, Slots(), se.Integer(1), direct=True)
        found = self._direct + self._joined()
        place, self.pattern = _pattern([target for _, some in found for target, _ in some] + [np.asarray(always, np.int64) * (self.height + 1)], self.height, n)
        if dense:
            place = lambda target: target
        loops = [Loop(slots, [(place(target), f) for target, f in some], "out", True) for slots, some in found]
        self.loops = self._reads(loops) + _side_by_side(loops)

    def _follow(self, rows, results, before, factor, direct, inside=False):
        """`rows` are values with one formula, and `results` change with them by `factor`, a formula of the slots `before`."""
        self._passes += len(rows)
        self._count += 1  # Also of ways that lead nowhere yet: where each step reads the one before twice, their number doubles with each.
        if self._passes > N.ROWS:
            raise TooMuch("too many ways from a state to an equation", self.t.origin[rows])
        if self._count > MOST_DERIVATIVES:
            raise TooMuch(f"more than {MOST_DERIVATIVES:,} different derivatives", self.t.origin[rows])
        slots, found = Slots(), []
        f = self.view.formula(rows, slots, inside)
        by = [s for s, (array, column) in slots.columns.items() if array == "stored" or array == "x" and self.first <= column[0] < self.first + self.n]
        factor = slots.take(before, factor)
        for s, slope in zip(by, gradient(f, by)):
            if slope == 0:
                continue
            array, column = slots.columns[s]
            if array == "x":
                found.append(((column - self.first) * self.height + results, factor * slope))
                continue
            sums = self.t.op[column] == N.SUM
            for own, is_sum in ((column[sums], True), (column[~sums], False)):
                if not len(own):
                    continue
                place = np.flatnonzero(sums == is_sum)
                parts, which = self.t.parts_of(own)
                which = place[which]
                for at in self.view.groups(parts) if is_sum else groups_of(self.view.form[parts]):
                    next = Slots()
                    self._follow(parts[at], results[which[at]], next, next.take(slots, factor * slope, which[at]), False, inside=not is_sum)
        self._count += len(found)
        if found:
            (self._direct if direct else self._terms).append((slots, found))

    def _joined(self):
        """What came through sums, in the order of the matrix. Loops that then write to the same entries become one."""
        joined = {}
        for slots, found in self._terms:
            for target, f in found:
                order = order_of(target)
                target = target[order]
                _, own, formulas = joined.setdefault(target.tobytes(), (target, Slots(), []))
                formulas.append(own.take(slots, f, order))
        return [(own, [(target, se.Add(*formulas))]) for target, own, formulas in joined.values()]

    def _reads(self, loops):
        """The loops for the stored values that `loops` read, and for those that these read."""
        needed = np.empty(0, np.int64)
        while True:
            before = _storing(self.view, needed)
            read = [loop.slots.columns[s][1] for loop in before + loops for s in set().union(*(f.free_symbols for _, f in loop.statements)) if loop.slots.columns[s][0] == "stored"]
            more = distinct(np.concatenate([needed, *read]))
            if len(more) == len(needed):
                return before
            needed = more


def _side_by_side(loops):
    """Loops of derivatives with the same passes as one, whatever the order of the passes. All derivatives of a flux need the same limiters: one pass works
    them out once for all its entries. The order is that of the first loop."""
    joined = []
    for loop in loops:
        columns = {(array, *_mark(column)): column for array, column in loop.slots.columns.values()}
        for into, known in joined:
            pick = next((pick for mark in columns if mark in known and (pick := _same_passes(known[mark], columns[mark])) is not None), None)
            if pick is not None:
                into.statements += [(target[pick], into.slots.take(loop.slots, f, pick)) for target, f in loop.statements]
                for mark, column in columns.items():
                    known.setdefault(mark, column[pick])
                break
        else:
            joined.append((loop, columns))
    return [loop for loop, _ in joined]


def _mark(column):
    """A few numbers that are the same for the same rows in another order. Most columns differ in them, and need not be sorted."""
    return len(column), int(column.min()), int(column.max()), int(column.sum()), int(column @ column)


def _same_passes(one, other):
    """For each pass of the column `one`, which pass of `other` reads the same number. None if that is not one pass for each."""
    ours, theirs = order_of(one), order_of(other)
    numbers = one[ours]
    if (numbers[1:] == numbers[:-1]).any() or (numbers != other[theirs]).any():
        return None
    pick = np.empty(len(one), np.int64)
    pick[ours] = theirs
    return pick


def _pattern(targets, height, n):
    """Where each target is among all of them, sorted and without repeats, and the pattern: starts of the columns, and rows."""
    if height * n < 1 << 22:  # Faster than sorting.
        there = np.zeros(height * n, bool)
        for some in targets:
            there[some] = True
        all, place = np.flatnonzero(there), np.cumsum(there) - 1
        find = lambda some: place[some]
    else:
        all = distinct(np.concatenate(targets))
        find = lambda some: np.searchsorted(all, some)
    return find, (np.searchsorted(all, np.arange(n + 1) * height).astype(np.uint64), (all % max(height, 1)).astype(np.uint64))


def written_out(t, inputs):
    """The results as formulas of the symbols `inputs`, one for each: what `Model` has without loops."""
    known = {}
    for rows in t.levels:
        for i in rows.tolist():
            op = t.op[i]
            if op == N.CONST:
                known[i] = se.Integer(int(t.value[i])) if float(t.value[i]).is_integer() else se.RealDouble(float(t.value[i]))
            elif op == N.INPUT:
                known[i] = se.Rational(1, 2) < inputs[t.a[i]] if t.value[i] == N.SWITCH else inputs[t.a[i]]
            elif op == N.SUM:
                known[i] = se.Add(*(known[k] for k in t.term[t.first[i]:t.first[i + 1]].tolist()))
            else:
                known[i] = FORMULAS[op](*(known[k] for k in (t.a[i], t.b[i], t.c[i]) if k >= 0))
    return [known[i] for i in t.out.tolist()]
