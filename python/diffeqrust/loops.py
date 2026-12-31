"""From the table of steps to loops: values with the same formula become one loop, and so do their derivatives. See docs/loops.md.

SymEngine sees each formula once, for all the values that have it. Which numbers each value reads is in columns of numbers, next to it.
"""
import numpy as np
import symengine as se

from . import tape as T
from .formulas import gradient
from .tape import NoLoops, TooMuch

FORMULAS = {
    T.SAME: lambda a: a, T.NEG: lambda a: -a, T.ADD: lambda a, b: a + b, T.SUB: lambda a, b: a - b, T.MUL: lambda a, b: a * b, T.DIV: lambda a, b: a / b, T.POW: lambda a, b: a ** b,
    T.EXP: se.exp, T.LOG: se.log, T.SIN: se.sin, T.COS: se.cos, T.TAN: se.tan, T.ASIN: se.asin, T.ACOS: se.acos, T.ATAN: se.atan, T.SINH: se.sinh, T.COSH: se.cosh, T.TANH: se.tanh,
    T.LESS: lambda a, b: a < b, T.LESS_EQUAL: lambda a, b: a <= b, T.AND: se.And, T.OR: se.Or, T.NOT: se.Not, T.WHERE: lambda c, a, b: se.Piecewise((a, c), (b, True)),
}
DEEPEST = 1000   # Steps that need each other, one after another.
MOST_LOOPS = 300  # In one function.
MOST_DERIVATIVES = 1000  # The same for derivatives, of which one loop can have several.
MOST_FORMS = 1 << 17  # So many different formulas, stored values left out. Twice as many fit into the 18 bits that `View` has for each.
LONG = 100       # A formula with more steps than this is not written into others.


class Trace:
    """The steps that some results need, and nothing else, in the order of the tape: `op`, `a`, `b`, `c`, `value` and `out`, the rows of the results.
    `first` and `term` have the terms of the sums. `where` says for each kind of input at which place of the array `x` it begins."""

    def __init__(self, tape, out, where):
        table = tape.table()
        out = np.asarray(out, np.int64)
        owner, term = tape.owner, tape.term
        used = _needed(tape, out)
        self.origin = np.flatnonzero(used)
        new = np.append(np.cumsum(used) - 1, -1)  # The last one is for -1, no argument.
        self.op, a, b, c, self.value = (column[self.origin] for column in table)
        there = used[owner]
        self.owner, self.term, self.out = new[owner[there]], new[term[there]], new[out]
        inputs = self.op == T.INPUT
        self.a, self.b, self.c = np.where(inputs, a, new[a]), new[b], new[c]
        self.a[inputs] += np.asarray(where)[self.value[inputs].astype(int)]
        # A flag is an input too. Its number is in `value`.
        flags = self.op == T.FLAG
        self.op[flags], self.a[flags], self.value[flags] = T.INPUT, where[T.SWITCH] + self.value[flags].astype(int), T.SWITCH
        piece = np.searchsorted(tape.starts, self.origin, side="right") - 1
        self.single = np.array([p[0] for p in tape.pieces], bool)[piece]
        self.piece = np.where(self.single, -1, piece)
        self._chains()
        self.first = np.searchsorted(self.owner, np.arange(len(self.op) + 1))
        self.levels = self._levels()

    def _chains(self):
        """Additions that were written one number at a time, such as `sum(terms)`, become sums if they have more than two terms."""
        op, a, b = self.op, self.a, self.b
        adds = self.single & ((op == T.ADD) | (op == T.SUB))
        chain = np.flatnonzero(adds)
        uses = np.bincount(np.concatenate([a[op > T.INPUT], b, self.c, self.term, self.out]) + 1, minlength=len(op) + 1)[1:]
        sides = [(a[chain], np.ones(len(chain))), (b[chain], np.where(op[chain] == T.SUB, -1.0, 1.0))]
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
        op[owner] = T.SUM
        # What is subtracted becomes a term with a minus, which is a row of its own.
        self.inner = np.append((up != np.arange(len(op))) & (op[up] == T.SUM), np.zeros(int(minus.sum()), bool))  # No longer needed.
        count, turned = len(op), term[minus]
        term[minus] = np.arange(count, count + len(turned))
        more = lambda column, values: np.append(column, np.broadcast_to(values, len(turned)))
        self.op, self.a, self.b, self.c, self.value = more(op, T.NEG), more(a, turned), more(b, -1), more(self.c, -1), more(self.value, 0.0)
        self.origin, self.single, self.piece = more(self.origin, self.origin[turned]), more(self.single, True), more(self.piece, -1)
        owner, term = np.append(self.owner, owner), np.append(self.term, term)
        order = np.lexsort((term, owner)) if len(chain) else np.argsort(owner, kind="stable")
        self.owner, self.term = owner[order], term[order]

    def _levels(self):
        """All rows, in groups that need only the groups before them."""
        known = self.op <= T.INPUT
        levels, todo = [np.flatnonzero(known)], np.flatnonzero(~known & ~self.inner)
        done = np.append(known, True)  # The last one is for -1.
        while len(todo):
            sums = self.op[todo] == T.SUM
            ready = done[self.a[todo]] & done[self.b[todo]] & done[self.c[todo]] | sums
            terms, which = self.terms_of(todo[sums])
            ready[np.flatnonzero(sums)[which[~done[terms]]]] = False
            if len(levels) > DEEPEST or not ready.any():
                raise TooMuch(f"more than {DEEPEST} steps that need each other", self.origin[todo])
            levels.append(todo[ready])
            done[todo[ready]] = True
            todo = todo[~ready]
        return levels

    def extend(self, steps, owner, term):
        """Puts new rows behind the others, (op, a, b, value) for each, and gives all sums new terms. What nobody needs then is `inner`."""
        op, a, b, value = zip(*steps)
        none, count = np.full(len(steps), -1), len(self.op)
        add = lambda column, more: np.append(column, np.array(more, column.dtype))
        self.op, self.a, self.b, self.c, self.value = add(self.op, op), add(self.a, a), add(self.b, b), add(self.c, none), add(self.value, value)
        self.origin, self.piece, self.single = add(self.origin, none), add(self.piece, none), add(self.single, none == -1)
        order = np.lexsort((term, owner))
        self.owner, self.term = owner[order], term[order]
        self.first = np.searchsorted(self.owner, np.arange(len(self.op) + 1))
        self.inner = ~self._reached()
        kept = ~self.inner[self.owner]
        self.owner, self.term = self.owner[kept], self.term[kept]
        self.first = np.searchsorted(self.owner, np.arange(len(self.op) + 1))
        self.levels = self._levels()

    def _reached(self):
        """The rows that the results need."""
        reached, now = np.zeros(len(self.op) + 1, bool), np.unique(self.out)
        while len(now):
            reached[now] = True
            sums, rest = now[self.op[now] == T.SUM], now[self.op[now] > T.SUM]
            read = np.concatenate([self.terms_of(sums)[0], self.a[rest], self.b[rest], self.c[rest]])
            now = np.unique(read[(read >= 0) & ~reached[read]])
        return reached[:-1]

    def work(self):
        """About how many operations the steps take: one for an addition or a product, 5 for a division, and 15 for a function such as `exp`. In a long
        sum, a product and its addition are one. The solver chooses by this how it solves its linear equations: see docs/gmres.md."""
        op = np.where(self.inner, T.CONST, self.op)  # Those that nobody needs do not count.
        exponent = self.b[op == T.POW]
        hard = np.count_nonzero(op >= T.EXP) + np.count_nonzero((op[exponent] != T.CONST) | (self.value[exponent] % 1 != 0))
        terms = np.diff(self.first)
        return float(np.count_nonzero(op > T.SUM) + terms[terms < 64].sum() + 4 * np.count_nonzero(op == T.DIV) + 14 * hard)

    def terms_of(self, rows):
        """All terms of these sums, one sum after another, and the place in `rows` that each belongs to."""
        counts = self.first[rows + 1] - self.first[rows]
        which = np.repeat(np.arange(len(rows)), counts)
        return self.term[np.arange(len(which)) - np.repeat(np.cumsum(counts) - counts, counts) + self.first[rows][which]], which

    def parts_of(self, rows):
        """The same for values that are stored: one that is no sum has one term, itself."""
        sums = self.op[rows[0]] == T.SUM
        return self.terms_of(rows) if sums else (rows, np.arange(len(rows)))


def _needed(tape, out):
    """Which rows `out` needs. Backwards through the pieces, as a step only reads what came before it."""
    first, term = tape.first, tape.term
    used = np.zeros(tape.count + 1, bool)  # The last one is for -1, no argument.
    used[out] = True
    for (single, op, a, b, c, _), start in zip(reversed(tape.pieces), reversed(tape.starts)):
        own = used[start:start + len(op)]
        if not own.any():
            continue
        if single:
            mark, reads = own.tolist(), (op > T.FLAG).tolist()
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
        elif op[0] == T.SUM:
            rows = start + np.flatnonzero(own)
            counts = first[rows + 1] - first[rows]
            used[term[np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts) + np.repeat(first[rows], counts)]] = True
        elif op[0] > T.FLAG:
            for column in (a, b, c):
                used[column[own]] = True
    used[-1] = False
    return used[:-1]


class Loop:
    """`for k: base[target[k]] = formula`, or `+=` with `add`, for each (target, formula) in `statements`. `base` is "out" or "stored".
    `slots` says for every `k` which number each symbol of the formulas is."""

    def __init__(self, slots, statements, base, add):
        self.slots, self.statements, self.base, self.add = slots, statements, base, add

    def __len__(self):
        return len(self.statements[0][0])


class Slots:
    """The symbols of a loop. `columns` has for each its array, "x", "const" or "stored", and the place in it for every pass of the loop.
    Two that always read the same number are one symbol, so SymEngine can simplify."""

    def __init__(self):
        self.columns, self._known = {}, {}

    def symbol(self, array, column):
        key = array, column.tobytes()
        if key not in self._known:
            s = self._known[key] = se.Symbol(f"u{len(self._known)}")
            self.columns[s] = array, column
        return self._known[key]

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
        inputs = op == T.INPUT
        self.form[:-1][op == T.CONST] = self.NUMBER
        self.form[:-1][inputs] = self.FIRST_INPUT + trace.value[inputs].astype(int)
        known, exponent = {}, self._exponents()
        for rows in trace.levels[1:]:
            sums, rest = rows[op[rows] == T.SUM], rows[op[rows] != T.SUM]
            terms, which = trace.terms_of(sums)
            last = np.zeros(len(sums), np.int64)
            np.maximum.at(last, which, self.stage[terms])
            self.stage[sums] = last + 1
            a, b, c = (side[rest] for side in (trace.a, trace.b, trace.c))
            keys, inverse = np.unique((op[rest] << 54) + (self.kind(a) << 36) + (np.where(exponent[b], exponent[b], self.kind(b)) << 18) + self.kind(c), return_inverse=True)
            if len(known) + len(keys) > MOST_FORMS:
                raise NoLoops("hardly any formula occurs twice", trace.origin[rest])
            self.form[rest] = np.array([known.setdefault(k, len(known) + self.FIRST_FORMULA) for k in keys.tolist()], np.int64)[inverse]
            self.stage[rest] = np.maximum(np.maximum(self.stage[a], self.stage[b]), self.stage[c]) + stored[rest]

    def _exponents(self):
        """For each number that is an exponent, a number of its own above all others, so that `x^2` and `x^3` are two formulas. 0: all other rows."""
        t, found = self.t, np.zeros(len(self.t.op) + 1, np.int64)
        rows = t.b[t.op == T.POW]
        rows = rows[t.op[rows] == T.CONST]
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
        kinds = np.where((kinds == self.STORED) & (self.t.op[rows] == T.SUM), -1, kinds)
        return [np.flatnonzero(kinds == k) for k in np.unique(kinds)]

    def formula(self, rows, slots, inside=False):
        """The formula of values that all have the same one. `inside`: how they are worked out, although they are stored."""
        t, one = self.t, rows[0]
        op = t.op[one]
        if self.stored[one] and not inside:
            return slots.symbol("stored", rows)
        if op == T.CONST:
            all = t.value[rows]
            if (all == all[0]).all():
                return se.Integer(int(all[0])) if float(all[0]).is_integer() else se.RealDouble(float(all[0]))
            return slots.symbol("const", rows)
        if op == T.INPUT:
            s = slots.symbol("x", t.a[rows])
            return se.Rational(1, 2) < s if t.value[one] == T.SWITCH else s
        return FORMULAS[op](*(self.formula(side[rows], slots) for side in (t.a, t.b, t.c) if side[one] >= 0))


def _storing(view, needed):
    """The loops that work out the stored values `needed`, in an order that is possible."""
    t, loops = view.t, []
    for stage in np.unique(view.stage[needed]):
        now = needed[view.stage[needed] == stage]
        sums, rest = now[t.op[now] == T.SUM], now[t.op[now] != T.SUM]
        for form in np.unique(view.form[rest]):
            rows, slots = rest[view.form[rest] == form], Slots()
            loops.append(Loop(slots, [(rows, view.formula(rows, slots, inside=True))], "stored", False))
        terms, which = t.terms_of(sums)
        for at in view.groups(terms):
            slots = Slots()
            loops.append(Loop(slots, [(sums[which[at]], view.formula(terms[at], slots))], "stored", True))
        if len(loops) > MOST_LOOPS:
            raise TooMuch(f"more than {MOST_LOOPS} different steps", t.origin[needed])
    return loops


def _whole_steps(t, rows):
    """The rows in the mask `rows`, and all others of the same step on arrays. Otherwise a loop would fall into pieces."""
    steps = np.zeros(t.piece.max(initial=0) + 2, bool)
    steps[t.piece[rows]] = True
    steps[-1] = False  # Those on single numbers, with the piece -1.
    return rows | steps[t.piece]


def _uses(t):
    """How often each value is read."""
    plain = (t.op > T.SUM) & ~t.inner
    own = np.concatenate([side[plain] for side in (t.a, t.b, t.c)])
    return np.bincount(np.concatenate([own, t.term, t.out]) + 1, minlength=len(t.op) + 1)[1:]


def values(t, written=False):
    """The loops for the results themselves. What is read more than once is stored. For code that is written out, `-x` is not, but then `x` is:
    a sum can subtract it."""
    numbers, uses = (t.op > T.SUM) & ~np.isin(t.op, T.CONDITIONS), _uses(t)
    if written:
        minus = t.op == T.NEG
        uses[t.a[minus & (uses > 1)]] += 1
        stored = (t.op == T.SUM) | numbers & ~minus & (uses > 1)
    else:
        stored = (t.op == T.SUM) | numbers & _whole_steps(t, numbers & (uses > 1))
    view = View(t, stored)
    needed = np.concatenate([np.empty(0, np.int64), *(rows[stored[rows]] for rows in t.levels[1:])])
    loops = _storing(view, np.sort(needed))
    for at in view.groups(t.out):
        slots = Slots()
        loops.append(Loop(slots, [(at, view.formula(t.out[at], slots))], "out", False))
    return loops


def written_size(t):
    """How many steps the results have if each is written out as one formula."""
    size = np.append(np.ones(len(t.op)), 0)
    for rows in t.levels[1:]:
        sums, rest = rows[t.op[rows] == T.SUM], rows[t.op[rows] != T.SUM]
        size[rest] = 1 + size[t.a[rest]] + size[t.b[rest]] + size[t.c[rest]]
        terms, which = t.terms_of(sums)
        size[sums] = 1 + np.bincount(which, size[terms], len(sums))
    return float(size[t.out].sum())


def _long(t):
    """What is stored for derivatives besides sums: values with a long formula that several others read."""
    size = np.ones(len(t.op) + 1)
    size[-1] = 0
    barrier, often = np.zeros(len(t.op), bool), _uses(t) > 1
    for rows in t.levels[1:]:
        rows = rows[t.op[rows] != T.SUM]
        size[rows] = 1 + size[t.a[rows]] + size[t.b[rows]] + size[t.c[rows]]
        long = rows[(size[rows] > LONG) & (often[rows] | (size[rows] > 10 * LONG)) & ~np.isin(t.op[rows], T.CONDITIONS)]
        barrier[long], size[long] = True, 1
    return _whole_steps(t, barrier) & (t.op > T.SUM) if barrier.any() else barrier


class Slopes:
    """The derivatives of the results of `t` by `n` inputs, from place `first` of `x` on: `loops`, and `pattern`, the starts of the
    columns and the rows of the entries.

    The chain rule goes from a result to what its formula reads, and through stored values on into their terms, until only inputs are left.
    So each loop adds the product of some derivatives to the entries of the matrix. A target is `column * height + row`.
    `always`: the rows whose diagonal entry is in the pattern in any case. `dense`: there is an entry for every row, and one column.
    """

    def __init__(self, t, first, n, always=(), dense=False):
        self.t, self.first, self.n, self.height = t, first, n, len(t.out)
        self.view = View(t, (t.op == T.SUM) | _long(t))
        self._direct, self._terms, self._passes, self._count = [], [], 0, 0
        for at in self.view.groups(t.out):
            self._follow(t.out[at], at, Slots(), se.Integer(1), direct=True)
        found = self._direct + self._joined()
        place, self.pattern = _pattern([target for _, some in found for target, _ in some] + [np.asarray(always, np.int64) * (self.height + 1)], self.height, n)
        if dense:
            place = lambda target: target
        loops = [Loop(slots, [(place(target), f) for target, f in some], "out", True) for slots, some in found]
        self.loops = self._reads(loops) + loops

    def _follow(self, rows, results, before, factor, direct, inside=False):
        """`rows` are values with one formula, and `results` change with them by `factor`, a formula of the slots `before`."""
        self._passes += len(rows)
        if self._passes > T.ROWS:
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
            sums = self.t.op[column] == T.SUM
            for own, is_sum in ((column[sums], True), (column[~sums], False)):
                if not len(own):
                    continue
                place = np.flatnonzero(sums == is_sum)
                parts, which = self.t.parts_of(own)
                which = place[which]
                for at in self.view.groups(parts) if is_sum else [np.flatnonzero(self.view.form[parts] == k) for k in np.unique(self.view.form[parts])]:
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
                order = np.argsort(target, kind="stable")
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
            more = np.unique(np.concatenate([needed, *read]))
            if len(more) == len(needed):
                return before
            needed = more


def _pattern(targets, height, n):
    """Where each target is among all of them, sorted and without repeats, and the pattern: starts of the columns, and rows."""
    if height * n < 1 << 22:  # Faster than sorting.
        there = np.zeros(height * n, bool)
        for some in targets:
            there[some] = True
        all, place = np.flatnonzero(there), np.cumsum(there) - 1
        find = lambda some: place[some]
    else:
        all = np.unique(np.concatenate(targets))
        find = lambda some: np.searchsorted(all, some)
    return find, (np.searchsorted(all, np.arange(n + 1) * height).astype(np.uint64), (all % max(height, 1)).astype(np.uint64))


def written_out(t, inputs):
    """The results as formulas of the symbols `inputs`, one for each: what `Model` has without loops."""
    known = {}
    for rows in t.levels:
        for i in rows.tolist():
            op = t.op[i]
            if op == T.CONST:
                known[i] = se.Integer(int(t.value[i])) if float(t.value[i]).is_integer() else se.RealDouble(float(t.value[i]))
            elif op == T.INPUT:
                known[i] = se.Rational(1, 2) < inputs[t.a[i]] if t.value[i] == T.SWITCH else inputs[t.a[i]]
            elif op == T.SUM:
                known[i] = se.Add(*(known[k] for k in t.term[t.first[i]:t.first[i + 1]].tolist()))
            else:
                known[i] = FORMULAS[op](*(known[k] for k in (t.a[i], t.b[i], t.c[i]) if k >= 0))
    return [known[i] for i in t.out.tolist()]
