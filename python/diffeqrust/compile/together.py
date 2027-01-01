"""Terms that always come together are added up once.

A reaction A + B <-> C changes three amounts, and each of their sums has the same two terms: the speeds there and back. In a large network many
reactions change the same amounts in the same proportions. So we look for terms that are in the same sums with the same factors, up to one
common number. They get a sum of their own, and the other sums read that one.
"""
from collections import defaultdict

import numpy as np

from . import notes as N


def share_sums(t):
    """Does this to the sums of the trace `t`. Returns whether there were any such terms."""
    core, factor = _split(t)
    order = np.lexsort((factor[t.term], t.owner, core[t.term]))
    owner, term = t.owner[order], t.term[order]
    begin, end = _runs_of(core[term])
    ratio = factor[term] / np.repeat(factor[term[begin]], end - begin)
    groups = [np.array(some) for some in _alike(owner, ratio, begin, end) if len(some) > 1]
    if not groups:
        return False
    rows, gone = _NewRows(len(t.op)), np.zeros(len(term), bool)
    for some in groups:
        for k in some:
            gone[begin[k]:end[k]] = True
        first = slice(begin[some[0]], end[some[0]])
        shared = rows.sum(term[begin[some]].tolist())
        for sum, times in zip(owner[first].tolist(), ratio[first].tolist()):
            rows.add_term(sum, rows.times(times, shared))
    t.extend(rows.steps, np.append(owner[~gone], np.array(rows.owner, np.int64)), np.append(term[~gone], np.array(rows.term, np.int64)))
    return True


def _split(t):
    """Each row as a number times another row, its core: `-x` is -1 times `x`, and `2 * x` is 2 times `x`."""
    core, factor = np.arange(len(t.op)), np.ones(len(t.op))
    minus = t.op == N.NEG
    core[minus], factor[minus] = t.a[minus], -1.0
    products = np.flatnonzero(t.op == N.MUL)
    for number, other in ((t.a[products], t.b[products]), (t.b[products], t.a[products])):
        value = np.where(t.op[number] == N.CONST, t.value[number], np.nan)
        found = np.isfinite(value) & (value != 0) & (t.op[other] != N.CONST)
        core[products[found]], factor[products[found]] = other[found], value[found]
    return core, factor


def _runs_of(sorted):
    """Where each run of equal numbers begins and ends."""
    begin = np.flatnonzero(np.append(True, sorted[1:] != sorted[:-1])[:len(sorted)])
    return begin, np.append(begin[1:], len(sorted))[:len(begin)]


def _alike(owner, ratio, begin, end):
    """The cores that are in the same sums with the same ratios, if these are two sums or more."""
    groups = defaultdict(list)
    owners, ratios = owner.tobytes(), ratio.tobytes()
    for k, (i, j) in enumerate(zip((8 * begin).tolist(), (8 * end).tolist())):
        if j - i > 8:
            groups[owners[i:j], ratios[i:j]].append(k)
    return groups.values()


class _NewRows:
    """Steps to add to a trace of `count` rows: `steps` has (op, a, b, value) for each, and `owner` and `term` are the terms of sums."""

    def __init__(self, count):
        self.count, self.steps, self.owner, self.term, self._known = count, [], [], [], {}

    def _step(self, *step):
        if step not in self._known or step[0] == N.SUM:
            self._known[step] = self.count + len(self.steps)
            self.steps.append(step)
        return self._known[step]

    def sum(self, terms):
        row = self._step(N.SUM, -1, -1, 0.0)
        self.term += terms
        self.owner += [row] * len(terms)
        return row

    def times(self, number, row):
        if number == 1:
            return row
        return self._step(N.NEG, row, -1, 0.0) if number == -1 else self._step(N.MUL, self._step(N.CONST, -1, -1, number), row, 0.0)

    def add_term(self, sum, row):
        self.owner.append(sum)
        self.term.append(row)
