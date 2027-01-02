"""The functions of a model as machine code, with their derivatives: from a formula for each value, or from loops."""
import time
from copy import copy
from functools import cached_property

import numpy as np
import symengine as se

from .. import cache
from . import notes as N
from .formulas import Derivatives, Numbers, code
from .fusing import fused
from .loops import Slopes, values, written_out
from .machine import Loaded, Machine
from .together import share_sums
from .written import Written, irregular, short
from .symbols import symbols
from .notes import NoLoops


class once(cached_property):
    """A property of a function that is made when it is first asked for. Threads that ask at the same time wait for the first one: Python's own
    `cached_property` has no lock since 3.12, and each of them would compile."""

    def __get__(self, function, owner=None):
        if function is None:
            return self
        with function._model._making:
            return super().__get__(function, owner)


class Function:
    """One function of the model as machine code. `model.f(t, y, p)` gives its values.

    `by_y` and `by_p` are its derivatives, made when first asked for. A matrix has a `pattern`, the starts of its columns
    and the rows of its entries, and only those entries as values. `by_t` has every value. `more` are inputs behind those of the model.
    A matrix gets its machine code when that is first asked for: explicit methods never call df/dy. `often`: the solver calls it more than others.
    """
    work = 0.0  # Not known. Counting the operations of large formulas takes long, and small models do not need it.

    def __init__(self, model, formulas, pattern=None, diagonal=(), more=(), often=False):
        self.formulas, self.pattern, self._model, self._more, self._level = formulas, pattern, model, more, model._levels[not often]
        self._diagonal = diagonal  # The rows whose diagonal entry `by_y` always has.

    @once
    def code(self):
        return code([*self._model._inputs, *self._more], self.formulas, self._level)

    def __call__(self, t, y, p, amount=0.0):
        return self.code(self._model._pack(t, y, p, amount))

    def entries(self, x):
        """Of a matrix: the row, the column and the values of each entry, for many inputs."""
        rows, columns = places_of(self.pattern)
        return zip(rows.tolist(), columns.tolist(), self.code(x).T)

    @once
    def by_t(self):
        return self._each_by(self._model._t)

    @once
    def by_amount(self):
        return self._each_by(self._model._amount)

    def _each_by(self, symbol):
        found = [se.Integer(0)] * len(self.formulas)
        _, rows, entries = Derivatives(symbol).sparse(self.formulas)
        for row, derivative in zip(rows, entries):
            found[int(row)] = derivative
        return Function(self._model, found)

    @once
    def by_y(self):
        return self._matrix(self._model._y, self._diagonal)

    @once
    def by_p(self):
        return self._matrix(self._model._p)

    def _matrix(self, by, always=()):
        starts, rows, found = Derivatives(by).sparse(self.formulas, always)
        return Function(self._model, found, (starts, rows), more=self._more)

    def along(self):
        """`D = df/dy k + tau df/dt`, how fast `f` changes if the state moves along `k` and the time along `tau`. The steps of a Rosenbrock method have the
        Jacobian in them, so their derivatives need those of `D`: second ones of the model. See docs/sensitivities.md."""
        k, _ = symbols(len(self._model._y), "k")
        tau, _ = symbols(1, "tau")
        terms = [[slope * tau[0]] for slope in self.by_t.formulas]
        _add_products(terms, self.by_y, k)
        return Function(self._model, [se.Add(*some) for some in terms], more=[*k, *tau])

    def moved(self):
        """`df/dy k + df/dp v`, how fast `f` changes if the state moves along `k` and the parameters along `v`. A recorded solve with an explicit
        method asks for it at every stage: it costs about as much as two calls of `f`, and the matrices of a large model many times that."""
        k, _ = symbols(len(self._model._y), "k")
        v, _ = symbols(len(self._model._p), "v")
        terms = [[] for _ in self.formulas]
        _add_products(terms, self.by_y, k)
        _add_products(terms, self.by_p, v)
        return Function(self._model, [se.Add(*some) for some in terms], more=[*k, *v], often=True)


class Together:
    """The code of several functions that are mostly copies, made when the first one is needed: LLVM takes milliseconds for each function that it gets alone.
    `several()` gives them, as functions with `new`, their formulas by place."""

    def __init__(self, model, several):
        self._model, self._several = model, several

    @once
    def _place(self):
        return {id(f): k for k, f in enumerate(self._several())}

    @once
    def _code(self):
        inputs, level, several = self._model._inputs, self._model._levels[1], [f.new for f in self._several()]
        places, formulas = [list(new) for new in several], [f for new in several for f in new.values()]
        key = "together", level, tuple(map(str, inputs)), str(places), tuple(map(str, formulas)), tuple(formulas)
        return cache.remembered(key, lambda: Loaded(cache.compiled(inputs, formulas, [level, places], lambda: Machine.one_of(inputs, several, level))))

    def part(self, function, **copied):
        """The code of one of them."""
        return self._code.part(self._place[id(function)], len(function.formulas), **copied)


class Changes:
    """What the events do to the states. An event changes few of them, and the others are copied. Of its derivatives, most are 0 or 1."""

    def __init__(self, model, new):
        """`new`: for each event, the formulas of the states that it changes, by place."""
        self._model, self.derivatives = model, {}  # Those by the states and so on, for all events.
        self.values = Together(model, lambda: self.each)
        self.slopes = Together(model, lambda: self._slopes)
        self.each = [Change(self, own) for own in new]

    @once
    def _slopes(self):
        return [f for change in self.each for f in (change.by_t, change.by_y, change.by_p, change.by_amount)]


class Change(Function):
    """What one event does to the states."""

    def __init__(self, all, new):
        y = all._model._y
        super().__init__(all._model, [new.get(i, old) for i, old in enumerate(y)])
        self.new, self._all = new, all

    @once
    def code(self):
        return self._all.values.part(self, first=self._model._inputs.index(self._model._y[0]))

    def _each_by(self, symbol):
        _, rows, found = self._sparse(symbol)
        return Slope(self._all, [0] * len(self.formulas), dict(zip(rows.tolist(), found)))

    def _matrix(self, by, always=()):
        columns, rows, found = self._sparse(by)
        copied = np.setdiff1d(np.arange(len(self.formulas)), list(self.new)) if by is self._model._y else np.empty(0, np.int64)
        order = np.lexsort((np.append(rows, copied), np.append(columns, copied)))
        columns, rows = np.append(columns, copied)[order], np.append(rows, copied)[order]
        pattern = np.searchsorted(columns, np.arange(len(by) + 1)).astype(np.uint64), rows.astype(np.uint64)
        place = np.argsort(order)
        return Slope(self._all, (order >= len(found)).astype(int).tolist(), dict(zip(place.tolist(), found)), pattern)

    def _sparse(self, by):
        """The derivatives of the new states by these symbols: columns, rows and formulas."""
        known = self._all.derivatives.setdefault(tuple(by), Derivatives(by))
        starts, rows, found = known.sparse(self.new.values())
        places = np.array(list(self.new), np.int64)
        return np.repeat(np.arange(len(by)), np.diff(starts.astype(np.int64))), places[rows.astype(np.int64)], found


class Slope(Function):
    """A derivative of a `Change`: these `numbers`, and `new` formulas in some places."""

    def __init__(self, all, numbers, new, pattern=None):
        super().__init__(all._model, [new.get(i, number) for i, number in enumerate(numbers)], pattern)
        self.new, self._all, self._numbers = new, all, numbers

    @once
    def code(self):
        return self._all.slopes.part(self, numbers=self._numbers)


def changes(model, way, rows):
    """A `Function` for what each event does, by its name. `rows`: as the way has formulas, for the whole state after each event."""
    new = dict(zip(rows, way.changed(model, list(rows.values()))))
    small = [name for name, own in new.items() if own is not None]
    found = dict(zip(small, Changes(model, [new[name] for name in small]).each))
    return {name: found[name] if name in found else way.function(model, rows[name]) for name in rows}


def places_of(pattern):
    """The row and the column of each entry."""
    starts, rows = (a.astype(np.int64) for a in pattern)
    return rows, np.repeat(np.arange(starts.size - 1), np.diff(starts))


def _add_products(terms, matrix, by):
    """Adds each entry of `matrix`, times the number in `by` for its column, to the terms of its row."""
    for row, column, slope in zip(*places_of(matrix.pattern), matrix.formulas):
        terms[row].append(slope * by[column])


def _each_once(trace):
    """The code for the results of a trace without loops, with every step written once."""
    return Machine(trace, values(trace, written=True), len(trace.out), Written)


def _values(trace, size):
    """The code for the results of a trace: loops, or every pass written out if it reads here and there, as in a network."""
    loops, trace.loops = trace.loops or values(trace), None
    if not irregular(loops):
        return Machine(trace, fused(loops, len(trace.op)), size, inline=True)
    trace = copy(trace)
    share_sums(trace)
    loops = values(trace, written=True)
    return Machine(trace, loops, size, Written) if short(loops) else Machine(trace, values(trace), size, inline=True)


class TracedFunction(Function):
    """The same from the steps in the notes: `out` has the rows of its values. Its code has loops, or every step written once. What that cannot do is done
    with formulas."""

    def __init__(self, model, way, out, diagonal=(), more=()):
        self.pattern, self._model, self._way, self._out, self._diagonal, self._more = None, model, way, out, diagonal, more

    @once
    def _trace(self):
        return self._way.trace(self._out)

    @property
    def work(self):
        """About how many operations one call takes."""
        return self._trace.work()

    @once
    def formulas(self):
        return written_out(self._trace, [*self._model._inputs, *self._more])

    @once
    def code(self):
        steps, out = self._trace, self._trace.out
        return Numbers(steps.value[out], self._compiled) if (steps.op[out] == N.CONST).all() else self._compiled()

    def _compiled(self):
        try:
            key = self._key("values")
            return cache.remembered(key, lambda: Loaded(cache.kept(key, self._machine)))
        except NoLoops as why:
            self._way.warn(why)
            return code([*self._model._inputs, *self._more], self.formulas, 0)

    def _machine(self):
        if self._way.loops:
            try:
                return _values(self._trace, len(self._out))
            except NoLoops as why:
                self._way.warn(why, slow=False)
        return _each_once(self._trace)

    def _key(self, *what):
        return cache.key_of_steps(self._trace, [self._way.loops, *what])

    def _slopes(self, first, count, always=(), dense=False):
        """A function that makes the code of derivatives by `count` inputs, the first of which is at `first`, and their pattern. The loops are found now, so
        that the user hears at once if there are none. `dense`: by one input, with a value for every result."""
        key = self._key("slopes", first, count, list(always), dense)
        if known := cache.recall(key):
            return lambda: known, known.pattern
        if found := cache.find(key):
            return lambda: cache.remembered(key, lambda: Loaded(*found)), found[1]
        begin = time.perf_counter()
        make, pattern = self._found_slopes(first, count, always, dense)
        took = time.perf_counter() - begin
        return lambda: cache.remembered(key, lambda: Loaded(*cache.kept(key, lambda: (make(), pattern), took))), pattern

    def _found_slopes(self, first, count, always, dense):
        if self._way.loops:
            try:
                slopes = Slopes(self._trace, first, count, always, dense)
                written = Written if irregular(slopes.loops) and short(slopes.loops) else None
                return lambda: Machine(self._trace, slopes.loops, len(self._out) if dense else len(slopes.pattern[1]), written), slopes.pattern
            except NoLoops as why:
                self._way.warn(why, slow=False)
        trace, pattern = self._way.slopes(self._trace, first, count, range(len(self._out)) if dense else [i * (len(self._out) + 1) for i in always])
        return lambda: _each_once(trace), pattern

    def _each_by(self, symbol):
        try:
            code, _ = self._slopes(self._model._inputs.index(symbol[0]), 1, dense=True)
        except NoLoops as why:
            self._way.warn(why)
            return super()._each_by(symbol)
        return TracedDerivatives(self, code, None, lambda: Function._each_by(self, symbol))

    def _matrix(self, by, always=()):
        if not by:
            return super()._matrix(by, always)
        try:
            code, pattern = self._slopes(self._model._inputs.index(by[0]), len(by), always)
        except NoLoops as why:
            self._way.warn(why)
            return super()._matrix(by, always)
        return TracedDerivatives(self, code, pattern, lambda: Function._matrix(self, by, always))

    def along(self):
        try:
            k, _ = symbols(len(self._model._y), "k")
            tau, _ = symbols(1, "tau")
            return TracedFunction(self._model, self._way, self._way.along(self._trace), more=[*k, *tau])
        except NoLoops as why:
            self._way.warn(why)
            return super().along()

    def moved(self):
        try:
            k, _ = symbols(len(self._model._y), "k")
            v, _ = symbols(len(self._model._p), "v")
            return TracedFunction(self._model, self._way, self._way.moved(self._trace), more=[*k, *v])
        except NoLoops as why:
            self._way.warn(why)
            return super().moved()


class TracedDerivatives(Function):
    """Derivatives of a `TracedFunction`. `compiled()` makes their code, when it is first asked for. So are their formulas: `usual()` makes the function
    without loops."""

    def __init__(self, function, compiled, pattern, usual):
        self._compiled, self.pattern, self._model, self._usual = compiled, pattern, function._model, usual

    @once
    def code(self):
        return self._compiled()

    @once
    def formulas(self):
        return self._usual().formulas
