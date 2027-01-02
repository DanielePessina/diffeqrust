"""`Model.from_function`: models whose functions are only called, and not traced."""
import ctypes

import numpy as np

from . import _core
from .events import CROSSINGS, add
from .model import Model, _checked_events, _Raw
from .compile.reading import one_state, positions
from .schedules import in_order
from .shape import Shape
from .solvers import EXPLICIT

_double_p = ctypes.POINTER(ctypes.c_double)
# The two kinds of callback, see crates/capi/src/lib.rs: one puts numbers in an array, one answers an event.
_FILL = ctypes.CFUNCTYPE(None, ctypes.c_double, _double_p, ctypes.c_size_t, _double_p, ctypes.c_size_t, ctypes.c_void_p)
_ANSWER = ctypes.CFUNCTYPE(ctypes.c_int32, ctypes.c_uint64, ctypes.c_double, _double_p, ctypes.c_size_t, ctypes.c_void_p)


class PlainModel(Model):
    """See `Model.from_function`. It has no parameters and no outputs."""

    def __init__(self, f, start, events, jacobian, pattern, mass):
        if isinstance(start, dict):
            raise TypeError("the start of Model.from_function is an array, as `f` gets and returns arrays")
        self._start = np.array(start, dtype=np.float64)
        self.shape, self._p_shape = Shape(self._start), Shape({}, "parameter")
        self._o_shape = Shape({}, "output")
        self._states, self._parameters, self._usual = positions(self.shape), {}, np.empty((1, 0))
        self._y = list(self._states)  # No integrals.
        self._matters, self._timed = np.empty(0, bool), True  # Maybe.
        self.outputs, self.constrained, self.delays = None, {}, {}
        self.events = _checked_events(events)
        for name, event in self.events.items():
            if callable(event.delay) or isinstance(event.change, add) and (callable(event.change.amount) or callable(event.change.fraction)):
                raise ValueError(f"event {name!r}: a model from a function has no parameters, so its delay, amount and fraction are numbers")
            if isinstance(event.change, add):
                one_state(event.change.state, name, self._states)
        self._f, self._jacobian = f, jacobian
        self._starts, self._rows, self._place, self._masses = _matrices(pattern, mass, self.shape.size)
        if isinstance(jacobian, int) and self._place.size != self._rows.size:
            raise ValueError("with the address of a Jacobian, the pattern has to cover the mass matrix")

    def plain(self, t, y, p=None):
        return np.ravel(self._f(t, self._state(y).reshape(self._start.shape)))

    @property
    def _without_rates(self):
        return self._masses.size > 0

    def _checked(self, solver, derived=False):
        solver = solver.for_all() if self._without_rates else solver
        if self._without_rates and isinstance(solver, EXPLICIT):
            raise ValueError(f"{type(solver).__name__} cannot solve a model with a mass matrix: use another method")
        return solver

    def _columns(self, asked, count):
        if asked:
            raise ValueError("a model from a function has no sensitivities: write it as Model(rhs, start, parameters)")
        return super()._columns(None, count)

    def _points(self, p):
        return np.empty((len(p), 0))  # Nobody can see a table in a function.

    def _delay(self, name, p):
        return np.full(len(p), self.events[name].delay or 0.0)

    def _run_once(self, task, wanted, record=False):
        if record:
            raise ValueError("a model from a function has no derivatives: write it as Model(rhs, start, parameters)")
        first = np.where(task.named, task.y0, self._start.ravel())
        begin, stops, which, amounts, *_ = in_order(self.events, self._delay, task, wanted)
        solver = self._checked(task.solver)
        one = lambda i: self._one_solve(task.at[i], task.t0[i], first[i], [v[int(begin[i]):int(begin[i + 1])] for v in (stops, which, amounts)], solver, task.before)
        solves = [one(i) for i in range(len(first))]
        codes, ends, y, saved, counters, happened = zip(*solves)
        codes = np.array(codes, np.int32)
        errors = [_core.reason(code, last) if _core.failed(code) else None for code, last in zip(codes, ends)]
        events = [pair for own in happened for pair in own]
        return _Raw(codes, errors, np.array(ends), np.stack(saved), np.stack(y), np.stack(counters), np.array([i for i, _ in events], int), np.array([t for _, t in events], float))

    def _one_solve(self, at, t0, first, plan, solver, before):
        """One call of the library. Returns its code, where it ended, the state there, the saved states, the counters, and
        the number and time of each event."""
        n, shape = first.size, self._start.shape
        raised, happened = [], []
        names, y = list(self.events.values()), first.copy()
        caused = [(i, e) for i, e in enumerate(names) if e.when is not None]
        conditions = [e.when for e in names if e.when is not None]
        stops, which, amounts = plan
        see = lambda u: np.reshape(u, shape)

        def change(i, t, u, amount=0.0):
            """Notes event `i` and lets it change the row `u`."""
            event = names[i]
            happened.append((i, t))
            if isinstance(event.change, add):
                j = one_state(event.change.state, i, self._states)
                u[j] = event.change.to(u[j], amount, None)
            elif event.change is not None:
                new = see(u.copy())
                result = event.change(t, new, *[amount] * event.amount)
                u[:] = np.reshape(new if result is None else result, n)
            return not event.stop

        def answer(k, t, u, m, _):
            """The `k`-th condition was met, or behind these, the next stop of the schedule was reached. 0 ends the solve."""
            if raised:
                return 0
            try:
                u = np.ctypeslib.as_array(u, (m,))
                if k < len(caused):
                    return int(change(caused[k][0], t, u))
                k -= len(caused)
                return int(change(int(which[k]), t, u, amounts[k]))
            except BaseException as e:  # noqa: BLE001  As below.
                raised.append(e)
                return 0

        call_f = _fill(self._f, see, lambda v: np.reshape(v, n), raised)
        call_jacobian = _fill(self._jacobian, see, lambda v: _entries(v, n, self._rows.size, self._place), raised) if self._jacobian else 0
        call_when = _fill(lambda t, u: [when(t, u) for when in conditions], see, lambda v: np.array(v, dtype=np.float64), raised)
        call_answer = _ANSWER(answer)
        states, end, counters = np.full(at.size * n, np.nan), np.empty(1), np.zeros(_core.PLACES, np.uint64)
        a, method = _core.arrays, solver.code.encode()
        code = _core.lib.bde_solve(
            method, len(method), _address(call_f), _address(call_jacobian), _address(call_when), _address(call_answer), None,
            *a(self._starts, self._rows, self._masses, np.array([CROSSINGS[e.direction] for _, e in caused], np.int32), stops, y), t0, at[-1],
            *_core.options(solver, self._tolerances(solver.atol), before), *a(at, states, end, counters))
        if raised:
            raise raised[0]
        _core.raise_trap()
        states = states.reshape(-1, n)
        counters[7] = len(happened)
        return code, end[0], y, states, counters.astype(np.int64), happened


def _address(callback):
    return callback if isinstance(callback, int) else ctypes.cast(callback, ctypes.c_void_p).value


def _fill(f, see, convert, raised):
    """`f(t, y)` as a C function that puts `convert` of the result in an array. `f` can also be an address already."""
    if isinstance(f, int):
        return f

    def call(t, y_p, n, out_p, m, _):
        out = np.ctypeslib.as_array(out_p, (m,))
        try:
            # A copy, so that keeping `y` cannot outlive the solver's memory.
            out[:] = np.nan if raised else convert(f(t, see(np.ctypeslib.as_array(y_p, (n,)).copy())))
        except BaseException as e:  # noqa: BLE001  An exception cannot cross the C frame: stop, then re-raise.
            raised.append(e)
            out[:] = np.nan

    return _FILL(call)


def _matrices(pattern, mass, n):
    """The pattern that covers `pattern` and `mass`, as column starts and rows (empty: every entry), where the entries of
    `pattern` are in it, and the values of `mass` in it."""
    none = np.array([], np.uint64)
    if pattern is None:
        if mass is None:
            return none, none, none, np.empty(0)
        dense = np.array(mass.toarray() if hasattr(mass, "toarray") else mass, dtype=np.float64)
        return none, none, none, dense.reshape(n, n).T.ravel()
    from scipy import sparse

    def entries(matrix):
        """Each entry as one number, `column n + row`, in order, and the values."""
        a = sparse.csc_matrix(matrix)
        if a.shape != (n, n) or not a.has_canonical_format:
            raise ValueError(f"a sparse matrix must be {n} by {n}, with sorted rows and no entry twice")
        return np.repeat(np.arange(n), np.diff(a.indptr)) * n + a.indices, a.data

    own, _ = entries(pattern)
    heavy, values = ([], []) if mass is None else entries(mass)
    both = np.union1d(own, heavy).astype(np.int64)
    masses = np.zeros(0 if mass is None else both.size)
    masses[np.searchsorted(both, heavy)] = values
    starts = np.searchsorted(both, np.arange(n + 1) * n)
    return starts.astype(np.uint64), (both % n).astype(np.uint64), np.searchsorted(both, own), masses


def _entries(jacobian, n, size, place):
    """What a Python `jac` returned, in the order of the solver's pattern."""
    if size == 0:
        full = jacobian.toarray() if hasattr(jacobian, "toarray") else jacobian
        return np.reshape(full, (n, n)).T.ravel()
    out = np.zeros(size)
    out[place] = np.reshape(jacobian, place.size)
    return out
