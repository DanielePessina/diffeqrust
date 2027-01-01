"""`Model`: a Python function, prepared once and solved many times."""
import threading
import zlib
from functools import cached_property
from itertools import chain
from typing import NamedTuple

import numpy as np

from . import _core, ways
from .events import WAYS, Event
from .reading import positions
from .shape import Parts, Shape, inside
from .simulator import Simulator
from .past import Past, Recorded
from .solution import Sensitivities, Solution
from .solvers import EXPLICIT, ONLY_ODES, ROSENBROCK, checked
from .symbols import Balance, symbols
from .task import Directions, Task


_NO_NUMBERS = np.empty(0, np.uint64)
_NOTHING = np.empty(0)
MOST_NAMED = 10  # An error names so many numbers that are not finite.
MOST_CHECKED = 2**20  # Failed solves are looked at together, up to about this many numbers.
# Outputs are worked out for about this many numbers of input at a time. For 500 solves of 1000 states and 50,000 of 2, a quarter took 8 % longer
# at worst, and 64 times as many 11 % and needed 270 MB more.
_PIECE = 2**18


class _Raw(NamedTuple):
    """What the solver gave back, with a row for each solve: at the times asked for, and at the `ends`. `which` and `when` are all
    events that happened, one solve after another. `saved` has columns behind the state, whose numbers are `kept`."""
    codes: np.ndarray
    errors: list
    ends: np.ndarray
    saved: np.ndarray
    y_end: np.ndarray
    counters: np.ndarray
    which: np.ndarray
    when: np.ndarray
    kept: object = slice(None)
    recorded: object = None

    def columns(self, n, count):
        """All `count` columns, solves x times x states x columns. Those that the solver did not have to find are zero."""
        solves, times, size = self.saved.shape
        found = np.swapaxes(self.saved[..., n:].reshape(solves, times, size // max(n, 1) - 1, n), -1, -2)
        if isinstance(self.kept, slice) or not count:
            return found
        out = np.zeros((*found.shape[:3], count))
        out[np.isnan(self.saved[..., :n])] = np.nan
        out[..., self.kept] = found
        return out


class _Columns:
    """The derivatives that solves are asked for. Each has one column for every number in the state. Column `j` says how the
    state changes when the parameters `which[starts[j]:starts[j + 1]]` move together, at the speeds in `weights`, which
    has a row for each solve. `along`: they are for `Directions`, and not for single parameters. `moves` is then their `starts`.
    Behind these, there is one for each number of the first state in `states`. Then come those by events with a schedule:
    `events` has for each group of columns the name of an event, "time" or "amount", and its number of rows. `first`: a recorded solve is also for the
    derivatives by its first state."""

    def __init__(self, starts, which, weights, along=False, states=(), events=(), moves=None, first=False):
        starts = list(starts)
        self.first, self.states, self.along, self._events, self._moves, self._first_state = first, states, along, events, moves, len(starts) - 1
        self._planned, self.count = {}, len(starts) - 1 + len(states)  # For each event, "time" or "amount": its columns.
        for name, what, rows in events:
            self._planned[name, what] = range(self.count, self.count + rows)
            self.count += rows
        self.arrays = np.array(starts + starts[-1:] * (self.count + 1 - len(starts)), np.uint64), np.array(which, np.uint64), np.array(weights, np.float64, order="C")
        self._used = {}  # For each parameter: the columns it is in, and its place in `which`.
        for j in range(len(starts) - 1):
            for e in range(starts[j], starts[j + 1]):
                self._used.setdefault(int(which[e]), []).append((j, e))

    def of_the_solve(self, matters):
        """The columns that the solver has to find, and their numbers. The others are zero: `matters` says which parameters
        the solution depends on."""
        if not self.count:
            return self, slice(None)
        starts, which, weights = self.arrays[0].astype(int), self.arrays[1].astype(int), self.arrays[2]
        kept = [j for j in range(self._first_state) if self._moves is not None or matters[which[starts[j]:starts[j + 1]]].any()]
        if len(kept) == self._first_state:
            return self, slice(None)
        entries = [e for j in kept for e in range(starts[j], starts[j + 1])]
        fewer = _Columns([0, *np.cumsum([starts[j + 1] - starts[j] for j in kept], dtype=int)], which[entries], weights[:, entries], self.along, self.states, self._events, self._moves, self.first)
        return fewer, [*kept, *range(self._first_state, self.count)]

    def for_solver(self, task, y0):
        """The arrays that the solver gets, for these first states, solves x numbers. The last one says how far
        one can go along each column before something changes by about its own size. Its error is measured by that. For a
        first state, which is often zero, that is the largest number in the state. For an amount, it is the largest one of
        that event, and for a time the length of the solve. What is zero counts as 1. Along a direction, the number that
        changes fastest for its size counts: a sum over hundreds of them would make the absolute tolerance hundreds of times as large."""
        starts, which, weights = self.arrays
        if not self.count:
            return *self.arrays, _NOTHING
        p, spans = task.p, np.abs(task.t1 - task.t0)
        size = lambda values: np.where(values != 0, np.abs(values), 1.0)
        parts = np.abs(weights) / size(p[:, which.astype(np.int64)])
        steps = np.empty((len(p), self.count))
        for j, (a, b) in enumerate(zip(starts.tolist(), starts[1:].tolist())):
            steps[:, j] = parts[:, a:b].max(axis=1, initial=0.0)
        largest = size(np.abs(y0).max(axis=1, initial=0.0))[:, None]
        steps[:, self._first_state:self._first_state + len(self.states)] = 1 / largest
        if self._moves is not None:
            steps = np.maximum(steps, np.abs(self._moves).max(axis=2, initial=0.0) / largest)
        for (name, what), own in self._planned.items():
            for k, plan in enumerate(task.schedules[name]):
                steps[k, own.start:own.stop] = 1 / size(spans[k] if what == "time" else np.abs(plan[:, 1]).max(initial=0.0))
        return *self.arrays, 1 / size(steps)

    def directions(self, sizes):
        """For a recorded solve: how far each column goes in the sum of all, which decides on the steps: by its size, forwards or backwards. The signs only
        have to look random. Each depends on what the column stands for and not on the other solves, so that a solve gives the same digits in any batch."""
        signs = [_signs("parameters", self._first_state)]
        signs += [_signs(f"{what} of {name}", len(own)) for (name, what), own in self._planned.items()]
        return sizes * np.concatenate(signs)

    def add_sum(self, by_p, x, directions, out):
        """Adds derivatives by the parameters, summed in these directions, to `out`: inputs x formulas."""
        for row, parameter, values in by_p.entries(x):
            for j, e in self._used.get(parameter, ()):
                out[:, row] += np.nan_to_num(self.arrays[2][:, e] * values * directions[:, j], posinf=0.0, neginf=0.0)

    def of_rows(self, name, rows):
        """The columns by the time and by the amount of each row in the schedule of an event. `count` stands for none."""
        return [self._planned.get((name, what), [self.count] * rows)[:rows] for what in ("time", "amount")]

    def by_time(self):
        """The columns by the times of events."""
        return [j for (_, what), own in self._planned.items() if what == "time" for j in own]

    def add(self, by_p, x, out, solve=slice(None)):
        """Adds derivatives by the parameters to `out`: inputs x formulas x columns. Row `i` of `x` belongs to `solve[i]`, or to solve `i`."""
        weights = self.arrays[2][solve]
        for row, parameter, values in by_p.entries(x):
            for j, e in self._used.get(parameter, ()):
                out[:, row, j] += weights[:, e] * values

    def add_first_states(self, out):
        """The same for the first state, by itself."""
        for i, s in enumerate(self.states):
            out[:, s, self._first_state + i] += 1.0
        if self._moves is not None:
            out[:, :self._moves.shape[2]] += np.swapaxes(self._moves, 1, 2)


def _signs(name, count):
    """`count` times 1 or -1. They look random, but are always the same for a name, and more of them begin with the same ones. This is SplitMix64: G. L. Steele,
    D. Lea and C. H. Flood, Fast splittable pseudorandom number generators, OOPSLA 2014, 453."""
    z = np.arange(1, count + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(zlib.crc32(name.encode()))
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return np.where((z >> np.uint64(63)) == 1, 1.0, -1.0)


# Nothing is asked. All solves without derivatives share it.
_NO_COLUMNS = _Columns([0], [], np.empty((0, 0)))


class Model:
    """The equations `dy/dt = rhs(t, y, p)`, with exact derivatives, as machine code.

    The state looks as `start` does. An array of any shape: then `y` is that array. A dictionary of numbers, arrays and
    more dictionaries: then `y.bins` is an array and `y.liver.drug` a number. So a model can be put together from parts,
    each with its own function.

    rhs         Called once, with symbols. Returns the rate of change of each state, arranged as the state, or
                `balance(a, b)` for a state that follows from an equation. `y[0]` is the first number of a dictionary, and
                a list in that order can be returned for one too.
                Use NumPy for functions, `sparse_dot(matrix, y)` for a sparse matrix, and `np.where` instead of `if`. The
                solver stops where a comparison in `np.where` changes, but not for `safe_where`, `np.maximum`,
                `np.minimum` and `abs`.
    start       The first state, or a function `start(p)` that returns it.
    parameters  The usual values of the parameters, arranged in any way that a state can be: `p` looks the same.
    events      A dictionary of `Event`, by name.
    outputs     `outputs(t, y, p)` returns what is wanted besides the states, such as what an instrument measures, as a
                dictionary, an array or a number. Each solve then gives it too, also its sensitivities. Parameters that
                only this function uses cost nothing in the solve. `integral(y.blood)` in it is the area up to each time.
    compile     "auto": a large model with equal formulas, such as a grid, keeps its loops, which is quick to prepare and fast to run. Others get
                a formula for each value. You can also ask for those: "optimized" takes longer to prepare than "quick". Neither has to be faster than "auto".

    `model.parameters` has the usual values.
    """

    def __init__(self, rhs, start, parameters=None, *, events=None, outputs=None, compile="auto"):
        if compile not in ways.COMPILE:
            raise ValueError(f"compile is 'auto', 'quick' or 'optimized', not {compile!r}")
        parameters = {} if parameters is None else parameters
        self._making = threading.RLock()  # Held by the thread that compiles.
        self._p_shape = Shape(parameters, "parameter")
        self._usual = self._p_shape.rows(parameters)
        self._parameters = positions(self._p_shape)
        self.events = _checked_events(events)
        self._rhs = rhs
        read = ways.read(compile, rhs, start, self._p_shape, self.events, outputs)
        way, self._levels = read.way, read.way.levels
        self.shape, self._states, self.balanced, self._o_shape = read.shape, read.states, read.balanced, read.o_shape
        # All functions read one array: these symbols, in this order. What `outputs` integrates are more states, behind those that the user sees.
        (self._t, self._y, self._p, flags, self._amount) = (symbols(count, letter)[0] for count, letter in (
            (1, "t"), (len(read.equations), "y"), (len(self._parameters), "p"), (len(read.switches), "s"), (1, "amount")))
        self._inputs = [*self._t, *self._y, *self._p, *flags, *self._amount]
        self._at_equal = np.array(read.at_equal, np.int32)

        self.conditions = way.function(self, read.switches + read.whens)
        # With a balance, the solver needs a 1 for each state that has a rate, in the pattern of df/dy.
        balanced = set(self.balanced.values())
        moving = [i for i in range(len(self._y)) if i not in balanced]
        self.f = way.function(self, read.equations, diagonal=moving if self.balanced else (), often=True)
        self.start = way.function(self, read.start)
        self.changes = {name: way.function(self, rows) for name, rows in read.changes.items()}
        self.delays = {name: way.function(self, rows) for name, rows in read.delays.items()}
        self.outputs = None if read.outputs is None else way.function(self, read.outputs)
        if self.balanced:
            self._check_balances()
        # The parameters that the solution depends on. Only `outputs` may use the others.
        solved = [*read.equations, *read.switches, *read.whens, *read.start, *(f for some in (*read.changes.values(), *read.delays.values()) for f in some)]
        self._matters = way.reads(solved, "p")
        self._condition_reads = _pattern_of(way.reads_of_each(read.switches + read.whens, [*self._t, *self._y]), len(self._y))
        # What the solver may call. The loops or formulas of df/dy are found now, its machine code when a method needs it. Without `t` in the equations
        # there is no df/dt, and without events and switches there are no conditions.
        timed = way.reads(read.equations, "t")[0]
        self._functions = [self.f, self.f.by_y, self.f.by_t if timed else None, self.conditions if self.conditions.code.size else None, *self.changes.values()]
        self._ready = threading.local()

    @staticmethod
    def from_function(f, start, *, events=None, jacobian=None, pattern=None, mass=None):
        """A model from a function that cannot be traced, such as a table or compiled code. Each call of it is a call of
        Python, and there are no sensitivities.

        f         `f(t, y)` gets and returns an array like `start`. Or the address (int) of a native function
                  `void f(double t, const double *y, size_t n, double *dy, size_t n, void *ctx)`, such as the `.address`
                  of a `numba.cfunc`, which avoids calls of Python.
        start     The first state, an array.
        events    As in `Model`, but the functions are `when(t, y)` and `change(t, y)`, or `change(t, y, amount)`. The change
                  returns the new state, or writes it into `y`. A delay is a number.
        pattern   A sparse matrix with an entry wherever df/dy can have one. None: everywhere.
        jacobian  `jacobian(t, y)` returns the entries of df/dy in the order of `pattern` as CSC with sorted rows, or the
                  whole matrix if there is no pattern. Also the address of a function like `f`, which writes the entries by
                  columns. None: differences.
        mass      The matrix `M` in `M dy/dt = f(t, y)`, dense or sparse. It may be singular: then some equations always
                  hold, and the solver makes the start fit them, also after events.
        """
        from .plain import PlainModel
        return PlainModel(f, start, events, jacobian, pattern, mass)

    @staticmethod
    def from_c(file, start, parameters=None, *, events=None, outputs=None, pattern=None, parameter_pattern=None, balances=()):
        """A model whose equations are in a C file. It is compiled here, and saved, so that this happens once.

            void rhs(double t, const double *y, const double *p, double *dy)
            void jacobian(double t, const double *y, const double *p, double *values)         df/dy, if you like
            void by_parameters(double t, const double *y, const double *p, double *values)    df/dp, if you like
            void by_time(double t, const double *y, const double *p, double *values)          df/dt, if you like

        `y` and `p` have the numbers of the state and the parameters in order. The matrices are written column after column: every
        entry, or only those of a pattern. Without `jacobian` or `by_time`, the solver takes differences. Gradients and
        sensitivities need `jacobian` and `by_parameters`, and a method other than Rosenbrock's. The functions are called from many
        threads at once, so they must not write anywhere else. The solver does not see an `if` in them: write what jumps as an event.

        start, parameters, events, outputs   As in `Model`, in Python.
        pattern            A sparse matrix with an entry wherever df/dy can have one, whose values `jacobian` writes in the order of CSC
                           with sorted rows. None: everywhere.
        parameter_pattern  The same for df/dp, states x parameters.
        balances           The names of states without a rate of change: what `rhs` writes for them has to be zero.
        """
        from .c_model import CModel
        return CModel(file, start, parameters, events, outputs, pattern, parameter_pattern, balances)

    @property
    def parameters(self):
        """The usual values, arranged as they were given."""
        return self._p_shape.arrange(self._usual[0])

    def solve(self, t, parameters=None, *, start=None, t0=None, schedule=None, solver=None, sensitivities=False, record=False, at_events="after"):
        """Solves once, and returns a `Solution` with the state at each time in `t`. Raises `SolveError` if that fails.

        parameters     Values that differ from the usual ones, by name. Or all of them in one row.
        start          The same for the first state.
        t0             When it starts, if that is not `t[0]`. The times may also go backwards.
        schedule       For each event without `when`, a list of `(time, amount)`, or of times if it takes no amount. One at
                       the start is part of it. One at the last time or later is not given, so that the next solve can give
                       it. Before the start is an error. At the same instant, they happen in the order of the model.
        solver         Such as `BDF(rtol=1e-8)`, which is also the method if there is none.
        sensitivities  Names of parameters, or True for all: solves also for how the solution changes with them. These are
                       exact derivatives, not differences. What is given in `start` does not depend on parameters.
        record         Remembers every step, for `backward` of the result: the gradient of one number by everything that went in.
                       Not together with `sensitivities`, which answer the same question for few parameters.
        at_events      Whether a state at the instant of an event is the one "after" or "before" it.
        """
        return self._solve(False, t, parameters, start, t0, schedule, solver, sensitivities, record, at_events)

    def solve_many(self, t, parameters=None, *, start=None, t0=None, schedule=None, solver=None, sensitivities=False, record=False, at_events="after"):
        """Many solves at once, on all cores. As `solve`, but where that takes a number, this also takes an array with one for
        each solve, and where that takes an array, one more axis in front. `schedule` may be a list with one dictionary for
        each solve. What is given once serves all.

        A solve that fails does not stop the others: it has NaN in the results, False in `ok`, and the reason in `error`.
        """
        return self._solve(True, t, parameters, start, t0, schedule, solver, sensitivities, record, at_events)

    def simulator(self, experiments, unknown, observe=None, log10=(), *, solver=None, gradient="auto"):
        """The solves of a fit, as plain arrays: numbers in, values and derivatives out. See `Simulator`."""
        return Simulator(self, experiments, unknown, observe, log10, solver, gradient)

    def to_jax(self):
        """This model for programs in JAX: `solve` of the result works inside `jit`, `vmap`, `jacfwd` and `grad`. Needs diffeqrust[jax]."""
        from .jax import JaxModel
        return JaxModel(self)

    def to_torch(self):
        """This model for programs in PyTorch: `solve` and `solve_many` of the result take and return tensors. Needs diffeqrust[torch]."""
        from .torch import TorchModel
        return TorchModel(self)

    def plain(self, t, y, p=None):
        """`rhs` itself with numbers instead of symbols, for a check with another solver. Returns one row of numbers."""
        out = self._rhs(t, self.shape.split(self._state(y)), self._p_shape.split(self._values(p)))
        return np.array([v.off if isinstance(v, Balance) else v for v in self.shape.join(out, "rhs")], dtype=np.float64)

    def _solve(self, many, t, parameters, start, t0, schedule, solver, sensitivities, record, at_events):
        if at_events not in ("after", "before"):
            raise ValueError(f"at_events is 'after' or 'before', not {at_events!r}")
        p, y0, named, schedules = self._inputs_of_all(many, parameters, start, schedule)
        at, t0 = _times(t, t0)
        rows = lambda row: row[None].repeat(len(p), axis=0)
        task = Task(rows(at), np.full(len(p), t0), p, y0, rows(named), schedules, checked(solver), at_events == "before", np.full(len(p), at.size), at[-1:].repeat(len(p)))
        wanted = self._columns(sensitivities, len(p))
        if record and wanted.count:
            raise ValueError("ask for `sensitivities` or for `record`, not both: `backward` and `forward` of the result give derivatives too")
        raw = self._run(task, self._everything(task) if record else wanted, record)
        if not many and raw.errors[0]:
            raise _core.SolveError(raw.errors[0])
        return self._solution(raw, task, wanted, many)

    def _inputs_of_all(self, many, parameters, start, schedule):
        """What differs between the solves, with a row for each: the parameters, the given start and which states it names,
        and the schedules."""
        p = self._p_shape.over(parameters, self._usual)
        y0, named = self.shape.rows(start), self.shape.named(start)
        plans = [{} if schedule is None else schedule] if schedule is None or isinstance(schedule, dict) else list(schedule)
        if len(p) == len(y0) == len(plans) == 1:
            return p, y0, named, self._schedules(plans)
        sizes = {"parameters": len(p), "start": len(y0), "schedule": len(plans)}
        if not many:
            if wrong := [f"{name} has {size}" for name, size in sizes.items() if size != 1]:
                raise ValueError(f"solve is for one solve, but {', '.join(wrong)}: use solve_many")
        count = max(sizes.values()) if min(sizes.values()) else 0
        if count == 0 or not set(sizes.values()) <= {1, count}:
            raise ValueError(f"the number of solves is not clear: {', '.join(f'{k} has {v}' for k, v in sizes.items())}")
        if count > 1:
            p, y0, plans = np.repeat(p, count // len(p), axis=0), np.repeat(y0, count // len(y0), axis=0), plans * (count // len(plans))
        return p, y0, named, self._schedules(plans)

    def _run(self, task, wanted, record=False):
        """The solves themselves. Returns a `_Raw`. With `record`, `wanted` is what the way back is for."""
        columns, kept = wanted.of_the_solve(self._matters)
        self._check_solver(task.solver)
        first = self._first(task, None if record else columns)
        n = len(self._y) if record else first.shape[1]
        t1, (count, times) = task.t1, task.at.shape
        plans = self._plans(task, columns)
        saved = np.empty((count, times, n))
        ends, counters, codes = np.empty(count), np.zeros((count, _core.PLACES), np.uint64), np.zeros(count, np.int32)
        numbers = np.full(count, max(_core.room() // max(count, 1), 1), np.uint64) if record else _NO_NUMBERS
        derived = columns.count > 0 or record
        curved, explicit = derived and isinstance(task.solver, ROSENBROCK), isinstance(task.solver, EXPLICIT)
        check = record and task.solver.check_gradient
        a, handle, method = _core.arrays, self._handle(derived, curved, derived or not explicit, check and explicit), task.solver.code.encode()
        sizes = columns.for_solver(task, first[:, :len(self._y)])
        if record:
            sizes = *sizes[:3], columns.directions(sizes[3])
        if check:
            first = self._with_a_column(task, first, columns, sizes[3])
        y = first.copy()
        options = _core.options(task.solver, self._tolerances(task.solver.atol), task.before)
        _core.lib.bde_model_solve(handle.number, method, len(method), *a(task.p, *sizes, *plans, y, task.t0, t1), *options,
                                  *a(task.counts.astype(np.uint64), task.at, saved, ends, counters, codes, numbers))
        self._after_a_trap()
        n_y = len(self._y)
        errors = self._errors(codes, ends, y, task.p, columns, not record, curved)
        recorded = Recorded(self, task, wanted, columns, kept, numbers, saved) if record else None
        return _Raw(codes, errors, ends, saved, y[:, :n_y], counters.astype(np.int64), *handle.events(int(counters[:, 7].sum()) if self.events else 0), kept, recorded)

    def _everything(self, task, moving=None, first=True):
        """What the way back is for: all parameters, and every time and amount in the schedules, or only those `moving`: `("dose", "time")`."""
        m = len(self._parameters)
        moving = [(name, what) for name in task.schedules for what in ("time", "amount")[:1 + self.events[name].takes_amount]] if moving is None else moving
        planned = [(name, what, max(map(len, task.schedules[name]))) for name, what in moving]
        return _Columns(range(m + 1), range(m), np.ones((len(task.p), m)), events=planned, first=first)

    def _columns(self, asked, count):
        """What `sensitivities` ask of so many solves."""
        if isinstance(asked, Directions):
            each = [np.broadcast_to(speeds, (count, len(self._parameters))) for speeds in asked.speeds]
            which = [np.flatnonzero(speeds.any(axis=0)) for speeds in each]
            weights = np.concatenate([np.empty((count, 0)), *(speeds[:, some] for speeds, some in zip(each, which))], axis=1)
            return _Columns([0, *np.cumsum([len(some) for some in which], dtype=int)], np.concatenate([np.empty(0, int), *which]), weights, True, moves=asked.starts)
        if asked is None or asked is False:
            return _NO_COLUMNS
        entries = [asked] if isinstance(asked, str) else asked
        if asked is not True and not (isinstance(entries, (list, tuple)) and all(isinstance(name, str) for name in entries)):
            raise TypeError(f"sensitivities are names of parameters, or True for all, not {asked!r}")
        which = sorted((self._parameters if asked is True else self._expand(entries, self._parameters, "sensitivities")).values())
        if 0 < len(which) < len(self._parameters):
            self._check_whole(set(which))
        return _Columns(range(len(which) + 1), which, np.ones((count, len(which))))

    def _check_whole(self, which):
        """The result has whole arrays, so they must be asked for as such."""
        def check(at, shape):
            asked = len(which.intersection(range(at.start, at.stop)))
            if 0 < asked < at.stop - at.start:
                names = list(self._parameters)[at]
                raise ValueError(f"sensitivities have some numbers of an array: ask for all of {names[0].split('[')[0] or 'the parameters'!r}")

        self._p_shape.each(check)

    def _solution(self, raw, task, wanted, many):
        """What the user sees: `many` solves, or one."""
        n, pick = len(self._y), (lambda values: values) if many else lambda values: values[0]
        y, columns = raw.saved[..., :n], raw.columns(n, wanted.count) if wanted.count else raw.saved[..., None][..., :n, :0]
        outputs = by_outputs = sensitivities = None
        if self.outputs is not None:
            values, changes = self._outputs_at(task, y, columns, wanted)
            outputs, by_outputs = self._o_shape.arrange(pick(values)), self._by_parameter(self._o_shape, pick(changes), wanted) if wanted.count else None
        if wanted.count:
            sensitivities = Sensitivities(self._by_parameter(self.shape, pick(columns), wanted), by_outputs)
        # When each event happened, for each solve.
        times = Parts()
        if self.events:
            times = Parts({name: pick(each) for name, each in self._event_times(raw).items()})
        codes, ends, counters = (raw.codes, raw.ends, raw.counters.T) if many else (int(raw.codes[0]), float(raw.ends[0]), raw.counters[0].tolist())
        stats = {name: counters[k] for name, k in _core.COUNTERS.items()}
        return Solution(task.at[0], self.shape.arrange(pick(y)), outputs, sensitivities, times, (codes == 0) | (codes == _core.STOPPED), pick(raw.errors),
                        codes == _core.STOPPED, ends, self.shape.arrange(pick(raw.y_end)), stats, Past(self, task, many, raw.recorded))

    def _event_times(self, raw):
        """When each event happened: for its name, an array for each solve."""
        solves = len(raw.codes)
        if solves == 1:
            return {name: [raw.when[raw.which == i]] for i, name in enumerate(self.events)}
        # One number for each event and solve. In the order of these, the times of each stand together.
        number = raw.which.astype(np.int64) * solves + np.repeat(np.arange(solves), raw.counters[:, 7])
        order = np.argsort(number, kind="stable")
        when, ends = raw.when[order], np.searchsorted(number[order], np.arange(len(self.events) * solves + 1)).tolist()
        each = [when[a:b] for a, b in zip(ends, ends[1:])]
        return {name: each[i * solves:(i + 1) * solves] for i, name in enumerate(self.events)}

    def _by_parameter(self, shape, columns, wanted):
        """Columns for the user, see `Sensitivities`. Their last axes are the numbers in `shape` and the columns. Along
        directions, the last axis stays as it is."""
        if wanted.along:
            return shape.arrange(columns, after=1)
        # Where the columns of each array of parameters are. They are in the order of the model.
        place = np.full(len(self._parameters), -1)
        place[wanted.arrays[1].astype(np.int64)] = np.arange(wanted.count)
        place = place.tolist()

        def where(at, wide):
            first = place[at.start] if at.stop > at.start else 0
            return None if first < 0 else (slice(first, first + at.stop - at.start), wide)

        # Once, and not for each state: a model can have many parameters, and only some are asked for.
        asked = self._p_shape.each(where)

        def one(at, own):
            found, lead = columns[..., at, :], columns.shape[:-2] + own

            def by(part):
                if isinstance(part, dict):
                    return Parts({name: by(inner) for name, inner in part.items()})
                return part and found[..., part[0]].reshape(lead + part[1])

            return by(asked)

        return shape.each(one)

    def _inputs_at(self, task, y):
        """The inputs of functions at all saved states `y`, one solve after another."""
        x = np.repeat(self._inputs_for(task.p), y.shape[1], axis=0)
        x[:, 0], x[:, 1:1 + y.shape[2]] = task.at.ravel(), y.reshape(-1, y.shape[2])
        return x

    def _outputs_at(self, task, y, columns, wanted):
        """The outputs at all states `y` of the solver, solves x times x outputs, and with another axis for the columns."""
        (solves, times, n), k = y.shape, wanted.count
        values, changes = self._outputs_of(np.repeat(np.arange(solves), times), task.p, task.at.ravel(), y.reshape(-1, n), columns.reshape(solves * times, n, k), wanted)
        return values.reshape(solves, times, -1), changes.reshape(solves, times, values.shape[1], k)

    def _outputs_of(self, solve, p, at, y, columns, wanted):
        """The outputs in rows: each belongs to a `solve`, and has a time and the states `y`. Their derivatives are those by the states times those of
        the states, and those by the parameters."""
        values, n = np.empty((len(y), self._o_shape.size)), y.shape[1]
        changes = np.zeros((*values.shape, wanted.count))
        rows = max(_PIECE // len(self._inputs), 1)
        for begin in range(0, len(y), rows):
            some = slice(begin, begin + rows)
            own, out, by = y[some], values[some], changes[some]  # These are views.
            x = self._inputs_for(p[solve[some]])
            x[:, 0], x[:, 1:1 + n] = at[some], own
            out[:] = self.outputs.code(x)
            if wanted.count:
                for row, state, slope in self.outputs.by_y.entries(x):
                    by[:, row] += slope[:, None] * columns[some, state]
                wanted.add(self.outputs.by_p, x, by, solve[some])
            unknown = np.isnan(own)  # After a solve has ended. A comparison would turn NaN into a number.
            if unknown.any():
                unknown = unknown.any(axis=1)
                out[unknown] = by[unknown] = np.nan
        return values, changes

    def _expand(self, names, known, what):
        """The positions of the numbers that these names stand for: `bins` is all of `bins[0]`, `bins[1]` and so on."""
        found, every, at = {}, list(known), list(known.values())
        for name, own in inside([names] if isinstance(names, str) else names, every).items():
            if not own:
                raise ValueError(f"{what} names {name!r}, which the model does not have")
            found |= {every[i]: at[i] for i in own}
        return found

    def _check_balances(self):
        """Finds equations that cannot give the states with a balance."""
        own = {i: name for name, i in self.balanced.items()}
        starts, rows = (a.astype(np.int64) for a in self.f.by_y.pattern)
        columns = np.repeat(np.arange(starts.size - 1), np.diff(starts))
        entries = [(row, column) for row, column in zip(rows.tolist(), columns.tolist()) if row in own and column in own]
        giving, given = {row for row, _ in entries}, {column for _, column in entries}
        for i, name in own.items():
            if i not in giving:
                raise ValueError(f"the balance of {name!r} has no state that is itself given by a balance, so it cannot give one")
        if unused := [name for i, name in own.items() if i not in given]:
            raise ValueError(f"no balance has {', '.join(map(repr, unused))}, so nothing says what it is")

    def _check_solver(self, solver):
        """Finds out before the solve what a method cannot do."""
        name = type(solver).__name__
        if self.balanced and isinstance(solver, ONLY_ODES):
            raise ValueError(f"{name} cannot solve a model with a `balance`; the implicit methods can, but for Rosenbrock23")

    def _tolerances(self, atol):
        """`atol` as one number, and as one for each state. If there are such, the first one does not count."""
        if isinstance(atol, (float, int)) or np.ndim(atol) == 0 and not isinstance(atol, dict):
            return atol, _NOTHING
        each = self.shape.over(atol, np.full((1, self.shape.size), 1e-9))[0]
        return 0.0, np.append(each, np.full(len(self._y) - each.size, 1e-9))

    def _first(self, task, columns=None):
        """The first state of each solve, with the columns behind it, if there are any."""
        x, n = self._inputs_for(task.p), self.shape.size
        y = self.start.code(x)
        np.copyto(y[:, :n], task.y0, where=task.named)
        if columns is None or not columns.count:
            return y
        by = np.zeros((*y.shape, columns.count))
        columns.add(self.start.by_p, x, by)
        by[:, :n][task.named] = 0.0
        columns.add_first_states(by)
        return np.concatenate([y, np.swapaxes(by, 1, 2).reshape(len(y), -1)], axis=1)

    def _with_a_column(self, task, y, columns, directions):
        """The first state of a recorded solve, and behind it the derivative that goes along: that by all `columns` at once, in these directions."""
        column = np.zeros_like(y)
        columns.add_sum(self.start.by_p, self._inputs_for(task.p), directions, column)
        column[:, :self.shape.size][task.named] = 0.0
        if columns.first:
            largest = np.abs(y).max(axis=1, initial=0.0)
            column += _signs("first state", y.shape[1]) * np.where(largest > 0, largest, 1.0)[:, None]
        return np.concatenate([y, column], axis=1)

    def _inputs_for(self, p):
        """The inputs of functions that read only parameters."""
        x = np.zeros((len(p), len(self._inputs)))
        begin = 1 + len(self._y)
        x[:, begin:begin + len(self._parameters)] = p
        return x

    def _takes_amount(self, name):
        """Whether an event with a schedule needs an amount for each time."""
        if name not in self.events:
            raise ValueError(f"the model has no event {name!r}, only {', '.join(map(repr, self.events)) or 'none'}")
        if self.events[name].when is not None:
            raise ValueError(f"event {name!r} happens where its `when` crosses zero, so it has no schedule")
        return self.events[name].takes_amount

    def _schedules(self, plans):
        """For each event in the dictionaries `plans`, its schedule in each: arrays with a row of time and amount for each."""
        if len(plans) == 1:
            return {name: [self._schedule(name, plan)] for name, plan in plans[0].items()}
        place = {}  # Solves that share a dictionary share its schedule.
        which = [place.setdefault(id(plan), len(place)) for plan in plans]
        own = list({id(plan): plan for plan in plans}.values())
        found = {}
        for name in dict.fromkeys(name for plan in own for name in plan):
            each = self._schedules_of(name, [plan.get(name, ()) for plan in own])
            found[name] = [each[k] for k in which]
        return found

    def _schedules_of(self, name, plans):
        """As `_schedule` for each of `plans`, but all lists become one array at once, which is much faster for many."""
        wide = self._takes_amount(name)
        if len(plans) > 1 and all(type(plan) in (list, tuple) for plan in plans):
            try:
                rows = np.array(list(chain.from_iterable(plans)), dtype=np.float64)
            except (ValueError, TypeError):
                rows = np.empty(0)
            if rows.size and rows.shape[1:] == (2,) * wide and np.all(np.isfinite(rows)):
                rows = rows if wide else np.column_stack([rows, np.zeros(len(rows))])
                ends = np.cumsum([0, *map(len, plans)]).tolist()
                return [rows[a:b] for a, b in zip(ends, ends[1:])]
        return [self._schedule(name, plan) for plan in plans]  # Also if something is wrong: this explains it.

    def _schedule(self, name, plan):
        wide = self._takes_amount(name)
        wrong = ValueError(f"the schedule of event {name!r} is a list of {'pairs (time, amount)' if wide else 'times'}")
        try:
            rows = np.array(plan if isinstance(plan, np.ndarray) else list(plan), dtype=np.float64)
        except (ValueError, TypeError):
            raise wrong from None
        if rows.size and (rows.ndim != 1 + wide or wide and rows.shape[1] != 2):
            raise wrong
        if not np.all(np.isfinite(rows)):
            raise ValueError(f"a time or amount of event {name!r} is not finite")
        return rows.reshape(-1, 2) if wide else np.column_stack([rows.ravel(), np.zeros(rows.size)])

    def _delay(self, name, p):
        """The delay of an event in each solve."""
        return self.delays[name].code(self._inputs_for(p))[:, 0] if name in self.delays else np.zeros(len(p))

    def _plans(self, task, columns):
        """The events with a schedule in each solve, in order: where those of each begin, the times, numbers and amounts, and
        the columns by the time and by the amount of each."""
        p, schedules, t0, t1 = task.p, task.schedules, task.t0, task.t1
        if not schedules:
            return np.zeros(len(p) + 1, np.uint64), _NOTHING, _NO_NUMBERS, _NOTHING, _NO_NUMBERS, _NO_NUMBERS
        way = np.where(t1 >= t0, 1, -1)
        # Times, numbers, amounts, solves and columns of all events, those of the model's first event first.
        rows = [np.empty((0, 6))]
        for i, name in enumerate(self.events):
            if name not in schedules:
                continue
            delay = self._delay(name, p)
            if not np.all(np.isfinite(delay)):
                raise ValueError(f"a delay of event {name!r} is not finite")
            sizes = np.array([len(plan) for plan in schedules[name]])
            k, plan = np.repeat(np.arange(len(p)), sizes), np.concatenate(schedules[name])
            own = plan[:, 0] + delay[k]
            if (early := np.flatnonzero(np.isfinite(own) & (way[k] * (own - t0[k]) < 0))).size:
                raise ValueError(f"event {name!r} at t = {own[early[0]]:g} is before the start at t = {t0[k[early[0]]]:g}")
            row = np.arange(len(k)) - np.repeat(np.cumsum(sizes) - sizes, sizes)  # Its place in the schedule of its solve.
            by = [np.array(numbers, int)[row] for numbers in columns.of_rows(name, sizes.max())]
            rows.append(np.column_stack([own, np.full(len(k), i), plan[:, 1], k, *by]))
        all = np.concatenate(rows)
        own = all[:, 3].astype(int)
        all = all[np.isfinite(all[:, 0]) & (way[own] * (t1[own] - all[:, 0]) > 0)]  # JAX gives times that are infinite to those not used.
        all = all[np.lexsort((way[all[:, 3].astype(int)] * all[:, 0], all[:, 3]))]  # Stable: those at the same time keep their order.
        begin = np.searchsorted(all[:, 3], np.arange(len(p) + 1))
        return begin.astype(np.uint64), all[:, 0].copy(), all[:, 1].astype(np.uint64), all[:, 2].copy(), *all[:, 4:].T.astype(np.uint64, order="C")

    def _after_a_trap(self):
        """The solver of this thread was left in the middle of something: the next solve makes a new one."""
        if _core.lib.bde_last_trap_code():
            del self._ready.handle
            _core.raise_trap()

    def _mass(self):
        """1 for each state with a rate, in the pattern of df/dy. Empty if all have one."""
        if not self.balanced:
            return np.empty(0)
        starts, rows = (a.astype(np.int64) for a in self.f.by_y.pattern)
        columns = np.repeat(np.arange(len(self._y)), np.diff(starts))
        return ((rows == columns) & np.isin(rows, self.f._diagonal)).astype(np.float64)

    @cached_property
    def _curve(self):
        """What Rosenbrock methods need for their derivatives; see `Function.along`."""
        return self.f.along()

    @cached_property
    def _moved(self):
        """What a recorded solve with an explicit method needs for the column that goes along; see `Function.moved`."""
        return self.f.moved()

    def _handle(self, with_derivatives, with_curves=False, with_jacobian=True, recorded=False):
        """The solver of this thread, made at its first solve. The first method that needs the Jacobian gets a new one that has it. The first solve with
        sensitivities adds what they need."""
        with self._making:  # Two threads would compile the same code twice.
            if not hasattr(self._ready, "handle") or with_jacobian and not self._ready.handle.has_jacobian:
                self._ready.handle = _Handle(self, with_jacobian)
            if with_derivatives and not self._ready.handle.has_derivatives:
                self._ready.handle.add_derivatives(self)
            if with_curves and not self._ready.handle.has_curves:
                self._ready.handle.add_curves(self)
            if recorded and not self._ready.handle.has_moved:
                self._ready.handle.add_moved(self)
            return self._ready.handle

    def _errors(self, codes, ends, y, p, wanted, with_columns, with_curves):
        """For each solve why it failed, or None."""
        if not np.count_nonzero(codes):
            return [None] * len(codes)
        errors, failed = [None] * len(codes), np.flatnonzero(_core.failed(codes))
        together = max(MOST_CHECKED // (len(self._inputs) + len(self.f.by_y.pattern[1])), 1)
        for begin in range(0, len(failed), together):
            some = failed[begin:begin + together]
            named = self._diagnose(ends[some], y[some], p[some], wanted, with_columns, with_curves)
            for i, text in zip(some.tolist(), named):
                errors[i] = _core.reason(codes[i], ends[i], bool(self.balanced) and np.isfinite(y[i, len(self._y):]).all()) + text
        return errors

    def _diagnose(self, t, y, p, wanted, with_columns=True, with_curves=False):
        """Names equations and derivatives that are not finite. Has a row, and returns a text, for each failed solve."""
        n, names, states = len(self._y), self._names_of_rates(), self._names_of_states()
        x = self._inputs_for(p)
        x[:, 0], x[:, 1:1 + n] = t, y[:, :n]
        self._set_flags(x)
        bad = [[] for _ in x]
        _name_bad(bad, self.f.code(x), lambda i: names[i])
        rows, columns = _entries_of(self.f.by_y)
        _name_bad(bad, self.f.by_y.code(x)[:, :len(rows)], lambda e: f"the derivative of {names[rows[e]]} with respect to {states[columns[e]]}")
        if wanted.count and with_columns:
            parameters = list(self._parameters)
            by = [f"along direction {j}" for j in range(wanted.count)] if wanted.along else [f"by {parameters[int(j)]}" for j in wanted.arrays[1]]
            _name_bad(bad, y[:, n:], lambda i: f"the derivative of {states[i % n]} {by[i // n]}")
            rows_p, columns_p = _entries_of(self.f.by_p)
            _name_bad(bad, self.f.by_p.code(x)[:, :len(rows_p)], lambda e: f"the derivative of {names[rows_p[e]]} with respect to {parameters[columns_p[e]]}")
        if with_curves:
            self._name_bad_curves(bad, x, names)
        return ["".join(f"\n  {b}" for b in own) for own in bad]

    def _name_bad_curves(self, bad, x, names):
        """The same for second derivatives, where nothing else was found."""
        more = np.concatenate([x, np.ones((len(x), len(names) + 1))], axis=1)
        found = [(f.pattern[1].astype(int), ~np.isfinite(f.code(more))) for f in (self._curve.by_y, self._curve.by_p)]
        for i, own in enumerate(bad):
            if not own:
                rows = {r for all, wrong in found for r in all[wrong[i, :len(all)]].tolist()}
                own += [f"a second derivative of {names[r]} is not finite. Rosenbrock methods need it here; others, such as BDF, do not" for r in sorted(rows)[:MOST_NAMED]]

    def _names_of_states(self):
        """Also of the integrals in `outputs`, which stand behind those that the user knows."""
        return [*self._states, *(f"integral {i + 1} in outputs" for i in range(len(self._y) - len(self._states)))]

    def _names_of_rates(self):
        own = len(self._states)
        return [f"the balance of {s}" if s in self.balanced else f"d{s}/dt" for s in self._states] + [f"the rate of {s}" for s in self._names_of_states()[own:]]

    def _pack(self, t, y, p, amount):
        """The input of all functions, with the flags as the comparisons are at this point."""
        m = self._at_equal.size
        x = np.concatenate([[t], self._state(y), self._values(p), np.zeros(m), [amount]])
        self._set_flags(x[None])
        return x

    def _set_flags(self, x):
        """Sets the flags in each row of inputs as the comparisons are there."""
        m = self._at_equal.size
        for _ in range(m + 1 if m else 0):  # A comparison can depend on another switch.
            g = self.conditions.code(x)[:, :m]
            holds = (g > 0) | ((g == 0) & (self._at_equal != 0))
            if np.array_equal(holds, x[:, -m - 1:-1]):
                break
            x[:, -m - 1:-1] = holds

    def _state(self, y):
        """One state as a row, with the integrals behind it. If `y` does not have them, they are 0. Other solvers only know rows, also of a matrix."""
        n = self.shape.size
        if not isinstance(y, dict) and np.size(y) == len(self._y) > n:
            return np.ravel(y)
        return np.append(self.shape.rows(np.reshape(y, self.shape.shape) if self.shape.parts is None else y)[0], np.zeros(len(self._y) - n))

    def _values(self, p):
        return self._p_shape.over(p, self._usual)[0]


class _Handle:
    """A prepared solver in Rust, freed with this object."""

    def __init__(self, model, with_jacobian):
        self.has_jacobian, self.has_derivatives, self.has_curves, self.has_moved = with_jacobian, False, False, False
        self._codes = []  # They have to live as long as the solver.
        functions = [v for f in model._functions for v in self._addresses(f if with_jacobian or f is not model.f.by_y else None)]
        caused = [(i, e) for i, e in enumerate(model.events.values()) if e.when is not None]
        self.number = _core.lib.bde_model_new(len(model._y), model.f.work, *_core.arrays(
            *model.f.by_y.pattern, model._mass(), np.array(functions, np.uint64), model._at_equal, np.array([WAYS[e.way] for _, e in caused], np.int32),
            np.array([i for i, _ in caused], np.uint64), np.array([e.stop for _, e in caused], np.int32)))
        _core.raise_trap()
        if model._condition_reads is not None:
            _core.lib.bde_model_event_reads(self.number, *_core.arrays(*model._condition_reads))
            _core.raise_trap()

    def _addresses(self, function):
        """Those of its code and of its data. None: the model does not have it, or the method does not need it."""
        if function is None:
            return 0, 0
        self._codes.append(function.code)
        return self._codes[-1].address, self._codes[-1].data

    def add_derivatives(self, model):
        """Gives the solver the derivatives that sensitivities need, in the order that `bde_model_slopes` says."""
        m = len(model._parameters)
        functions, starts, rows = [], [], []

        def add(function, matrix):
            functions.extend(self._addresses(function))
            if matrix:
                pattern = function.pattern if function else (np.zeros(m + 1, np.uint64), np.empty(0, np.uint64))
                starts.append(pattern[0])
                rows.append(pattern[1])

        add(model.f.by_p, True)
        for name, f in [(None, model.conditions), *model.changes.items()]:
            add(f.by_t, False)
            add(f.by_y, True)
            add(f.by_p, True)
            if name is not None:
                add(model.delays[name].by_p if name in model.delays else None, True)
                add(f.by_amount, False)
        _core.lib.bde_model_slopes(self.number, m, *_core.arrays(np.array(functions, np.uint64), np.concatenate(starts), np.concatenate(rows)))
        _core.raise_trap()
        self.has_derivatives = True

    def add_curves(self, model):
        """The same for second derivatives, which only Rosenbrock methods need."""
        by_y, by_p = model._curve.by_y, model._curve.by_p
        functions = np.array([v for f in (by_y, by_p) for v in self._addresses(f)], np.uint64)
        starts, rows = (np.concatenate(both) for both in zip(by_y.pattern, by_p.pattern))
        _core.lib.bde_model_curves(self.number, len(model._parameters), *_core.arrays(functions, starts, rows))
        _core.raise_trap()
        self.has_curves = True

    def add_moved(self, model):
        """The same for recorded solves with explicit methods."""
        _core.lib.bde_model_moved(self.number, *_core.arrays(np.array(self._addresses(model._moved), np.uint64)))
        _core.raise_trap()
        self.has_moved = True

    def events(self, count):
        """The numbers and times of the events in the last solve or batch."""
        if not count:
            return _NO_NUMBERS, _NOTHING
        which, at = np.empty(count, np.uint64), np.empty(count)
        _core.lib.bde_model_jumps(self.number, *_core.arrays(which, at))
        return which, at

    def __del__(self):
        if getattr(self, "number", 0):
            _core.lib.bde_model_free(self.number)


def _entries_of(matrix):
    """The row and the column of each entry."""
    starts, rows = (a.astype(np.int64) for a in matrix.pattern)
    return rows, np.repeat(np.arange(len(starts) - 1), np.diff(starts))


def _name_bad(bad, values, name):
    """Adds to the list of each solve which of its `values` are not finite, up to `MOST_NAMED`."""
    wrong = ~np.isfinite(values)
    for i in np.flatnonzero(wrong.any(axis=1)).tolist():
        bad[i] += [f"{name(k)} is {values[i, k]}" for k in np.flatnonzero(wrong[i])[:MOST_NAMED - len(bad[i])].tolist()]


def _checked_events(events):
    events = dict(events or {})
    for name, event in events.items():
        if not isinstance(event, Event):
            raise TypeError(f"event {name!r} is not an `Event`: write Event(add('gut')), for example")
    return events


def _pattern_of(reads, n):
    """For the solver: which states each event function reads, and `n` if it reads the time, which is number 0 in `reads`. None if it does not help to know."""
    if reads is None or len(reads) < 2:
        return None
    return np.cumsum([0, *map(len, reads)]).astype(np.uint64), np.array([i for own in reads for i in sorted((i - 1) % (n + 1) for i in own)], np.uint64)


def _times(t, t0):
    """The times to save, and the start."""
    at = np.array(t, dtype=np.float64).ravel()
    if at.size == 0 or t0 is None and at.size < 2:
        raise ValueError("t needs the first and the last time at least, or the last one and t0")
    t0 = at[0] if t0 is None else float(t0)
    way = 1 if at[-1] >= t0 else -1
    if not (way * (at[0] - t0) >= 0 and (way * (at[1:] - at[:-1]) >= 0).all()):
        raise ValueError(f"t must go in one direction, from the start at {t0:g}")
    return at, t0
