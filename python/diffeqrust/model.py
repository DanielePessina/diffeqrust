"""`Model`: a Python function, prepared once and solved many times."""
import threading
from dataclasses import replace
from functools import cached_property
from os import PathLike
from typing import Any, Callable, Literal, NamedTuple, Sequence

import numpy as np
from numpy.typing import ArrayLike

from . import _core, cache, failures, schedules
from .compile import ways
from .columns import NO_COLUMNS, Columns, random_signs
from .events import TABLES, Event
from .compile.functions import changes, places_of
from .handle import Handle
from .compile.reading import positions
from .shape import Arranged, Parts, Shape, inside
from .simulator import Experiment, Simulator
from .past import Past, Recorded
from .solution import Sensitivities, Solution
from .solvers import EXPLICIT, ONLY_ODES, ROSENBROCK, Auto, Solver, checked
from .steady import Steady, Through, check_rest, run_from_rest, until_rest, with_runs_to_rest
from .compile.symbols import Constraint, symbols
from .task import Directions, Task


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
    kept: slice | list[int] = slice(None)
    recorded: Recorded | Through | None = None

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


class Model:
    """The equations `dy/dt = rhs(t, y, p)`, with exact derivatives, as machine code.

    The state looks as `start` does. An array of any shape: then `y` is that array. A dictionary of numbers, arrays and
    more dictionaries: then `y.bins` is an array and `y.liver.drug` a number. So a model can be put together from parts,
    each with its own function.

    rhs         Called once, with symbols. Returns the rate of change of each state, arranged as the state, or
                `constraint(a, b)` for a state that follows from an equation. `y[0]` is the first number of a dictionary, and
                a list in that order can be returned for one too.
                Use NumPy for functions, `sparse_dot(matrix, y)` for a sparse matrix, and `np.where` instead of `if`. The
                solver stops where a comparison in `np.where` changes, but not for `safe_where`, `np.maximum`,
                `np.minimum` and `abs`. It also stops at the points of a table, `np.interp(t, hours, measured)`.
    start       The first state, or a function `start(p)` that returns it.
    parameters  The usual values of the parameters, arranged in any way that a state can be: `p` looks the same.
    events      A dictionary of `Event`, by name.
    outputs     `outputs(t, y, p)` returns what is wanted besides the states, such as what an instrument measures, as a
                dictionary, an array or a number. Each solve then gives it too, also its sensitivities. Parameters that
                only this function uses cost nothing in the solve. `integral(y.blood)` in it is the area up to each time.
    compile     "auto": a large model with equal formulas, such as a grid, keeps its loops, which is quick to prepare and fast to run. Others get
                a formula for each value. You can also ask for those: "optimized" takes longer to prepare than "quick". Neither has to be faster than "auto".
    compilation_cache  A folder for the compiled code, such as "compiled": what is in it is loaded, and the rest is compiled and saved there. Made if
                it is missing. A relative path starts at the working directory. None: nothing is read from disk or written to it.

    `model.parameters` has the usual values.
    """

    def __init__(self, rhs: Callable, start: Arranged, parameters: Arranged = None, *, events: dict[str, Event] | None = None, outputs: Callable | None = None,
                 compile: Literal["auto", "quick", "optimized"] = "auto", compilation_cache: str | PathLike | None = None):
        if compile not in ways.COMPILE:
            raise ValueError(f"compile is 'auto', 'quick' or 'optimized', not {compile!r}")
        parameters = {} if parameters is None else parameters
        self._folder = cache.folder(compilation_cache)
        self._making = threading.RLock()  # Held by the thread that compiles.
        self._p_shape = Shape(parameters, "parameter")
        self._usual = self._p_shape.rows(parameters)
        self._parameters = positions(self._p_shape)
        self.events = _checked_events(events)
        self._rhs = rhs
        read = ways.read(compile, rhs, start, self._p_shape, self.events, outputs)
        way, self._levels = read.way, read.way.levels
        self.shape, self._states, self.constrained, self._o_shape = read.shape, read.states, read.constrained, read.o_shape or Shape({}, "output")
        # All functions read one array: these symbols, in this order. What `outputs` integrates are more states, behind those that the user sees.
        (self._t, self._y, self._p, flags, self._amount) = (symbols(count, letter)[0] for count, letter in (
            (1, "t"), (len(read.equations), "y"), (len(self._parameters), "p"), (len(read.switches), "s"), (1, "amount")))
        self._inputs = [*self._t, *self._y, *self._p, *flags, *self._amount]
        self._at_equal = np.array(read.at_equal, np.int32)

        self.conditions = way.function(self, read.switches + read.whens)
        # With a constraint, the solver needs a 1 for each state that has a rate, in the pattern of df/dy.
        constrained = set(self.constrained.values())
        moving = [i for i in range(len(self._y)) if i not in constrained]
        self.f = way.function(self, read.equations, diagonal=moving if self.constrained else (), often=True)
        self.start = way.function(self, read.start)
        self.changes = changes(self, way, read.changes)
        self._tables = [way.function(self, points) for points in read.tables]
        self.delays = {name: way.function(self, rows) for name, rows in read.delays.items()}
        self.outputs = None if read.outputs is None else way.function(self, read.outputs)
        if self.constrained:
            self._check_constraints()
        # The parameters that the solution depends on. Only `outputs` may use the others.
        solved = [*read.equations, *read.switches, *read.whens, *read.start, *(f for some in (*read.changes.values(), *read.delays.values()) for f in some)]
        self._matters = way.reads(solved, "p")
        self._condition_reads = _pattern_of(way.reads_of_each(read.switches + read.whens, [*self._t, *self._y]), len(self._y))
        # What the solver may call. The loops or formulas of df/dy are found now, its machine code when a method needs it. Without `t` in the equations
        # there is no df/dt, and without events and switches there are no conditions.
        timed = way.reads(read.equations, "t")[0]
        self._timed = bool(timed or way.reads(read.switches + read.whens, "t")[0])
        self._functions = [self.f, self.f.by_y, self.f.by_t if timed else None, self.conditions if self.conditions.code.size else None, *self.changes.values()]
        self._ready = threading.local()

    @staticmethod
    def from_function(f: Callable | int, start: ArrayLike, *, events: dict[str, Event] | None = None, jacobian: Callable | int | None = None, pattern: Any = None, mass: Any = None) -> "Model":
        """A model from a function that cannot be traced, such as compiled code. Each call of it is a call of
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
    def from_c(file: str | PathLike, start: Arranged, parameters: Arranged = None, *, events: dict[str, Event] | None = None, outputs: Callable | None = None,
               pattern: Any = None, parameter_pattern: Any = None, constraints: str | Sequence[str] = (),
               compilation_cache: str | PathLike | None = None) -> "Model":
        """A model whose equations are in a C file. It is compiled each time, unless `compilation_cache` names a folder.

            void rhs(double t, const double *y, const double *p, double *dy)
            void jacobian(double t, const double *y, const double *p, double *values)         df/dy, if you like
            void param_jac(double t, const double *y, const double *p, double *values)        df/dp, if you like
            void by_time(double t, const double *y, const double *p, double *values)          df/dt, if you like

        `y` and `p` have the numbers of the state and the parameters in order. The matrices are written column after column: every
        entry, or only those of a pattern. Without `jacobian` or `by_time`, the solver takes differences. Gradients and
        sensitivities need `jacobian` and `param_jac`, and a method other than Rosenbrock's. The functions are called from many
        threads at once, so they must not write anywhere else. The solver does not see an `if` in them: write what jumps as an event.

        start, parameters, events, outputs, compilation_cache   As in `Model`, in Python.
        pattern            A sparse matrix with an entry wherever df/dy can have one, whose values `jacobian` writes in the order of CSC
                           with sorted rows. None: everywhere.
        parameter_pattern  The same for df/dp, states x parameters.
        constraints           The names of states without a rate of change: what `rhs` writes for them has to be zero.
        """
        from .c_model import CModel
        return CModel(file, start, parameters, events, outputs, pattern, parameter_pattern, constraints, compilation_cache)

    @property
    def parameters(self) -> Arranged:
        """The usual values, arranged as they were given."""
        return self._p_shape.arrange(self._usual[0])

    def solve(self, t: ArrayLike, parameters: Arranged = None, *, start: Arranged = None, t0: float | None = None, schedule: dict | None = None, solver: Solver | None = None,
              sensitivities: bool | str | Sequence[str] = False, record: bool = False, at_events: Literal["after", "before"] = "after") -> Solution:
        """Solves once, and returns a `Solution` with the state at each time in `t`. Raises `SolveError` if that fails.

        parameters     Values that differ from the usual ones, by name. Or all of them in one row.
        start          The same for the first state. Or `steady(...)`: it is then the state at rest.
        t              The times to save. Infinity as the last one is for the state at rest: see docs/steady-starts.md.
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

    def solve_many(self, t: ArrayLike, parameters: Arranged = None, *, start: Arranged = None, t0: float | None = None, schedule: dict | Sequence[dict] | None = None, solver: Solver | None = None,
              sensitivities: bool | str | Sequence[str] = False, record: bool = False, at_events: Literal["after", "before"] = "after") -> Solution:
        """Many solves at once, on all cores. As `solve`, but where that takes a number, this also takes an array with one for
        each solve, and where that takes an array, one more axis in front. `schedule` may be a list with one dictionary for
        each solve. What is given once serves all.

        A solve that fails does not stop the others: it has NaN in the results, False in `ok`, and the reason in `error`.
        """
        return self._solve(True, t, parameters, start, t0, schedule, solver, sensitivities, record, at_events)

    def simulator(self, experiments: Experiment | Sequence[Experiment], unknown: str | Sequence[str], observe: str | Sequence[str] | None = None,
                  log10: bool | str | Sequence[str] = (), *, solver: Solver | None = None, gradient: Literal["auto", "forward", "backward"] = "auto") -> Simulator:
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

    def plain(self, t: float, y: Arranged, p: Arranged = None) -> np.ndarray:
        """`rhs` itself with numbers instead of symbols, for a check with another solver. Returns one row of numbers."""
        out = self._rhs(t, self.shape.split(self._state(y)), self._p_shape.split(self._values(p)))
        return np.array([v.off if isinstance(v, Constraint) else v for v in self.shape.join(out, "rhs")], dtype=np.float64)

    def _solve(self, many, t, parameters, start, t0, schedule, solver, sensitivities, record, at_events):
        if at_events not in ("after", "before"):
            raise ValueError(f"at_events is 'after' or 'before', not {at_events!r}")
        resting = isinstance(start, Steady)
        p, y0, named, planned = self._inputs_of_all(many, parameters, *((self._p_shape, start.parameters) if resting else (self.shape, start)), schedule)
        at, t0 = _times(t, t0)
        rows = lambda row: row[None].repeat(len(p), axis=0)
        task = Task(rows(at), np.full(len(p), t0), p, y0, rows(named), planned, checked(solver), at_events == "before", np.full(len(p), at.size), at[-1:].repeat(len(p)))
        if resting:
            task = with_runs_to_rest(task, start.t_max, self.shape.size)
        task = until_rest(self, task)
        wanted = self._columns(sensitivities, len(p))
        if record and wanted.count:
            raise ValueError("ask for `sensitivities` or for `record`, not both: `backward` and `forward` of the result give derivatives too")
        raw = self._run(task, self._everything(task) if record else wanted, record)
        if not many and raw.errors[0]:
            raise _core.SolveError(raw.errors[0])
        return replace(self._solution(raw, task, wanted, many), t=at)

    def _inputs_of_all(self, many, parameters, shape, start, schedule):
        """What differs between the solves, with a row for each: the parameters, the given start and which of its numbers it names,
        and the schedules. `shape` is that of the start."""
        p = self._p_shape.over(parameters, self._usual)
        y0, named = shape.rows(start), shape.named(start)
        plans = [{} if schedule is None else schedule] if schedule is None or isinstance(schedule, dict) else list(schedule)
        if len(p) == len(y0) == len(plans) == 1:
            return p, y0, named, schedules.read(self.events, plans)
        sizes = {"parameters": len(p), "start": len(y0), "schedule": len(plans)}
        if not many:
            if wrong := [f"{name} has {size}" for name, size in sizes.items() if size != 1]:
                raise ValueError(f"solve is for one solve, but {', '.join(wrong)}: use solve_many")
        count = max(sizes.values()) if min(sizes.values()) else 0
        if count == 0 or not set(sizes.values()) <= {1, count}:
            raise ValueError(f"the number of solves is not clear: {', '.join(f'{k} has {v}' for k, v in sizes.items())}")
        if count > 1:
            p, y0, plans = np.repeat(p, count // len(p), axis=0), np.repeat(y0, count // len(y0), axis=0), plans * (count // len(plans))
        return p, y0, named, schedules.read(self.events, plans)

    def _run(self, task, wanted, record=False):
        """The solves, and before them the runs to rest, if there are any. Those to infinity have to end at rest. See `_run_once`."""
        raw = self._run_once(task, wanted, record) if task.rest is None else run_from_rest(self, task, wanted, record)
        if task.at_rest is not None:
            check_rest(self, task, raw)
        return raw

    def _run_once(self, task, wanted, record=False):
        """The solves themselves. Returns a `_Raw`. With `record`, `wanted` is what the way back is for."""
        columns, kept = wanted.of_the_solve(self._matters)
        derived = columns.count > 0 or record
        task = task._replace(solver=self._checked(task.solver, derived))
        first = self._first(task, None if record else columns)
        n = len(self._y) if record else first.shape[1]
        t1, (count, times) = task.t1, task.at.shape
        # Behind the user's events comes our own, for the points of tables.
        events = {**self.events, TABLES: Event()} if self._tables else self.events
        plans = schedules.in_order(events, self._delay, self._with_tables(task), columns)
        saved = np.empty((count, times, n))
        ends, counters, codes = np.empty(count), np.zeros((count, _core.PLACES), np.uint64), np.zeros(count, np.int32)
        numbers = np.full(count, max(_core.room() // max(count, 1), 1), np.uint64) if record else np.empty(0, np.uint64)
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
        errors = failures.reasons(self, codes, ends, y, task.p, columns, not record, curved)
        recorded = Recorded(self, task, wanted, columns, kept, numbers, saved) if record else None
        which, when = handle.events(int(counters[:, 7].sum()) if events else 0)
        return _Raw(codes, errors, ends, saved, y[:, :n_y], counters.astype(np.int64), which, when, kept, recorded)

    def _everything(self, task, moving=None, first=True):
        """What the way back is for: all parameters, and every time and amount in the schedules, or only those `moving`: `("dose", "time")`."""
        m = len(self._parameters)
        moving = [(name, what) for name in task.schedules for what in ("time", "amount")[:1 + self.events[name].takes_amount]] if moving is None else moving
        planned = [(name, what, max(map(len, task.schedules[name]))) for name, what in moving]
        return Columns(range(m + 1), range(m), np.ones((len(task.p), m)), events=planned, first=first)

    def _columns(self, asked, count):
        """What `sensitivities` ask of so many solves."""
        if isinstance(asked, Directions):
            each = [np.broadcast_to(speeds, (count, len(self._parameters))) for speeds in asked.speeds]
            which = [np.flatnonzero(speeds.any(axis=0)) for speeds in each]
            weights = np.concatenate([np.empty((count, 0)), *(speeds[:, some] for speeds, some in zip(each, which))], axis=1)
            return Columns([0, *np.cumsum([len(some) for some in which], dtype=int)], np.concatenate([np.empty(0, int), *which]), weights, True, moves=asked.starts)
        if asked is None or asked is False:
            return NO_COLUMNS
        entries = [asked] if isinstance(asked, str) else asked
        if asked is not True and not (isinstance(entries, (list, tuple)) and all(isinstance(name, str) for name in entries)):
            raise TypeError(f"sensitivities are names of parameters, or True for all, not {asked!r}")
        which = sorted((self._parameters if asked is True else self._expand(entries, self._parameters, "sensitivities")).values())
        if 0 < len(which) < len(self._parameters):
            self._check_whole(set(which))
        return Columns(range(len(which) + 1), which, np.ones((count, len(which))))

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
        if isinstance(task.solver, Auto):
            stats["stiff_from"] = self._stiff_from(raw, task, wanted, many)
        return Solution(task.at[0], self.shape.arrange(pick(y)), outputs, sensitivities, times, (codes == 0) | (codes == _core.STOPPED), pick(raw.errors),
                        codes == _core.STOPPED, ends, self.shape.arrange(pick(raw.y_end)), stats, Past(self, task, many, raw.recorded))

    @property
    def _without_rates(self):
        """Whether some equations have no rate of change, so that only an implicit method can solve them."""
        return bool(self.constrained)

    def _stiff_from(self, raw, task, wanted, many):
        """Since when `Auto` used its stiff method. In one solve None if it did not, in many NaN."""
        always = self._without_rates or wanted.count > 0 or raw.recorded is not None
        since = task.t0 if always else raw.counters[:, _core.STIFF_FROM].copy().view(np.float64)
        return since if many else None if np.isnan(since[0]) else float(since[0])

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
        assert self.outputs is not None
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

    def _check_constraints(self):
        """Finds equations that cannot give the states with a constraint."""
        own = {i: name for name, i in self.constrained.items()}
        rows, columns = places_of(self.f.by_y.pattern)
        entries = [(row, column) for row, column in zip(rows.tolist(), columns.tolist()) if row in own and column in own]
        giving, given = {row for row, _ in entries}, {column for _, column in entries}
        for i, name in own.items():
            if i not in giving:
                raise ValueError(f"the constraint of {name!r} has no state that is itself given by a constraint, so it cannot give one")
        if unused := [name for i, name in own.items() if i not in given]:
            raise ValueError(f"no constraint has {', '.join(map(repr, unused))}, so nothing says what it is")

    def _checked(self, solver, derived=False):
        """The method that solves it, `derived` if with derivatives. An error if it cannot solve this model."""
        solver = solver.for_all() if derived or self.constrained else solver
        if self.constrained and isinstance(solver, ONLY_ODES):
            raise ValueError(f"{type(solver).__name__} cannot solve a model with a `constraint`; the implicit methods can, but for Rosenbrock23")
        return solver

    def _tolerances(self, atol):
        """`atol` as one number, where -1 stands for "auto", and as one for each state. If there are such, the first one does not count."""
        if isinstance(atol, str):
            return -1.0, np.empty(0)
        if isinstance(atol, (float, int)) or np.ndim(atol) == 0 and not isinstance(atol, dict):
            return atol, np.empty(0)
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
            column += random_signs("first state", y.shape[1]) * np.where(largest > 0, largest, 1.0)[:, None]
        return np.concatenate([y, column], axis=1)

    def _inputs_for(self, p):
        """The inputs of functions that read only parameters."""
        x = np.zeros((len(p), len(self._inputs)))
        begin = 1 + len(self._y)
        x[:, begin:begin + len(self._parameters)] = p
        return x

    def _delay(self, name, p):
        """The delay of an event in each solve."""
        return self.delays[name].code(self._inputs_for(p))[:, 0] if name in self.delays else np.zeros(len(p))

    def _points(self, p):
        """The points of all tables that the equations read by the time, solves x points."""
        inputs, points = self._inputs_for(p), [np.empty((len(p), 0))]
        for table in self._tables:
            points.append(table.code(inputs))
            if (np.diff(points[-1]) < 0).any():
                raise ValueError("the points of np.interp have to go up")
        return np.concatenate(points, axis=1)

    def _with_tables(self, task):
        """The task with an event at each point of the tables that the equations read by the time."""
        if not self._tables:
            return task
        points = self._points(task.p)
        begin, end = np.minimum(task.t0, task.t1)[:, None], np.maximum(task.t0, task.t1)[:, None]
        inside = (begin < points) & (points < end)  # Also false for NaN.
        plans = [np.column_stack([own := np.unique(row[there]), np.zeros(own.size)]) for row, there in zip(points, inside)]
        return task._replace(schedules={**task.schedules, TABLES: plans})

    def _after_a_trap(self):
        """The solver of this thread was left in the middle of something: the next solve makes a new one."""
        if _core.lib.bde_last_trap_code():
            del self._ready.handle
            _core.raise_trap()

    def _mass(self):
        """1 for each state with a rate, in the pattern of df/dy. Empty if all have one."""
        if not self.constrained:
            return np.empty(0)
        rows, columns = places_of(self.f.by_y.pattern)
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
                self._ready.handle = Handle(self, with_jacobian)
            if with_derivatives and not self._ready.handle.has_derivatives:
                self._ready.handle.add_derivatives(self)
            if with_curves and not self._ready.handle.has_curves:
                self._ready.handle.add_curves(self)
            if recorded and not self._ready.handle.has_moved:
                self._ready.handle.add_moved(self)
            return self._ready.handle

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
        n, array = self.shape.size, self.shape.shape  # None for a dictionary.
        if not isinstance(y, dict) and np.size(y) == len(self._y) > n:
            return np.ravel(y)
        return np.append(self.shape.rows(y if array is None or isinstance(y, dict) else np.reshape(y, array))[0], np.zeros(len(self._y) - n))

    def _values(self, p):
        return self._p_shape.over(p, self._usual)[0]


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
