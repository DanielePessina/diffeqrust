"""What an optimiser needs of a `Model`: numbers in a row go in, and plain arrays come out."""
import threading
from dataclasses import KW_ONLY, dataclass
from typing import NamedTuple

import numpy as np

from .solvers import checked
from .task import Directions, Task


@dataclass(frozen=True)
class Experiment:
    """One solve of a fit.

    t           The times of its measurements.
    schedule    As in `Model.solve`, such as its doses.
    parameters  What differs from the usual values: numbers, or the name of an unknown number, which only some experiments may share:
                `{"weight": 70.0, "ke": "ke_human"}`.
    start       As in `Model.solve`.
    t0          When it starts, if that is not `t[0]`.
    name        For `Simulator.index`. Without one, it is the position in the list.
    """
    t: object
    _: KW_ONLY
    schedule: dict | None = None
    parameters: object = None
    start: object = None
    t0: float | None = None
    name: object = None


class Index(NamedTuple):
    """For each number in `Simulator.values`: the name or the position of its experiment, its time, and the name of what was observed."""
    experiment: np.ndarray
    time: np.ndarray
    name: np.ndarray


class Simulator:
    """Solves experiments for the unknown numbers `x` that an optimiser tries. Made by `model.simulator(...)`.

    experiments  A list of `Experiment`. All are solved together, on all cores.
    unknown      The names of the numbers in `x`, in order: parameters of the model, and names that experiments give instead of a
                 number. A parameter of the model is the same in all experiments that do not say something else.
    observe      The outputs or states that are wanted. If both have a name, it is the output. Without it, all outputs, or all states of a model
                 without outputs.
    log10        The unknown ones whose logarithm to base 10 is in `x`, or True for all.
    solver       As in `Model.solve`.
    gradient     How `value_and_gradient` finds the gradient: "forward", with a sensitivity for each unknown, or "backward", which is
                 faster from about 20 of them on.

    `names` lists the numbers in `x`, with each number of an array. `index` says what the values are. If a solve fails, its values are NaN, and
    `errors` has the reason for each experiment in the last call of this thread, or None. Several threads can use one `Simulator`.
    """

    def __init__(self, model, experiments, unknown, observe=None, log10=(), solver=None, gradient="forward"):
        experiments = [experiments] if isinstance(experiments, Experiment) else list(experiments)
        if not experiments or not all(isinstance(e, Experiment) for e in experiments):
            raise TypeError("a simulator needs a list of Experiment(t, schedule=..., parameters=...)")
        if gradient not in ("forward", "backward"):
            raise ValueError(f"gradient is 'forward' or 'backward', not {gradient!r}")
        self._model, self._gradient, self._last = model, gradient, threading.local()
        self._find_unknown(experiments, [unknown] if isinstance(unknown, str) else list(unknown))
        logs = self.names if log10 is True else self._expand(log10, "log10")
        self._log = np.isin(self.names, logs)
        self._find_observed(observe)
        starts = [(model.shape.rows(e.start), model.shape.named(e.start)) for e in experiments]
        if many := [k for k, (y0, _) in enumerate(starts) if len(y0) != 1]:
            raise ValueError(f"experiment {many[0]} has several starts: make an Experiment for each")
        at, t0 = _all_times(experiments)
        self._task = Task.of(at, t0, self._fixed, np.concatenate([y0 for y0, _ in starts]), np.stack([named for _, named in starts]),
                             model._schedules([e.schedule or {} for e in experiments]), checked(solver))
        # Which places in the table solves x times are filled. The values are these rows of the table, one after another.
        self._filled = ~np.isnan(at)
        self._solve_of, _ = np.nonzero(self._filled)
        names = np.empty(len(experiments), object)
        names[:] = [k if e.name is None else e.name for k, e in enumerate(experiments)]
        width = len(self._observed)
        self.index = Index(np.repeat(names[self._solve_of], width), np.repeat(at[self._filled], width), np.tile(np.array(self._observed), len(self._solve_of)))

    @property
    def errors(self):
        return self._last.errors

    def values(self, x):
        """All simulated values in one row, one experiment after another, and in each one time after another. See `index`."""
        raw, task = self._solved(x)
        return self._observed_rows(raw, task)[0].ravel()

    def jacobian(self, x):
        """How the values change with each number in `x`: values x unknowns."""
        return self._values_and_jacobian(x)[1]

    def forward(self, x, v):
        """How the values change if `x` moves along `v`: the Jacobian times `v`, for the price of one sensitivity."""
        speeds = np.zeros_like(self._fixed)
        solve, place, number = self._entries
        speeds[solve, place] = (self._slopes(x) * self._checked(v, "v"))[number]
        raw, task = self._solved(x, wanted := self._model._columns(Directions([speeds]), len(speeds)))
        return self._observed_rows(raw, task, wanted)[1].ravel()

    def backward(self, x, w):
        """The gradient of `w · values`: the Jacobian from the left, without the Jacobian. Goes back through the steps."""
        raw, _ = self._solved(x, record=True)
        return self._back(raw, x, w)

    def value_and_gradient(self, x, loss):
        """The value of a function of the values, such as a misfit, and its gradient by `x`. `loss(values)` returns the value, and its derivative by each
        of them."""
        if self._gradient == "backward":
            raw, task = self._solved(x, record=True)
            value, w = loss(self._observed_rows(raw, task)[0].ravel())
            return value, self._back(raw, x, w)
        values, columns = self._values_and_columns(x)
        value, w = loss(values.ravel())
        return value, self._gradient_of(self._weights(w).reshape(values.shape), columns)

    # What `x` means.

    def _find_unknown(self, experiments, unknown):
        """Fills `names`, the parameters `_fixed` of each experiment, and `_entries`: the solve, the parameter and the number in `x` that belong
        together."""
        model, known = self._model, list(self._model._parameters)
        rows, own = [], []
        for k, e in enumerate(experiments):
            named = {}
            row = model._p_shape.over(_numbers(model._p_shape, e.parameters, 0, "", named), model._usual)
            if len(row) != 1:
                raise ValueError(f"experiment {k} has several values for a parameter: make an Experiment for each")
            rows.append(row[0])
            given = model._p_shape.named(e.parameters)
            own.append({place: named.get(place) if given[place] else known[place] for place in range(len(known))})
            if extra := [n for n in named.values() if n not in unknown]:
                raise ValueError(f"experiment {k} names {', '.join(map(repr, extra))}, which is not unknown")
        self._fixed = np.array(rows).reshape(len(experiments), -1)
        shared = {name for places in own for name in places.values()}
        self.names = []
        for name in unknown:
            inside = [n for n in known if n == name or n.startswith((f"{name}.", f"{name}["))]
            self.names += inside or [name]
        if len(set(self.names)) < len(self.names):
            raise ValueError("a name in unknown occurs twice")
        if extra := [n for n in self.names if n not in shared]:
            raise ValueError(f"nothing uses the unknown {', '.join(map(repr, extra))}: it is not a parameter, or every experiment has a number for it")
        number = {name: j for j, name in enumerate(self.names)}
        entries = [(k, place, number[name]) for k, places in enumerate(own) for place, name in places.items() if name in number]
        self._entries = tuple(np.array(entries, int).reshape(-1, 3).T)
        self._share_columns(len(experiments))

    def _share_columns(self, solves):
        """Unknown numbers that never occur in the same experiment share a column of sensitivities."""
        solve, _, number = self._entries
        self._active = np.zeros((solves, len(self.names)), bool)  # Whether a solve depends on a number.
        self._active[solve, number] = True
        used, self._column = [], np.zeros(len(self.names), int)
        for j in range(len(self.names)):
            free = (c for c, taken in enumerate(used) if not (taken & self._active[:, j]).any())
            if (c := next(free, len(used))) == len(used):
                used.append(np.zeros(solves, bool))
            used[c] |= self._active[:, j]
            self._column[j] = c
        self._columns = len(used)

    def _expand(self, names, what):
        found = []
        for name in [names] if isinstance(names, str) else names:
            inside = [n for n in self.names if n == name or n.startswith((f"{name}.", f"{name}["))]
            if not inside:
                raise ValueError(f"{what} names {name!r}, which is not unknown")
            found += inside
        return found

    def _checked(self, x, what="x"):
        x = np.asarray(x, dtype=np.float64)
        if x.shape != (len(self.names),):
            raise ValueError(f"{what} has the shape {x.shape} for {len(self.names)} unknown numbers")
        return x

    def _numbers(self, x):
        x = self._checked(x)
        return np.where(self._log, 10.0 ** np.where(self._log, x, 0.0), x)

    def _slopes(self, x):
        """How fast each unknown number itself moves with the one in `x`: a logarithm has the derivative of 10^x."""
        return np.where(self._log, self._numbers(x) * np.log(10), 1.0)

    # The solves.

    def _solved(self, x, wanted=None, record=False):
        p, (solve, place, number) = self._fixed.copy(), self._entries
        p[solve, place] = self._numbers(x)[number]
        task = self._task._replace(p=p)
        wanted = self._model._everything(task, ()) if record else wanted or self._model._columns(None, len(p))
        raw = self._model._run(task, wanted, record)
        self._last.errors = raw.errors
        return raw, task

    def _values_and_columns(self, x):
        """What was observed, and how it changes along each column. Unknown numbers can share a column: see `_share_columns`."""
        speeds, (solve, place, number) = np.zeros((self._columns, *self._fixed.shape)), self._entries
        speeds[self._column[number], solve, place] = self._slopes(x)[number]
        raw, task = self._solved(x, wanted := self._model._columns(Directions(list(speeds)), len(self._fixed)))
        return self._observed_rows(raw, task, wanted)

    def _values_and_jacobian(self, x):
        values, columns = self._values_and_columns(x)
        if self._active.all():
            jacobian = columns[..., self._column]
        else:
            jacobian = np.zeros((*values.shape, len(self.names)))
            row, number = np.nonzero(self._active[self._solve_of])
            jacobian[row, :, number] = columns[row, :, self._column[number]]
        return values.ravel(), jacobian.reshape(-1, len(self.names))

    def _gradient_of(self, w, columns):
        """`w` times the Jacobian, without the Jacobian, which is mostly zeros if experiments have unknown numbers of their own. Each solve adds up its
        rows. Then each unknown number adds up its solves."""
        first = np.searchsorted(self._solve_of, np.arange(len(self._filled)))
        by_column = np.add.reduceat(np.einsum("rn,rnk->rk", w, columns), first)
        solve, number = np.nonzero(self._active)
        return np.bincount(number, by_column[solve, self._column[number]], len(self.names))

    def _back(self, raw, x, w):
        w = self._weights(w).reshape(-1, len(self._observed))
        n, m = self._model.shape.size, 0 if self._model.outputs is None else self._model._o_shape.size
        table = np.zeros((*self._filled.shape, n + m))
        for column, place in zip(w.T, self._places):
            table[self._filled, place] += column
        by_p = raw.recorded.back(table[..., :n], table[..., n:] if self._places.max() >= n else None)[0]
        solve, place, number = self._entries
        return np.bincount(number, by_p[solve, place], len(self.names)) * self._slopes(x)

    # What is observed.

    def _find_observed(self, observe):
        """Fills `_observed`, the names, and `_places`: where each is in a row of all states and then all outputs."""
        model, states = self._model, list(self._model.shape.names())
        outputs = [] if model.outputs is None else list(model._o_shape.names())
        found = {}
        for name in ([observe] if isinstance(observe, str) else observe) if observe is not None else ():
            for names, begin in ((outputs, len(states)), (states, 0)):
                inside = {n: begin + i for i, n in enumerate(names) if n == name or n.startswith((f"{name}.", f"{name}["))}
                if inside:
                    found |= inside
                    break
            else:
                raise ValueError(f"observe names {name!r}, which is neither an output nor a state")
        if observe is None:
            found = {n: len(states) * bool(outputs) + i for i, n in enumerate(outputs or states)}
        if not found:
            raise ValueError("observe has no names")
        self._observed, self._places = list(found), np.array(list(found.values()))

    def _observed_rows(self, raw, task, wanted=None):
        """What was observed, rows x names, and how it changes along each column of `wanted`. There is a row for each time of each experiment, and none for
        the empty places behind a shorter one: a single long experiment would make many."""
        n, wanted = self._model.shape.size, wanted or self._model._columns(None, len(task.p))
        every, saved, filled = len(self._model._y), raw.saved, ~np.isnan(task.at)
        raw = raw._replace(saved=saved.reshape(1, -1, saved.shape[2]) if filled.all() else saved[filled][None])
        y, columns = raw.saved[0, :, :every], raw.columns(every, wanted.count)[0]
        inside, outside = self._places[self._places < n], self._places[self._places >= n] - n
        order = np.argsort(np.argsort(self._places >= n, kind="stable"))
        if not outside.size:
            return y[:, inside], columns[:, inside]
        outputs, changes = self._model._outputs_of(np.nonzero(filled)[0], task.p, task.at[filled], y, columns, wanted)
        return tuple(np.concatenate([a[:, inside], b[:, outside]], axis=1)[:, order] for a, b in ((y, outputs), (columns, changes)))

    def _weights(self, w):
        w = np.asarray(w, dtype=np.float64)
        if w.shape != self.index.time.shape:
            raise ValueError(f"there are {len(self.index.time)} values, and the derivative by them has the shape {w.shape}")
        return w


def _numbers(shape, given, start, path, named):
    """`given` with NaN in place of the names of unknown numbers. `named` gets their positions."""
    if isinstance(given, str):
        if shape.shape != ():
            raise ValueError(f"{path or 'parameters'} names the unknown {given!r}, but only a single number can have a name")
        named[start] = given
        return np.nan
    if not isinstance(given, dict) or shape.parts is None:
        return given
    found = dict(given)
    for name, part in shape.parts.items():
        if name in given:
            found[name] = _numbers(part, given[name], start, f"{path}.{name}" if path else name, named)
        start += part.size
    return found


def _all_times(experiments):
    """A table of all times, with NaN behind shorter rows, and the starts."""
    from .model import _times

    each = [_times(e.t, e.t0) for e in experiments]
    at = np.full((len(each), max(len(t) for t, _ in each)), np.nan)
    for row, (t, _) in zip(at, each):
        row[:len(t)] = t
    return at, np.array([t0 for _, t0 in each])
