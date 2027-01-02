"""What an optimiser needs of a `Model`: numbers in a row go in, and plain arrays come out."""
import threading
from dataclasses import KW_ONLY, dataclass, replace
from typing import Callable, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from . import schedules
from .shape import Arranged, full, inside
from .solvers import BDF, EXPLICIT, Radau5, checked
from .steady import Steady, until_rest
from .task import Directions, Rest, Task

# For a Jacobian with few solves, each is made several times, with a part of the columns, so that more cores have work. There are at most `JOBS` solves
# in all. The solver takes columns in blocks of `SIDES`, and each part has at least `BLOCKS` of them, as it solves the state once more.
# That costs too much with explicit methods, and with fewer than `STATES` states.
SIDES, BLOCKS, JOBS, STATES = 8, 3, 8, 16
# Backward, only one column decides on the steps, and not each one. For these methods that leaves too large an error in the gradient, so a recorded solve
# has this part of the tolerance. All numbers here are measured in docs/decisions.md.
TIGHTER, TIGHTER_FOR = 0.1, (BDF, Radau5)
# From how many columns of sensitivities on "auto" goes backward. They are solved eight at a time, so this is where the third eight begin. It pays
# later for BDF, which takes more steps with the tighter tolerance, and for explicit methods, whose steps are shorter in a recorded solve.
MANY, MANY_BDF, MANY_EXPLICIT = 17, 25, 49
# What may end only a recorded solve: too many steps, a derivative that is missing, or no memory for the steps. See `_STATUS` in _core.py.
NO_WAY_BACK = 2, 11, 12, 13


@dataclass(frozen=True)
class Experiment:
    """One solve of a fit.

    t           The times of its measurements. Infinity as the last one: at rest.
    schedule    As in `Model.solve`, such as its doses.
    parameters  What differs from the usual values: numbers, or the name of an unknown number, which only some experiments may share:
                `{"weight": 70.0, "ke": "ke_human"}`.
    start       As in `Model.solve`. `steady(...)` can also name unknown numbers: `steady({"dose": "dose_before"})`.
    t0          When it starts, if that is not `t[0]`.
    name        For `Simulator.index`. Without one, it is the position in the list.
    """
    t: ArrayLike
    _: KW_ONLY
    schedule: dict | None = None
    parameters: Arranged = None
    start: Arranged = None
    t0: float | None = None
    name: str | int | None = None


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
    gradient     How `value_and_gradient` finds the gradient: "forward", with a sensitivity for each unknown, or "backward", through the
                 steps, which costs hardly more for many. "auto" takes "backward" if a solve needs more than 16 sensitivities, 24 with `BDF`
                 or 48 with an explicit method, and "forward" where there is no way back. Backward, `BDF` and `Radau5` solve at a tenth of the
                 tolerance, for a gradient as exact as forward. A fit then needs `rtol=1e-4` or smaller.

    `names` lists the numbers in `x`, with each number of an array. `index` says what the values are. If a solve fails, its values are NaN, and
    `errors` has the reason for each experiment in the last call of this thread, or None. Several threads can use one `Simulator`.
    """

    def __init__(self, model, experiments, unknown, observe=None, log10=(), solver=None, gradient="auto"):
        experiments = [experiments] if isinstance(experiments, Experiment) else list(experiments)
        if not experiments or not all(isinstance(e, Experiment) for e in experiments):
            raise TypeError("a simulator needs a list of Experiment(t, schedule=..., parameters=...)")
        if gradient not in ("auto", "forward", "backward"):
            raise ValueError(f"gradient is 'auto', 'forward' or 'backward', not {gradient!r}")
        self._model, self._gradient, self._last = model, gradient, threading.local()
        self._find_unknown(experiments, [unknown] if isinstance(unknown, str) else list(unknown))
        logs = self.names if log10 is True else self._expand(log10, "log10")
        self._log = np.isin(self.names, logs)
        self._find_observed(observe)
        given = [None if isinstance(e.start, Steady) else e.start for e in experiments]
        starts = [(model.shape.rows(start), model.shape.named(start)) for start in given]
        if many := [k for k, (y0, _) in enumerate(starts) if len(y0) != 1]:
            raise ValueError(f"experiment {many[0]} has several starts: make an Experiment for each")
        at, t0 = _all_times(experiments)
        self._task = Task.of(at, t0, self._fixed[:, :len(model._parameters)], np.concatenate([y0 for y0, _ in starts]), np.stack([named for _, named in starts]),
                             schedules.read(model.events, [e.schedule or {} for e in experiments]), checked(solver), rest=self._rest)
        self._task = until_rest(model, self._task)
        solver = self._task.solver.for_all()  # For derivatives.
        self._many = MANY_EXPLICIT if isinstance(solver, EXPLICIT) else MANY_BDF if isinstance(solver, BDF) else MANY
        self._back_solver = _tighter(solver, model.shape) if isinstance(solver, TIGHTER_FOR) else solver
        self._split_columns(len(experiments))
        # Which places in the table solves x times are filled. The values are these rows of the table, one after another.
        self._filled = ~np.isnan(at)
        self._solve_of, _ = np.nonzero(self._filled)
        names = np.empty(len(experiments), object)
        names[:] = [k if e.name is None else e.name for k, e in enumerate(experiments)]
        width = len(self._observed)
        self.index = Index(np.repeat(names[self._solve_of], width), np.repeat(at[self._filled], width), np.tile(np.array(self._observed), len(self._solve_of)))

    @property
    def errors(self) -> list[str | None]:
        return self._last.errors

    def values(self, x: ArrayLike) -> np.ndarray:
        """All simulated values in one row, one experiment after another, and in each one time after another. See `index`."""
        raw, task = self._solved(x)
        return self._observed_rows(raw, task)[0].ravel()

    def jacobian(self, x: ArrayLike) -> np.ndarray:
        """How the values change with each number in `x`: values x unknowns."""
        return self._values_and_jacobian(x)[1]

    def forward(self, x: ArrayLike, v: ArrayLike) -> np.ndarray:
        """How the values change if `x` moves along `v`: the Jacobian times `v`, for the price of one sensitivity."""
        speeds = np.zeros_like(self._fixed)
        solve, place, number = self._entries
        speeds[solve, place] = (self._slopes(x) * self._checked(v, "v"))[number]
        raw, task = self._solved(x, wanted := self._directions(speeds[None]))
        return self._observed_rows(raw, task, wanted)[1].ravel()

    def backward(self, x: ArrayLike, w: ArrayLike) -> np.ndarray:
        """The gradient of `w · values`: the Jacobian from the left, without the Jacobian. Goes back through the steps."""
        raw, _ = self._solved(x, record=True)
        return self._back(raw, x, w)

    def value_and_gradient(self, x: ArrayLike, loss: Callable[[np.ndarray], tuple[float, ArrayLike]]) -> tuple[float, np.ndarray]:
        """The value of a function of the values, such as a misfit, and its gradient by `x`. `loss(values)` returns the value, and its derivative by each
        of them."""
        if self._gradient == "backward":
            raw, task = self._solved(x, record=True)
            value, w = loss(self._observed_rows(raw, task)[0].ravel())
            return value, self._back(raw, x, w)
        if self._gradient == "auto" and self._solver_columns >= self._many and (found := self._backward_if_possible(x, loss)):
            return found
        values, columns = self._values_and_columns(x)
        value, w = loss(values.ravel())
        return value, self._gradient_of(self._weights(w).reshape(values.shape), columns)

    # What `x` means.

    def _find_unknown(self, experiments, unknown):
        """Fills `names`, the parameters `_fixed` of each experiment, and `_entries`: the solve, the parameter and the number in `x` that belong
        together. If there are runs to rest, as `_rest` says, those given for them are more parameters, behind those of the solve."""
        model, known = self._model, list(self._model._parameters)
        self._find_rest(experiments)
        rows, own, allowed = [], [], set(unknown)
        for k, e in enumerate(experiments):
            named = {}
            row = model._p_shape.over(_numbers(model._p_shape, e.parameters, 0, "", named), model._usual)
            if len(row) != 1:
                raise ValueError(f"experiment {k} has several values for a parameter: make an Experiment for each")
            rows.append(row[0])
            if self._rest:
                self._read_rest(self._rest, k, e, named, rows)
            given = model._p_shape.named(e.parameters)
            own.append({place: named.get(place) if given[place] else known[place] for place in range(len(known))} | {place: name for place, name in named.items() if place >= len(known)})
            if extra := [n for n in named.values() if n not in allowed]:
                raise ValueError(f"experiment {k} names {', '.join(map(repr, extra))}, which is not unknown")
        self._fixed = np.array(rows).reshape(len(experiments), -1)
        shared = {name for places in own for name in places.values()}
        self.names, stands_for = [], inside(unknown, known)
        for name in unknown:
            self.names += [known[i] for i in stands_for[name]] or [name]
        if len(set(self.names)) < len(self.names):
            raise ValueError("a name in unknown occurs twice")
        if extra := [n for n in self.names if n not in shared]:
            raise ValueError(f"nothing uses the unknown {', '.join(map(repr, extra))}: it is not a parameter, or every experiment has a number for it")
        number = {name: j for j, name in enumerate(self.names)}
        entries = [(k, place, number[name]) for k, places in enumerate(own) for place, name in places.items() if name in number]
        self._entries = tuple(np.array(entries, int).reshape(-1, 3).T)
        self._matters = np.tile(model._matters, 2 if self._rest else 1)
        self._share_columns(len(experiments))

    def _find_rest(self, experiments):
        """The runs to rest without their parameters, or None."""
        which, m = [isinstance(e.start, Steady) for e in experiments], len(self._model._parameters)
        t_max = np.array([e.start.t_max if at_rest else np.nan for e, at_rest in zip(experiments, which)])
        named = np.zeros((len(experiments), m), bool)
        self._rest = Rest(np.zeros(named.shape), named, t_max) if any(which) else None

    def _read_rest(self, rest, k, e, named, rows):
        """Puts the parameters for the run to rest of experiment `k` behind those in `rows`, and the places of unknown ones in `named`."""
        shape, given = self._model._p_shape, e.start.parameters if isinstance(e.start, Steady) else None
        more = shape.rows(_numbers(shape, given, shape.size, "", named))
        if len(more) != 1:
            raise ValueError(f"experiment {k} has several values for a parameter of its steady start: make an Experiment for each")
        rest.named[k] = shape.named(given)
        rows[k] = np.append(rows[k], more[0])

    def _directions(self, speeds):
        """One direction for each of `speeds`, which are solves x parameters with those of the runs to rest."""
        m = len(self._model._parameters)
        return self._model._columns(Directions(list(speeds[..., :m]), np.swapaxes(speeds[..., m:], 0, 1) if self._rest else None), speeds.shape[1])

    def _share_columns(self, solves):
        """Unknown numbers that never occur in the same experiment share a column of sensitivities."""
        solve, place, number = self._entries
        self._active = np.zeros((solves, len(self.names)), bool)  # Whether a solve depends on a number.
        self._active[solve, number] = True
        used, self._columns, self._column = np.zeros_like(self._active.T), 0, np.zeros(len(self.names), int)  # `used`: columns x solves.
        for j, own in enumerate(self._active.T):
            # A number that every solve has can share with none.
            free = [] if own.all() else np.flatnonzero(~used[:self._columns, own].any(axis=1))
            self._column[j] = c = int(free[0]) if len(free) else self._columns
            used[c] |= own
            self._columns = max(self._columns, c + 1)
        # Those that the solver has to find. The unknown numbers that only `outputs` uses cost it nothing.
        self._solver_columns = len(np.unique(self._column[number[self._matters[place]]]))

    def _split_columns(self, solves):
        """Each solve is made `_parts` times for a Jacobian, with `_width` columns each. `_part` and `_slot` say where that of each unknown number is."""
        _, place, number = self._entries
        solved = np.unique(self._column[number[self._matters[place]]])
        rest = np.setdiff1d(np.arange(self._columns), solved)  # Only `outputs` uses these, and they cost the solver nothing: all in the first part.
        blocks = -(-len(solved) // SIDES)
        whole = isinstance(self._task.solver.for_all(), EXPLICIT) or self._model.shape.size < STATES
        self._parts = 1 if whole else _parts(blocks, solves)
        width = max(1, len(solved) if self._parts == 1 else SIDES * -(-blocks // self._parts))
        rank = np.argsort(np.append(solved, rest))[self._column]
        alone = rank >= len(solved)
        self._part, self._slot = np.where(alone, 0, rank // width), np.where(alone, width + rank - len(solved), rank % width)
        self._width = width + len(rest)
        self._place = self._part * self._width + self._slot  # Among the columns of all parts, side by side.

    def _expand(self, names, what):
        found = inside([names] if isinstance(names, str) else names, self.names)
        for name, own in found.items():
            if not own:
                raise ValueError(f"{what} names {name!r}, which is not unknown")
        return [self.names[i] for own in found.values() for i in own]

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

    def _solved(self, x, wanted=None, record=False, parts=1):
        p, (solve, place, number) = self._fixed.copy(), self._entries
        p[solve, place] = self._numbers(x)[number]
        m = len(self._model._parameters)
        rest = self._rest and self._rest._replace(values=p[:, m:])
        task = self._task._replace(p=np.ascontiguousarray(p[:, :m]), rest=rest, solver=self._back_solver if record else self._task.solver)
        if parts > 1:  # All of them, then all of them again.
            task = task.of_rows(np.tile(np.arange(len(p)), parts))
        wanted = self._model._everything(task, (), False) if record else wanted or self._model._columns(None, len(p))
        raw = self._model._run(task, wanted, record)
        self._last.errors = [next(filter(None, raw.errors[k::len(p)]), None) for k in range(len(p))]
        return raw, task

    def _values_and_columns(self, x):
        """What was observed, and how it changes along each column, those of all parts side by side. `_place` says which one an unknown number has."""
        (solve, place, number), solves, parts = self._entries, len(self._fixed), self._parts
        speeds = np.zeros((self._width, parts * solves, self._fixed.shape[1]))
        speeds[self._slot[number], self._part[number] * solves + solve, place] = self._slopes(x)[number]
        raw, task = self._solved(x, wanted := self._directions(speeds), parts=parts)
        values, columns = self._observed_rows(raw, task, wanted)
        # Each part has its own steps, so also values of its own. Their mean is nearly as exact as one solve with all columns, and NaN if a part failed.
        rows, names = len(self._solve_of), len(self._observed)
        columns = np.moveaxis(columns.reshape(parts, rows, names, self._width), 0, 2).reshape(rows, names, -1)
        return values.reshape(parts, rows, names).mean(axis=0), columns

    def _values_and_jacobian(self, x):
        values, columns = self._values_and_columns(x)
        if self._active.all():
            jacobian = columns[..., self._place]
        else:
            jacobian = np.zeros((*values.shape, len(self.names)))
            row, number = np.nonzero(self._active[self._solve_of])
            jacobian[row, :, number] = columns[row, :, self._place[number]]
        return values.ravel(), jacobian.reshape(-1, len(self.names))

    def _gradient_of(self, w, columns):
        """`w` times the Jacobian, without the Jacobian, which is mostly zeros if experiments have unknown numbers of their own. Each solve adds up its
        rows. Then each unknown number adds up its solves. A value without a weight adds nothing, even if it is NaN because its experiment does not
        give a parameter that only this output needs."""
        columns = np.where(w[..., None] == 0, 0.0, columns)
        first = np.searchsorted(self._solve_of, np.arange(len(self._filled)))
        by_column = np.add.reduceat(np.einsum("rn,rnk->rk", w, columns), first)
        solve, number = np.nonzero(self._active)
        return np.bincount(number, by_column[solve, self._place[number]], len(self.names))

    def _backward_if_possible(self, x, loss):
        """`value_and_gradient` by the way back. None if there is none, but maybe a way forward."""
        raw, task = self._solved(x, record=True)
        if np.isin(raw.codes, NO_WAY_BACK).any():
            return None
        value, w = loss(self._observed_rows(raw, task)[0].ravel())
        gradient = self._back(raw, x, w)
        if any(raw.errors) or np.isfinite(gradient).all() or not np.isfinite(w).all():
            return value, gradient
        values, columns = self._values_and_columns(x)
        return value, self._gradient_of(self._weights(w).reshape(values.shape), columns)

    def _back(self, raw, x, w):
        w = self._weights(w).reshape(-1, len(self._observed))
        n, m = self._model.shape.size, self._model._o_shape.size
        table = np.zeros((*self._filled.shape, n + m))
        for column, place in zip(w.T, self._places):
            table[self._filled, place] += column
        ((by_p, by_start, *_),) = raw.recorded.back(table[None, ..., :n], table[None, ..., n:] if self._places.max() >= n else None)
        if self._rest:
            by_p = np.concatenate([by_p, by_start], axis=1)
        solve, place, number = self._entries
        return np.bincount(number, by_p[solve, place], len(self.names)) * self._slopes(x)

    # What is observed.

    def _find_observed(self, observe):
        """Fills `_observed`, the names, and `_places`: where each is in a row of all states and then all outputs."""
        model, states = self._model, list(self._model.shape.names())
        outputs = list(model._o_shape.names())
        asked = [] if observe is None else [observe] if isinstance(observe, str) else list(observe)
        found, among_outputs, among_states = {}, inside(asked, outputs), inside(asked, states)
        for name in asked:
            if not (own := among_outputs[name] or among_states[name]):
                raise ValueError(f"observe names {name!r}, which is neither an output nor a state")
            names, begin = (outputs, len(states)) if among_outputs[name] else (states, 0)
            found |= {names[i]: begin + i for i in own}
        if observe is None:
            found = {n: len(states) * bool(outputs) + i for i, n in enumerate(outputs or states)}
        if not found:
            raise ValueError("observe has no names")
        self._observed, self._places = list(found), np.array(list(found.values()))

    def _observed_rows(self, raw, task, wanted=None):
        """What was observed, rows x names, and how it changes along each column of `wanted`. There is a row for each time of each experiment, and none for
        the empty places behind a shorter one: a single long experiment would make many."""
        n, wanted = self._model.shape.size, wanted or self._model._columns(None, len(task.p))
        every, saved, filled, solve = len(self._model._y), raw.saved, self._filled, self._solve_of
        if (parts := len(task.p) // len(filled)) > 1:
            filled = np.tile(filled, (parts, 1))
            solve = np.nonzero(filled)[0]
        raw = raw._replace(saved=saved.reshape(1, -1, saved.shape[2]) if filled.all() else saved[filled][None])
        y, columns = raw.saved[0, :, :every], raw.columns(every, wanted.count)[0]
        inside, outside = self._places[self._places < n], self._places[self._places >= n] - n
        order = np.argsort(np.argsort(self._places >= n, kind="stable"))
        if not outside.size:
            return y[:, inside], columns[:, inside]
        outputs, changes = self._model._outputs_of(solve, task.p, task.at[filled], y, columns, wanted)
        return tuple(np.concatenate([a[:, inside], b[:, outside]], axis=1)[:, order] for a, b in ((y, outputs), (columns, changes)))

    def _weights(self, w):
        w = np.asarray(w, dtype=np.float64)
        if w.shape != self.index.time.shape:
            raise ValueError(f"there are {len(self.index.time)} values, and the derivative by them has the shape {w.shape}")
        return w


def _parts(blocks, solves):
    """Into how many parts to split the columns of each solve. All parts are equally wide, so one that is not full costs time for nothing. The number of cores
    does not count, as it must not change the results."""
    for parts in range(JOBS // solves, 1, -1):
        width = -(-blocks // parts)
        if width >= BLOCKS and parts * width - blocks <= blocks // 12:
            return parts
    return 1


def _tighter(solver, shape):
    """`solver` for a recorded solve, with `TIGHTER` times its tolerances. `atol` may be one number, or arranged as the state."""
    atol = solver.atol
    if isinstance(atol, str):  # A part of `rtol`.
        return replace(solver, rtol=TIGHTER * solver.rtol)
    if np.ndim(atol) or isinstance(atol, dict):
        atol = shape.over(atol, np.full((1, shape.size), 1e-9))[0]  # Those left out have 1e-9.
        return replace(solver, rtol=TIGHTER * solver.rtol, atol=shape.arrange(TIGHTER * atol))
    return replace(solver, rtol=TIGHTER * solver.rtol, atol=TIGHTER * atol)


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
            found[name] = _numbers(part, given[name], start, full(path, name), named)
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
