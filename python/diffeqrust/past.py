"""What a `Solution` remembers of its solve, to say how it depends on what went in."""
import threading

import numpy as np

from . import _core
from .shape import Parts
from .solution import Gradient, Sensitivities
from .task import Directions


class Past:
    """The model and the `Task` of a solve. `many` is false if it was `solve`. `recorded` is None without `record=True`."""

    def __init__(self, model, task, many, recorded=None):
        self._model, self._task, self._many, self._recorded = model, task, many, recorded

    def _pick(self, values):
        return values if self._many else values[0]

    def forward(self, parameters):
        speeds = self._model._p_shape.rows(parameters)
        if len(speeds) not in (1, len(self._task.p)):
            raise ValueError(f"the speeds are for {len(speeds)} solves, and there are {len(self._task.p)}")
        wanted = self._model._columns(Directions([speeds]), len(self._task.p))
        found = self._model._solution(self._model._run(self._task, wanted), self._task, wanted, self._many)
        if not self._many and found.error:
            raise _core.SolveError(found.error)
        last = lambda tree: Parts({name: last(part) for name, part in tree.items()}) if isinstance(tree, dict) else tree[..., 0]
        return Sensitivities(*(None if tree is None else last(tree) for tree in found.sensitivities))

    def backward(self, y, outputs):
        model, lead = self._model, self._task.at.shape if self._many else self._task.at.shape[1:]
        if outputs is not None and model.outputs is None:
            raise ValueError("the model has no outputs")
        weights = [None if given is None else shape.table(given, lead, what).reshape(1, *self._task.at.shape, shape.size)
                   for given, shape, what in ((y, model.shape, "y"), (outputs, getattr(model, "_o_shape", None), "outputs"))]
        return self.backward_all(*weights)[0]

    def backward_all(self, y, outputs):
        """The `Gradient` of each of some numbers, all at once on all cores. The weights are as for `Recorded.back`."""
        if self._recorded is None:
            raise ValueError("backward needs a solve that remembers its steps: solve(..., record=True)")
        found = self._recorded.back(y, outputs)
        if not self._many and not all(fine[0] for *_, fine in found):
            raise _core.SolveError("the way back found no number: a condition may only touch zero, an event that moves with a parameter may turn a switch just after it, a weight is not finite, "
                                   "or a second derivative of the model is not finite, which only Rosenbrock methods need")
        parameters = self._model._p_shape.arrange
        start = parameters if self._task.rest else self._model.shape.arrange
        return [Gradient(parameters(self._pick(by_p)), start(self._pick(by_start)), Parts({name: self._pick(rows) for name, rows in by_schedule.items()}))
                for by_p, by_start, by_schedule, _ in found]


class Recorded:
    """The steps of some solves, kept in Rust, and freed with this object. `columns` says what the way back is for, and `kept` the
    numbers of its columns among those of `wanted`; see `Columns`."""

    def __init__(self, model, task, wanted, columns, kept, numbers, states):
        self._model, self._task, self._wanted, self._columns, self._kept, self._numbers, self._states = model, task, wanted, columns, kept, numbers, states
        self._owner = None
        self._lock = threading.Lock()  # Rust lends the steps to one at a time.

    def of(self, rows):
        """The same solves in other rows, and maybe several times. This object still frees the steps, when the other one is gone."""
        other = Recorded(self._model, self._task.of_rows(rows), self._wanted, self._columns, self._kept, self._numbers[rows], self._states[rows])
        other._owner = self
        return other

    def back(self, y, outputs):
        """The derivatives of some numbers, all at once on all cores. For each number a tuple, with those for each solve: by the parameters, the first
        state and the numbers of the schedules, and whether they were found. `y` and `outputs` have its derivatives by the saved values,
        numbers x solves x times x values, or are None."""
        model, task = self._model, self._task
        many = len(outputs if y is None else y), len(self._numbers)
        weights = np.zeros((*many, *self._states.shape[1:]))
        if y is not None:
            weights[..., :y.shape[3]] = y  # The integrals behind the states only count through outputs.
        by_p = np.zeros((*many, len(model._parameters)))
        if outputs is not None:
            weights = self._through_outputs(weights, outputs, by_p)
        # A solve that failed, or a weight at a time that the solve did not come to.
        lost = np.isnan(self._states).any(axis=2)
        fine = (self._numbers != 0) & ~(lost & (weights != 0).any(axis=3)).any(axis=2)
        first, moved = np.full((*many, self._states.shape[2]), np.nan), np.full((*many, self._wanted.count), np.nan)
        if fine.any():
            some, codes = np.empty((int(fine.sum()), self._columns.count)), np.empty(int(fine.sum()), np.int32)
            start = np.empty((len(some), first.shape[2]))
            with self._lock:
                handle = model._handle(True)
                _core.lib.bde_model_back(handle.number, *_core.arrays(_core.dense(task.solver), np.broadcast_to(self._numbers, many)[fine], np.ascontiguousarray(weights[fine]), start, some, codes))
                model._after_a_trap()
            start[codes != 0] = some[codes != 0] = np.nan
            first[fine] = start
            whole = np.zeros((len(some), self._wanted.count))
            whole[:, self._kept] = some
            moved[fine] = whole
        by_p += moved[..., :by_p.shape[2]]
        self._through_start(first, by_p)
        # Only the time of a dose may be without a derivative: where it turns a switch just after it.
        known = np.delete(moved, self._wanted.by_time(), axis=2)
        found = np.isfinite(first).all(axis=2) & np.isfinite(known).all(axis=2) & np.isfinite(by_p).all(axis=2)
        by_schedule = [{name: [self._of_schedule(name, len(plan), own[k]) for k, plan in enumerate(plans)] for name, plans in task.schedules.items()} for own in moved]
        return list(zip(by_p, first, by_schedule, found))

    def _through_outputs(self, weights, outputs, by_p):
        """Outputs follow from the states at the same time, and from the parameters."""
        model, n, count = self._model, weights.shape[3], len(weights)
        x = model._inputs_at(self._task, self._states)
        flat, own = weights.reshape(count, -1, n), outputs.reshape(count, len(x), -1)
        for row, state, by in model.outputs.by_y.entries(x):
            flat[..., state] += times(own[..., row], by)
        for row, parameter, by in model.outputs.by_p.entries(x):
            by_p[..., parameter] += times(own[..., row], by).reshape(*by_p.shape[:2], -1).sum(axis=2)
        return flat.reshape(weights.shape)

    def _through_start(self, first, by_p):
        """What the model works out for the start from the parameters. What was given does not depend on them."""
        for state, parameter, by in self._model.start.by_p.entries(self._model._inputs_for(self._task.p)):
            by_p[..., parameter] += np.where(self._task.named[:, state], 0.0, first[..., state] * by)

    def _of_schedule(self, name, rows, moved):
        """Arranged as the schedule: pairs for a time and an amount, or only times."""
        moved = np.append(moved, 0.0)  # For those that the way back was not asked for.
        times, amounts = (list(own) for own in self._wanted.of_rows(name, rows))
        return np.column_stack([moved[times], moved[amounts]]) if self._model.events[name].takes_amount else moved[times]

    def __del__(self):
        for number in self._numbers if getattr(self, "_owner", self) is None else ():
            if number:
                _core.lib.bde_recorded_free(int(number))


def times(weights, values):
    """The product, but zero where the weight is zero. There may be no value there, as after the end of a solve."""
    return np.where(weights == 0, 0.0, weights * values)
