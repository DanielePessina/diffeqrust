"""What the solver is asked to do, as plain tables."""
from typing import NamedTuple

import numpy as np

from .solvers import Solver


class Rest(NamedTuple):
    """The runs to rest in a `Task`, with a row for each solve: the parameters that are given for it, which ones these are, and how long it takes. NaN: this solve
    has no such run. In a task with these, `Columns.states` and `Directions.starts` mean the given parameters, in place of a given start."""
    values: np.ndarray
    named: np.ndarray
    t_max: np.ndarray


class Task(NamedTuple):
    """What to solve. Every table and row has one entry for each solve.

    at         The times to save. A solve with fewer of them has NaN behind its last one.
    t0, p, y0  Where it starts, the parameters, and the given start.
    named      Which numbers of the state `y0` gives. The others come from the model.
    schedules  For each event in them, its schedule in each solve.
    before     Whether a state saved at an event is the one before it.
    rest       The runs to rest before the solves: see `Rest`. None: there are none.
    at_rest    Which solves were asked for the time infinity: their last time is a late one instead, and there the state has to be at rest. None: no solve.
    counts     How many times there are to save in each solve, and the last of them is at `t1`. From `Task.of`.
    """
    at: np.ndarray
    t0: np.ndarray
    p: np.ndarray
    y0: np.ndarray
    named: np.ndarray
    schedules: dict[str, list[np.ndarray]]
    solver: Solver
    before: bool
    counts: np.ndarray
    t1: np.ndarray
    rest: Rest | None = None
    at_rest: np.ndarray | None = None

    @staticmethod
    def of(at, t0, p, y0, named, schedules, solver, before=False, rest=None):
        counts = at.shape[1] - np.isnan(at).sum(axis=1)
        return Task(at, t0, p, y0, named, schedules, solver, before, counts, at[np.arange(len(at)), counts - 1], rest)

    def of_rows(self, rows):
        """Only these solves, or some of them several times."""
        each = {name: value[rows] for name, value in self._asdict().items() if isinstance(value, np.ndarray)}
        rest = None if self.rest is None else Rest._make(value[rows] for value in self.rest)
        return self._replace(rest=rest, schedules={name: [plans[k] for k in rows] for name, plans in self.schedules.items()}, **each)


class Directions(NamedTuple):
    """Asks for one sensitivity along each direction, instead of one for each parameter. A direction says how fast each
    parameter moves: solves x parameters, with one row for all or one for each. `starts` says the same of the numbers of the first
    state: solves x directions x states. None: only parameters move."""
    speeds: list
    starts: np.ndarray | None = None
