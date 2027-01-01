"""What the solver is asked to do, as plain tables."""
from typing import NamedTuple

import numpy as np


class Task(NamedTuple):
    """What to solve. Every table and row has one entry for each solve.

    at         The times to save. A solve with fewer of them has NaN behind its last one.
    t0, p, y0  Where it starts, the parameters, and the given start.
    named      Which numbers of the state `y0` gives. The others come from the model.
    schedules  For each event in them, its schedule in each solve.
    before     Whether a state saved at an event is the one before it.
    counts     How many times there are to save in each solve, and the last of them is at `t1`. From `Task.of`.
    """
    at: np.ndarray
    t0: np.ndarray
    p: np.ndarray
    y0: np.ndarray
    named: np.ndarray
    schedules: dict
    solver: object
    before: bool
    counts: np.ndarray
    t1: np.ndarray

    @staticmethod
    def of(at, t0, p, y0, named, schedules, solver, before=False):
        counts = at.shape[1] - np.isnan(at).sum(axis=1)
        return Task(at, t0, p, y0, named, schedules, solver, before, counts, at[np.arange(len(at)), counts - 1])

    def repeated(self, times):
        """Every solve so many times: all of them, then all of them again."""
        if times == 1:
            return self
        each = {name: np.concatenate([value] * times) for name, value in self._asdict().items() if isinstance(value, np.ndarray)}
        return self._replace(schedules={name: plans * times for name, plans in self.schedules.items()}, **each)


class Directions(NamedTuple):
    """Asks for one sensitivity along each direction, instead of one for each parameter. A direction says how fast each
    parameter moves: solves x parameters, with one row for all or one for each. `starts` says the same of the numbers of the first
    state: solves x directions x states. None: only parameters move."""
    speeds: list
    starts: np.ndarray | None = None
