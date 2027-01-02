"""`steady(...)`: a start at rest. The model first runs until nothing changes any more, and the solve goes on from there. And the other end: the time
infinity, at which the model is at rest again.

That first run is a solve like any other, of the length `t_max`, so derivatives go through it in both directions. They could also come from the
equation `rhs = 0` at rest. But if a total stays the same for ever, as in most networks, that equation has many solutions, and only the run
says which one is meant.

A run to `t_max` costs little, as the steps of an implicit method soon grow when nothing changes. To stop as soon as all rates are small would be less
safe: a part that has hardly begun to move has small rates too.
"""
from dataclasses import dataclass, fields, replace
from typing import NamedTuple

import numpy as np

from . import _core
from .solvers import EXPLICIT, Kvaerno5, Solver
from .task import Directions, Task

# The state is at rest if it is the same at these parts of the run, but for its tolerance. They have no common measure, so that an oscillation is not
# met at the same place each time.
_LOOKS = np.array([0.5, np.sqrt(0.5), 1.0])
# For how long a model runs to come to rest, in its own unit of time.
LONG = 1e6


@dataclass(frozen=True)
class Steady:
    """What `steady` returns."""
    parameters: object
    t_max: float


def steady(parameters=None, *, t_max=LONG):
    """For `start`: the state at rest. The model runs from its own start until nothing changes any more.

    parameters  Values that differ from those of the solve while it comes to rest, by name, such as `{"dose": 0.0}`.
    t_max       For how long it runs, in the unit of time of the model. If it still changes then, the solve fails and the error says what changes.

    The events of the `schedule` belong to the solve and not to this run; those with a `when` can happen in both. Equations that depend on the time see the time before the start. Solves
    with the same run share it. An explicit method leaves this run to `Kvaerno5`, as its own steps would stay short.
    """
    if not 0 < t_max < np.inf:
        raise ValueError(f"steady: t_max is a time above 0, not {t_max!r}")
    return Steady(parameters, float(t_max))


class Rest(NamedTuple):
    """The runs to rest in a `Task`, with a row for each solve: the parameters that are given for it, which ones these are, and how long it takes. NaN: this solve
    has no such run. In a task with these, `Columns.states` and `Directions.starts` mean the given parameters, in place of a given start."""
    values: np.ndarray
    named: np.ndarray
    t_max: np.ndarray


def before(task, t_max, states):
    """The task whose given start has the parameters of runs to rest, as one with these runs, for a model with so many `states`."""
    count = len(task.p)
    rest = Rest(task.y0, task.named, np.broadcast_to(np.asarray(t_max, dtype=np.float64), count).copy())
    return task._replace(y0=np.zeros((count, states)), named=np.zeros((count, states), bool), rest=rest)


class Rested(NamedTuple):
    """The runs of a batch. Solve `rows[i]` starts where run `run[i]` ended."""
    rows: np.ndarray
    run: np.ndarray
    states: np.ndarray
    codes: np.ndarray
    errors: list
    columns: np.ndarray | None  # How the states change along each column: runs x columns x states.
    recorded: object


def run(model, task, wanted, record):
    """`Model._run` for a task with runs to rest: first these, then the solves."""
    rested = _to_rest(model, task, wanted, record)
    y0, named, rows, which = task.y0.copy(), task.named.copy(), rested.rows, rested.run
    y0[rows], named[rows] = rested.states[which], True  # NaN for one that failed, so that its solves do not begin.
    moves = None
    if wanted.count and not record:
        moves = np.zeros((len(y0), wanted.count, y0.shape[1]))
        moves[rows, :rested.columns.shape[1]] = rested.columns[which]
    # A recorded solve has to be exact by its first state too, as the run before it goes on from there.
    after = wanted.from_rest(moves, record)
    raw = model._run_once(task._replace(y0=y0, named=named, rest=None), after, record)
    for i, k in zip(rows, which):
        if rested.errors[k]:
            raw.errors[i], raw.codes[i] = rested.errors[k], rested.codes[k]
    return raw._replace(recorded=Through(raw.recorded, rested, task)) if record else raw


def _to_rest(model, task, wanted, record):
    rest = task.rest
    rows = np.flatnonzero(~np.isnan(rest.t_max))
    p = np.where(rest.named, rest.values, task.p)[rows]
    speeds = np.zeros((len(rows), 0, p.shape[1])) if record else wanted.speeds_at_rest(p.shape[1], rest.named)[rows]
    # A model that reads the time sees that before the start. The others start at zero, which has more digits.
    begin = task.t0[rows] - rest.t_max[rows] if model._timed else np.zeros(len(rows))
    # Runs with the same numbers are one. A parameter that only `outputs` uses does not count.
    speeds[..., ~model._matters] = 0.0
    key = np.column_stack([p[:, model._matters], rest.t_max[rows], begin, speeds.reshape(len(rows), -1)])
    _, first, same = np.unique(key, axis=0, return_index=True, return_inverse=True)
    same = same.ravel()
    solver = _for_rest(task.solver)
    count, n = len(first), task.y0.shape[1]
    at = begin[first, None] + rest.t_max[rows][first, None] * _LOOKS
    runs = Task.of(at, begin[first], p[first], np.zeros((count, n)), np.zeros((count, n), bool), {}, solver)
    asked = model._everything(runs, ()) if record else model._columns(Directions(list(np.moveaxis(speeds[first], 1, 0))) if speeds.shape[1] else None, count)
    raw = model._run_once(runs, asked, record)
    states = raw.saved[:, -1, :n].copy()
    errors = [_not_at_rest(model, runs, raw, k) for k in range(count)]
    errors = [error and f"the steady start{error}" for error in errors]
    wrong = np.array([error is not None for error in errors], bool)
    states[wrong] = np.nan
    codes = np.where(_core.failed(raw.codes), raw.codes, _core.NOT_AT_REST)
    columns = None if record else np.swapaxes(raw.columns(len(model._y), asked.count)[:, -1, :n], 1, 2)
    return Rested(rows, same, states, codes, errors, columns, raw.recorded.of(same) if record else None)


def _for_rest(solver):
    """An explicit method would keep its steps short for the whole run. There is no schedule to miss, so `max_step` is not needed."""
    solver = solver.for_all()
    if isinstance(solver, EXPLICIT):
        return Kvaerno5(**{f.name: getattr(solver, f.name) for f in fields(Solver) if f.name != "max_step"})
    return replace(solver, max_step=np.inf)


def _not_at_rest(model, runs, raw, k):
    """Why run `k` does not end at rest, or None if it does. The message begins after the name of the run."""
    code, n = raw.codes[k], runs.y0.shape[1]
    if code == _core.STOPPED:
        return f": an event ended the run (at t = {raw.ends[k]:g})"
    if code != 0 and code != _core.TOO_MANY_STEPS:
        return f": {raw.errors[k]}"
    y = raw.y_end[k, :n]
    atol, each = model._tolerances(runs.solver.atol)
    allowed = (each[:n] if len(each) else max(atol, 0.0)) + runs.solver.rtol * np.abs(y)
    still = lambda: code == 0 and (np.abs(raw.saved[k, :, :n] - y) <= allowed).all()
    if atol == -1 and not still():  # "auto"
        allowed += 1e-3 * runs.solver.rtol * np.maximum(_largest(model, runs, k), 1e-9)
    if still():
        return None
    endless = runs.at_rest is not None
    by, zero = ("t", 0.0) if endless else ("t_max", runs.t0[k])
    ran = f"by {by} = {runs.t1[k] - zero:g}" if code == 0 else f"in {runs.solver.max_steps} steps, which took it to t = {raw.ends[k] - zero:g}"
    rates = model.plain(raw.ends[k], raw.y_end[k], runs.p[k])[:n]
    rates[list(model.constrained.values())] = 0.0  # These have none.
    most = int(np.argmax(np.abs(rates) / np.maximum(allowed, np.finfo(float).tiny)))
    return (f" did not come to rest {ran}: {list(model._states)[most]!r} still changes the most, at a rate of {rates[most]:.2g}. "
            "A model that oscillates or keeps growing has no state of rest. If it is only slow, give " + ("a late time in place of infinity" if endless else "a larger t_max"))


def _largest(model, runs, k):
    """How large each state gets in run `k`, from one more solve that saves many times."""
    one = runs.of_rows([k])
    at = one.t0 + (one.t1 - one.t0) * np.append(0.0, np.geomspace(1e-12, 1, 500))
    raw = model._run_once(Task.of(at[None], one.t0, one.p, one.y0, one.named, {}, one.solver), model._columns(None, 1))
    return np.fmax.reduce(np.abs(raw.saved[0, :, :one.y0.shape[1]]))


def until_rest(model, task):
    """`task` with a late time in place of infinity: `LONG` after the last other time and the last event in the schedule, and after the last point of a table."""
    if not np.isinf(task.at).any():
        return task
    endless = np.isinf(task.t1)
    others = np.where(np.isfinite(task.at), task.at, task.t0[:, None])
    if (np.isinf(task.at) & (task.at != np.inf)).any() or (others < task.t0[:, None]).any():
        raise ValueError("a solve to infinity goes forwards in time")
    if len(model._y) > model.shape.size:
        raise ValueError("a model with an `integral` in its outputs has no state at rest: give a last time")
    if isinstance(task.solver.for_all(), EXPLICIT):
        raise ValueError(f"{type(task.solver).__name__} would need too many steps to infinity: take an implicit method, such as BDF")
    last = others.max(axis=1)
    for name, plans in task.schedules.items():
        ends = [np.append(plan[:, 0] + wait, -np.inf) for plan, wait in zip(plans, model._delay(name, task.p))]
        last = np.maximum(last, [end[np.isfinite(end)].max(initial=-np.inf) for end in ends])  # JAX gives times that are infinite to those not used.
    last = np.fmax(last, np.fmax.reduce(model._points(task.p), axis=1, initial=-np.inf))
    at = np.where(np.isinf(task.at), last[:, None] + LONG, task.at)
    return task._replace(at=at, t1=np.where(endless, last + LONG, task.t1), at_rest=endless)


def check_rest(model, task, raw):
    """Makes those solves fail that should have come to rest and did not. Each one goes on for as long again from its end: if it was at rest, that
    takes few steps and changes nothing."""
    n = task.y0.shape[1]
    wrong = {k: _not_at_rest(model, task, raw, k) for k in np.flatnonzero(task.at_rest & (raw.codes == _core.TOO_MANY_STEPS))}
    rows = np.flatnonzero(task.at_rest & (raw.codes == 0))
    if rows.size:
        begin, end = task.t1[rows], np.ascontiguousarray(raw.y_end[rows, :n])
        more = task._replace(rest=None, schedules={}, solver=_for_rest(task.solver)).of_rows(rows)
        at = begin[:, None] + LONG * np.append(0.0, _LOOKS)
        more = more._replace(at=at, t0=begin, t1=at[:, -1].copy(), counts=np.full(len(rows), at.shape[1]), y0=end, named=np.ones(end.shape, bool))
        found = model._run_once(more, model._columns(None, len(rows)))
        wrong |= {k: _not_at_rest(model, more, found, i) for i, k in enumerate(rows)}
    for k, error in wrong.items():
        if error is not None:
            raw.errors[k], raw.codes[k] = f"the solve to infinity{error}", _core.NOT_AT_REST
            raw.saved[k, task.counts[k] - 1] = np.nan


class Through:
    """The way back of recorded solves, and then through their runs to rest. Works as `past.Recorded`."""

    def __init__(self, solves, rested, task):
        self._solves, self._rested, self._task = solves, rested, task

    def back(self, y, outputs):
        """As `Recorded.back`, but in place of the first state are the parameters given for the run."""
        rows, n, named = self._rested.rows, self._task.y0.shape[1], self._task.rest.named
        found = self._solves.back(y, outputs)
        weights = np.zeros((len(found), len(rows), len(_LOOKS), n))
        weights[:, :, -1] = np.stack([first[rows, :n] for _, first, _, _ in found])
        before = self._rested.recorded.back(weights, None)
        result = []
        for (by_p, _, by_schedule, fine), (by_run, _, _, fine_too) in zip(found, before):
            by_given = np.zeros_like(by_p)
            by_given[rows] = np.where(named[rows], by_run, 0.0)
            by_p[rows] += np.where(named[rows], 0.0, by_run)
            fine[rows] &= fine_too
            result.append((by_p, by_given, by_schedule, fine))
        return result
