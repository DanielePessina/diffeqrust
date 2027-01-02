"""The schedules of events: from what the user gives to what the solver reads."""
from itertools import chain

import numpy as np


def takes_amount(events, name):
    """Whether an event with a schedule needs an amount for each time."""
    if name not in events:
        raise ValueError(f"the model has no event {name!r}, only {', '.join(map(repr, events)) or 'none'}")
    if events[name].when is not None:
        raise ValueError(f"event {name!r} happens where its `when` crosses zero, so it has no schedule")
    return events[name].takes_amount


def read(events, plans):
    """For each event in the dictionaries `plans`, its schedule in each: arrays with a row of time and amount for each."""
    if len(plans) == 1:
        return {name: [_read_one(events, name, plan)] for name, plan in plans[0].items()}
    place = {}  # Solves that share a dictionary share its schedule.
    which = [place.setdefault(id(plan), len(place)) for plan in plans]
    own = list({id(plan): plan for plan in plans}.values())
    found = {}
    for name in dict.fromkeys(name for plan in own for name in plan):
        each = _read_together(events, name, [plan.get(name, ()) for plan in own])
        found[name] = [each[k] for k in which]
    return found


def _read_together(events, name, plans):
    """As `_read_one` for each of `plans`, but all lists become one array at once, which is much faster for many."""
    wide = takes_amount(events, name)
    if len(plans) > 1 and all(type(plan) in (list, tuple) for plan in plans):
        try:
            rows = np.array(list(chain.from_iterable(plans)), dtype=np.float64)
        except (ValueError, TypeError):
            rows = np.empty(0)
        if rows.size and rows.shape[1:] == (2,) * wide and np.all(np.isfinite(rows)):
            rows = rows if wide else np.column_stack([rows, np.zeros(len(rows))])
            ends = np.cumsum([0, *map(len, plans)]).tolist()
            return [rows[a:b] for a, b in zip(ends, ends[1:])]
    return [_read_one(events, name, plan) for plan in plans]  # Also if something is wrong: this explains it.


def _read_one(events, name, plan):
    wide = takes_amount(events, name)
    wrong = ValueError(f"the schedule of event {name!r} is a list of {'pairs (time, amount)' if wide else 'times'}")
    try:
        rows = np.array(plan if isinstance(plan, np.ndarray) else list(plan), dtype=np.float64)
    except (ValueError, TypeError):
        raise wrong from None
    if rows.size and (rows.ndim != 1 + wide or wide and rows.shape[1] != 2):
        raise wrong
    if not np.isfinite(rows).all():
        raise ValueError(f"a time or amount of event {name!r} is not finite")
    return rows.reshape(-1, 2) if wide else np.column_stack([rows.ravel(), np.zeros(rows.size)])


def in_order(events, delay_of, task, columns):
    """The events with a schedule in each solve, in order: where those of each begin, the times, numbers and amounts, and
    the columns by the time and by the amount of each. `delay_of(name, p)` is the delay of an event in each solve."""
    p, schedules, t0, t1 = task.p, task.schedules, task.t0, task.t1
    if not schedules:
        nothing, no_numbers = np.empty(0), np.empty(0, np.uint64)
        return np.zeros(len(p) + 1, np.uint64), nothing, no_numbers, nothing, no_numbers, no_numbers
    # Times, numbers, amounts, solves and columns of all events, those of the model's first event first.
    tables: list[np.ndarray] = [np.empty((0, 6))]
    for i, name in enumerate(events):
        if name not in schedules:
            continue
        delay, plans = delay_of(name, p), schedules[name]
        if not np.isfinite(delay).all():
            raise ValueError(f"a delay of event {name!r} is not finite")
        sizes = np.array([len(plan) for plan in plans])
        k, plan = np.arange(len(p)).repeat(sizes), np.concatenate(plans)
        table = np.empty((len(k), 6))
        table[:, 0], table[:, 1], table[:, 2], table[:, 3], table[:, 4:] = plan[:, 0] + delay[k], i, plan[:, 1], k, columns.count
        if columns.count:
            row = np.arange(len(k)) - (sizes.cumsum() - sizes).repeat(sizes)  # Its place in the schedule of its solve.
            for column, numbers in enumerate(columns.of_rows(name, sizes.max()), 4):
                table[:, column] = np.array(numbers, float)[row]
        tables.append(table)
    all = np.concatenate(tables)
    times, k = all[:, 0], all[:, 3].astype(int)
    way = (1 - 2 * (t1 < t0))[k]
    finite = np.isfinite(times)  # JAX gives times that are infinite to those not used.
    if (early := finite & (way * (times - t0[k]) < 0)).any():
        first = early.argmax()
        raise ValueError(f"event {list(events)[int(all[first, 1])]!r} at t = {times[first]:g} is before the start at t = {t0[k[first]]:g}")
    order = np.lexsort((way * times, k))  # Stable: those at the same time keep their order.
    order = order[(finite & (way * (t1[k] - times) > 0))[order]]
    all, begin = all[order], k[order].searchsorted(np.arange(len(p) + 1))
    return begin.astype(np.uint64), all[:, 0].copy(), all[:, 1].astype(np.uint64), all[:, 2].copy(), *all[:, 4:].T.astype(np.uint64, order="C")
