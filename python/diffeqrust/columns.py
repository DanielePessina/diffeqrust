"""What solves are asked to differentiate by, as the columns that the solver carries."""
import zlib

import numpy as np


class Columns:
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
        moved = np.zeros(self.count, bool) if self._moves is None else self._moves.any(axis=(0, 2))
        kept = [j for j in range(self._first_state) if moved[j] or matters[which[starts[j]:starts[j + 1]]].any()]
        if len(kept) == self._first_state:
            return self, slice(None)
        entries = [e for j in kept for e in range(starts[j], starts[j + 1])]
        all = [*kept, *range(self._first_state, self.count)]
        moves = None if self._moves is None else self._moves[:, all]
        fewer = Columns([0, *np.cumsum([starts[j + 1] - starts[j] for j in kept], dtype=int)], which[entries], weights[:, entries], self.along, self.states, self._events, moves, self.first)
        return fewer, all

    def speeds_at_rest(self, m, named):
        """How fast each of the `m` parameters moves in a run to rest, along every column but those of a schedule: solves x columns x parameters. Those that are `named`
        for the run only move with a column of their own; see `steady.Rest`."""
        starts, which, weights = self.arrays
        speeds = np.zeros((len(named), self._first_state + len(self.states), m))
        for parameter, entries in self._used.items():
            for j, e in entries:
                speeds[:, j, parameter] += weights[:, e]
        speeds *= ~named[:, None]
        for i, parameter in enumerate(self.states):
            speeds[:, self._first_state + i, parameter] = named[:, parameter]
        if self._moves is not None:
            speeds += self._moves * named[:, None]
        return speeds

    def from_rest(self, moves, record):
        """The same columns for the solve after a run to rest, whose first state changes along them by `moves`: solves x columns x states."""
        starts, which, weights = self.arrays
        count = self._first_state + len(self.states)
        return Columns(starts[:count + 1].tolist(), which, weights, self.along, events=self._events, moves=moves, first=self.first or record)

    def for_solver(self, task, y0):
        """The arrays that the solver gets, for these first states, solves x numbers. The last one says how far
        one can go along each column before something changes by about its own size. Its error is measured by that. For a
        first state, which is often zero, that is the largest number in the state. For an amount, it is the largest one of
        that event, and for a time the length of the solve. What is zero counts as 1. Along a direction, the number that
        changes fastest for its size counts: a sum over hundreds of them would make the absolute tolerance hundreds of times as large."""
        starts, which, weights = self.arrays
        if not self.count:
            return *self.arrays, np.empty(0)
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
        signs = [random_signs("parameters", self._first_state)]
        signs += [random_signs(f"{what} of {name}", len(own)) for (name, what), own in self._planned.items()]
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


def random_signs(name, count):
    """`count` times 1 or -1. They look random, but are always the same for a name, and more of them begin with the same ones. This is SplitMix64: G. L. Steele,
    D. Lea and C. H. Flood, Fast splittable pseudorandom number generators, OOPSLA 2014, 453."""
    z = np.arange(1, count + 1, dtype=np.uint64) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(zlib.crc32(name.encode()))
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return np.where((z >> np.uint64(63)) == 1, 1.0, -1.0)


# Nothing is asked. All solves without derivatives share it.
NO_COLUMNS = Columns([0], [], np.empty((0, 0)))
