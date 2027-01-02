"""How well a model explains measurements: the number that a fit makes as small as possible.

Uses only what `diffeqrust` offers to everyone. `fit_petab.py` is an example.
"""
from dataclasses import dataclass, field, replace

import numpy as np


@dataclass
class Measurement:
    """A measured `value` at a `time`, in the experiment with this position.

    observable  Its name in the `outputs` of the model.
    parameters  Those that hold only for this measurement, such as a scale. For each a number, or the name of an unknown one:
                `{"scale": "scale_A", "offset": 0.1}`. Other measurements in the experiment may be solved together with this one, so
                give them the same parameters if their observable uses them too.
    noise       Its standard deviation, if that is known. Otherwise the model gives it.
    transformation  "log" or "log10" if it is the logarithm of the value that is normally distributed. The noise is then that of the logarithm.
    """
    observable: str
    time: float
    value: float
    parameters: dict = field(default_factory=dict)
    experiment: int = 0
    noise: float | None = None
    transformation: str = "lin"


class Misfit:
    """Minus the logarithm of how likely the measurements are, by the unknown numbers `x`.

    model         For each observable, its `outputs` return `{"value": ..., "noise": ...}`: what the instrument would show
                  without noise, and the standard deviation of the noise, which is normally distributed. The noise can
                  be left out if all measurements have their own.
    experiments   A list of `diffeqrust.Experiment`. Their times do not count, only the start: the measurements say when.
    measurements  A list of `Measurement`.
    unknown, log10, solver, gradient  As in `Model.simulator`. A name can also be one that measurements use.

    Measurements in one experiment can have different scales. So there is a solve for each experiment, and one more for
    every other set of `parameters` in it. Those that only `outputs` uses cost the solver nothing.
    If a solve fails, the results are NaN.
    """

    def __init__(self, model, experiments, measurements, unknown, log10=(), solver=None, gradient="auto"):
        self.measurements = list(measurements)
        if not self.measurements:
            raise ValueError("there are no measurements")
        self._measured = np.array([m.value for m in self.measurements], float)
        self._noise = np.array([np.nan if m.noise is None else m.noise for m in self.measurements], float)
        self._own = np.isfinite(self._noise)  # Which ones have a noise of their own.
        # What a natural logarithm is multiplied with, and NaN without one.
        self._log = np.array([{"lin": np.nan, "log": 1.0, "log10": 1 / np.log(10)}[m.transformation] for m in self.measurements])
        rows, row = _rows(self.measurements)
        solves, times_of = [], [set() for _ in rows]
        for m, r in zip(self.measurements, row):
            times_of[r].add(m.time)
        for i, ((e, parameters), times) in enumerate(zip(rows, times_of)):
            given = experiments[e]
            solves.append(replace(given, t=sorted(times), t0=given.t[0] if given.t0 is None else given.t0, parameters={**(given.parameters or {}), **parameters}, name=i))
        observe = dict.fromkeys(name for m, own in zip(self.measurements, self._own) for name in [f"{m.observable}.value", *[f"{m.observable}.noise"] * (not own)])
        self.simulator = model.simulator(solves, unknown, list(observe), log10, solver=solver, gradient=gradient)
        # Where the value and the noise of each measurement are among those of the simulator.
        at = {key: i for i, key in enumerate(zip(*(part.tolist() for part in self.simulator.index)))}
        self._value_at = np.array([at[r, m.time, f"{m.observable}.value"] for m, r in zip(self.measurements, row)])
        self._noise_at = np.array([at[r, m.time, f"{m.observable}.noise"] for m, r, own in zip(self.measurements, row, self._own) if not own], int)

    def simulated(self, x):
        """What each measurement would be without noise."""
        return self.simulator.values(x)[self._value_at]

    def value(self, x):
        """The misfit."""
        return self._loss(self.simulator.values(x))[0]

    def value_and_gradient(self, x):
        """The misfit, and its derivative by each number in `x`."""
        return self.simulator.value_and_gradient(x, self._loss)

    def _loss(self, values):
        """The misfit, and its derivative by each simulated value."""
        noise = self._noise.copy()
        noise[~self._own] = values[self._noise_at]
        simulated, logs = values[self._value_at], np.isfinite(self._log)
        off, slope, density = (simulated - self._measured) / noise, 1 / noise, np.zeros(len(noise))
        with np.errstate(divide="ignore", invalid="ignore"):  # A logarithm of nothing: NaN, or an infinite misfit.
            off[logs] = (self._log * np.log(simulated / self._measured) / noise)[logs]
            slope[logs] = (self._log / simulated / noise)[logs]
        density[logs] = np.log(self._measured / self._log)[logs]  # How much denser the values are than their logarithms.
        slopes = np.zeros(len(values))
        np.add.at(slopes, self._value_at, off * slope)
        np.add.at(slopes, self._noise_at, ((1 - off**2) / noise)[~self._own])
        return np.sum(0.5 * np.log(2 * np.pi * noise**2) + 0.5 * off**2 + density), slopes


def _rows(measurements):
    """The solves: for each its experiment and the parameters that hold in it. And the solve of each measurement: the first one
    of its experiment whose parameters do not contradict its own."""
    rows, row, rows_of = [], [], {}
    for m in measurements:
        own = rows_of.setdefault(m.experiment, [])
        fits = (i for i in own if all(rows[i][1].get(k, v) == v for k, v in m.parameters.items()))
        i = next(fits, len(rows))
        if i == len(rows):
            rows.append((m.experiment, {}))
            own.append(i)
        rows[i][1].update(m.parameters)
        row.append(i)
    return rows, row
