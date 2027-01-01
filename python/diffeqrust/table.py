"""Reads experiments from a table of data."""
import numpy as np

from .simulator import Experiment


def read(frame, experiment, time, amount=None, to=None):
    """A list of `Experiment`, in the order in which they first occur.

    frame       A data frame of pandas or Polars, or a dictionary of columns. Each row is a dose or a measurement.
    experiment  The column that says to which experiment a row belongs. It becomes the `name`.
    time        The column with the times.
    amount      The column with the amounts of doses. A row where it is empty or 0 is a measurement, and its time is saved. Any other row is a dose.
    to          The name of the event of the model that gives the doses.

    An experiment starts at its first row. Each time is saved once, in order; `Simulator.index` tells which value is which.
    """
    if (amount is None) != (to is None):
        raise ValueError("`amount` names the column with the doses, and `to` the event that gives them: name both")
    column = lambda name: np.asarray(frame[name])
    owner, times = column(experiment), column(time).astype(np.float64)
    amounts = np.zeros(len(times)) if amount is None else np.nan_to_num(column(amount).astype(np.float64))
    if not np.isfinite(times).all():
        raise ValueError(f"a row has no time in the column {time!r}")
    rows = {}
    for i, name in enumerate(owner.tolist()):
        rows.setdefault(name, []).append(i)
    if any(name != name for name in rows):  # NaN.
        raise ValueError(f"a row has no experiment in the column {experiment!r}")
    found = []
    for name, own in rows.items():
        at, amount = times[own], amounts[own]
        dose, saved = amount != 0, np.unique(at[amount == 0])
        if not saved.size:
            raise ValueError(f"experiment {name!r} has no measurement")
        schedule = {} if to is None else {to: list(zip(at[dose].tolist(), amount[dose].tolist()))}
        found.append(Experiment(saved, schedule=schedule, t0=float(at.min()), name=name))
    return found
