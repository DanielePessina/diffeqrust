"""What a solve returns."""
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from .shape import Arranged, Parts, names_in

if TYPE_CHECKING:
    from .past import Past


class Sensitivities(NamedTuple):
    """How a solution changes with the parameters. `y` and `outputs` are arranged as those of the result. In place of each
    number or array they have the parameters asked for, arranged as in the model: `y.liver.drug.ke`. Its arrays have the
    axes of the result first, then those of the parameter."""
    y: Arranged
    outputs: Arranged = None


class Gradient(NamedTuple):
    """The derivatives of one number, such as a misfit, that `Solution.backward` finds. For many solves, each has its own.

    parameters  By each parameter, arranged as in the model. A start that the model works out from parameters counts here too.
    start       By each number of the first state. With `steady(...)`, by each parameter given there, arranged as in the model.
    schedule    By each number in the schedule of each event, with the same rows. For many solves, a list with one for each.
    """
    parameters: Arranged
    start: Arranged
    schedule: Parts


@dataclass
class Solution:
    """One solve, or many. The first axis of every array is the time. For many, the solve comes before it.

    t              The times asked for.
    y              The state at these times, arranged as the start: `y.blood` or `y["blood"]`. NaN from where a solve ended.
    outputs        What `outputs` of the model gives, in the same way.
    sensitivities  How both change with the parameters, if asked for: `sensitivities.y.blood.ke`.
    event_times    When each event happened: `event_times.dose`. For many solves, a list with one array for each.
    ok, error      Whether the solve worked, and if not, why.
    stopped        Whether an event ended it.
    t_end, y_end   Where it ended, and the state there.
    stats          Numbers of steps, Jacobians and so on.

    `backward` and `forward` ask how the solution depends on what went in.
    """
    t: np.ndarray
    y: Arranged
    outputs: Arranged
    sensitivities: Sensitivities | None
    event_times: Parts
    ok: bool | np.ndarray
    error: str | None | list[str | None]
    stopped: bool | np.ndarray
    t_end: float | np.ndarray
    y_end: Arranged
    stats: dict
    _past: "Past" = field(repr=False, compare=False)

    def backward(self, y: Arranged = None, outputs: Arranged = None) -> Gradient:
        """Goes back through the steps of a solve with `record=True`, and returns the `Gradient` of a number, such as a misfit.

        `y` and `outputs` have the derivatives of that number by each saved value, arranged as in this solution; what does not count
        can be left out: `r.backward({"blood": r.y.blood - data})` for half the sum of squares. It costs about the same for one
        parameter and for a thousand, and can be asked for again with other weights. A solve that failed has NaN.
        """
        return self._past.backward(y, outputs)

    def forward(self, parameters: Arranged) -> Sensitivities:
        """How this solution changes if the parameters move with the given speeds: `r.forward({"ke": 1.0}).y.blood`. Those left out stay.
        Returns `y` and `outputs`, arranged as in this solution. This solves again, with one sensitivity."""
        return self._past.forward(parameters)

    def to_pandas(self):
        """A table with a row for each time and a column for each number in the state and the outputs. Many solves are one
        table, with the solve first in the index. An output with the name of a state gets "outputs." in front."""
        import pandas as pd

        many = np.ndim(self.ok) > 0
        named = lambda tree, whole: names_in(tree, 1 + many, "" if isinstance(tree, dict) else whole)
        columns = named(self.y, "y")
        for name, values in ({} if self.outputs is None else named(self.outputs, "outputs")).items():
            columns[f"outputs.{name}" if name in columns else name] = values
        index = pd.MultiIndex.from_product([range(np.size(self.ok)), self.t], names=["solve", "t"]) if many else pd.Index(self.t, name="t")
        return pd.DataFrame({name: values.ravel() for name, values in columns.items()}, index=index)
