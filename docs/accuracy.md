# Check the accuracy

To see how accurate a solve is, solve the model again with smaller tolerances and compare. Do this once for each new model. The tolerances are `rtol` and `atol`.

## Solve again with smaller tolerances

This is the model of [the first page](getting-started.md#a-first-model): water runs from an upper tank into a lower one, and out of it. The first solve has the default tolerances, and the second has tolerances that are 100 times smaller:

```python
import numpy as np
from diffeqrust import BDF, Event, Model, add

def rhs(t, y, p):
    flow = p.k1 * y.upper
    return {"upper": -flow, "lower": flow - p.k2 * y.lower}

model = Model(
    rhs,
    start={"upper": 0.0, "lower": 0.0},
    parameters={"k1": 1.0, "k2": 0.1},
    events={"pour": Event(add("upper"))},
)
t = np.linspace(0, 48, 97)
plan = {"pour": [(0, 100), (24, 50)]}

usual = model.solve(t, schedule=plan)  # rtol=1e-6, atol=1e-9
finer = model.solve(t, schedule=plan, solver=BDF(rtol=1e-8, atol=1e-11))
print(f"largest difference: {np.abs(usual.y.lower - finer.y.lower).max():.1e}")
```

```text
largest difference: 5.9e-05
```

The second solve is much closer to the true solution, so the difference is about the error of the first one. Here it is about a millionth of the amounts in the tank. If it is too large for you, keep the smaller tolerances and compare again.

## What the tolerances mean

The solver estimates the error of each step, and keeps it below `atol + rtol * |y|`, where `y` is the value of the state.

| | What it limits | Default |
|---|---|---|
| `rtol` | the error relative to the state. `1e-6` asks for about six correct digits in a step | `1e-6` |
| `atol` | the error of a state that is close to zero, where a relative error means little | `1e-9` |

With several states, the limit holds for their root mean square, so the error of one state can be somewhat larger.

The errors of all steps add up, so the error at the end of a solve is usually larger than the tolerance. How much larger depends on the model: with `BDF` at `rtol=1e-6`, the largest error was less than 100 times as large on 9 of 17 models that we [timed](timings.md), and far larger on models that magnify small errors, such as the paths of stars. More measurements: [Error control](error-control.md).

## Choose `atol` for small states

Set `atol` well below the smallest value that you care about, since the solver ignores digits below it. If a state is around `1e-9` itself, for example because it is a concentration in mol/l, the default is too large. `atol` can differ by state, and states that it does not name keep the default:

```python
model.solve(t, schedule=plan, solver=BDF(atol={"lower": 1e-15}))
```

If you do not know how large your states get, let the solver find out:

```python
model.solve(t, schedule=plan, solver=BDF(atol="auto"))
```

Each state then gets its own `atol`: a thousandth of `rtol` times the largest value that the state has had so far. This suits models whose states differ by many orders of magnitude, such as the concentrations in a reaction network. It can take more steps than the default, since the small states now count as well.

- A state that falls far below its own peak is accurate relative to the peak. With `rtol=1e-6`, digits below a billionth of the peak are ignored.
- A state that never gets above `1e-9` counts as one of that size, so the smallest `atol` at `rtol=1e-6` is `1e-18`. For smaller states, give numbers.
- `rtol` has to be above 0.

Another way is to write the model in units in which its states are around 1, such as nmol/l.

## The times that you save

The times in `t` say where you want to see the result. They do not change the steps of the solver, so the accuracy is the same for 10 times and for 1,000.

If a solve fails or looks wrong: [When a solve fails](failed-solves.md).
