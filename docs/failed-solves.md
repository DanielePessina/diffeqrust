# When a solve fails

`solve` raises a `SolveError`. Its message has the reason, and the time at which the solver stopped. This state grows without a limit, and reaches infinity at t = 1:

```python
import numpy as np
from diffeqrust import Model, SolveError

model = Model(lambda t, y, p: {"x": y.x**2}, start={"x": 1.0}, parameters={})
try:
    model.solve([0, 2])
except SolveError as error:
    print(error)
```

```text
no step was short enough: the solution may go to infinity or jump here, or the tolerance is too tight (at t = 0.999986)
```

`solve_many` raises nothing. The solves that fail have NaN in the results, and the same message in `r.error`:

```python
r = model.solve_many([0, 0.5, 2], start={"x": np.array([0.1, 1.0])})
print(r.ok)
print(r.y.x)
```

```text
[ True False]
[[0.1        0.10526327 0.12500042]
 [1.         2.00001347        nan]]
```

To see what went wrong, solve again up to just before the time in the message, and look for the state that grows, jumps or becomes negative.

## Reasons

The message begins with one of these:

| Message | Usual reason | Try |
|---|---|---|
| too many steps | a stiff model with an explicit method, or two events that keep causing each other | `BDF` |
| no step was short enough | the solution goes to infinity or jumps, or the tolerance is too tight | look at the state at the time where it stopped |
| became NaN or infinite | the equations gave NaN or infinity, such as the logarithm of a negative state | guard that expression: [below](#a-state-just-below-zero) |
| the matrix of the method is singular | the equations do not determine every state, for example two constraints that say the same | check that each state has its own rate or `constraint` |
| no state in which every constraint holds | no state near the start, or after an event, satisfies the constraints | a better first guess |
| the steady start did not come to rest | the model oscillates, keeps growing, or is slow | a larger `t_max`: [Start at rest](steady-starts.md) |
| takes more than half of the memory | `record=True` remembers every step | a larger `rtol`, fewer solves at once, or `sensitivities=` |

### A state just below zero

A tank that runs empty ends at zero. On the way, the solver tries values with a small error, such as -1e-10, and the square root of that is NaN. Say in the model what the rate is for an empty tank:

```python
import numpy as np
from diffeqrust import Model, safe_where

def rhs(t, y, p):
    outflow = safe_where(y.level > 0, p.k * np.sqrt(y.level), 0.0)
    return {"level": -outflow}

tank = Model(rhs, start={"level": 1.0}, parameters={"k": 1.0})
print(np.round(tank.solve([0, 1, 2, 3]).y.level, 6) + 0.0)
```

```text
[1.   0.25 0.   0.  ]
```

For a root or a power, `np.sqrt(np.maximum(y.level, 0))` does the same. The guard also suits others, such as `np.log(y.level)`.

## The numbers are there, but look wrong

| What you see | Usual reason | Try |
|---|---|---|
| a small state is jagged, or negative | it is below `atol` | a smaller `atol` for that state |
| an event at a given time is missing | it is at the last time in `t`, or later | one more time after it |
| an event is missing | the function crossed zero and came back within a part of a step | `max_step` |
| a short pulse in a rate is missing | it is written as a smooth formula, and a step went over it | `np.where`, where the solver stops, or `max_step` |
| results change with the tolerance | the errors of the steps add up | smaller `rtol` and `atol`, until they no longer change |

## Errors before the solve

- **"a model is written once for all values"**: the model has an `if`, `and`, `or` or `max` that depends on a state or a parameter. Use `np.where`, `&`, `|` and `np.maximum`.
- **A name that the model does not have**, or an option that the method does not have: the message names it.
- **A `constraint` with `Rosenbrock23`** or an explicit method: use another method, such as `BDF`.
