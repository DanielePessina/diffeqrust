# When a solve fails or looks wrong

`solve` raises `SolveError`, with the reason and the time. `solve_many` and `simulator` raise nothing: they give NaN, and the reasons are in `r.error` and `sim.errors`.

First solve again up to just before the time in the message, and look for a state that grows, jumps or becomes negative:

```python
import numpy as np
from diffeqrust import Model, SolveError

model = Model(lambda t, y, p: {"x": y.x**2}, start={"x": 1.0}, parameters={})
try:
    model.solve([0, 2])
except SolveError as error:
    assert "no step was short enough" in str(error)
print(model.solve([0, 0.9, 0.99]).y.x.round(1))
```

```text
[ 1. 10. 100.]
```

## Messages

| Message | Usual reason | Do |
|---|---|---|
| too many steps | stiff model with an explicit method, or two events that cause each other | `BDF()`. Do not raise `max_steps` first |
| no step was short enough | the solution goes to infinity or jumps, or the tolerance is too tight | look at the state there. Do not loosen `rtol` first |
| became NaN or infinite | a logarithm, root or division outside its range | `safe_where` around that formula |
| the matrix of the method is singular | the equations do not determine every state | one rate or `constraint` for each state, none twice |
| no state in which every constraint holds | the first guess is far off, or there is no solution | a better guess in `start` |
| the steady start did not come to rest | it oscillates, keeps growing, or is slow | only if slow: `steady({...}, t_max=1e9)` |
| takes more than half of the memory | `record=True` with many steps or solves | fewer solves at once, a larger `rtol`, or `sensitivities=` |
| a model is written once for all values | `if`, `and`, `or` or `max` on a state, the time or a parameter | `np.where`, `np.maximum`, and `&` in place of `and` |
| the model has no state, no parameter | a wrong name | the message says which |

## Numbers that look wrong

| Sign | Usual reason | Do |
|---|---|---|
| a small state is jagged or negative | it is below `atol` | a smaller `atol` for it, or `atol="auto"`. Do not clip it in `rhs` |
| the last dose is missing | it is at the last time in `t` | one later time in `t` |
| an event is missing | `when` crossed zero and came back within one step | `max_step` |
| a pulse is missing | a smooth formula that a step went over | `np.where`, or an `Event` |
| the result changes with the tolerance | errors of the steps add up | smaller `rtol` and `atol`, until it does not |
| a fit stops early | the gradient is too inexact | a smaller `rtol` |

## It is slow

1. Is the first solve slow and the next one fast? Then it is compiling. Build the `Model` once, and make numbers that vary parameters.
2. Is there a Python loop over `solve`? Use `solve_many` or a `simulator`.
3. Is there a warning about a formula that did not become a loop? Write it for the whole array.
4. Then compare methods, at equal error: [solvers.md](solvers.md).

More: [When a solve fails](https://danielepessina.github.io/diffeqrust/failed-solves.html).
