# Choose a method

**Start with BDF.** It is the default in Python, and suits [stiff](glossary.md#stiff) models of any size. A model is stiff if some parts of it change much faster than others, such as a fast reaction next to a slow one. [Explicit](glossary.md#explicit) methods can solve these models too, but they need very many small steps, even where the solution is smooth.

| Your model | Try | Because |
|---|---|---|
| Stiff, or you are not sure | `BDF` | it was the fastest on most stiff models that we timed, small and large |
| Small and stiff, at a tight tolerance | `Rodas5P` | it has no iterations in a step, and was as fast as `BDF` there |
| Not stiff | `Tsit5` | a step only evaluates the equations, so it costs little |

If speed matters, time two or three methods on your model. Compare their errors too, since the same tolerance gives a different error with each method. [Timings](timings.md) has the times of five methods on 17 models.

## Is my model stiff?

Solve it with `BDF` and with `Tsit5`. In a stiff model, `Tsit5` needs many times as many steps. Here `fast` follows `slow` within about a millisecond, while `slow` takes seconds to change:

```python
from diffeqrust import BDF, Model, Tsit5

def rhs(t, y, p):
    return {"slow": -y.slow, "fast": p.rate * (y.slow - y.fast)}

model = Model(rhs, start={"slow": 1.0, "fast": 0.0}, parameters={"rate": 1000.0})
for solver in (BDF(), Tsit5()):
    r = model.solve([0, 10], solver=solver)
    print(type(solver).__name__, r.stats["accepted"], "steps")
```

```text
BDF 218 steps
Tsit5 2887 steps
```

If `Tsit5` ends with "too many steps", the model is stiff too.

## Models with constraints

If an equation has to hold at every time, written with [`balance`](constraints.md), take `BDF`. All [implicit](glossary.md#implicit) methods except `Rosenbrock23` solve such models too. The explicit ones, `Tsit5`, `Dopri5` and `Bs3`, cannot.

## What to do next

- Set the tolerances, and see how large the error is: [Check the accuracy](accuracy.md).
- See all 19 methods and their options: [All methods](all-methods.md).
