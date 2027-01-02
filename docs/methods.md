# Choose a method

**Start with BDF.** It is the default in Python, and suits [stiff](glossary.md#stiff) models of any size. A model is stiff if some parts of it change much faster than others, such as a fast reaction next to a slow one. [Explicit](glossary.md#explicit) methods can solve these models too, but they need very many small steps, even where the solution is smooth.

| Your model | Try | Because |
|---|---|---|
| Stiff, or you are not sure | `BDF` | it was the fastest on most stiff models that we timed, small and large |
| Small and stiff, at a tight tolerance | `Rodas5P` | it has no iterations in a step, and was as fast as `BDF` there |
| Not stiff | `Tsit5` | a step only evaluates the equations, so it costs little |
| Sometimes stiff, or many different ones | `Auto` | it begins with `Tsit5`, and goes on with `BDF` if the model is stiff |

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

## Let the solver decide

`Auto` begins with `Tsit5` and watches its steps. If the model turns out to be stiff, it goes on with `BDF` from there, and stays with it until the end. `stats["stiff_from"]` is the time of that change, or `None`:

```python
from diffeqrust import Auto

for rate in (1.0, 1000.0):
    r = model.solve([0, 10], {"rate": rate}, solver=Auto())
    print(rate, r.stats["stiff_from"] is not None)
```

```text
1.0 False
1000.0 True
```

In a batch, each solve decides for itself. This helps in a fit too, where some parameters make a model stiff and others do not.

You can choose both methods: `Auto(rtol=1e-8, nonstiff=Dopri5, stiff=Rodas5P)`. The tolerances belong to `Auto`. A method with options of its own is an object, as in `Auto(stiff=BDF(max_order=6))`.

Derivatives, and models with a `constraint` or a mass matrix, get the stiff method from the start. So `Auto` makes no difference for a gradient.

## Models with constraints

If an equation has to hold at every time, written with [`constraint`](constraints.md), take `BDF`. All [implicit](glossary.md#implicit) methods except `Rosenbrock23` solve such models too. The explicit ones, `Tsit5`, `Dopri5` and `Bs3`, cannot.

## What to do next

- Set the tolerances, and see how large the error is: [Check the accuracy](accuracy.md).
- See all 19 methods and their options: [All methods](all-methods.md).
