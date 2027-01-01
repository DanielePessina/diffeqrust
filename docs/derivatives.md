# Derivatives

A derivative says how much a result changes if a parameter changes. The package computes derivatives from exact formulas, with every method. They include the effect of events, delays, switches and constraints.

To fit a model to data, you do not need to compute them yourself: [Fit a model to data](fitting.md) and [JAX and PyTorch](jax-and-pytorch.md) do it for you.

Use `sensitivities` for the derivatives of every result by a few parameters, and `backward` for the gradient of one number, such as a misfit, by many parameters.

## Every result by a few parameters

Name the parameters in `sensitivities`, or write `True` for all of them:

```python
import numpy as np
from diffeqrust import Event, Model, add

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

r = model.solve(t, schedule=plan, sensitivities=["k2"])
print("lower at the end:", r.y.lower[-1])
print("its derivative by k2:", r.sensitivities.y.lower.k2[-1])
```

```text
lower at the end: 5.954301572979006
its derivative by k2: -158.2333859562537
```

`r.sensitivities.y.lower.k2` has a value for each time in `t`. At the end it is about -158, so if `k2` grows by 0.001, the amount in the lower tank falls by about 0.16.

If the model has [outputs](python.md#outputs), their derivatives are in `r.sensitivities.outputs`.

## By a start value

Derivatives are by parameters. To get one by a start value, make that value a parameter and compute the start from it:

```python
from_first = Model(
    rhs,
    start=lambda p: {"upper": 0.0, "lower": p.first},
    parameters={"k1": 1.0, "k2": 0.1, "first": 2.0},
)
r = from_first.solve([0, 5], sensitivities=["first"])
print(r.sensitivities.y.lower.first)
```

```text
[1.         0.60653128]
```

## One number by many parameters

`sensitivities` costs more with every parameter. If you need the gradient of one number, the solver can go backwards through its steps, which costs about the same for ten parameters as for ten thousand. Try it from about 20 parameters on.

First solve with `record=True`, so that the solver remembers its steps. Then give `backward` the derivative of your number by each saved state. Here the number is the sum of squares between the solution and some data, divided by two, so its derivative is the difference between both:

```python
data = model.solve(t, schedule=plan).y.lower  # made up, with k2 = 0.1

r = model.solve(t, {"k2": 0.2}, schedule=plan, record=True)
off = r.y.lower - data
print("misfit:", off @ off / 2)

g = r.backward({"lower": off})
print("by k2:", g.parameters.k2)
print("by the two pours:", g.schedule.pour[:, 1])
```

```text
misfit: 11564.691023365616
by k2: 130293.80675023931
by the two pours: [-164.85766583 -138.14740231]
```

- `g.parameters`, `g.start` and `g.schedule` have the derivatives by each parameter, each start value, and the times and amounts in the schedule. `g.schedule.pour` has the same rows as the schedule: a time and an amount. With a [start at rest](steady-starts.md), `g.start` is by the parameters given to `steady`.
- If your number uses outputs, write `r.backward(outputs={"signal": off})`.
- `record` needs memory for every step, and the solve takes longer, as its steps have to [suit the derivatives too](sensitivities.md#the-steps-of-a-recorded-solve). `check_gradient=False` leaves that out: [when you can](fitting.md#without-the-gradient-check). It works in `solve_many` as well.

## In one direction

`r.forward` says how the results change if the parameters move together in some direction. It solves once more, and does not need `record`:

```python
r = model.solve(t, schedule=plan)
moved = r.forward({"k1": 1.0, "k2": 0.1})
print("change of lower at the end:", moved.y.lower[-1])
```

```text
change of lower at the end: -16.484925396699115
```

This is a rate of change. If `k1` grows by 0.001 and `k2` by 0.0001, the amount in the lower tank falls by about 0.016.

## Names in the literature

| Here | Literature | JAX |
|---|---|---|
| `sensitivities=` | forward sensitivities | `jacfwd` |
| `r.forward` | a sensitivity along a direction | `jvp` |
| `r.backward` | adjoint sensitivities | `vjp`, `grad` |

In PyTorch, `backward` means the same as here. `forward` means running the model there, which is `solve` here.

How the derivatives are computed, and how accurate they are: [Sensitivities](sensitivities.md).
