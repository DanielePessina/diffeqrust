# Many solves

`solve_many` solves one model for many parameters, starts or schedules in one call, and shares the work among all cores.

## Many parameters

Water runs from an upper tank into a lower one, and out of it. Give an array where there was a number, here 1,000 values of `k2`:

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

r = model.solve_many(t, {"k2": np.linspace(0.05, 0.5, 1000)}, schedule=plan)
print(r.y.lower.shape)  # solves x times
print("at the end, for the smallest and largest k2:", r.y.lower[[0, -1], -1])
```

```text
(1000, 97)
at the end, for the smallest and largest k2: [2.54015851e+01 6.14429256e-04]
```

`k1` was not named, so all solves use its usual value. If several parameters differ, give arrays of the same length: the first solve takes the first value of each, and so on.

## A start or schedule for each solve

The start takes arrays in the same way. One schedule serves all solves, and a list of schedules has one for each:

```python
r = model.solve_many(t, start={"lower": np.array([0.0, 1.0, 2.0])},
                     schedule=[{"pour": [(0, pour)]} for pour in (50, 100, 200)])
print("at the end:", r.y.lower[:, -1])
```

```text
at the end: [0.45721317 0.92264823 1.84529606]
```

## Solves that fail

`solve` raises an error if it fails. `solve_many` goes on with the other solves. A failed solve has NaN in the results, False in `r.ok`, and the reason in `r.error`. This state grows without a limit, and for the second start it reaches infinity before the last time:

```python
growing = Model(lambda t, y, p: {"x": y.x**2}, start={"x": 1.0}, parameters={})
r = growing.solve_many([0, 0.5, 2], start={"x": np.array([0.1, 1.0])})
print(r.ok)
print("that worked:", r.y.x[r.ok])
```

```text
[ True False]
that worked: [[0.1        0.10526327 0.12500042]]
```

What the reasons mean: [When a solve fails](failed-solves.md).

## Use fewer cores

On a shared computer, set the variable `DIFFEQRUST_THREADS` before Python starts:

```sh
DIFFEQRUST_THREADS=4 python many.py
```

## Other ways to many solves

| I have | Use |
|---|---|
| many parameters, starts or schedules, and one row of times | `solve_many` |
| experiments with different times, for a fit | a `Simulator`: [Fit a model to data](fitting.md) |
| a program in JAX | `jax.vmap`: [JAX and PyTorch](jax-and-pytorch.md) |
