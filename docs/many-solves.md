# Many solves

One model, and many sets of parameters, starts or doses. `solve_many` shares the work among all cores.

The examples go on from the model in [Getting started](getting-started.md#a-first-model): `model`, `rhs`, `t` and `plan` are those from there.

## Parameters

Give an array where there was a number:

```python
r = model.solve_many(t, {"ke": np.linspace(0.05, 0.5, 1000)}, schedule=plan)
r.y.blood          # solves x times
r.ok               # which of them worked
```

One value serves all solves. If several parameters differ, give arrays of the same length: each solve takes one row of them.

## A start or doses for each solve

The start works in the same way. One dictionary as `schedule` serves all solves, and a list of them has one for each:

```python
doses = [50, 100, 200]
r = model.solve_many(t, start={"blood": np.array([0.0, 1.0, 2.0])}, schedule=[{"dose": [(0, dose)]} for dose in doses])
r.y.blood[:, -1]   # the last value of each
```

## Solves that fail

`solve` raises a `SolveError` if it fails. `solve_many` does not, because one bad solve should not lose the others. A failed solve has NaN in the results, False in `r.ok`, and its reason in `r.error`:

```python
good = r.y.blood[r.ok]
for i in np.flatnonzero(~r.ok):
    print(i, r.error[i])
```

What the reasons mean: [When a solve fails](failed-solves.md).

## Which way for which task

| I have | Use |
|---|---|
| many parameters or doses, and one row of times | `solve_many`, as above |
| experiments with different times, for a fit | a `Simulator`: [Fit a model to data](fitting.md) |
| a program in JAX | `jax.vmap`: [JAX and PyTorch](jax-and-pytorch.md) |

A single solve runs on one core.
