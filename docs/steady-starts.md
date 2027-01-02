# Start at rest

Many experiments begin with something that has been left alone for a long time: cells before a drug is added, or a tank before a valve is turned. The model is then at rest: nothing changes any more. `steady` finds that state, and the solve begins there.

## Before something changes

Water runs into an upper tank, from there into a lower one, and out of it. At time 0, someone opens the lower tank further, so `k2` becomes 0.4. Before that, it was 0.1 for a long time:

```python
import numpy as np
from diffeqrust import Model, steady

def rhs(t, y, p):
    flow = p.k1 * y.upper
    return {"upper": p.inflow - flow, "lower": flow - p.k2 * y.lower}

model = Model(
    rhs,
    start={"upper": 0.0, "lower": 0.0},
    parameters={"inflow": 2.0, "k1": 1.0, "k2": 0.1},
)
t = np.linspace(0, 12, 5)

r = model.solve(t, {"k2": 0.4}, start=steady({"k2": 0.1}))
print(r.y.lower)
```

```text
[20.          9.51791326  6.36080977  5.40988428  5.12345894]
```

The lower tank begins with 20, which is what it holds at rest with `k2=0.1`, and falls towards 5.

- `steady({...})` names only what was different before. Everything else is as in the solve. `steady()` is for a model that was at rest with the same parameters.
- The model comes to rest from its own `start`. This matters if a total never changes, such as the amount of a substance that only changes its form.
- The `schedule` belongs to the solve, and nothing in it happens before. Events with a `when` can happen before too.

## Measure at rest

The other end can be at rest too. For what a model settles to, give infinity as the last time:

```python
r = model.solve([0, 2, np.inf], {"k2": 0.4})
print(r.y.lower)
```

```text
[0.         1.70671053 5.        ]
```

This works in `solve_many`, in an `Experiment` for measurements that were made at rest, and with derivatives. All events in the `schedule` happen first. If the model does not come to rest, the solve fails as below. It needs an implicit method, such as the default one, and an output with an `integral` has no value there.

## How long it may take

The model runs for `t_max`, which is 1,000,000 in the unit of time of your model. The steps soon become long, so that costs little. If something still changes over the last half of that time, by more than the tolerance, the solve fails and says what:

```python
from diffeqrust import SolveError

try:
    model.solve(t, start=steady({"k2": 0.0}))
except SolveError as error:
    print(error)
```

```text
the steady start did not come to rest by t_max = 1e+06: 'lower' still changes the most, at a rate of 2. A model that oscillates or keeps growing has no state of rest. If it is only slow, give a larger t_max
```

With `k2=0.0` the lower tank only fills. A model that swings for ever has no state of rest either. If yours is only slow, give it more time: `steady({...}, t_max=1e9)`.

Two limits:

- If equations depend on the time `t`, they see the times before the start.
- With a large `rtol`, such as 1e-4, a method can slowly damp a swing that should go on for ever, and then finds rest where there is none. The default tolerance is safer.

## Many solves and fits

Solves with the same state of rest find it once, and share it:

```python
r = model.solve_many(t, {"k2": np.array([0.2, 0.4, 0.8])}, start=steady({"k2": 0.1}))
print(r.y.lower[:, -1])
```

```text
[10.90717075  5.12345894  2.50118595]
```

In a fit, each `Experiment` takes it as its `start`, and the values can be names of unknowns, such as `steady({"k2": "k2_before"})`: [Fit a model to data](fitting.md).

## Derivatives

They are exact and count both ways in which a parameter matters: through the state at rest, and through the solve after it. `k1` and `inflow` act in both, and `k2` only after the start, as it was given for the time before:

```python
r = model.solve(t, {"k2": 0.4}, start=steady({"k2": 0.1}), sensitivities=["inflow", "k2"])
print("by inflow:", r.sensitivities.y.lower.inflow)
print("by k2:", r.sensitivities.y.lower.k2)
```

```text
by inflow: [10.          4.75895759  3.18038589  2.70492887  2.56172413]
by k2: [  0.         -22.28878428 -19.53061551 -15.84714181 -13.87847333]
```

With `record=True`, `r.backward` has the derivatives by what `steady` was given in `g.start`: [Derivatives](derivatives.md#one-number-by-many-parameters).
