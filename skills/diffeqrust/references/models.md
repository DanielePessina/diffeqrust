# Parts of a model

The examples go on from each other.

```python
import numpy as np
from diffeqrust import Event, Model, add, constraint, integral, safe_where, sparse_dot, steady

def rhs(t, y, p):
    absorbed = p.ka * y.gut
    return {"gut": -absorbed, "blood": absorbed - p.ke * y.blood}

start = {"gut": 0.0, "blood": 0.0}
parameters = {"ka": 1.0, "ke": 0.1, "part": 0.5, "lag": 2.0, "volume": 30.0}
t = np.linspace(0, 48, 97)
```

## Events: a state jumps

| What happens | Write | In the `schedule` |
|---|---|---|
| a different amount each time | `Event(add("gut"))` | `[(0, 100), (24, 50)]` |
| always the same amount | `Event(add("gut", 50.0))` | `[0, 24]` |
| a part arrives, later | `Event(add("gut", fraction=lambda p: p.part), delay=lambda p: p.lag)` | times and amounts |
| any other change | `Event(lambda t, y, p: {"blood": 0.5 * y.blood})` | times |
| any other change, with an amount | `Event(lambda t, y, p, amount: {"gut": amount}, amount=True)` | times and amounts |
| at a threshold | `Event(add("gut", 50.0), when=lambda t, y, p: y.blood - 5.0, direction="down")` | nothing |
| only note the time | `Event(when=..., direction="up")` | nothing |
| end the solve | `Event(when=..., stop=True)` | nothing |

```python
model = Model(
    rhs,
    start,
    parameters,
    events={
        "dose": Event(add("gut", fraction=lambda p: p.part), delay=lambda p: p.lag),
        "low": Event(when=lambda t, y, p: y.blood - 5.0, direction="down"),
    },
)
r = model.solve(t, schedule={"dose": [(0, 100), (24, 50)]})
print("arrives at:", r.event_times.dose)
```

```text
arrives at: [ 2. 26.]
```

- `direction` is the one in which `when` crosses zero. Left out, both count.
- At the time of an event the result has the value after it, or with `at_events="before"` the one before.
- An event at the last time in `t` does not happen. Add a later time.
- A function that changes the state names only what changes. For a state that is an array it returns all of it.
- After `stop=True`, `r.t_end` and `r.y_end` say where it ended, and later saved values are NaN. The next solve can begin with them.

## Switches: a rate jumps

An infusion that runs for three hours. The solver stops at the switch:

```python
infused = Model(
    lambda t, y, p: {"blood": np.where(t < p.stop, p.rate, 0.0) - p.ke * y.blood},
    start={"blood": 0.0},
    parameters={"rate": 20.0, "stop": 3.0, "ke": 0.1},
)
print(infused.solve([0, 3, 24]).y.blood[1])
```

```text
51.836371
```

`safe_where` is for a choice that only keeps a formula from a value that it cannot take. The solver does not stop there:

```python
entropy = lambda t, y, p: {"x": -safe_where(y.x > 0, y.x * np.log(y.x), 0.0)}
assert Model(entropy, {"x": 0.5}, {}).solve([0, 1]).ok
```

## Rates from measured values

`np.interp` reads a table, with straight lines between its points. The solver stops at each point:

```python
logged = Model(
    lambda t, y, p: {"level": np.interp(t, p.hours, p.measured) - p.k * y.level},
    start={"level": 0.0},
    parameters={"hours": np.array([0.0, 6.0, 12.0, 24.0]), "measured": np.array([2.0, 8.0, 3.0, 3.0]), "k": 0.1},
)
print(logged.solve([0, 12, 24]).y.level)
```

```text
[ 0.         36.81340151 32.05215755]
```

- As parameters, the table can differ in each solve, and has derivatives by its values. One that never changes can be plain arrays.
- The points go up. Outside them, the first or the last value holds. For a value that jumps, use `np.where`.

## Outputs and integrals

What is measured, if it is not a state. A parameter that only `outputs` uses costs nothing in the solve:

```python
def outputs(t, y, p):
    concentration = y.blood / p.volume
    return {"concentration": concentration, "area": integral(concentration)}

measured = Model(rhs, start, parameters, outputs=outputs, events={"dose": Event(add("gut"))})
r = measured.solve(t, schedule={"dose": [(0, 100)]})
print(r.outputs.area[-1])
```

```text
33.027857
```

`integral` begins at 0 at the start of each solve and works only in `outputs`. If an equation or an event needs the area, make it a state with the rate `y.blood`.

## Constraints

For a state that follows from an equation at all times. Give `constraint(a, b)` in place of its rate:

```python
bound = Model(
    lambda t, y, p: {
        "total": -p.decay * y.free,
        "free": constraint(y.total, y.free + 2 * p.k * y.free**2),
    },
    start={"total": 10.0, "free": 1.0},  # free is a first guess
    parameters={"k": 0.5, "decay": 0.2},
)
print(bound.solve([0, 20]).y.free[0])
```

```text
2.701562
```

One constraint for each state without a rate, and together they must determine those states (index 1). Use `BDF`. For a strongly curved constraint with many rejected steps: `BDF(newton_tol=0.01)`.

## Start at rest

The solve begins where nothing changes any more. `steady` names what was different before, and the model comes to rest from its own `start`:

```python
turnover = Model(
    lambda t, y, p: {"x": p.made - p.lost * y.x}, start={"x": 0.0}, parameters={"made": 2.0, "lost": 0.1}
)
print(turnover.solve([0, 12], {"lost": 0.4}, start=steady({"lost": 0.1})).y.x[0])
```

```text
20.0
```

Do not solve for a long time by hand first: derivatives go through `steady`. To measure at rest at the end, make infinity the last time: `turnover.solve([0, np.inf])`. If it is only slow, give `t_max`, which is 1e6.

To get a derivative by a start value, compute the start from a parameter: `start=lambda p: {"gut": p.first, "blood": 0.0}`.

## Large models

Arrays under one name, and NumPy formulas for whole arrays. Dictionaries can hold dictionaries, as in `y.wall.surface`.

```python
from scipy import sparse

A = sparse.diags_array([1.0, -2.0, 1.0], offsets=[-1, 0, 1], shape=(1000, 1000)).tocsr()
first = np.zeros(1000)
first[:100] = 1.0
spread = Model(lambda t, y, p: {"c": p.d * sparse_dot(A, y.c)}, start={"c": first}, parameters={"d": 50.0})
assert spread.solve([0, 50, 100]).y.c.shape == (3, 1000)
```

- The Jacobian and its sparsity are found for you. Do not pass them.
- A warning that names a line means that its formula did not become a loop. It still works, but compiles slowly.
- Compiled models stay in memory. `Model(..., compilation_cache="compiled")` also keeps them in that folder for the next session. Delete the folder to remove them.
- `DIFFEQRUST_THREADS=4`, set before Python starts, limits the cores that `solve_many` uses. One solve runs on one core.

## Equations that exist already

| You have | Use |
|---|---|
| a function that cannot be traced, such as compiled code | `Model.from_function(f, start=array)` with `f(t, y)`. Slow, no derivatives |
| C code | `Model.from_c("model.c", start, parameters)` |
| SBML or PEtab files | [derivatives.md](derivatives.md#data-and-files) |

More: [Events](https://danielepessina.github.io/diffeqrust/discontinuities.html), [Constraints](https://danielepessina.github.io/diffeqrust/constraints.html), [Start at rest](https://danielepessina.github.io/diffeqrust/steady-starts.html), [Large models](https://danielepessina.github.io/diffeqrust/large-models.html), [The Python package](https://danielepessina.github.io/diffeqrust/python.html).
