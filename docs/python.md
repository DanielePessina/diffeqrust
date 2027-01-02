# The Python package

What the package can do, part by part. New here? Begin with [Install and first model](getting-started.md).

The examples on this page use this model:

```python
import numpy as np
from diffeqrust import Event, Model, add

def rhs(t, y, p):
    flow = p.k1 * y.upper
    return {"upper": -flow, "lower": flow - p.k2 * y.lower}

start = {"upper": 0.0, "lower": 0.0}
parameters = {"k1": 1.0, "k2": 0.1, "half": 5.0, "limit": 30.0}
events = {"pour": Event(add("upper"))}
model = Model(rhs, start, parameters, events=events)
t = np.linspace(0, 48, 97)
plan = {"pour": [(0, 100), (24, 50)]}
```

## A model

A model has equations, a start and parameters, and if you like events and outputs:

| | |
|---|---|
| `rhs(t, y, p)` | returns the rate of change of each state |
| `start`, `parameters` | the names, and the usual values |
| `events` | what jumps, and when: [Events and discontinuities](discontinuities.md) |
| `outputs(t, y, p)` | what follows from the states: [Outputs](#outputs) |

The package calls these functions once, with symbols, derives exact derivatives, and compiles the equations in memory. The exact rules: [Models from Python](models-from-python.md). Models can also come [from files](fitting.md#from-files-and-tables), which then have the names and the values too.

## Solve

`model.solve(t, ...)` solves once and returns a `Solution`. `model.solve_many` takes the same arguments, with arrays for many solves: [Many solves](many-solves.md).

| Argument | |
|---|---|
| `t` | the times to save. The solve starts at the first one, unless `t0` says otherwise. Infinity as the last one: [at rest](steady-starts.md#measure-at-rest) |
| `parameters`, `start` | values that differ from the usual ones, by name. Or `start=steady({...}, t_max=1e6)`: [Start at rest](steady-starts.md) |
| `t0` | when it starts, if that is before the first saved time |
| `schedule` | for each event without `when`, its times and amounts: [Events and discontinuities](discontinuities.md) |
| `solver` | the method with its tolerances: [The solver](#the-solver) |
| `sensitivities` | names of parameters, or `True` for all: [Derivatives](#derivatives) |
| `record` | `True` remembers every step, for `r.backward` |
| `at_events` | whether a result at the time of an event is the one `"after"` it, as usual, or `"before"` |

```python
r = model.solve(t, {"k2": 0.2}, schedule=plan)
r = model.solve(t, start={"lower": 10.0})
r = model.solve([1.0, 4.0, 12.0], t0=0.0, schedule=plan)
```

## Results

Every solve gives a `Solution`, whether it is one solve or thousands.

| | |
|---|---|
| `r.t` | the times |
| `r.y.lower` | a state at these times. `r.y["lower"]` is the same, for a name in a variable |
| `r.outputs.signal` | what follows from the states, see below |
| `r.sensitivities` | how both change with the parameters, if asked for |
| `r.event_times.pour` | when each event happened |
| `r.ok`, `r.error` | whether the solve worked, and if not, why |
| `r.stopped` | whether an event ended the solve |
| `r.t_end`, `r.y_end` | where it ended, and the state there. A next solve can start with them |
| `r.stats` | a dictionary: `accepted` and `rejected` steps, `evals` of the equations, `jacobians`, `factorisations`, `products`, and `condition_changes`: how often an `np.where` or a comparison in the model changed side. With `Auto` also `stiff_from`: since when its stiff method was used, or `None`, and NaN in a batch |
| `r.to_pandas()` | a table with a row for each time. Needs pandas |

At the time of an event, the results hold the value just **after** it. `at_events="before"` gives the one before.

Thousands of solves in one call: [Many solves](many-solves.md).

## The solver

The method and its tolerances are one object:

```python
from diffeqrust import BDF, Rodas5P

model.solve(t, solver=BDF(rtol=1e-8, atol=1e-10))
model.solve(t, solver=Rodas5P())
```

Without `solver`, it is `BDF(rtol=1e-6, atol=1e-9)`. Which method to take: [Choose a method](methods.md). All methods and their options: [All methods](all-methods.md).

## Outputs

What an instrument measures is often not a state. `outputs` says what follows from the states:

```python
def outputs(t, y, p):
    return {"signal": y.lower / (p.half + y.lower)}

model = Model(rhs, start, parameters, outputs=outputs, events=events)
r = model.solve(t, schedule=plan)
r.outputs.signal
```

Parameters that only `outputs` uses, such as a scale, cost nothing in the solve.

### Integrals

`integral(rate)` in `outputs` adds up a rate over time, from the start of the solve to each saved time:

```python
from diffeqrust import integral

def outputs(t, y, p):
    area = integral(y.lower)
    return {
        "area": area,  # under the curve of lower
        "average": area / 48,  # an ordinary number, to go on with
        # how long lower was above a limit
        "above": integral(np.where(y.lower > p.limit, 1.0, 0.0)),
    }

model = Model(rhs, start, parameters, outputs=outputs, events=events)
r = model.solve(t, start={"upper": 100.0}, sensitivities=["k2"])
r.outputs.area[-1]  # the whole area
r.outputs.area[24] - r.outputs.area[12]  # between two saved times
r.sensitivities.outputs.area.k2
```

- The solver finds an integral together with the states, to the same tolerances. It is one more state inside, which `y` does not show. So it does not depend on how many times you save.
- It is 0 at the start of every solve, also if you go on from `r.y_end`.
- The solver stops where an `np.where` inside an integral changes, so the time above a limit is exact. It does not for one outside.
- All derivatives work, also if a limit or the time of an event moves.
- It is only for `outputs`. If an equation or an event needs the area, write a state for it: `"area": y.lower`. The same goes for models from `Model.from_function`, which have no `outputs`, and from `Model.from_c`.

## Derivatives

| | |
|---|---|
| `model.solve(..., sensitivities=["k2"])` | the derivatives of all results by some parameters, in `r.sensitivities`. `True` is for all parameters |
| `model.solve(..., record=True)`, then `r.backward({"lower": w})` | the gradient of one number by everything, in `g.parameters`, `g.start` and `g.schedule` |
| `r.forward({"k2": 1.0})` | how the results change in one direction |

How to use them: [Derivatives](derivatives.md).

## More in a model

| | |
|---|---|
| `constraint(a, b)` | in place of a rate, for a state that follows from an equation. `a` equals `b` at all times; it is not a limit such as `a >= b`: [Constraints](constraints.md) |
| `np.where(condition, a, b)` | a choice, where the solver stops: [Rates that switch](discontinuities.md#rates-that-switch) |
| `np.interp(t, hours, measured)` | a table of measured values: [Rates from measured values](discontinuities.md#rates-from-measured-values) |
| `safe_where(condition, a, b)` | a choice that protects a formula, where it does not stop |
| `sparse_dot(A, y.c)` | `A @ y.c` for a sparse matrix of SciPy: [Large models](large-models.md#write-whole-arrays) |
| `Model(..., compile="quick")` | one formula for each state in place of [loops](loops.md), compiled quickly. With `"optimized"`, compiled for longer. Keep the default unless you have timed your model |
| `Model(..., compilation_cache="compiled")` | keeps the compiled code in this folder for the next session: [Compile once](large-models.md#compile-once). `Model.from_c` and `petab.read` have it too |

## Models from other code

**Functions that cannot be traced,** such as compiled code. Each evaluation is then a call to Python, and there are no derivatives:

```python
def f(t, y):
    return [y[1], -y[0]]

model = Model.from_function(
    f, start=np.array([1.0, 0.0]), jacobian=None, pattern=None, mass=None
)
```

`f(t, y)` gets and returns an array, or is the address of a compiled function.

**Equations in C.** For models that somebody already has in C. Only the equations are in the file:

```c
void rhs(double t, const double *y, const double *p, double *dy) {
    dy[0] = -p[0] * y[0];
    dy[1] = p[0] * y[0] - p[1] * y[1];
}
```

```python
in_c = Model.from_c(
    "model.c",
    start={"upper": 10.0, "lower": 0.0},
    parameters={"k1": 1.0, "k2": 0.2},
    events={"pour": Event(add("upper"))},
    outputs=lambda t, y, p: {"level": y.lower / 5.0},
)
```

- `y` and `p` have the numbers in the order of `start` and `parameters`. The rest is as in every model: events, outputs, `solve_many`.
- It is compiled each time the model is made, with `clang` or `cc`. With `compilation_cache="compiled"`, it is saved in that folder and compiled once. `CC` in the environment names another compiler, also with options: `CC="gcc -ffast-math"`. Functions such as `exp` and `sqrt` do not set `errno`.
- The file can also have `jacobian`, `param_jac` and `by_time`, of the same form. They write df/dy, df/dp and df/dt, matrices column after column. Without `jacobian` the solver takes differences. Gradients need the first two, and a method other than the Rosenbrock ones, such as `BDF`.
- For a large model, `pattern` is a sparse matrix that says which entries `jacobian` writes, and `parameter_pattern` does the same for `param_jac`.
- `constraints=["free"]` names states without a rate. What `rhs` writes for them has to be zero.
