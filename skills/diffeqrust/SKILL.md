---
name: diffeqrust
description: Write, solve, fit and debug ODE and DAE models with the Python package diffeqrust. Covers which solver to take (BDF, Rodas5P, Tsit5, Auto and others), their options and tolerances, events and doses, constraints, batches, derivatives, parameter fits, JAX and PyTorch. Use when code imports diffeqrust, when the user wants to simulate or fit a model with it, when porting a model to it from SciPy, diffrax or Julia, or when one of its solves fails or looks wrong. Not for work on the solver's own source code.
---

# diffeqrust

You write the equations once as a Python function with NumPy. The package traces it with symbols, derives exact derivatives, compiles it, and solves it in Rust.

Read a reference when the task needs it:

| Task | Read |
|---|---|
| A method or an option other than the usual ones | [references/solvers.md](references/solvers.md) |
| Events, switches, constraints, outputs, a start at rest, large models | [references/models.md](references/models.md) |
| Derivatives, fits, PEtab, JAX, PyTorch | [references/derivatives.md](references/derivatives.md) |
| An error, NaN, or numbers that look wrong | [references/failures.md](references/failures.md) |

Do not guess an argument: what is not here is in the [guides](https://danielepessina.github.io/diffeqrust/python.html).

## A complete model

A drug is absorbed from the gut into the blood. `gut` and `blood` are names that this model chose, not names of the package.

```python
import numpy as np
from diffeqrust import BDF, Event, Model, add

def rhs(t, y, p):
    absorbed = p.ka * y.gut
    return {"gut": -absorbed, "blood": absorbed - p.ke * y.blood}

model = Model(
    rhs,
    start={"gut": 0.0, "blood": 0.0},
    parameters={"ka": 1.0, "ke": 0.1},
    events={"dose": Event(add("gut"))},
)
t = np.linspace(0, 48, 97)
plan = {"dose": [(0, 100), (24, 50)]}  # times and amounts
r = model.solve(t, {"ke": 0.2}, schedule=plan, solver=BDF(rtol=1e-8, atol=1e-10))
print(r.y.blood[-1])
```

```text
0.522828
```

Every solve returns a `Solution`: `r.t`, `r.y`, `r.outputs`, `r.event_times`, `r.stats`, and `r.to_pandas()`. Name only what differs from the usual values. A name that the model does not have is an error.

## Names or positions

Prefer names. Positions work too:

| | Names | One array | An array under a name |
|---|---|---|---|
| `start` | `{"gut": 0.0, "blood": 0.0}` | `np.zeros(2)` | `{"x": np.zeros(2)}` |
| in `rhs` | `y.gut`, `y["gut"]`, also `y[0]` | `y[0]`, `y[1]` | `y.x[0]` |
| `rhs` returns | a dictionary | a list or an array | `{"x": [...]}` |
| a dose | `add("gut")` | `add(0)` | `add("x[0]")` |
| result | `r.y.gut` | `r.y[:, 0]` | `r.y.x[:, 0]` |

The same model by position:

```python
by_position = Model(
    lambda t, y, p: [-p[0] * y[0], p[0] * y[0] - p[1] * y[1]],
    start=np.zeros(2),
    parameters=np.array([1.0, 0.2]),
    events={"dose": Event(add(0))},
)
print(by_position.solve(t, schedule=plan).y[-1, 1])
```

```text
0.522825
```

- A result with named states has no positions: `r.y.gut`, not `r.y[0]`.
- The axis of time comes before those of the state, and in `solve_many` the axis of solves comes first.

## Which solver

| Model | Take |
|---|---|
| Stiff, or not sure | `BDF()`, the default |
| Small and stiff, at a tight tolerance | `Rodas5P()` |
| Not stiff | `Tsit5()` |
| Stiff at times, or only for some parameters | `Auto()` |
| Has a `constraint` | `BDF()`. Never `Rosenbrock23`, `Tsit5`, `Dopri5` or `Bs3` |

To see whether a model is stiff, solve it with `BDF()` and `Tsit5()`. If `Tsit5` needs many times the steps in `r.stats["accepted"]`, or ends with "too many steps", it is stiff. Keep the other options at their defaults unless `r.stats` shows a reason.

## Which call

| Goal | Write |
|---|---|
| One solve | `model.solve(t, ...)` |
| Many parameters, starts or schedules, same times | `model.solve_many(t, {"ke": array})`, not a Python loop |
| Experiments with different times, or a fit | `model.simulator(experiments, unknown=[...])` |
| Every result by a few parameters | `sensitivities=["ke"]` |
| The gradient of one number by about 20 parameters or more | `record=True`, then `r.backward({...})` |
| A part of a JAX or PyTorch program | `model.to_jax()`, `model.to_torch()` |

## Rules for the equations

| Do not write | Write | Why |
|---|---|---|
| `if t < p.stop:`, `and`, `or`, `max` | `np.where`, `np.maximum` | `rhs` is called once, with symbols. The solver stops at the switch |
| `np.where(y.x > 0, np.log(y.x), 0.0)` | `safe_where(y.x > 0, np.log(y.x), 0.0)` | it only protects the formula, so the solver need not stop |
| `jnp.exp(...)`, `torch.exp(...)` | `np.exp(...)` | the equations are always NumPy, also for JAX and PyTorch |
| a dose as a narrow pulse in `rhs` | `Event(add("gut"))` and a `schedule` | a step can go over a pulse |
| `-0.1 * y.blood`, if 0.1 will vary | `-p.ke * y.blood` | a number in `rhs` is compiled in, a parameter is not |
| SciPy's interpolation of measured values | `np.interp(t, p.hours, p.measured)` | the solver stops at each point, and there are derivatives by the values |
| a loop over the elements of an array | one NumPy formula for the whole array | it compiles to one loop |
| `A @ y.c` with a sparse `A` | `sparse_dot(A, y.c)` | SciPy's product cannot be traced |

Join conditions with `&` and `|`, each in brackets: `np.where((t > 1) & (t < p.stop), p.rate, 0.0)`.

Build the `Model` once and solve it many times. Do not build it inside a loop or a loss function.

## Before you trust a result

1. Solve again with `rtol` and `atol` 100 times smaller, and compare. Do this once for each new model.
2. Set `atol` well below the smallest value that matters. The default is `1e-9`, too large for concentrations in mol/l: use `atol="auto"`, a number for each state such as `atol={"blood": 1e-15}`, or other units.
3. After `solve_many`, look at `r.ok` and `r.error`. A failed solve is NaN and raises nothing. `solve` raises `SolveError`.

```python
usual = model.solve(t, schedule=plan)
finer = model.solve(t, schedule=plan, solver=BDF(rtol=1e-8, atol=1e-11))
assert np.abs(usual.y.blood - finer.y.blood).max() < 1e-3

many = model.solve_many(t, {"ke": np.linspace(0.05, 0.5, 100)}, schedule=plan)
assert many.ok.all() and many.y.blood.shape == (100, 97)
```

## What it cannot do

Say so, and do not invent an argument for it:

- Constraints of index above 1, such as a pendulum with a rod of fixed length. Write it with the angle.
- Limits on a state, such as "never below zero". `constraint(a, b)` means that `a` equals `b`.
- Second derivatives, and solves on a GPU.
- Windows, and Macs with Intel processors.

There are no releases on PyPI yet. Install from GitHub, with Rust and a C compiler: [Install](https://danielepessina.github.io/diffeqrust/getting-started.html#install).

For a program in Rust: [Start with Rust](https://danielepessina.github.io/diffeqrust/rust.html).
