# Install and first model

Install the package and solve a first model. You write the equations as a Python function, and need no Rust.

## Install

In a project of [uv](https://docs.astral.sh/uv/), or with pip:

```sh uv
uv add "diffeqrust @ git+https://github.com/DanielePessina/diffeqrust#subdirectory=python"
```

```sh pip
pip install "diffeqrust @ git+https://github.com/DanielePessina/diffeqrust#subdirectory=python"
```

This compiles the solver on your computer, which takes about a minute the first time. It needs:

- **Rust 1.101** or later, from [rustup](https://rustup.rs).
- **Clang**, or another C compiler, which Rust uses to put the library together. On a Mac: `xcode-select --install`.
- **Python 3.11 or later**.

It works on macOS 15 or later with Apple silicon, and on Linux. Windows and Macs with Intel processors are not supported.

To get a newer version: `uv lock --upgrade-package diffeqrust`, then `uv sync`.

### Extra packages

Some parts need more packages. Name them in brackets, as in `"diffeqrust[jax] @ git+..."`:

| | For |
|---|---|
| `[jax]` | [JAX](jax-and-pytorch.md#in-jax) |
| `[torch]` | [PyTorch](jax-and-pytorch.md#in-pytorch) |
| `[petab]` | [files in SBML and PEtab](fitting.md#from-files-and-tables). Needs Python 3.12 |

## A first model

Water runs from an upper tank into a lower one, and out of it. You pour 100 litres into the upper tank at the start, and 50 litres after 24 hours. `k1` and `k2` say how fast the two tanks empty, per hour. Put this in a file `first.py`, and start it with `uv run first.py`, or with `python first.py` if you used pip:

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
r = model.solve(t, schedule=plan)

print("hours:", r.t[::24])
print("lower:", r.y.lower[::24])
```

It prints:

```text
hours: [ 0. 12. 24. 36. 48.]
lower: [ 0.         33.46534082 10.07977253 19.7686396   5.95430171]
```

- `rhs` returns the rate of change of each state. `y` has the states, `p` the parameters.
- `start` and `parameters` give the names and the usual values.
- The event adds to `upper`. The `schedule` says when and how much, and each solve can have its own.

The first solve of a new model takes longer, because the equations are compiled. The compiled model is kept on disk.

## Read the result

- `r.y.lower` has the litres in the lower tank at each time in `t`, here every half hour. `r.t` has the times.
- At the time of a pour, the results hold the value just **after** it.
- `r.to_pandas()` makes a table with a row for each time. It needs pandas.

All parts of a result: [Results](python.md#results).

## Change something

Name only what differs. The rest keeps its usual value, and a name that the model does not have is an error.

```python
faster = model.solve(t, {"k2": 0.2}, schedule=plan)
print("at the end, if the lower tank empties twice as fast:", faster.y.lower[-1])
```

```text
at the end, if the lower tank empties twice as fast: 0.5228255384024751
```

For your own model, change `rhs`, `start` and `parameters`. Write the equations with NumPy, and use `np.where` in place of `if`.

## Before you use the numbers

Solve each new model twice, the second time with smaller tolerances, and compare the results: [Check the accuracy](accuracy.md).

## Where to go next

| I want to | Read |
|---|---|
| Know which method to take | [Choose a method](methods.md) |
| Know how accurate a result is | [Check the accuracy](accuracy.md) |
| Copy a complete program that is close to mine | [Examples](examples.md) |
| Let something jump at a given time, or at a threshold | [Events and discontinuities](discontinuities.md) |
| Solve one model for many parameters or starts | [Many solves](many-solves.md) |
| Compute a concentration, a signal or an area under a curve | [Outputs](python.md#outputs) |
| Fit parameters to measurements | [Fit a model to data](fitting.md) |
| Keep an equation true at all times | [Constraints](constraints.md) |
| Write a model with thousands of states | [Large models](large-models.md) |
| Know how a result changes with a parameter | [Derivatives](derivatives.md) |
| Use a solve inside JAX or PyTorch | [JAX and PyTorch](jax-and-pytorch.md) |
| Find out why a solve fails | [When a solve fails](failed-solves.md) |
| Look up a part of the package | [The Python package](python.md) |

## Install for an older processor

On Linux with an x86-64 processor, the solver is built for the computer on which you install it. To run it on an older one too, such as on a cluster with different computers, build it for all of them. It is then several times slower:

```sh
RUSTFLAGS="-C target-cpu=x86-64" uv add "diffeqrust @ git+https://github.com/DanielePessina/diffeqrust#subdirectory=python"
```

## Versions

There are no releases yet, and names can change until there is one.

Equations cannot contain `np.interp` or other tables of measured values. [`Model.from_function`](python.md#models-from-other-code) solves models with them, without derivatives.

## Future plans

- Releases on PyPI
- A solver that changes between methods by itself
- Starts in a steady state
- Automatic absolute tolerances
- More of PEtab, the format for fitting problems
- Tables of measured values in the equations
- States kept at or above zero
- Results as xarray
- Later: ready-made infusions and second derivatives
