# Getting started

Install the package, solve a first model, and check how far its numbers can be trusted. You write the equations as a Python function. You do not need to know Rust, the language of the solver.

## Install

In a project of [uv](https://docs.astral.sh/uv/):

```sh
uv add "diffeqrust @ git+https://github.com/DanielePessina/diffeqrust#subdirectory=python"
```

With pip: `pip install "diffeqrust @ git+https://github.com/DanielePessina/diffeqrust#subdirectory=python"`.

This compiles the solver on your computer, which takes about a minute the first time. It needs:

- **Rust 1.101**, from [rustup](https://rustup.rs). We test with this version; older ones are not tried.
- **Clang**, or another C compiler, which Rust uses to put the library together. On a Mac: `xcode-select --install`.
- **Python 3.11 or later**.

| System | |
|---|---|
| macOS 15 or later, Apple silicon | works, and is tested |
| Linux, arm64 | should build, but is not tested |
| Linux, x86-64 | works, and is tested. See [below](#linux-on-x86-64) for processors from before about 2013, and for several computers |
| Intel Macs, Windows | no |

For a newer version: `uv lock --upgrade-package diffeqrust`, then `uv sync`.

Some parts need more packages. Name them in brackets: `"diffeqrust[jax] @ git+..."` for JAX, `[torch]` for PyTorch, and `[petab]` for files in SBML and PEtab, which needs Python 3.12.

**It is early.** Names may still change, and there are no releases yet. What is missing: [Not there yet](python.md#not-there-yet).

### Linux on x86-64

The solver is built for the processor it finds. With AVX2 and FMA, which nearly all have since about 2013, it uses them, and then runs on no older one. If you install on one computer and run on another that is older, `import diffeqrust` says so. For one library that runs on all of them, but several times slower:

```sh
RUSTFLAGS="-C target-cpu=x86-64" uv add "diffeqrust @ git+https://github.com/DanielePessina/diffeqrust#subdirectory=python"
```

`-C target-cpu=native` gains nothing more: between 0.89 and 1.08 times as fast on three processors of AMD and Intel, on 1 January 2027.

## A first model

A drug goes from the gut to the blood, and leaves it. There are two doses: 100 at the start, and 50 after 24 hours. Put this in a file `first.py`, and start it with `uv run first.py`:

```python
import numpy as np
from diffeqrust import Event, Model, add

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
plan = {"dose": [(0, 100), (24, 50)]}
r = model.solve(t, schedule=plan)

print("at the end:", r.y.blood[-1])
print("highest:", r.y.blood.max(), "at", r.t[r.y.blood.argmax()], "h")
```

It prints:

```text
at the end: 5.954301714730002
highest: 77.41280819695655 at 2.5 h
```

- `rhs` returns the rate of change of each state. `y` has the states, `p` the parameters.
- `start` and `parameters` give the names and the usual values. Nothing else has to be declared.
- An event changes the state at once. This one adds to `gut`. The `schedule` says when and how much, so each solve can have its own.

The first solve of a new model takes longer, because the equations are compiled. The compiled model stays on disk for the next time.

## Read the result

- `r.y.blood` has the amount in the blood at each time in `t`, and `r.t` has the times.
- At the time of a dose, the results hold the value just **after** it.
- "Highest" above means the highest of the saved values, every half hour. The solver takes its own steps, so more times in `t` show more of the curve but do not make it more accurate.
- `r.to_pandas()` makes a table with a row for each time. It needs pandas.

All parts of a result: [Results](python.md#results).

## Change something

Name only what differs. The rest keeps its usual value, and a name that the model does not have is an error.

```python
faster = model.solve(t, {"ke": 0.2}, schedule=plan)
print("at the end, if it leaves twice as fast:", faster.y.blood[-1])
```

```text
at the end, if it leaves twice as fast: 0.5228255384024751
```

For your own model, change `rhs`, `start` and `parameters`. Write the equations with NumPy, and use `np.where` in place of `if`.

## Before you trust the numbers

A solver gives approximate numbers. No error message tells you that they are less accurate than you need. Check these points once for each new model:

1. **Solve again with smaller tolerances**, here 100 times smaller, and compare. The difference is about the error of the first solve.

```python
from diffeqrust import BDF

finer = model.solve(t, schedule=plan, solver=BDF(rtol=1e-8, atol=1e-11))
print(f"largest difference: {np.abs(r.y.blood - finer.y.blood).max():.1e}")
```

```text
largest difference: 5.9e-05
```

2. **Compare `atol` with your smallest state.** The solver does not look after digits below `atol`, which is `1e-9` if you do not set it. If a state is around `1e-9` itself, because it is in mol/l for example, give that state a smaller one: `BDF(atol={"blood": 1e-15})`.
3. **Look at when events happened.** `r.event_times.dose` has the times. A dose at the last time in `t` or later is not given.
4. **After many solves, look at `r.ok`.** A failed one has NaN in its results and does not stop the others.

More about both tolerances: [Methods and tolerances](methods.md#tolerances).

## Where to go next

| I want to | Read |
|---|---|
| Copy a complete program that is close to mine | [Examples](examples.md) |
| Give doses, or react to a threshold | [Doses and events](doses-and-events.md) |
| Solve one model for many patients or parameters | [Many solves](many-solves.md) |
| Fit parameters to measurements | [Fit a model to data](fitting.md) |
| Use a solve inside JAX or PyTorch | [JAX and PyTorch](jax-and-pytorch.md) |
| Find out why a solve fails | [When a solve fails](failed-solves.md) |
| Look up a part of the package | [The Python package](python.md) |
