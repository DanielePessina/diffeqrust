# Start with Python

`diffeqrust` solves differential equations, with events, many at once, and with exact derivatives. It does not fit them to data, but gives an optimiser all that it needs. You write the equations as a Python function. The package derives exact derivatives, compiles the equations in memory, and solves them with a solver written in [Rust](https://rust-lang.org), a compiled language. You do not need to know Rust.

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
| Linux, x86-64 | the same. It is slow without the [option below](#linux-on-x86-64) |
| Intel Macs, Windows | no |

Put the first model below in a file `first.py`, and start it with `uv run first.py`. For a newer version: `uv lock --upgrade-package diffeqrust`, then `uv sync`.

Some parts need more packages. Name them in brackets: `"diffeqrust[jax] @ git+..."` for JAX, `[torch]` for PyTorch, and `[petab]` for files in SBML and PEtab, which needs Python 3.12.

**It is early.** Names may still change, and there are no releases yet. What is missing: [the last section](#not-there-yet).

### Linux on x86-64

Without more information, Rust makes code that runs on every such processor, and leaves out the fast instructions of the newer ones. Let it make code for yours. The library may then not run on another computer:

```sh
RUSTFLAGS="-C target-cpu=native" uv add "diffeqrust @ git+https://github.com/DanielePessina/diffeqrust#subdirectory=python"
```

## A first model

A drug goes from the gut to the blood, and leaves it.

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
r = model.solve(t, schedule={"dose": [(0, 100), (24, 50)]})
print(r.y.blood[-1])          # the amount in the blood at the end: 5.9543
```

- `start` and `parameters` give the names and the usual values. Nothing else has to be declared. For a model from a file, both come from the file.
- `rhs` returns the rate of change of each state.
- `r.y.blood` has the amount in the blood at each time in `t`.
- An event changes the state at once; this one adds to `gut`. The `schedule` says when and how much, so each solve can have its own.

The examples below go on from this one: `model`, `t` and `rhs` are those above, and `plan` is its schedule, `{"dose": [(0, 100), (24, 50)]}`.

**Other values.** Name only what differs. The rest keeps its usual value, and a name that the model does not have is an error.

```python
r = model.solve(t, {"ke": 0.2}, schedule=plan)
r = model.solve(t, start={"blood": 10.0})
```

**When it starts.** A solve starts at `t[0]`. If the first measurement comes later than the start, say so with `t0`:

```python
r = model.solve([1.0, 4.0, 12.0], t0=0.0, schedule=plan)
```

A dose before the start is an error. A dose at the last time or later is not given, so that a next solve can start with it.

**Where to go next.** [Examples](examples.md) has a complete program for each common task. [Methods and tolerances](methods.md) helps to choose a solver. The rest of this page goes through the package part by part, and [Models from Python](models-from-python.md) has the exact rules behind it.

## Results

Every solve gives a `Solution`, whether it is one solve or thousands.

| | |
|---|---|
| `r.t` | the times |
| `r.y.blood` | a state at these times. `r.y["blood"]` is the same, for a name in a variable |
| `r.outputs.effect` | what follows from the states, see below |
| `r.sensitivities` | how both change with the parameters, if asked for |
| `r.event_times.dose` | when each event happened |
| `r.ok`, `r.error` | whether the solve worked, and if not, why |
| `r.stopped` | whether an event ended the solve |
| `r.t_end`, `r.y_end` | where it ended, and the state there. A next solve can start with them |
| `r.stats` | a dictionary: `accepted` and `rejected` steps, `evals` of the equations, `jacobians`, `factorisations`, `products`, `switches` |
| `r.to_pandas()` | a table with a row for each time. Needs pandas |

At the time of a dose, the results hold the value just **after** it. `at_events="before"` gives the one before.

## Many solves

`solve_many` uses all cores. Give an array where there was a number:

```python
r = model.solve_many(t, {"ke": np.linspace(0.05, 0.5, 1000)}, schedule=plan)
r.y.blood          # solves x times
r.ok               # which of them worked
```

- One value serves all solves. One dictionary as `schedule` does too; a list of them has one for each solve.
- `solve` raises a `SolveError` if it fails. `solve_many` does not, because one bad solve should not lose the others: it has NaN in the results, and its reason in `r.error`.

## The solver

The method and its accuracy are one object, which everything here accepts:

```python
from diffeqrust import BDF, Radau5, Rodas5P

model.solve(t, solver=BDF(rtol=1e-8, atol=1e-10))
model.solve(t, solver=Rodas5P())
```

- Without `solver`, it is `BDF(rtol=1e-6, atol=1e-9)`, everywhere.
- All methods take `rtol`, `atol`, `max_step` and `max_steps`. An option that belongs to one method is only there. A wrong option is an error in the line that has it.
- `max_steps` is 100,000 if you do not set it, and `max_step` has no limit.
- `Tsit5`, `Dopri5` and `Bs3` are explicit: for models that are not stiff. In stiff ones they end with "too many steps". They do all that the others do, except models with a `balance`.
- On a Mac, the implicit methods let Apple's Accelerate do large full blocks of their matrix. `BDF(linear="own")` keeps everything in our code, which rounds the same way on every computer.
- `atol` can differ by state: `atol={"blood": 1e-6}`. States that it does not name have 1e-9.
- `BDF` solves its linear equations by elimination (LU) or by GMRES, whichever takes less work. `BDF(linear="lu")` and `BDF(linear="gmres")` choose one. Models with a `balance` or a mass matrix, derivatives, and an infinite `atol` always use LU. `r.stats["products"]` is above 0 where GMRES was used. More: [LU or GMRES](gmres.md).
- `BDF` and the ESDIRK methods can use the same Jacobian for several steps: `BDF(keep_jacobian=50)`. Without it, the solver decides. When that helps: [Keeping a Jacobian](jacobian-reuse.md).
- Something that a method cannot do, such as a `balance` with `Rosenbrock23`, is an error before the solve starts.

## Events

An event is a callback: at some instant, the solver calls a function that changes the state. It needs two things: **what** changes, and **when**. A dose is nothing special: it is an event that adds to a state.

```python
events = {
    # An amount at times that each solve gives. A part of it is absorbed, after a delay.
    "dose": Event(add("gut", fraction=lambda p: p.f), delay=lambda p: p.lag),
    # At times that each solve gives, without an amount.
    "wash": Event(lambda t, y, p: {"blood": 0.5 * y.blood}),
    # Where a function crosses zero.
    "limit": Event(lambda t, y, p: {"blood": 0.0}, when=lambda t, y, p: y.blood - p.limit, way="up"),
    # The same, but adding: a refill of 50 whenever the gut is nearly empty.
    "refill": Event(add("gut", 50.0), when=lambda t, y, p: y.gut - 1.0, way="down"),
}
model = Model(rhs, start, parameters, events=events)
model.solve(t, schedule={"dose": [(0, 100), (24, 50)], "wash": [12.0, 36.0]})
```

- **What:** `add(state)`, `add(state, amount)`, or a function that returns the new values.
- **When:** where `when` crosses zero, or else at the times in the `schedule`.
- `add(state)` leaves the amount open, so its schedule has pairs of a time and an amount. All other schedules have times only.
- A change is worked out from the state just before. States that it does not name stay as they are. Without a change, `Event(when=...)` only notes when it happened.
- `stop=True` ends the solve there.
- An amount can also do something else than being added: `Event(lambda t, y, p, amount: {"bound": y.bound + amount * p.share}, amount=True)`. Its schedule has pairs too.

**Rates that switch**, such as an infusion that ends, are written with `np.where`. The solver finds the switch and does not step over it:

```python
infusion = np.where(t < p.stop, p.rate, 0.0)
```

Use `np.where` for every choice in a model: `if` is an error, because the function is called only once, with symbols. If a choice only protects a formula, as in `safe_where(y.x > 0, np.log(y.x), 0.0)`, use `safe_where` of this package. The solver does not stop there.

## Outputs

What an instrument measures is often not a state. `outputs` says what follows from the states:

```python
def outputs(t, y, p):
    return {"effect": y.blood / (p.ec50 + y.blood)}

model = Model(rhs, start, parameters, outputs=outputs)
r = model.solve(t)
r.outputs.effect
```

Parameters that only `outputs` uses, such as a scale, cost nothing in the solve.

### Integrals

`integral(rate)` in `outputs` adds up a rate over time, from the start of the solve to each saved time:

```python
from diffeqrust import integral

def outputs(t, y, p):
    area = integral(y.blood)
    return {
        "area": area,                                                 # under the curve of blood
        "average": area / 48,                                         # an ordinary number, to go on with
        "above": integral(np.where(y.blood > p.limit, 1.0, 0.0)),     # how long blood was above a limit
    }

model = Model(rhs, start, parameters, outputs=outputs)
r = model.solve(t, start={"gut": 100.0}, sensitivities=["ke"])
r.outputs.area[-1]                        # the whole area
r.outputs.area[24] - r.outputs.area[12]   # between two saved times
r.sensitivities.outputs.area.ke
```

- The solver finds an integral together with the states, to the same tolerances. It is one more state inside, which `y` does not show. So it does not depend on how many times you save.
- It is 0 at the start of every solve, also if you go on from `r.y_end`.
- The solver stops where an `np.where` inside an integral changes, so the time above a limit is exact. It does not for one outside.
- All derivatives work, also if a limit or the time of a dose moves.
- It is only for `outputs`. If an equation or an event needs the area, write a state for it: `"area": y.blood`. The same goes for models from `Model.from_function`, which have no `outputs`, and from `Model.from_c`.

## Sensitivities

How does the solution change with a parameter? These derivatives are exact formulas solved next to the states, not differences between two solves.

```python
r = model.solve(t, schedule=plan, sensitivities=["ke"])      # or True, for all parameters
r.sensitivities.y.blood.ke                                   # -158.233 at the end
r.sensitivities.outputs.effect.ke
```

They work for doses, delays, switches and balances too, and with every method. For the sensitivity to a start value, make it a parameter: `start=lambda p: {"gut": 0.0, "blood": p.first}`.

### Backwards, for many parameters

Sensitivities cost more with every parameter. If you only need the gradient of one number, such as a misfit, the solver can go backwards instead. That costs about the same for ten parameters or ten thousand. As a rule of thumb, try it from about 20 parameters on.

```python
r = model.solve(t, {"ke": 0.2}, schedule=plan, record=True)      # remembers its steps

off = r.y.blood - data                   # the loss is sum(off**2) / 2
g = r.backward({"blood": off})               # goes back: its derivative by each saved state goes in
g.parameters.ke, g.start.gut, g.schedule.dose
```

The loss stays in your hands: the solver only needs to know how it changes with each saved state. For `outputs`, write `r.backward(outputs={"effect": off})`. `g.schedule.dose` has the same rows as the schedule: the derivatives by each time and by each amount. `record` needs memory for each step, and works in `solve_many` too.

The opposite is `r.forward`, in the direction of time: how does the result change if the parameters move this way? `r.forward({"ke": 1.0}).y.blood`. It solves once more, and does not need `record`. **JAX, PyTorch and the `Simulator` below are all made of these two.** The literature calls them forward sensitivities and adjoints; JAX calls them `jvp` and `vjp`. In PyTorch, `backward` means the same as here, but `forward` means running the model, which is `solve` here.

## For optimisers and samplers

Optimisers such as Ipopt, pyPESTO, Ceres and SciPy want one row of numbers `x` in, and plain arrays out. A `Simulator` is that connection. It knows nothing about any of them, or about noise or likelihoods.

```python
from diffeqrust import Experiment

experiments = [
    Experiment(t_low, schedule={"dose": [(0, 50)]}, parameters={"weight": 0.02, "ke": "ke_mouse"}),
    Experiment(t_high, schedule={"dose": [(0, 200)]}, parameters={"weight": 70.0, "ke": "ke_human"}),
]
sim = model.simulator(experiments, unknown=["ka", "ke_mouse", "ke_human"], observe=["blood"], log10=True)
```

An `Experiment` describes one solve: its times, doses, start, and what differs in its parameters. That is a number, or the name of an unknown that only some experiments share. As in `solve`, it starts at its first time, or at `t0=`. With `name="mouse"`, `sim.index` calls it so.

| | Gives | For |
|---|---|---|
| `sim.names` | the order of `x` | |
| `sim.values(x)` | all simulated values in one row | methods without derivatives, samplers |
| `sim.jacobian(x)` | values x unknowns | least squares |
| `sim.forward(x, v)` | how the values change if `x` moves along `v` | methods that use products only |
| `sim.backward(x, w)` | the gradient of `w · values` | the same, backwards |
| `sim.value_and_gradient(x, loss)` | a number and its gradient; `loss(values)` returns a number and its derivative | Ipopt, quasi-Newton methods, Hamiltonian Monte Carlo |
| `sim.index` | experiment, time and name of each value | matching with a table of data |

- All experiments are solved together, on all cores.
- `solver=` is as everywhere. The way to the gradient in `value_and_gradient` is chosen by `gradient="forward"`, the default, or `"backward"`, for many unknowns: try it from about 20 on.
- `observe` names outputs or states. Without it, all outputs are observed, or all states of a model without outputs.
- A solve that fails gives NaN, and `sim.errors` has the reason for each experiment.
- One `Simulator` can be used from several threads.

With SciPy, for example:

```python
least_squares(lambda x: sim.values(x) - data, x0, sim.jacobian)
```

## From files and tables

```python
from diffeqrust import petab, sbml, table

model = sbml.read("model.xml")                     # a `Model`

problem = petab.read("problem.yaml")               # reads the model and the experiments of a fitting problem
problem.model, problem.experiments, problem.unknown

experiments = table.read(frame, experiment="id", time="time", amount="dose", to="dose")     # from a data frame
```

Each of these gives a list of `Experiment`, for `model.simulator`. The table has one row for each measurement or dose; a row with an amount is a dose. An experiment starts at its first row. `sbml` and `petab` need the extra packages of `[petab]`, see [Install](#install). They know only a part of both formats; anything else is an error that names it.

## In JAX

```python
jmodel = model.to_jax()

def loss(p):
    r = jmodel.solve(t, p, schedule=plan)
    return jnp.sum((r.y.blood - data) ** 2)

jax.grad(loss)({"ka": 1.0, "ke": 0.1})
```

`jmodel.solve` has the arguments of `model.solve`, and parameters that are left out keep their usual values. `r` has `y`, `outputs` and `ok`. `jit`, `vmap`, `grad` and `jacfwd` work, also by the start, and by the times and amounts of doses. `vmap` runs many solves at once, on all cores, so there is no `solve_many`. `grad` by more than 30 numbers goes backwards through the steps by itself.

## In PyTorch

```python
tmodel = model.to_torch()

r = tmodel.solve(t, {"ka": ka, "ke": ke}, schedule=plan)      # tensors go in and come out
torch.sum((r.y.blood - data) ** 2).backward()
```

Parameters, start, and the times and amounts of doses can be tensors. `tmodel.solve_many` works in the same way. The results are 64-bit tensors.

Under it are only `solve(..., record=True)` and `backward`, so other frameworks can be connected in the same way.

### Limits in both

- **The equations** are ordinary Python with NumPy, as everywhere here. They cannot contain functions of `jnp` or `torch`, and so no neural network: that is an error when the model is made. What goes into a solve and what is done with its result can be anything.
- **On the CPU.** The solver runs there. JAX and PyTorch move the numbers, also from and to a GPU.
- **First derivatives only.** `jax.hessian`, or `grad` of `grad`, through a solve is an error of JAX: "Pure callbacks do not support JVP". So is it in PyTorch with `create_graph=True`. No wrong number comes out. For a sum of squares, `J.T @ J` with `J = jax.jacfwd(residuals)(p)` is the usual replacement.
- **JAX** needs 64-bit numbers, `jax.config.update("jax_enable_x64", True)`. The saved times are fixed when it compiles.
- **`Model.from_function`** has no derivatives. `to_torch()` solves such models, but not if a tensor needs a gradient. `to_jax()` is an error.

## Larger models

**Loops.** Write whole-array NumPy, as in `p.k * np.convolve(n, n)[:500] - n * n.sum()`. In a large model, equal formulas become [loops in machine code](loops.md), so that it is ready soon. If that is not possible, a warning names the line of your model, and the model still works. `Model(..., compile="quick")` or `"optimized"` asks for one formula for each state instead.

**Arrays and parts.** `y` and `p` look as `start` and `parameters` do. These may hold arrays and more dictionaries, so a model can be put together from parts:

```python
start = {"blood": 10.0, "liver": {"drug": 0.0, "layers": np.zeros(20)}}
# in rhs: y.liver.layers is an array of 20
# in results: r.y.liver.layers is times x 20
```

**Compiled models stay on disk**, so the next session does not compile them again. `diffeqrust.cache.clear()` deletes them, and the environment variable `DIFFEQRUST_CACHE=off` keeps none.

**Sparse matrices.** Write `sparse_dot(A, y.layers)` instead of `A @ y.layers`.

**Equations that always hold.** Some states have no rate. They follow from an equation, such as a binding so fast that it is always in balance. `balance(a, b)` says that both sides are equal:

```python
def rhs(t, y, p):
    bound = p.target * y.free / (p.kd + y.free)
    return {"total": -p.ke * y.free,
            "free": balance(y.total, y.free + bound)}
```

The start of such a state is only a first guess.

**Functions that cannot be traced,** such as a table or compiled code. Everything else stays the same, but there are no sensitivities, and each call is a call to Python:

```python
model = Model.from_function(f, start=np.array([1.0, 0.0]), jacobian=None, pattern=None, mass=None)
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
in_c = Model.from_c("model.c", start={"gut": 10.0, "blood": 0.0}, parameters={"ka": 1.0, "ke": 0.2},
                    events={"dose": Event(add("gut"))}, outputs=lambda t, y, p: {"level": y.blood / 5.0})
```

- `y` and `p` have the numbers in the order of `start` and `parameters`. The rest is as in every model: events, doses, outputs, `solve_many`.
- It is compiled at the first use, with `clang` or `cc`, and then saved.
- The file can also have `jacobian`, `by_parameters` and `by_time`, of the same form. They write df/dy, df/dp and df/dt, matrices column after column. Without `jacobian` the solver takes differences. Gradients need the first two, and are refused without them.
- For a large model, `pattern` is a sparse matrix that says which entries `jacobian` writes, and `parameter_pattern` does the same for `by_parameters`.
- `balances=["free"]` names states without a rate. What `rhs` writes for them has to be zero.

## Not there yet

- A ready-made package on PyPI, and tests on Linux.
- A start in a steady state.
- Events with `when` that one solve switches off.
- Infusions as a ready-made event. Write them with `np.where`.
- Second derivatives, and more than one core for a single solve.
- Results as xarray.

Fitting, noise, likelihoods, priors, bounds and random starts are left to other packages, on purpose.
