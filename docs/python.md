# The Python package

What the package can do, part by part. New here? Begin with [Getting started](getting-started.md).

The examples go on from the model in [Getting started](getting-started.md#a-first-model): `model`, `rhs`, `t` and `plan` are those from there.

## A model

A model has equations, a start and parameters, and if you like events and outputs:

| | |
|---|---|
| `rhs(t, y, p)` | returns the rate of change of each state |
| `start`, `parameters` | the names, and the usual values |
| `events` | what happens at an instant: [Doses and events](doses-and-events.md) |
| `outputs(t, y, p)` | what follows from the states: [Outputs](#outputs) |

The package calls these functions once, with symbols, derives exact derivatives, and compiles the equations in memory. The exact rules: [Models from Python](models-from-python.md). Models can also come [from files](fitting.md#from-files-and-tables), which then have the names and the values too.

**Other values.** Name only what differs:

```python
r = model.solve(t, {"ke": 0.2}, schedule=plan)
r = model.solve(t, start={"blood": 10.0})
```

**When it starts.** A solve starts at `t[0]`. If the first measurement comes later than the start, say so with `t0`:

```python
r = model.solve([1.0, 4.0, 12.0], t0=0.0, schedule=plan)
```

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
| `r.stats` | a dictionary: `accepted` and `rejected` steps, `evals` of the equations, `jacobians`, `factorisations`, `products`, and `condition_changes`: how often an `np.where` or a comparison in the model changed side |
| `r.to_pandas()` | a table with a row for each time. Needs pandas |

At the time of a dose, the results hold the value just **after** it. `at_events="before"` gives the one before.

Thousands of solves in one call: [Many solves](many-solves.md).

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
- On a Mac, the implicit methods let Apple's Accelerate do large full blocks of their matrix. `BDF(accelerate=False)` keeps everything in our code, which rounds the same way on every computer.
- `atol` can differ by state: `atol={"blood": 1e-6}`. States that it does not name have 1e-9.
- `BDF` solves its linear equations by elimination (LU) or by GMRES, whichever takes less work. It makes no Jacobian at all where the equations themselves are cheaper to compute. `BDF(linear_solver="lu")` and `BDF(linear_solver="gmres")` choose one. Models with a `balance` or a mass matrix, derivatives, and an infinite `atol` always use LU. `r.stats["products"]` is above 0 where GMRES was used. More: [LU or GMRES](gmres.md).
- `BDF(max_order=6)` allows steps of order 6, and any whole number from 1 to 6 sets the highest order. The default is 5. When order 6 helps: [Order 6 in BDF](methods.md#order-6-in-bdf).
- `BDF` and the ESDIRK methods can use the same Jacobian for several steps: `BDF(keep_jacobian=50)`. Without it, the solver decides. When that helps: [Keeping a Jacobian](jacobian-reuse.md).
- Something that a method cannot do, such as a `balance` with `Rosenbrock23`, is an error before the solve starts.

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

The loss stays in your hands: the solver only needs to know how it changes with each saved state. For `outputs`, write `r.backward(outputs={"effect": off})`. `g.schedule.dose` has the same rows as the schedule: the derivatives by each time and by each amount. `record` needs memory for each step, and works in `solve_many` too. It takes longer than a plain solve, as its steps must [suit the derivatives too](sensitivities.md#the-steps-of-a-recorded-solve).

The opposite is `r.forward`, in the direction of time: how does the result change if the parameters move this way? `r.forward({"ke": 1.0}).y.blood`. It solves once more, and does not need `record`. **[JAX, PyTorch](jax-and-pytorch.md) and the [`Simulator`](fitting.md) are all made of these two.** The literature calls them forward sensitivities and adjoints; JAX calls them `jvp` and `vjp`. In PyTorch, `backward` means the same as here, but `forward` means running the model, which is `solve` here.

## Larger models

**Loops.** Write whole-array NumPy, as in `p.k * np.convolve(n, n)[:500] - n * n.sum()`. In a large model, equal formulas become [loops in machine code](loops.md), so that it is ready soon. If that is not possible, a warning names the line of your model, and the model still works. `Model(..., compile="quick")` or `"optimized"` asks for one formula for each state instead. Keep the default unless you have timed your model: on the three models that we tried with `BDF`, with 356 to 1,000 states, `"optimized"` was slower and took 1 to 6 seconds to compile (31 December 2026, Apple M1 Pro).

**Arrays and parts.** `y` and `p` look as `start` and `parameters` do. These may hold arrays and more dictionaries, so a model can be put together from parts:

```python
start = {"blood": 10.0, "liver": {"drug": 0.0, "layers": np.zeros(20)}}
# in rhs: y.liver.layers is an array of 20
# in results: r.y.liver.layers is times x 20
```

**Compiled models stay in memory and on disk**, so the same model is not compiled again when it is made again, or in the next session. `diffeqrust.cache.clear()` deletes them, and the environment variable `DIFFEQRUST_CACHE=off` keeps none on disk. Make a number that changes a parameter, not a constant in `rhs`: another constant is another model, and is compiled.

**Sparse matrices.** Write `sparse_dot(A, y.layers)` instead of `A @ y.layers`.

## Equations that always hold

Some states have no rate. They follow from an equation, such as a binding so fast that it is always in balance. `balance(a, b)` says that both sides are equal:

```python
def rhs(t, y, p):
    bound = p.target * y.free / (p.kd + y.free)
    return {"total": -p.ke * y.free,
            "free": balance(y.total, y.free + bound)}
```

The start of such a state is only a first guess.

## Models from other code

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
- It is compiled at the first use, with `clang` or `cc`, and then saved. `CC` in the environment names another compiler, also with options: `CC="gcc -ffast-math"`. Functions such as `exp` and `sqrt` do not set `errno`.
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
