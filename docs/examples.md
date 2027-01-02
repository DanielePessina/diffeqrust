# Examples

Seven complete programs, and below each what it prints. Each one runs as it stands: copy it into a file and start it. You need the package, see [Install](getting-started.md#install). What else a program needs is said above it.

| I have | Section |
|---|---|
| parts that change at very different speeds | [A stiff model](#a-stiff-model) |
| jumps at given times or at a threshold | [Repeated doses](#repeated-doses) |
| an equation without a derivative | [A DAE](#a-dae) |
| one model and many sets of parameters | [Many solves](#many-solves) |
| measurements | [A fit with gradients](#a-fit-with-gradients) |
| a program in JAX or PyTorch | [JAX](#jax), [PyTorch](#pytorch) |

## A stiff model

Robertson's reaction is a common test. A turns into B slowly, and B reacts on within a fraction of a second. The solve covers eleven hours. A model like this, with very fast and very slow parts, is called **stiff**. The default method, `BDF`, is made for it.

```python
import numpy as np
from diffeqrust import BDF, Model, Radau5

def rhs(t, y, p):
    slow = p.k1 * y.a  # A -> B
    back = p.k2 * y.b * y.c  # B + C -> A + C
    fast = p.k3 * y.b**2  # B + B -> C + B
    return {"a": back - slow, "b": slow - back - fast, "c": fast}

model = Model(
    rhs,
    start={"a": 1.0, "b": 0.0, "c": 0.0},
    parameters={"k1": 0.04, "k2": 1e4, "k3": 3e7},
)
t = [0, 0.4, 4, 40, 400, 4000, 40000]

r = model.solve(t, solver=BDF(rtol=1e-6, atol={"b": 1e-12}))
print(r.y.a)
print(r.stats["accepted"], "steps")

# How large is the error? Solve again, with a smaller tolerance and another method.
exact = model.solve(t, solver=Radau5(rtol=1e-10, atol=1e-14))
print(f"largest error of A: {np.abs(r.y.a - exact.y.a).max():.1e}")
```

```text
[1.         0.98517211 0.90551876 0.71582744 0.4505182  0.18320256
 0.03898348]
439 steps
largest error of A: 4.7e-07
```

- B stays below 0.00004. The default `atol` of 1e-9 would leave it only a few digits, so it gets a smaller one.
- An explicit method, such as `Tsit5`, would need millions of steps here. It gives up with "too many steps".
- How to choose a method: [Choose a method](methods.md).

## Repeated doses

A patient takes a tablet of 100 mg every 12 hours. Half an hour later it starts to be absorbed. An alarm notes when the concentration rises above 2 mg/l. The solve ends when the concentration has fallen below 0.2 mg/l after the last tablet.

```python
import numpy as np
from diffeqrust import Event, Model, add

def rhs(t, y, p):
    absorbed = p.ka * y.gut
    return {"gut": -absorbed, "blood": absorbed - p.ke * y.blood}

def concentration(y, p):
    return y.blood / p.volume

model = Model(
    rhs,
    start={"gut": 0.0, "blood": 0.0},
    parameters={"ka": 1.0, "ke": 0.2, "volume": 30.0, "lag": 0.5},
    events={
        "dose": Event(add("gut"), delay=lambda p: p.lag),
        "alarm": Event(when=lambda t, y, p: concentration(y, p) - 2.0, direction="up"),
        "gone": Event(
            when=lambda t, y, p: np.where(t > 36, concentration(y, p) - 0.2, 1.0),
            direction="down",
            stop=True,
        ),
    },
    outputs=lambda t, y, p: {"concentration": concentration(y, p)},
)

t = np.linspace(0, 72, 145)
r = model.solve(t, schedule={"dose": [(0, 100), (12, 100), (24, 100), (36, 100)]})

print("doses arrive at", r.event_times.dose)
print("alarm at", r.event_times.alarm)
print("ended at", r.t_end)  # after that, the results are NaN
```

```text
doses arrive at [ 0.5 12.5 24.5 36.5]
alarm at [ 1.66349852 13.29955495 25.27335293 37.27101471]
ended at 52.157916128930275
```

- The solver stops exactly at each dose and each crossing. You do not have to save times around them.
- An event without a change, such as `alarm`, only notes when it happened.
- All that an event can do: [Events and discontinuities](discontinuities.md). What happens in which order: [Events](events.md).

## A DAE

A **DAE** is a system in which some states have no rate of change. They follow from an equation that always holds. Here a substance binds to a surface so fast that binding is always in balance. The model knows the total amount, and the free part follows from it:

```python
import numpy as np
from diffeqrust import Model, constraint

def rhs(t, y, p):
    bound = p.sites * y.free / (p.kd + y.free)
    return {
        "total": -p.k2 * y.free,  # only the free part leaves
        # total = free + bound, at every time
        "free": constraint(y.total, y.free + bound),
    }

model = Model(
    rhs,
    start={"total": 10.0, "free": 1.0},
    parameters={"k2": 0.5, "sites": 5.0, "kd": 0.1},
)
r = model.solve(np.linspace(0, 20, 41))

print("free at the start:", r.y.free[0])
bound = 5.0 * r.y.free / (0.1 + r.y.free)
gap = np.abs(r.y.total - r.y.free - bound).max()
print(f"largest gap in the constraint: {gap:.1e}")
```

```text
free at the start: 5.09622372447984
largest gap in the constraint: 7.1e-07
```

- The start of `free` is only a first guess. The solver finds the value that fits, and the first saved state has it.
- The explicit methods and `Rosenbrock23` cannot solve a DAE. All others can.
- The equations must determine the states without a rate as they are written. In the literature: the DAE has index 1.

## Many solves

The same two tanks with a thousand different valves. `solve_many` shares the work among all cores.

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

random = np.random.default_rng(1)
k2 = 0.1 * np.exp(0.3 * random.standard_normal(1000))  # one number for each solve
t = np.linspace(0, 48, 97)
r = model.solve_many(t, {"k2": k2}, schedule={"pour": [(0, 100), (24, 50)]})

print(r.y.lower.shape)  # solves x times
print("failed:", np.sum(~r.ok))
low, middle, high = np.percentile(r.y.lower, [5, 50, 95], axis=0)
print("at 24 h:", low[48], middle[48], high[48])
```

```text
(1000, 97)
failed: 0
at 24 h: 2.4646663733116427 10.308520335202436 24.638284616837204
```

- What is given once, such as the schedule here, serves all solves. A list of schedules gives each solve its own.
- A solve that fails does not stop the others. It has NaN in the results, and its reason in `r.error`.

## A fit with gradients

Needs SciPy: `uv add scipy`.

Two tanks were filled with different amounts, and the lower one was measured. We look for the two rates that explain the measurements. The package does not fit. It gives SciPy the simulated values and their exact derivatives. A `Simulator` is that connection: one row of numbers `x` goes in, plain arrays come out.

```python
import numpy as np
from scipy.optimize import least_squares
from diffeqrust import Event, Experiment, Model, add

def rhs(t, y, p):
    flow = p.k1 * y.upper
    return {"upper": -flow, "lower": flow - p.k2 * y.lower}

model = Model(
    rhs,
    start={"upper": 0.0, "lower": 0.0},
    parameters={"k1": 1.0, "k2": 0.1},
    events={"pour": Event(add("upper"))},
)

times = [0.5, 1, 2, 4, 8, 24]
experiments = [
    Experiment(times, t0=0, schedule={"pour": [(0, pour)]}) for pour in (50, 200)
]
sim = model.simulator(
    experiments, unknown=["k1", "k2"], observe=["lower"], log10=True
)

# Measurements, made up here: the true rates are 0.7 and 0.15, and the noise is 3%.
random = np.random.default_rng(1)
data = sim.values(np.log10([0.7, 0.15])) * (1 + 0.03 * random.standard_normal(12))

def residuals(x):
    return (sim.values(x) - data) / (0.03 * data)

def slopes(x):
    return sim.jacobian(x) / (0.03 * data)[:, None]

fit = least_squares(residuals, np.log10([1.0, 0.1]), jac=slopes)
print("k1, k2:", 10**fit.x)

# The same with one gradient for each step, for methods that make one number small.
def loss(values):
    off = (values - data) / (0.03 * data)
    # The number, and its derivative by each value.
    return 0.5 * off @ off, off / (0.03 * data)

value, gradient = sim.value_and_gradient(fit.x, loss)
print("at the best fit:", value)
# As near as the tolerance allows:
print("gradient nearly zero:", np.abs(gradient).max() < 0.02)
```

```text
k1, k2: [0.70598729 0.14918631]
at the best fit: 1.984896454983009
gradient nearly zero: True
```

- With `log10=True`, `x` has the logarithms of the rates. That keeps them positive, and suits rates of very different size.
- For many unknown numbers, the gradient comes [from the way back](fitting.md#forwards-or-backwards) by itself. Its cost then hardly grows with their number.
- A fit can end in the wrong place, so start it from several points. [boehm2014_fit.py](../python/examples/boehm2014_fit.py) does this with real measurements.

## JAX

Needs JAX: `uv add "diffeqrust[jax] @ git+https://github.com/DanielePessina/diffeqrust#subdirectory=python"`.

The solve is one step in a JAX program, with exact derivatives. `vmap` makes many solves of one, on all cores.

```python
import jax
import jax.numpy as jnp
import numpy as np
from diffeqrust import Event, Model, add

jax.config.update("jax_enable_x64", True)  # the solver needs 64-bit numbers

def rhs(t, y, p):  # with NumPy, not with jnp
    flow = p.k1 * y.upper
    return {"upper": -flow, "lower": flow - p.k2 * y.lower}

model = Model(
    rhs,
    start={"upper": 0.0, "lower": 0.0},
    parameters={"k1": 1.0, "k2": 0.1},
    events={"pour": Event(add("upper"))},
).to_jax()
t = np.linspace(0, 24, 25)

def at_end(k2, amount):
    r = model.solve(t, {"k2": k2}, schedule={"pour": [(0.0, amount)]})
    return r.y.lower[-1]

value, (by_k2, by_amount) = jax.jit(jax.value_and_grad(at_end, argnums=(0, 1)))(
    0.1, 100.0
)
# This model is linear in the amount, so by_amount is value / 100.
print(value, by_k2, by_amount)

print(jax.vmap(at_end, in_axes=(0, None))(jnp.array([0.05, 0.1, 0.2]), 100.0))
```

```text
10.079770968940567 -230.7148392880239 0.10079770968940562
[31.70465389 10.07977253  1.02871893]
```

## PyTorch

Needs PyTorch: `uv add "diffeqrust[torch] @ git+https://github.com/DanielePessina/diffeqrust#subdirectory=python"`.

Tensors go in and come out, and `backward` goes through the solve. Here PyTorch's optimiser finds the rate from three measurements.

```python
import torch
from diffeqrust import Model

def rhs(t, y, p):  # with NumPy, not with torch
    return {"lower": -p.k2 * y.lower}

model = Model(rhs, start={"lower": 10.0}, parameters={"k2": 0.1}).to_torch()
t = [0.0, 1.0, 2.0, 4.0]
# Made up here: the true rate is 0.3.
data = 10 * torch.exp(-0.3 * torch.tensor(t, dtype=torch.float64))

log_k2 = torch.tensor(-2.0, dtype=torch.float64, requires_grad=True)
optimiser = torch.optim.LBFGS([log_k2], line_search_fn="strong_wolfe")

def loss():
    optimiser.zero_grad()
    r = model.solve(t, {"k2": torch.exp(log_k2)})
    off = torch.sum((r.y.lower - data) ** 2)
    off.backward()
    return off

for _ in range(5):
    optimiser.step(loss)
print("k2:", torch.exp(log_k2).item())
```

```text
k2: 0.30000023179927177
```

What a solve inside JAX and PyTorch can do: [What can be in the program](jax-and-pytorch.md#what-can-be-in-the-program).
