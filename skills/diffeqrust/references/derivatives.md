# Derivatives and fits

Derivatives are exact and go through events, switches, constraints and steady starts. Do not write finite differences. The examples go on from each other.

```python
import numpy as np
from diffeqrust import BDF, Event, Experiment, Model, add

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
```

| You want | Use | Cost |
|---|---|---|
| all results by a few parameters | `sensitivities=["ke"]`, or `True` for all | grows with the parameters |
| the gradient of one number | `record=True`, then `r.backward(...)` | nearly the same for any number, and memory for each step |
| the change along one direction | `r.forward({"ka": 1.0})` | one more solve |
| a fit | `model.simulator(...)` | it chooses |

```python
r = model.solve(t, schedule=plan, sensitivities=["ke"])
assert r.sensitivities.y.blood.ke.shape == (97,)

data = np.zeros(97)
r = model.solve(t, schedule=plan, record=True)
g = r.backward({"blood": r.y.blood - data})  # the derivative of half the sum of squares by each saved value
assert g.parameters.ke < 0 and g.schedule.dose.shape == (2, 2)
```

- `backward` takes the derivative of your number by the results, not the number. For outputs: `r.backward(outputs={...})`.
- `g` has `parameters`, `start` and `schedule`.
- For a parameter that is an array, ask for all of it: `"k"`, not `"k[0]"`.

## Fit with a Simulator

One row of numbers goes in, plain arrays come out, so any optimiser works. Do not write your own loop over experiments.

```python
from scipy.optimize import least_squares

times = [0.5, 1, 2, 4, 8, 24]
experiments = [
    Experiment(times, t0=0, schedule={"dose": [(0, 50)]}),
    Experiment(times, t0=0, schedule={"dose": [(0, 200)]}, parameters={"ke": "ke_second"}),
]
sim = model.simulator(experiments, unknown=["ka", "ke", "ke_second"], observe=["blood"], log10=True)

true = np.log10([0.7, 0.3, 0.15])
data = sim.values(true)
fit = least_squares(
    lambda x: (sim.values(x) - data) / data,
    np.log10([1.0, 0.1, 0.1]),
    jac=lambda x: sim.jacobian(x) / data[:, None],
)
assert np.allclose(fit.x, true, atol=1e-3)
```

- A parameter of an `Experiment` is a number, or the name of an unknown that only it uses, such as `"ke_second"`.
- With `log10=True`, `x` has logarithms, which keeps rates positive. `log10=["ka"]` does it for some.
- `x` is in the order of `sim.names`. `sim.index` says to which experiment, time and name each value belongs.
- For one number and its gradient: `sim.value_and_gradient(x, loss)`, where `loss(values)` returns the number and its derivative by each value.
- A failed solve gives NaN. The reason is in `sim.errors`.
- Start from several points, and keep `rtol` at 1e-5 or smaller.

```python
def loss(values):
    off = (values - data) / data
    return 0.5 * off @ off, off / data

value, gradient = sim.value_and_gradient(np.log10([1.0, 0.1, 0.1]), loss)
assert gradient.shape == (3,)
```

`BDF(check_gradient=False)` can halve the time of a backward gradient, but for some models it is then wrong without a sign. Use it only after one comparison with the default, and compare again where the fit ends.

## Data and files

- `table.read(frame, experiment="id", time="hours", amount="dose", to="dose")` makes experiments from a data frame or a dictionary of columns. `to` is the name of the event.
- `petab.read("problem.yaml")` gives `model`, `experiments`, `unknown`, `log10`, `measurements` and `priors`. You write the misfit.
- `diffeqrust.sbml.Network(document.getModel()).model()` makes a model from SBML.

The first two are `from diffeqrust import table, petab`. PEtab and SBML need the extra packages `[petab]`.

## JAX

Needs `[jax]`, and 64-bit numbers. The equations stay in NumPy; only what is around the solve is JAX:

```python
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)
jmodel = model.to_jax()

def misfit(p):
    return jnp.mean(jmodel.solve(t, p, schedule=plan).y.blood ** 2)

assert jax.grad(misfit)({"ka": 1.0, "ke": 0.1})["ke"] < 0
```

`jit`, `vmap`, `grad`, `jvp`, `jacfwd` and `jacrev` work. `vmap` takes the place of `solve_many`. The saved times are fixed in a compiled function.

## PyTorch

Needs `[torch]`. Use tensors of `float64`:

```python
import torch

ke = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)
r = model.to_torch().solve(t, {"ke": ke}, schedule=plan)
torch.mean(r.y.blood ** 2).backward()
assert ke.grad < 0
```

For many solves `solve_many`, for a Jacobian `torch.func.jacrev`. `torch.func.jacfwd` and `torch.func.vmap` do not work.

Neither has second derivatives. For a sum of squares, `J.T @ J` is the usual approximation.

More: [Derivatives](https://danielepessina.github.io/diffeqrust/derivatives.html), [Fit a model to data](https://danielepessina.github.io/diffeqrust/fitting.html), [JAX and PyTorch](https://danielepessina.github.io/diffeqrust/jax-and-pytorch.html).
