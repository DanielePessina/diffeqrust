# JAX and PyTorch

A solve can be one step in a JAX or PyTorch program. Gradients go through it, with exact derivatives. The equations themselves are written with NumPy. What goes into a solve and what you do with its result can be anything in JAX or PyTorch, such as a neural network.

## In JAX

This needs the extra packages of `[jax]`: [Install](getting-started.md#extra-packages). `model.to_jax()` gives the model for JAX. Here `grad` gives the derivatives of a misfit by two parameters:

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
)
t = np.linspace(0, 48, 97)
plan = {"pour": [(0, 100), (24, 50)]}
data = model.solve(t, {"k2": 0.2}, schedule=plan).y.lower  # made up, with k2 = 0.2

jmodel = model.to_jax()

def loss(p):
    r = jmodel.solve(t, p, schedule=plan)
    return jnp.mean((r.y.lower - data) ** 2)

gradient = jax.grad(loss)({"k1": 1.0, "k2": 0.1})
print(gradient["k1"], gradient["k2"])
```

```text
-40.8969499108473 -8335.558553934135
```

- `jmodel.solve` takes the arguments of `model.solve`, and its result has `y`, `outputs` and `ok`.
- `jit`, `vmap`, `grad`, `jvp`, `jacfwd` and `jacrev` work, by parameters, by the start, and by the times and amounts in the schedule.
- `vmap` runs many solves at once on all cores, so there is no `solve_many`.
- `grad` by more than 30 numbers goes [backwards](derivatives.md#one-number-by-many-parameters) by itself.
- The saved times are fixed when JAX compiles the function.

## In PyTorch

This needs the extra packages of `[torch]`. Tensors go in and come out, and `backward` goes through the solve. This goes on from the program above:

```python
import torch

tmodel = model.to_torch()
k1 = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
k2 = torch.tensor(0.1, dtype=torch.float64, requires_grad=True)

r = tmodel.solve(t, {"k1": k1, "k2": k2}, schedule=plan)
torch.mean((r.y.lower - torch.tensor(data)) ** 2).backward()
print(k1.grad.item(), k2.grad.item())
```

```text
-40.89732206928616 -8335.557353211929
```

- Parameters, the start, and the times and amounts in the schedule can be tensors. The results are 64-bit tensors.
- `tmodel.solve_many` solves many at once.
- For a Jacobian, use `torch.func.jacrev(residuals)(p)`, which solves once and then goes back for all residuals at once, on all cores.

## What can be in the program

| | |
|---|---|
| The equations | NumPy. Functions of `jnp` or `torch` in them are an error when the model is made |
| The processor | the solver runs on the CPU. JAX and PyTorch move the numbers to and from a GPU |
| Derivatives | first derivatives. For the second derivatives of a sum of squares, use `J.T @ J` with `J = jax.jacfwd(residuals)(p)`, which is the usual approximation |
| `torch.autograd.functional.jacobian` | works, and goes back for one residual after another. With `vectorize=True` it is an error, as are `torch.func.jacfwd` and `torch.func.vmap` |
| `Model.from_function` | `to_torch()` solves these models, without gradients. `to_jax()` needs a model written in Python |
