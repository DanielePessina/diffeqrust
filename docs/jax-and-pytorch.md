# JAX and PyTorch

A solve can be one step in a JAX or PyTorch program, with exact derivatives. Complete programs: [Examples](examples.md#jax).

The examples go on from the model in [Getting started](getting-started.md#a-first-model): `model`, `rhs`, `t` and `plan` are those from there.

## In JAX

```python
jmodel = model.to_jax()

def loss(p):
    r = jmodel.solve(t, p, schedule=plan)
    return jnp.sum((r.y.blood - data) ** 2)

jax.grad(loss)({"ka": 1.0, "ke": 0.1})
```

`jmodel.solve` has the arguments of `model.solve`, and parameters that are left out keep their usual values. `r` has `y`, `outputs` and `ok`. `jit`, `vmap`, `grad` and `jacfwd` work, also by the start, and by the times and amounts of doses. `vmap` runs many solves at once, on all cores, so there is no `solve_many`. `grad` by more than 30 numbers goes backwards through the steps by itself. `jvp` then solves for one sensitivity along its direction, and `jacfwd` by five numbers, of which hundreds of parameters are made, for five. If times or amounts of doses move, each number that moves has its own sensitivity.

## In PyTorch

```python
tmodel = model.to_torch()

r = tmodel.solve(t, {"ka": ka, "ke": ke}, schedule=plan)      # tensors go in and come out
torch.sum((r.y.blood - data) ** 2).backward()
```

Parameters, start, and the times and amounts of doses can be tensors. `tmodel.solve_many` works in the same way. The results are 64-bit tensors.

For a Jacobian, use `torch.func.jacrev(residuals)(p)`: it solves once, and goes back for all residuals at once, on all cores. `torch.autograd.functional.jacobian` gives the same numbers, but goes back for one after another. Its `vectorize=True`, `jacfwd`, and `torch.func.vmap` of a solve are errors; for many solves there is `solve_many`.

Under it are only `solve(..., record=True)` and `backward`, so other frameworks can be connected in the same way.

## Limits in both

- **The equations** are ordinary Python with NumPy, as everywhere here. They cannot contain functions of `jnp` or `torch`, and so no neural network: that is an error when the model is made. What goes into a solve and what is done with its result can be anything.
- **On the CPU.** The solver runs there. JAX and PyTorch move the numbers, also from and to a GPU.
- **First derivatives only.** `jax.hessian`, or `grad` of `grad`, through a solve is an error of JAX: "Pure callbacks do not support JVP". In PyTorch it is one too: "a solve in PyTorch has only first derivatives". No wrong number comes out. For a sum of squares, `J.T @ J` with `J = jax.jacfwd(residuals)(p)` is the usual replacement.
- **JAX** needs 64-bit numbers, `jax.config.update("jax_enable_x64", True)`. The saved times are fixed when it compiles.
- **`Model.from_function`** has no derivatives. `to_torch()` solves such models, but not if a tensor needs a gradient. `to_jax()` is an error.
