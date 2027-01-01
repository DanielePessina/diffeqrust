# Fit a model to data

This package does not fit. It gives an optimiser or a sampler what it needs: simulated values, and their exact derivatives. A complete program with SciPy is in [Examples](examples.md#a-fit-with-gradients).

## A simulator

Optimisers such as Ipopt, pyPESTO, Ceres and SciPy want one row of numbers `x` in, and plain arrays out. A `Simulator` is that connection. It knows nothing about any of them, or about noise or likelihoods.

Here a mouse and a human got a drug. They share the rate `ka`, and each has its own `ke`. The `model` also has a parameter `weight`, which is known:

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

- All experiments are solved together, on all cores. Where there are fewer than five, with many unknowns, `jacobian` also spreads the unknowns over the cores, with implicit methods and from 16 states on. The digits do not depend on how many cores there are.
- `solver=` is as everywhere. The way to the gradient in `value_and_gradient` is chosen by `gradient=`: `"auto"`, the default, goes backwards for many unknowns; `"forward"` and `"backward"` always go one way. See [Forwards or backwards](#forwards-or-backwards).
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

Each of these gives a list of `Experiment`, for `model.simulator`. The table has one row for each measurement or dose; a row with an amount is a dose. An experiment starts at its first row. `sbml` and `petab` need the extra packages of `[petab]`, see [Install](getting-started.md#install). They know only a part of both formats; anything else is an error that names it.

## Forwards or backwards

There are two ways to a gradient. Forwards costs more with every unknown. Backwards costs about the same for any number of them, but needs memory for every step: with `BDF`, about 8 bytes for each state. So 1000 steps of 100 states need about 1 MB.

`gradient="auto"` is the default. It goes backwards if one solve needs more than 16 sensitivities, more than 24 with `BDF`, or more than 48 with an explicit method. An unknown that only `outputs` uses needs none, and unknowns that never occur in the same experiment share one. Where there is no way back, such as without room for the steps, it goes forwards. The choice depends on the problem and not on the number of cores. Only the room for the steps depends on the memory of the computer.

**Backwards, use `rtol=1e-4` or smaller.** The default, `1e-6`, is fine. With a looser tolerance, a fit that goes backwards can stop a little too early: with `BDF` and `rtol=1e-3`, 6 of 60 fits of a diffusion did, and none with `1e-4`.

Backwards, `BDF` and `Radau5` solve at a tenth of the tolerance that you give. Otherwise their gradient would be less exact than forwards, as only one sensitivity decides on the steps and not each of them. So the values that `loss` gets are also more exact than those of `sim.values`. In our trials the gradient was then more exact than forwards in most cases. With the other methods its error was two to four times as large as forwards, but seldom above the tolerance.

`jacobian` always goes forwards. To call both ways without a `Simulator`: [Sensitivities](python.md#sensitivities).

## Before you trust the fit

- **Start from several points.** An optimiser can end in the wrong place.
- **Look at `sim.errors`** if values are NaN. Some parameters far from the answer make a model that cannot be solved: [When a solve fails](failed-solves.md).
- **Solve tighter than you measure.** The error of the solver should be much smaller than the noise. If the optimiser stops early, a smaller `rtol` can help, because its gradient is then more exact.
- **Use `log10=True`** for rates. It keeps them positive, and suits rates of very different size.
