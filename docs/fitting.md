# Fit a model to data

Fit with the package of your choice, such as SciPy, Ipopt, pyPESTO or PyTorch. diffeqrust gives it the simulated values and their derivatives.

## A fit with SciPy

Water runs from an upper tank into a lower one, and out of it. The level of the lower tank was measured in two experiments, which began with different amounts. They share the rate `k1` of the upper tank. The lower one was opened less in the second experiment, so each has its own rate `k2`. This program finds the three rates. It needs SciPy:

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
    Experiment(
        times, t0=0, schedule={"pour": [(0, 50)]}, parameters={"k2": "k2_first"}
    ),
    Experiment(
        times, t0=0, schedule={"pour": [(0, 200)]}, parameters={"k2": "k2_second"}
    ),
]
sim = model.simulator(
    experiments,
    unknown=["k1", "k2_first", "k2_second"],
    observe=["lower"],
    log10=True,
)

# Measurements, made up here with known rates and 3 % noise.
true = [0.7, 0.3, 0.15]
noise = np.random.default_rng(1).standard_normal(12)
data = sim.values(np.log10(true)) * (1 + 0.03 * noise)

def residuals(x):
    return (sim.values(x) - data) / (0.03 * data)

def slopes(x):
    return sim.jacobian(x) / (0.03 * data)[:, None]

fit = least_squares(residuals, np.log10([1.0, 0.1, 0.1]), jac=slopes)
for name, rate in zip(sim.names, 10**fit.x):
    print(name, rate)
```

```text
k1 0.7055658476553271
k2_first 0.2990111278140509
k2_second 0.1491594357251699
```

- An `Experiment` is one solve: its times, schedule and start, and the parameters that differ. A parameter is a number, or the name of an unknown, such as `"k2_first"`. It starts at its first time, or at `t0`. Its start can be [at rest](steady-starts.md).
- A `Simulator` connects the model to the optimiser. One row of numbers `x` goes in, in the order of `sim.names`, and plain arrays come out.
- With `log10=True`, `x` has the logarithms of the rates. This keeps the rates positive, and suits rates of different size.

## Check the fit

- Start from several points, since an optimiser can end in the wrong place.
- If values are NaN, look at `sim.errors`. Parameters far from the answer can make a model that cannot be solved: [When a solve fails](failed-solves.md).
- Keep the error of the solver much smaller than the noise. If the optimiser stops early, a smaller `rtol` can help, because its gradient is then more exact.

## If you measure something other than a state

An instrument often shows something else, such as a level or a voltage. Give the model `outputs`, which compute it from the states, and name them in `observe`:

```python
with_level = Model(
    rhs,
    start={"upper": 0.0, "lower": 0.0},
    parameters={"k1": 1.0, "k2": 0.1, "area": 5.0},
    events={"pour": Event(add("upper"))},
    outputs=lambda t, y, p: {"level": y.lower / p.area},
)
sim_level = with_level.simulator(
    experiments,
    unknown=["k1", "k2_first", "k2_second", "area"],
    observe=["level"],
)
```

More about them: [Outputs](python.md#outputs).

## What a simulator gives

| | Gives | For |
|---|---|---|
| `sim.names` | the order of `x` | |
| `sim.values(x)` | all simulated values in one row | methods without derivatives, samplers |
| `sim.jacobian(x)` | values x unknowns | least squares |
| `sim.forward(x, v)` | how the values change if `x` moves along `v` | methods that use products only |
| `sim.backward(x, w)` | the gradient of `w · values` | the same, backwards |
| `sim.value_and_gradient(x, loss)` | a number and its gradient; `loss(values)` returns a number and its derivative | Ipopt, quasi-Newton methods, Hamiltonian Monte Carlo |
| `sim.index` | experiment, time and name of each value | matching with a table of data |

- All experiments are solved together, on all cores. The digits do not depend on how many cores there are.
- `solver=` is the method with its tolerances, as in `solve`.
- `observe` names outputs or states. Without it, all outputs are observed, or all states of a model without outputs.
- A solve that fails gives NaN, and `sim.errors` has the reason for each experiment.
- One `Simulator` can be used from several threads.

If your optimiser wants one number and its gradient, give `value_and_gradient` a function that turns the values into that number, and into its derivative by each value:

```python
def loss(values):
    off = (values - data) / (0.03 * data)
    return 0.5 * off @ off, off / (0.03 * data)

value, gradient = sim.value_and_gradient(fit.x, loss)
print("misfit:", value)
```

```text
misfit: 1.998424290841319
```

## Without the gradient check

With many unknowns, the gradient [goes backwards](#forwards-or-backwards) through the steps of the solve. Then the solver also checks that its steps are short enough for the gradient. With `check_gradient=False` it does not, which takes about half the time with `BDF`. Most models do not need the check. But in some, such as heat that spreads soon after the start, the derivatives change much faster than the states. Their gradient is then wrong, and nothing tells you. So compare one gradient first:

```python
from diffeqrust import BDF

def gradient_with(check):
    simulator = model.simulator(
        experiments,
        unknown=["k1", "k2_first", "k2_second"],
        observe=["lower"],
        log10=True,
        gradient="backward",
        solver=BDF(check_gradient=check),
    )
    return simulator.value_and_gradient(np.log10([1.0, 0.1, 0.1]), loss)[1]

with_check, without = gradient_with(True), gradient_with(False)
print(np.allclose(with_check, without, rtol=1e-4))
```

```text
True
```

If they agree, leave the check out for the fit. Compare again where the fit ends.

## From files and tables

**A table of data.** `table.read` makes the experiments from a data frame of pandas or Polars, or from a dictionary of columns. Each row is a measurement or an event, and a row with an amount is an event:

```python
from diffeqrust import table

frame = {
    "id": [1, 1, 1, 2, 2],
    "hours": [0, 2, 8, 0, 4],
    "added": [50, 0, 0, 200, 0],
}
experiments = table.read(
    frame, experiment="id", time="hours", amount="added", to="pour"
)
print(model.simulator(experiments, unknown=["k2"], observe=["lower"]).values([0.1]))
```

```text
[ 37.96638449  24.94408285 144.8898174 ]
```

`to` names the event that adds the amounts. An experiment starts at its first row.

**A fitting problem in PEtab.** `petab.read` reads the model, the experiments and the unknowns. PEtab and SBML need the extra packages of `[petab]`: [Install](getting-started.md#extra-packages).

```python
from diffeqrust import petab

problem = petab.read("problem.yaml")
sim = problem.model.simulator(
    problem.experiments, problem.unknown, log10=problem.log10
)
```

Large models take a while to compile. `petab.read("problem.yaml", compilation_cache="compiled")` keeps the code in that folder: [Compile once](large-models.md#compile-once).

The misfit is yours to write, and the problem has what it needs:

- `problem.measurements` has a dictionary for each measurement. If its `transformation` is `"log"` or `"log10"`, then the noise is that of the logarithm.
- `problem.priors` says what was known about each unknown before: a distribution and its two parameters, or `None`.
- A condition can set how much there is of a species `x` at the start. In the experiment, that is the parameter `initial_x`, as a number or the name of an unknown.
- If the cells were at rest in another condition before an experiment, the experiment already [starts there](steady-starts.md).
- A measurement in the state at rest has the time infinity, and so has [the experiment](steady-starts.md#measure-at-rest).

`workflows/fit_petab.py` in the repository is a complete fit with all of this. What `petab.read` does not support raises an error that names it.

**A model in SBML.** Each species is a state: its concentration, or its amount if the file counts it as an amount (`hasOnlySubstanceUnits`). A species that a rule of the file gives follows from the others, and is no state. A parameter that the file gives a rate, or that an event changes, is a state:

```python
import libsbml
from diffeqrust.sbml import Network

document = libsbml.readSBMLFromFile("model.xml")
network_model = Network(document.getModel()).model()
```

diffeqrust reads a part of both formats. If a file uses something else, an error names it.

## Forwards or backwards

A gradient can be computed in two ways. Forwards costs more with every unknown. Backwards costs about the same for any number of them, but needs memory for every step. `value_and_gradient` chooses for you, and `gradient="forward"` or `"backward"` always goes one way.

Use `rtol=1e-5` or smaller, such as the default. With a looser tolerance, a fit that goes backwards can stop too early, as small changes of the steps make the loss jump a little.

To make it faster where that is safe: [Without the gradient check](#without-the-gradient-check).

How it chooses: [Sensitivities](sensitivities.md#how-a-simulator-chooses). To call both ways without a `Simulator`: [Derivatives](derivatives.md).
