# Solvers and their options

The method and its tolerances are one object, given as `solver=` to `solve`, `solve_many` and `simulator`. All options are named, and one that the method does not have is an error.

```python
import numpy as np
from diffeqrust import Auto, BDF, Dopri5, Model, Rodas5P, Tsit5

def rhs(t, y, p):
    return {"slow": -y.slow, "fast": p.rate * (y.slow - y.fast)}

model = Model(rhs, start={"slow": 1.0, "fast": 0.0}, parameters={"rate": 1000.0})
for solver in (BDF(rtol=1e-8, atol=1e-10), Rodas5P(), Auto(rtol=1e-8, nonstiff=Dopri5, stiff=Rodas5P)):
    r = model.solve([0, 10], solver=solver)
    assert abs(r.y.slow[-1] - np.exp(-10)) < 1e-6
```

## All methods

| Family | Method | Order | When |
|---|---|---|---|
| Multistep | `BDF` | 1 to 5, or 6 | the default: stiff models of any size, and constraints |
| Rosenbrock, without iterations | `Rosenbrock23` | 2 | no constraints |
| | `Rodas3P` | 3 | |
| | `Rodas4`, `Rodas4P`, `Rodas4P2` | 4 | |
| | `Rodas5`, `Rodas5P` | 5 | `Rodas5P`: small stiff models at tight tolerances |
| | `Rodas6P` | 6 | |
| ESDIRK, Newton's method for each stage | `TRBDF2` | 2 | |
| | `Kvaerno3` | 3 | |
| | `Kvaerno4`, `KenCarp4` | 4 | |
| | `Kvaerno5`, `KenCarp5` | 5 | |
| Fully implicit | `Radau5` | 5 | stiff, high accuracy |
| Explicit | `Bs3` | 3 | not stiff, no constraints |
| | `Dopri5`, `Tsit5` | 5 | not stiff, no constraints. Begin with `Tsit5` |
| One after the other | `Auto` | | begins with `Tsit5`, goes on with `BDF` if the model is stiff |

An empty "When" means that there is no general reason to begin with it. To choose by speed, time two or three on the user's model and compare their errors too: the same tolerance gives another error with each method.

All have events, batches and derivatives.

`Auto` never goes back to the first method. For derivatives and models with a constraint it uses the stiff method from the start, so it gains nothing there. Tolerances and the other options that all methods have belong to `Auto` itself, options of one method to that method: `Auto(rtol=1e-8, stiff=BDF(max_order=6))`.

## All options

| Option | Methods | Default | Change it when |
|---|---|---|---|
| `rtol` | all | `1e-6` | the result is not accurate enough. In a fit, `1e-5` or smaller |
| `atol` | all | `1e-9` | states that matter are small. A number, a dictionary by state, or `"auto"` |
| `max_step` | all | no limit | a short event or pulse is missed |
| `max_steps` | all | 100,000 | a long solve really needs more. First check that the model is not stiff |
| `first_step` | all | the solver decides | something short right after the start or a dose is missed |
| `check_gradient` | all | `True` | a backward gradient is too slow, and one with `False` was compared and agrees |
| `nonstiff`, `stiff` | `Auto` | `Tsit5`, `BDF` | other methods suit the two parts |
| `max_order` | `BDF` | 5 | 6: a large, smooth model at a tight tolerance. Not if fast parts oscillate |
| `linear_solver` | `BDF` | `"auto"` | `"lu"` or `"gmres"`: only after timing both |
| `keep_jacobian` | `BDF`, ESDIRK | the solver decides | the Jacobian is slow plain Python: try 50 |
| `min_newton_iterations` | `BDF` | 1 | 2: a strongly curved constraint, and more than one step in twenty is rejected |
| `max_newton_iterations` | `BDF`, `Radau5`, ESDIRK | 4, 7, 6 | the Jacobian is slow and there are many: more |
| `newton_tol` | `BDF`, `Radau5`, ESDIRK | 0.1, about 0.03, 0.1 (0.01 in `Kvaerno3`) | 0.01: a strongly curved constraint. Not below 1e-4 |
| `safety_factor` | all but `BDF` and `Auto` | 0.9, in ESDIRK 0.7 | many steps are rejected: smaller |
| `accelerate` | all implicit | `True` | `False`: the same rounding on every computer. Only matters on a Mac |

## Read the work of a solve

`r.stats` is a dictionary: `accepted`, `rejected`, `evals`, `jacobians`, `factorisations`, `products`, `condition_changes`, and with `Auto` also `stiff_from`, the time of the change or `None`. Compare it and the error before and after each change of an option.

```python
steps = {type(s).__name__: model.solve([0, 10], solver=s).stats["accepted"] for s in (BDF(), Tsit5())}
assert steps["Tsit5"] > 5 * steps["BDF"]  # so the model is stiff
```

More: [Choose a method](https://danielepessina.github.io/diffeqrust/methods.html), [All methods](https://danielepessina.github.io/diffeqrust/all-methods.html), [Check the accuracy](https://danielepessina.github.io/diffeqrust/accuracy.html), [Timings](https://danielepessina.github.io/diffeqrust/timings.html).
