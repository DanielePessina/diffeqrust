# All methods

Every method, its order, and its options. To choose one, read [Choose a method](methods.md).

## The methods

The names are those of Python. In Rust, `BDF` is `Bdf` and `TRBDF2` is `TrBdf2`; the others are the same.

| Family | Methods | Order | Work in one step |
|---|---|---|---|
| Multistep | `BDF` | 1 to 5, or to 6 if you ask for it, chosen as it goes | one system of equations, by Newton's method |
| Rosenbrock | `Rosenbrock23` | 2 | one factorisation, and one linear solve per stage. No iterations |
| | `Rodas3P` | 3 | |
| | `Rodas4`, `Rodas4P`, `Rodas4P2` | 4 | |
| | `Rodas5`, `Rodas5P` | 5 | |
| | `Rodas6P` | 6 | |
| Diagonally implicit Runge-Kutta (ESDIRK) | `TRBDF2` | 2 | Newton's method for one stage after another |
| | `Kvaerno3` | 3 | |
| | `Kvaerno4`, `KenCarp4` | 4 | |
| | `Kvaerno5`, `KenCarp5` | 5 | |
| Fully implicit Runge-Kutta | `Radau5` | 5 | Newton's method for three stages together |
| Explicit Runge-Kutta | `Bs3` | 3 | only evaluations. Not for stiff models |
| | `Dopri5`, `Tsit5` | 5 | |
| One after the other | `Auto` | | begins with `Tsit5`, and goes on with `BDF` if the model is stiff: [Let the solver decide](methods.md#let-the-solver-decide) |

The papers are named in `crates/bde/src/methods/`, at the top of each family's file and next to the coefficients.

All methods have events, saved times, batches and derivatives. `Rosenbrock23` and the explicit methods cannot solve DAEs, which are models with a `constraint` or a singular mass matrix.

## Options

The method and its accuracy are one object, which `solve`, `solve_many` and a `Simulator` accept as `solver`:

```python
from diffeqrust import BDF

r = model.solve(t, solver=BDF(rtol=1e-8, atol=1e-10))
```

An option that a method does not have is an error in the line that has it.

| Option | Methods | Default | |
|---|---|---|---|
| `rtol` | all | `1e-6` | the tolerance relative to the state: [Check the accuracy](accuracy.md#what-the-tolerances-mean) |
| `atol` | all | `1e-9` | the tolerance close to zero. A number, or a dictionary with some states, such as `{"lower": 1e-6}`, or `"auto"`, which [follows the size of each state](accuracy.md#choose-atol-for-small-states) |
| `max_step` | all | no limit | the longest step |
| `max_steps` | all | 100,000 | after so many steps the solve fails |
| `first_step` | all | the solver decides | the first step, at the start and after each event or dose |
| `check_gradient` | all | `True` | with `False`, a gradient that goes backwards is faster, but can be wrong: [Without the gradient check](fitting.md#without-the-gradient-check) |
| `nonstiff` | `Auto` | `Tsit5` | the first method: `Tsit5` or `Dopri5`, also with options of its own, as in `Tsit5(safety_factor=0.8)` |
| `stiff` | `Auto` | `BDF` | the second one: any implicit method, also with options of its own, as in `BDF(max_order=6)` |
| `max_order` | `BDF` | 5 | the highest order, from 1 to 6 |
| `linear_solver` | `BDF` and ESDIRK | `"auto"` in `BDF`, `"lu"` in ESDIRK | `"lu"`, `"gmres"`, or `"auto"`, which takes whichever is less work: [LU or GMRES](gmres.md). For a large model, try `"auto"` |
| `keep_jacobian` | `BDF` and ESDIRK | the solver decides | for how many steps a Jacobian is kept: [Keeping a Jacobian](jacobian-reuse.md) |
| `min_newton_iterations` | `BDF` | 1 | each step has at least so many iterations of Newton's method |
| `max_newton_iterations` | `BDF`, `Radau5` and ESDIRK | 4 in `BDF`, 7 in `Radau5`, 6 in ESDIRK | after so many iterations without success, a step is tried again with a new Jacobian, or shorter. ESDIRK methods count them for each stage |
| `newton_tol` | `BDF`, `Radau5` and ESDIRK | 0.1, in `Radau5` about 0.03, in `Kvaerno3` 0.01 | the part of the allowed error that Newton's method may leave |
| `safety_factor` | all except `BDF` and `Auto` | 0.9, in ESDIRK 0.7 | the next step is this part of the longest one that the error estimate allows. Smaller: shorter steps, of which fewer are repeated |
| `accelerate` | all except explicit | `True` | on a Mac, Apple's Accelerate factors large full blocks. With `False`, results are rounded in the same way on every computer |

With GMRES, no Jacobian is made where evaluating the equations is cheaper. Models with a `constraint` or a mass matrix, derivatives, and an infinite `atol` always use LU.

## Newton's method and the step size

`BDF`, `Radau5` and the ESDIRK methods solve the equations of each step with Newton's method, in iterations that come closer and closer. The defaults suit most models. Change an option if a solve shows one of these signs, and compare `r.stats` and [the error](accuracy.md) before and after:

| Sign | Option |
|---|---|
| one step in twenty or more is in `stats["rejected"]`, in a model with a `constraint` | `newton_tol=0.01`, or `BDF(min_newton_iterations=2)`: [Strongly curved constraints](constraints.md#strongly-curved-constraints) |
| many steps are rejected, with a method that has `safety_factor` | a smaller `safety_factor`, so that fewer steps are repeated |
| the solve misses something short right after the start or a dose | `first_step`, as long as that |
| the Jacobian is slow to compute, and there are many in `stats["jacobians"]` | a larger `max_newton_iterations`, which gives an old Jacobian more attempts |

A smaller `newton_tol` makes a step more exact and costs more evaluations. Below about 1e-4 that mostly gains nothing, since the error of the method itself stays, and at tight tolerances rounding can keep Newton's method from getting there, so that the solve fails.

Rosenbrock and explicit methods also follow how the error changes, which makes `safety_factor` stronger there: 0.8 in place of 0.9 gives steps about a third shorter. `BDF` has no `safety_factor`, as it divides the step by another number for each order.

What all methods have, such as `rtol` and `first_step`, belongs to `Auto` itself. Its `first_step` is for the method that begins.

## Order 6 in BDF

`BDF(max_order=6)` lets a step have order 6. Try it for a large model at a tight tolerance, since a higher order allows longer steps on a smooth solution and a step costs about the same: at the error that order 5 has with `rtol=1e-9`, `egfr` takes 0.74 of the time and `lorenz96` 0.67 (31 December 2026, M1 Pro, one thread). At `1e-6` most small models gain nothing.

Order 6 is not the default because it is stable only for solutions that fade with little oscillation. In numbers, the eigenvalues of the Jacobian must lie within 18 degrees of the negative axis, against 52 for order 5. After a failed step of order 6 the solver therefore goes back to order 5, and waits 100 steps before it tries again, then 200, then 400. With this wait it solves the stiff models that oscillate as well, but some of them need up to 18 % more steps than with order 5. Stay with the default if the fast parts of your model oscillate while they fade, as in a damped beam.
