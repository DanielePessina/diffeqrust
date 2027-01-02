# Constraints

Some states follow from an equation that holds at every time, such as a reaction so fast that it is always in balance, or a sum that is fixed. Write such a state with `constraint(a, b)`, which says that `a` equals `b`. A model with such equations is called a [DAE](glossary.md#dae).

## A state that follows from an equation

The molecules of a substance form pairs. Pairs form and fall apart much faster than the substance decays, so single molecules and pairs are always in balance: there are `k * single**2` pairs. Only single molecules decay. The model follows the total amount, and `single` follows from it:

```python
import numpy as np
from diffeqrust import Model, constraint

def rhs(t, y, p):
    pairs = p.k * y.single**2
    return {
        "total": -p.decay * y.single,
        # a pair has two molecules
        "single": constraint(y.total, y.single + 2 * pairs),
    }

model = Model(
    rhs, start={"total": 10.0, "single": 1.0}, parameters={"k": 0.5, "decay": 0.2}
)
t = np.linspace(0, 20, 41)
r = model.solve(t)

print("single at the start:", r.y.single[0])
print("single at the end:", r.y.single[-1])
```

```text
single at the start: 2.7015621186955325
single at the end: 1.1351106115416365
```

- `total` has a rate, as in every model. `single` has a `constraint` in place of one.
- The start of `single` is a first guess. The solver finds the value that satisfies the constraint before it begins, so the result starts with about 2.7. If there are several solutions, it finds one near the guess.
- The constraint holds to the accuracy of the solve, which the tolerances set.

## Which equations are possible

It must be possible to compute the states without a rate from the constraints and the other states. In the example, `single` follows from `total`. A model needs one constraint for each state without a rate, and each constraint can contain any of the states.

In the literature, this is a DAE of index 1. A pendulum in which `constraint` fixes the length of the rod has index 3, because the constraint does not say how large the force in the rod is. Write such a model with its angle, which needs no constraint.

## Methods, events and derivatives

`BDF`, the default, solves these models. So do all other [implicit](glossary.md#implicit) methods except `Rosenbrock23`. The [explicit](glossary.md#explicit) methods, such as `Tsit5`, cannot. [All methods](all-methods.md) has the list.

After an event, such as an amount added to `total`, the solver finds the states without a rate again. [Derivatives](derivatives.md) include the constraints too:

```python
r = model.solve(t, sensitivities=["k"])
print("change of single with k, at the start:", r.sensitivities.y.single.k[0])
```

```text
change of single with k, at the start: -2.2796489996607274
```

## Strongly curved constraints

In each step, `BDF` solves the equations with [Newton's method](all-methods.md#newtons-method-and-the-step-size), which treats them as straight lines. The more a constraint is curved, the more error this can leave, and the solver then rejects steps. With a smaller `newton_tol`, less error is left. Here a machine stretches a spring that becomes much harder with its length:

```python
from diffeqrust import BDF

def rhs(t, y, p):
    return {
        "force": np.cos(t) * (1 + 3 * p.hard * y.stretch**2),
        "stretch": constraint(y.force, y.stretch + p.hard * y.stretch**3),
    }

spring = Model(rhs, start={"force": 0.0, "stretch": 0.0}, parameters={"hard": 100.0})
for newton_tol in (0.1, 0.01):
    r = spring.solve([0, 20], solver=BDF(rtol=1e-8, newton_tol=newton_tol))
    print(newton_tol, r.stats["accepted"] + r.stats["rejected"], "steps")
```

```text
0.1 1918 steps
0.01 1444 steps
```

`newton_tol=0.1` is the default. Each step costs more with 0.01, so compare `r.stats["evals"]` too: here it falls by 12 %. If the constraint is less curved, it can rise instead.

`BDF(min_newton_iterations=2)` is for the same kind of model. By default, `BDF` can stop after one iteration if an earlier step has shown that little error is left. With 2, it measures that in every step. In this example that saves nothing, and in most models it costs evaluations. Try it if `r.stats["rejected"]` stays above one in twenty.

## If the solve fails

If the solve ends with "no state in which every constraint holds", the guess is too far from a solution, or there is none: [When a solve fails](failed-solves.md).
