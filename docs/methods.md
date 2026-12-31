# Choosing a method and a tolerance

**Start with BDF.** It is the default in Python, and suits stiff models of any size. A model is **stiff** if some parts of it change much faster than others. An explicit method then needs very many small steps, even where the solution is smooth.

| Your model | Try | Because |
|---|---|---|
| Not sure, or large and stiff | `BDF` | few factorisations, which are the main cost in large models |
| Small and stiff | `Rodas5P` | no iterations in a step |
| Stiff, and needs high accuracy | `Radau5` | order 5, and stable however stiff the model is |
| Not stiff | `Tsit5` | a step only evaluates the equations |

These are starting points. If speed matters, time two or three methods on your model, and compare their errors too: the same tolerance does not give the same error.

## All methods

The names are those of Python. In Rust, `BDF` is `Bdf` and `TRBDF2` is `TrBdf2`; the others are the same.

| Family | Methods | Order | Work in one step |
|---|---|---|---|
| Multistep | `BDF` | 1 to 5, chosen as it goes | one system of equations, by Newton's method |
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

The papers are named in `crates/bde/src/`, at the top of each family's file and next to the coefficients.

All methods have events, saved times, batches and derivatives. `Rosenbrock23` and the explicit methods cannot solve DAEs, which are models with a `balance` or a singular mass matrix.

## Tolerances

In each step the solver estimates its error, and keeps it below `atol + rtol * |y|`.

- `rtol` is relative to the state: `1e-6` asks for about six correct digits in each step. The default is `1e-6`.
- `atol` matters for states close to zero. Set it well below the smallest value that you care about. The default is `1e-9`, which is far too large if your states are around `1e-9` themselves.
- `atol` can differ by state.

**The error at the end can be larger than the tolerance**, because the errors of all steps add up. BDF is typically 10 to 50 times over it. To see how large it is, solve again with a tolerance 100 times smaller and compare. Measurements: [Error control](error-control.md).

## If a solve fails

In Python, `solve` raises a `SolveError` that says the reason, and `solve_many` puts it in `r.error`. In Rust, it is `report.status`.

| Python says | Status in Rust | Usual reason | Try |
|---|---|---|---|
| too many steps | `MaxSteps` | a stiff model with an explicit method, or two events that keep causing each other | `BDF` |
| no step was short enough | `StepTooSmall` | the solution goes to infinity or jumps, or the tolerance is too tight | look at the state at the time where it stopped |
| became NaN or infinite | `NonFinite` | the equations gave NaN or infinity, such as the logarithm of a negative state | guard that expression |
| the matrix of the method is singular | `Singular` | the matrix of the method cannot be factored, often because an equation is missing | check the equations |
| no state in which every balance holds | `Inconsistent` | no state near the start, or after an event, satisfies the constraints | a better first guess |

The rest is in [solve.rs](../crates/bde/src/solve.rs).
