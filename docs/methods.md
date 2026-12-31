# Methods and tolerances

**Start with BDF.** It is the default in Python, and suits stiff models of any size. A model is **stiff** if some parts of it change much faster than others, such as a fast reaction next to a slow one. Explicit methods can solve these models too, but they need very many small steps, even where the solution is smooth.

| Your model | Try | Because |
|---|---|---|
| Stiff, or you are not sure | `BDF` | it was the fastest on most stiff models that we timed, small and large |
| Small and stiff, at a tight tolerance | `Rodas5P` | it has no iterations in a step, and was as fast as `BDF` there |
| Not stiff | `Tsit5` | a step only evaluates the equations, so it costs little |

These are starting points. If speed matters, time two or three methods on your model, and compare their errors too, since the same tolerance does not give the same error.

If you do not know whether a model is stiff, begin with `BDF` and then try `Tsit5`. In a stiff model, `Tsit5` can end with "too many steps", and then you know.

## Measured times

The time of one solve in milliseconds. In each row all methods are compared at the same error, the one that `BDF` made at that tolerance. The fastest is in bold.

**At the default tolerance**, `rtol=1e-6`:

| Kind | Model | States | Error | `BDF` | `Kvaerno5` | `Rodas5P` | `Radau5` | `Tsit5` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Small and stiff | `robertson`, a chemical reaction | 3 | 3e‑5 | **0.21** | 0.23 | 0.24* | 0.31* | – |
|  | `drug`, a drug that binds its target, 14 doses | 5 | 3e‑4 | **0.58** | 0.67 | 0.63* | 0.75* | 8* |
|  | `boehm`, cell signalling | 8 | 2e‑6 | **0.14** | 0.18* | 0.2* | 0.2* | – |
|  | `astrochem`, chemistry between the stars | 14 | 2e‑4 | **0.2** | 0.35* | 0.41* | 0.34* | – |
|  | `pollution`, chemistry of the air | 20 | 1e‑5 | **0.18** | 0.27 | 0.3* | 0.27 | – |
| Reaction network | `egfr`, cell signalling | 356 | 4e‑6 | 1.32 | 20.2 | 34.6* | 48.1 | **1.14**\* |
|  | `bcr`, cell signalling | 1,122 | 7e‑5 | **2,626** | 6,567 | – | – | – |
| Line or grid | `akzo`, a drug that enters tissue | 401 | 2e‑4 | **4.52** | 13.8* | 16.7* | 13.3* | – |
|  | `nerve`, a signal along a nerve | 4,000 | 2e‑4 | **85.2** | 400 | 366 | 342 | – |
|  | `cahn_hilliard`, a mixture that separates | 4,096 | 7e‑5 | **355** | 1,344* | 1,790* | 3,846* | – |
|  | `brusselator`, a reaction that spreads | 8,192 | 4e‑4 | **50** | 528* | 1,015* | 2,058* | – |
| Every state acts on every other | `coagulation`, particles that stick together | 500 | 5e‑6 | 14.7 | 97.9 | 168* | 387 | **9.4**\* |
| With constraints (DAE) | `amplifier`, an electronic circuit | 8 | 3e‑6 | **2.02** | 8.43 | 8.44 | 3.93 | – |
|  | `foodweb`, predators and prey on a grid | 5,000 | 1e‑6 | **108** | 216 | 202* | 379* | – |
| Not stiff | `lotka_volterra`, predators and prey | 2 | 1e‑2 | 0.49 | 0.75* | 0.74* | 1.08* | **0.21**\* |
|  | `pleiades`, seven stars | 28 | 1e‑1 | 0.96 | 2.4* | 2.48* | 2.71* | **0.19**\* |
|  | `lorenz96`, a simple model of weather | 1,000 | 2e‑3 | 1.79 | 19.5* | 14.9* | 22.9* | **0.35**\* |

**At a tight tolerance**, `rtol=1e-9`:

| Kind | Model | States | Error | `BDF` | `Kvaerno5` | `Rodas5P` | `Radau5` | `Tsit5` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Small and stiff | `robertson` | 3 | 1e‑7 | 0.41 | 0.41 | **0.27** | 0.5 | – |
|  | `drug` | 5 | 1e‑6 | 1.17 | 1.74 | **0.73** | 1.27 | 8.48 |
|  | `boehm` | 8 | 6e‑9 | **0.22** | 0.36 | 0.23 | 0.35 | – |
|  | `astrochem` | 14 | 3e‑7 | **0.4** | 0.97 | 0.41* | 0.47 | – |
|  | `pollution` | 20 | 7e‑8 | **0.32** | 1 | 0.38 | 0.58 | – |
| Reaction network | `egfr` | 356 | 9e‑9 | 2.84 | 45.1 | 47.7 | 107 | **1.98** |
|  | `bcr` | 1,122 | 2e‑7 | **5,231** | 17,640 | – | – | – |
| Line or grid | `akzo` | 401 | 5e‑7 | **11.5** | 55.8 | 24.1 | 29.4 | – |
|  | `nerve` | 4,000 | 1e‑6 | **235** | 1,192 | 894 | 814 | – |
|  | `cahn_hilliard` | 4,096 | 2e‑8 | **583** | 2,474 | 5,572 | too rough | – |
|  | `brusselator` | 8,192 | 9e‑7 | **111** | 815 | 2,094 | 2,423 | – |
| Every state acts on every other | `coagulation` | 500 | 2e‑8 | 36.4 | 233 | 236 | 950* | **19.5** |
| With constraints (DAE) | `amplifier` | 8 | 1e‑9 | **4.96** | too rough | 47.4 | 14.1 | – |
|  | `foodweb` | 5,000 | 8e‑9 | **220** | 389 | 290 | 564 | – |
| Not stiff | `lotka_volterra` | 2 | 5e‑5 | 1.24 | 1.81 | 1.31 | 1.66 | **0.29** |
|  | `pleiades` | 28 | 2e‑4 | 2.38 | 4.49 | 3.94 | 2.71 | **0.21** |
|  | `lorenz96` | 1,000 | 6e‑6 | 4.23 | 42 | 25.1 | 37.3 | **0.48** |

`*`: more than three times as accurate as the error in the row. That was the fastest of its runs that were accurate enough, so part of its time paid for accuracy that `BDF` did not give.

What this shows:

- **`BDF` is a good default.** At the default tolerance it was the fastest on every stiff model here, except `egfr` and `coagulation`, where `Tsit5` was faster.
- **`Tsit5` was the fastest on all three models that are not stiff.** It can suit a large model too, so it is worth a try on reaction networks and on models where every state acts on every other.
- **`Rodas5P` suits small stiff models at a tight tolerance.** It was the fastest on `robertson` and `drug`, and close to `BDF` on `boehm` and `astrochem`. At the default tolerance it took up to twice as long as `BDF` on the small models, but its errors were about 50 to 2,000 times smaller.
- **`Kvaerno5` and `Radau5` were the fastest nowhere here.**

How to read the numbers:

- Every method was run at several values of `rtol`, from 1e-6 to 1e-10. The time at the error of the row is read between two of its runs. If a run was both faster and more accurate, the table has that run.
- The error is the largest at any saved time. At each time it is the root mean square over the states of the error relative to the state.
- The time to compile the model is not included. The other settings are the defaults.
- "Too rough": not even the run with `rtol=1e-10` was accurate enough.
- "–" was not timed. Methods that are not in the table were not timed either, and there is no comparison yet for solves with many events.
- Measured on 31 December 2026 with commit `8125b0e`, on one core of an Apple M1 Pro. Your computer and your model will give other numbers.

## All methods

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

The papers are named in `crates/bde/src/`, at the top of each family's file and next to the coefficients.

All methods have events, saved times, batches and derivatives. `Rosenbrock23` and the explicit methods cannot solve DAEs, which are models with a `balance` or a singular mass matrix.

## Order 6 in BDF

`BDF(max_order=6)` lets a step have order 6. Try it for a large model at a tight tolerance, since a higher order allows longer steps on a smooth solution and a step costs about the same: at the error that order 5 has with `rtol=1e-9`, `egfr` takes 0.74 of the time and `lorenz96` 0.67 (31 December 2026, M1 Pro, one thread). At `1e-6` most small models gain nothing.

Order 6 is not the default because it is stable only for solutions that fade with little oscillation. In numbers, the eigenvalues of the Jacobian must lie within 18 degrees of the negative axis, against 52 for order 5. After a failed step of order 6 the solver therefore goes back to order 5, and waits 100 steps before it tries again, then 200, then 400. With this wait it solves the stiff models that oscillate as well, but some of them need up to 18 % more steps than with order 5. Stay with the default if the fast parts of your model oscillate while they fade, as in a damped beam.

## Tolerances

In each step the solver estimates its error, and keeps it below `atol + rtol * |y|`.

- `rtol` is relative to the state: `1e-6` asks for about six correct digits in each step. The default is `1e-6`.
- `atol` matters for states close to zero. Set it well below the smallest value that you care about. The default is `1e-9`, which is far too large if your states are around `1e-9` themselves.
- `atol` can differ by state.

**The error at the end can be larger than the tolerance**, because the errors of all steps add up. BDF is typically 10 to 50 times over it. To see how large it is, solve again with a tolerance 100 times smaller and compare. Measurements: [Error control](error-control.md).

What to do if a solve fails: [When a solve fails](failed-solves.md).
