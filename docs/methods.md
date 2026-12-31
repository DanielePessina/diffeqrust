# Methods and tolerances

**Start with BDF.** It is the default in Python, and suits stiff models of any size. A model is **stiff** if some parts of it change much faster than others, such as a fast reaction next to a slow one. Explicit methods can solve these models too, but they need very many small steps, even where the solution is smooth.

| Your model | Try | Because |
|---|---|---|
| Stiff, or you are not sure | `BDF` | it was the fastest on most stiff models that we timed, small and large |
| Stiff, and needs high accuracy | `Radau5` | order 5, and stable however stiff the model is |
| Not stiff | `Tsit5` | a step only evaluates the equations, so it costs little |

These are starting points. If speed matters, time two or three methods on your model, and compare their errors too, since the same tolerance does not give the same error.

If you do not know whether a model is stiff, begin with `BDF` and then try `Tsit5`. In a stiff model, `Tsit5` can end with "too many steps", and then you know.

## Measured times

Each cell has the time of one solve in milliseconds, and in brackets the error that it reached.

| Kind | Model | States | `BDF` | `Kvaerno5` | `Rodas5P` | `Tsit5` |
|---|---|---:|---:|---:|---:|---:|
| Small and stiff | `robertson`, a chemical reaction | 3 | 0.53 (6e‑8) | 0.64 (1e‑8) | 0.81 (4e‑9) | – |
|  | `drug`, a drug that binds its target, 14 doses | 5 | 1.4 (1e‑7) | 2.4 (1e‑7) | 2.5 (1e‑8) | 8.5 (5e‑8) |
|  | `boehm`, cell signalling | 8 | 0.27 (9e‑10) | 0.53 (9e‑10) | 0.45 (5e‑11) | – |
|  | `astrochem`, chemistry between the stars | 14 | 0.55 (5e‑8) | 1.5 (5e‑8) | 1.3 (1e‑9) | – |
|  | `pollution`, chemistry of the air | 20 | 0.4 (1e‑8) | 1.4 (1e‑8) | 0.93 (3e‑10) | – |
| Reaction network | `egfr`, cell signalling | 356 | 3.9 (2e‑9) | 59.6 (2e‑9) | 132 (2e‑10) | 3.4 (4e‑10) |
|  | `bcr`, cell signalling | 1,122 | 7,183 (3e‑8) | 29,330 (2e‑8) | – | – |
| Line or grid | `akzo`, a drug that enters tissue | 401 | 15.7 (9e‑8) | 84.3 (9e‑8) | 74.9 (5e‑9) | – |
|  | `nerve`, a signal along a nerve | 4,000 | 346 (2e‑7) | 1,650 (2e‑7) | 1,681 (5e‑8) | – |
|  | `cahn_hilliard`, a mixture that separates | 4,096 | 630 (1e‑8) | 3,521 (1e‑8) | 11,040 (2e‑9) | – |
|  | `brusselator`, a reaction that spreads | 8,192 | 152 (1e‑7) | 1,766 (4e‑8) | 3,749 (4e‑8) | – |
| Every state acts on every other | `coagulation`, particles that stick together | 500 | 49.7 (3e‑9) | 312 (3e‑9) | 514 (2e‑10) | 27.9 (3e‑9) |
| With constraints (DAE) | `amplifier`, an electronic circuit | 8 | 5 (1e‑9) | 58.5 (2e‑9) | 42.8 (2e‑9) | – |
|  | `foodweb`, predators and prey on a grid | 5,000 | 319 (1e‑9) | 596 (5e‑10) | 634 (9e‑11) | – |
| Not stiff | `lotka_volterra`, predators and prey | 2 | 1.8 (6e‑6) | 2.8 (6e‑6) | 2.6 (1e‑6) | 0.6 (8e‑8) |
|  | `pleiades`, seven stars | 28 | 3.4 (3e‑5) | 9.2 (8e‑6) | 8.5 (2e‑6) | 0.46 (2e‑7) |
|  | `lorenz96`, a simple model of weather | 1,000 | 5.9 (8e‑7) | 64 (7e‑7) | 60.6 (6e‑8) | 1 (3e‑8) |

What this shows:

- **`BDF` is a good default.** It had the shortest time on all models here that are not listed as "not stiff", except `egfr` and `coagulation`, where `Tsit5` was faster.
- **`Tsit5` was the fastest on all three models that are not stiff**, and it also had the smallest errors there.
- **`Tsit5` can suit a large model too.** On `egfr` and `coagulation` it needed less time than `BDF`, so it is worth a try on reaction networks and on models where every state acts on every other.
- **`Rodas5P` often reached a much smaller error than the others**, so part of its longer time paid for accuracy that `BDF` did not give. The table therefore cannot say which of the two is faster at a loose tolerance.

How to read the numbers:

- Every method was run at `rtol` 1e-9 and 1e-10. The table has the time at the smallest error that all methods for that model reached. If a method was more accurate than that in both runs, or faster in its more accurate one, the table has that run. **At the default `rtol` of 1e-6 the order can differ.**
- The error is the largest at any saved time. At each time it is the root mean square over the states of the error relative to the state.
- The time to compile the model is not included. The other settings are the defaults.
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
