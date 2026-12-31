# Error control

A tolerance is a promise about one step: the estimated error of that step stays below `atol + rtol |y|`, in the RMS over the states. The error at the end can be larger, because the errors of all steps add up and the model can make them grow. So we measure it.

`atols` in `Options` gives each state its own absolute tolerance. Infinity leaves a state out of the test.

## Between steps

Saved times and events need states inside a step. Those come from a polynomial, and the usual error estimate says nothing about it. Other solvers normally leave this unchecked.

When a step has a saved time or an event inside, we put the polynomial into the equation at one point, and solve with the matrix of the method to turn what is missing into an error of the state (`Track.defect`). If that is over the tolerance, the step is repeated with a shorter one. This costs one evaluation and one solve, and only in those steps.

Largest error at 40 saved times, as a multiple of the tolerance `rtol = 1e-9`, before and after:

| | Robertson | van der Pol | Oregonator | HIRES |
|---|---|---|---|---|
| Kvaerno5 | 582 → 2 | 21,096 → 98 | 549 → 6 | 20,684 → 4 |
| KenCarp5 | 3,520 → 8 | 22,532 → 280 | 3,279 → 376 | 425 → 11 |
| Radau IIA | 13 → 1 | 50 → 2 | 21 → 17 | 837 → 15 |
| Rodas5P | 1 → 1 | 6 → 6 | 0.6 → 0.5 | 6 → 0.2 |
| BDF | 12 → 12 | 508 → 472 | 373 → 373 | 28 → 28 |
| TR-BDF2 | 153 → 161 | 19,963 → 19,963 | 30,801 → 38,175 | 2,279 → 1,835 |

Methods with long steps gain the most, and need up to 1.8 times as many steps for it, counting repeated ones. The last two lines are errors that add up over the steps, which no control of single steps removes; TR-BDF2 is a method for loose tolerances.

These numbers are of 30 December 2026, measured with an earlier version of this solver. BDF at `rtol = 1e-3` on the Oregonator is 1,000 times over: a small error moves the moment of the next ignition.

## When a step is too short

The shortest step depends only on the time: `4 eps |t|`, about what still moves `t` in rounding (`least_step` in `crates/bde/src/solve.rs`). At `t = 0` it is 1e-40, which only ends a solve that fails with every step. The length of the solve has no part in it: Robertson's problem to 1e11 needs steps of 1e-6 at its start.

If a solve ends there, the status says why the last attempt failed:

| Status | What |
|---|---|
| `NonFinite` | a number was NaN or infinite |
| `Singular` | the matrix had no factors |
| `StepTooSmall` | all was finite, but the error stayed too large: the solution goes to infinity or jumps, or the tolerance is too tight. Far from `t = 0`, a fast start can also need steps that the time cannot show; then count the time from the start |

At the start of a DAE, `settle` first tries a step of `1e-9` of the way to the end, and shorter ones if that fails. A constraint that depends on the time is looked at over a time in which the states change by at most a thousandth.

## An estimate that is blind

The error estimate of Rodas5 is exactly zero for a term that depends only on the time: with `y' = 30 sin(100 t)` it would take 19 steps over 32 periods and report success. That comes with the published coefficients. So when a model depends on the time, Rodas5 uses the check above in every step.

## DAEs

- A mass matrix can be singular without an empty row. We find out by solving with it.
- At the start, and after each event and dose, the state is moved onto the constraints (`crates/bde/src/start.rs`). What has a derivative keeps its value. If that fails, the status is `Inconsistent`.
- In BDF, an error that Newton's method leaves in a constraint does not fade with shorter steps, so there the speed of convergence is measured in each step.

- In ESDIRK that speed is measured in every stage, for the same reason. On the food web, at 40 saved times and tolerances from 1e-3 to 1e-7, its errors were up to 43 times the tolerance, and now up to 15; in the middle 6.8 before and 2.1 now. It takes up to 16% more instructions at the same tolerance, and fewer evaluations at equal error (0.77 times).

**Open: the transistor amplifier.** Its errors stay above the tolerance with most methods, also with this rule. Largest error at 40 saved times, as a multiple of the tolerance (30 December 2026, also with the earlier version; the reference is Radau IIA at 1e-12):

| | 1e-3 | 1e-5 | 1e-7 | 1e-9 |
|---|---:|---:|---:|---:|
| Rodas3P | 1.6 | 7.2 | 31 | too many steps |
| Rodas4 | 0.3 | 0.5 | 1.0 | 3.8 |
| Rodas4P | 1.6 | 1.7 | 1.8 | 3.1 |
| Rodas4P2 | 0.3 | 5.5 | 6.5 | 2.4 |
| Rodas5 | 0.1 | 0.1 | 1.1 | too many steps |
| Rodas5P | 0.1 | 0.1 | 1.0 | 1.7 |
| Rodas6P | 0.0 | 0.1 | 0.5 | 9.2 |
| TR-BDF2 | 2.4 | 8.2 | 37 | too many steps |
| Kvaerno3 | 2.3 | 4.8 | 10 | too many steps |
| Kvaerno4 | 2.1 | 1.3 | 1.0 | 2.1 |
| Kvaerno5 | 2.6 | 7.0 | 12 | 2.5 |
| KenCarp4 | 3.1 | 5.5 | 8.6 | 8.4 |
| KenCarp5 | 3.7 | 3.6 | 3.2 | 6.7 |
| BDF | 8.9 | 6.4 | 11 | 23 |
| Radau IIA | 0.9 | 2.1 | 3.0 | 2.5 |

The error at the end is below the tolerance for nearly all of them, so it comes and goes on the way. Between these tolerances it is up to 26 times (Kvaerno5 at 2e-7). The cause is not known.

At `rtol = 1e-12` the amplifier needs more than 100,000 steps with Rodas6P, so its reference, by Radau IIA, has no second method to confirm it at that tolerance.
