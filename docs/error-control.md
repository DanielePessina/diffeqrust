# Error control

A tolerance is a promise about one step: the estimated error of that step stays below `atol + rtol |y|`, in the RMS over the states. The error at the end can be larger, because the errors of all steps add up and the model can make them grow. So we measure it.

`atol` is one number, or one for each state. Infinity leaves a state out of the test.

With `atol="auto"`, it is `rtol / 1000` times the largest value of each state so far (`crates/bde/src/stepping/adaptive_atol.rs`). The largest value is brought up to date after every accepted step, so a step is judged by what was known before it. In the first step, when nothing is known yet, `atol` is 1e-9. A dose or another event changes nothing in what was learned. Over a batch, each solve learns by itself.

## Between steps

Saved times and events need states inside a step. Those come from a polynomial, and the usual error estimate says nothing about it. Other solvers normally leave this unchecked.

When a step has a saved time or an event inside, we put the polynomial into the equation at one point, and solve with the matrix of the method to turn what is missing into an error of the state (`EventTracker.defect`). If that is over the tolerance, the step is repeated with a shorter one. This costs one evaluation and one solve, and only in those steps.

In a DAE, the polynomial of the ESDIRK methods also needs to know how fast the constraints change at the end of the step. That is a difference over a thousandth of the step to both sides (`bind_slope` in `crates/bde/src/methods/dirk.rs`): over much less, rounding would be larger than a tight tolerance, for short steps too.

Largest error at 40 saved times, as a multiple of the tolerance `rtol = 1e-9`, before and after. The ESDIRK methods had their old rule for the step size then:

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

## The next step size

After each step the methods choose the size of the next one from the error. Rosenbrock and explicit methods use a PI rule, BDF one of its own. Radau5 and the ESDIRK methods use the rule of K. Gustafsson (`LastStep::trend` in `crates/bde/src/stepping/size.rs`): the smaller of what this error allows, and what it allows if the errors go on to change as they did since the last step.

The ESDIRK methods had a PI rule before. This is what the new one changed, as the geometric mean of the six methods. "Work" is the instructions of the processor at equal error, new over old. "Error" is the largest at 20 saved times, as a multiple of the tolerance:

| | Work, 1e-6 | Work, 1e-9 | Error, 1e-6, before and after | Error, 1e-9, before and after |
|---|---:|---:|---:|---:|
| drug, 5 states, with doses | 0.78 | 0.77 | 234, 122 | 502, 650 |
| boehm, 8 | 0.86 | 0.83 | 1.9, 2.3 | 10, 11 |
| robertson, 3 | 0.83 | 0.82 | 19, 16 | 75, 149 |
| astrochem, a reaction network | 0.63 | 0.64 | 59, 18 | 126, 88 |
| pollution, 20 | 0.82 | 0.83 | 3.8, 14 | 54, 66 |
| amplifier, a DAE | 0.98 | 0.89 | 2.1, 2.0 | 5.3, 5.7 |
| foodweb, 800, a DAE | 0.96 | 0.87 | 1.3, 1.7 | 1.2, 1.4 |
| egfr, 356 | 0.79 | 0.79 | 9.2, 9.4 | 18, 28 |
| brusselator-16, 512 | 0.80 | 0.82 | 47, 31 | 223, 126 |
| nerve, 4,000 | 0.94 | 0.94 | 1,200, 656 | 465, 754 |

At 1e-9, foodweb counts three methods and nerve two: the others took too long. Events and derivatives in both directions gain as much, 0.75 to 0.91.

- **On drug, nerve and brusselator the errors lie far above the tolerance**, with either rule: those of many steps add up. `TRBDF2` is mostly the worst, up to 5,900 times.
- **At loose tolerances there is little to gain**: 0.92 of the work at 1e-4 and 0.97 at 1e-3. The error at the same tolerance is 1.5 and 2.7 times as large as before.
- **`TRBDF2` gains nothing**, and has nearly twice the error at the same tolerance.
- **`KenCarp5` at 1e-9** needs more work on two models, 1.4 times on nerve and 1.2 times on foodweb.

## What Newton's method may leave

An implicit method solves its equations in iterations, and stops when what is left is a small part of the allowed error, `newton_tol`. In the ESDIRK methods that part is 0.1 for each stage, and 0.01 in `Kvaerno3` (`STAGE` in `crates/bde/src/methods/dirk.rs`). The estimate of `Kvaerno3` is much larger than the error of its steps, so with 0.1 nearly all of its error came from there. [decisions.md](decisions.md) has the measurements.

Radau5 works with another tolerance inside, `0.1 rtol^(2/3)`, and stops at the square root of that, or at 0.03 if that is less, as in the code of Hairer and Wanner. In units of the tolerance that was asked for, this is about 0.03 at every `rtol`.

## When a step is too short

Steps are counted from where the solve last started, as at a dose or another event (`StepClock` in `crates/bde/src/stepping/size.rs`). So a solve takes the same steps wherever it starts: near `t = 14,400` two numbers are 2e-12 apart, and a fast model can begin with steps of 1e-15 there. The time of such a step is rounded, but its length and its state are not.

The shortest step is `4 eps` times the time since that start, and 1e-40 at the start itself, which only ends a solve that fails with every step. The length of the solve has no part in it: Robertson's problem to 1e11 needs steps of 1e-6 at its start.

If a solve ends there, the status says why the last attempt failed:

| Status | What |
|---|---|
| `NonFinite` | a number was NaN or infinite |
| `Singular` | the matrix had no factors |
| `StepTooSmall` | all was finite, but the error stayed too large: the solution goes to infinity or jumps, or the tolerance is too tight |

At the start of a DAE, `settle` first tries a step of `1e-9` of the way to the end, and shorter ones if that fails. A constraint that depends on the time is looked at over a time in which the states change by at most a thousandth.

## An estimate that is blind

The error estimate of Rodas5 is exactly zero for a term that depends only on the time: with `y' = 30 sin(100 t)` it would take 19 steps over 32 periods and report success. That comes with the published coefficients. So when a model depends on the time, Rodas5 uses the check above in every step.

## DAEs

- A mass matrix can be singular without an empty row. We find out by solving with it.
- At the start, and after each event and dose, the state is moved onto the constraints (`crates/bde/src/stepping/start.rs`). What has a derivative keeps its value. If that fails, the status is `Inconsistent`.
- In BDF, an error that Newton's method leaves in a constraint does not fade with shorter steps, and spoils the error estimate of the next step. So a step has a single iteration only if the speed of convergence is known from an earlier step with the same factors, when they were at least half as old, and if 0.03 of what is usual is left.

- In ESDIRK that speed is measured in every stage, for the same reason. On the food web, at 40 saved times and tolerances from 1e-3 to 1e-7, its errors were up to 43 times the tolerance, and now up to 15; in the middle 6.8 before and 2.1 now. It takes up to 16% more instructions at the same tolerance, and fewer evaluations at equal error (0.77 times).

**Open: the transistor amplifier.** Its errors stay above the tolerance with most methods, also with this rule. Largest error at 40 saved times, as a multiple of the tolerance (30 December 2026, also with the earlier version, and with the old rule for the step size in ESDIRK; the reference is Radau IIA at 1e-12):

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
