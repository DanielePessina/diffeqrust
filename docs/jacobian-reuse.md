# Keeping a Jacobian

An implicit method solves its equations with factors of `c M - J`. It makes new factors when the step size has changed much, or after 30 steps. The question here is whether each of them needs a new `J`.

## The rule

With `SolverOptions.keep_jacobian = k`, BDF and the ESDIRK methods keep `J` until one of these happens:

- Newton's method fails with it. Then the same step is tried again with a new one.
- A round of Newton's method leaves more than 0.2 of the error. The next factors get a new `J`.
- It is `k` steps old.
- An event, a stop, or the start of a solve.

`k = 0` means a new `J` for all new factors. **By default** `k` is 50 if `J` comes from differences and takes more than 10 evaluations, and otherwise 0. DAEs always get a new one. While BDF uses [GMRES](gmres.md), there are no factors, and a model's own `J` is made anew after 10 steps instead of 30 if it is sparse. Where `f` is cheap, BDF needs no `J` at all. Rosenbrock methods need the current `J` for their order, and Radau has its own rule.

## Why that default

BDF at `rtol = 1e-6`, 30 December 2026, measured with an earlier version of this solver. Instructions of the whole process, which repeat within 0.3%:

| Model | `J` | `k` | Steps | Jacobians | Evaluations | Instructions (M) | Error |
|---|---|---:|---:|---:|---:|---:|---:|
| egfr, 356 states | exact | 0 | 166 | 17 | 182 | 314 | 7.2e-7 |
| | exact | 50 | 166 | 3 | 184 | 305 | 1.2e-6 |
| | differences | 0 | 166 | 17 | 6,410 | 1,399 | 7.2e-7 |
| | differences | 50 | 166 | 3 | 1,568 | 550 | 1.2e-6 |
| BCR, 1,122 states | exact | 0 | 9,595 | 951 | 12,328 | 96,382 | 5.2e-5 |
| | exact | 50 | 10,312 | 261 | 13,815 | 100,019 | 1.1e-5 |
| | differences | 0 | 9,619 | 943 | 624,981 | 712,951 | 6.8e-5 |
| | differences | 50 | 10,215 | 257 | 181,077 | 266,741 | 2.3e-5 |
| Brusselator, 2,048 states | exact | 0 | 292 | 26 | 348 | 1,280 | 2.8e-5 |
| | exact | 50 | 297 | 7 | 368 | 1,348 | 2.3e-5 |
| | differences | 0 | 292 | 26 | 564 | 1,313 | 2.8e-5 |
| | differences | 50 | 297 | 7 | 432 | 1,360 | 2.3e-5 |

- **An exact `J` is so cheap** that keeping it changes the work by -3 to +5%, either way.
- **Differences on a network** take hundreds of evaluations. Keeping `J` makes the solve 2.5 to 2.7 times cheaper.
- **Differences on the grid** take only 8 evaluations, because the pattern lets many columns share one. There it does not pay either. It also cost 10% on a batch of a small dosing model.
- 20 steps saved less than 50. 100 was better or worse from case to case.
- KenCarp4 and Kvaerno5 behave alike. TR-BDF2 keeps its `J` less often, as its Newton iterations converge slowly.

If the model's own `J` is costly, as a plain Python function is, set `keep_jacobian` to 50.
