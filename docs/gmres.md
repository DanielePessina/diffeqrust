# LU or GMRES

BDF and the ESDIRK methods, such as Kvaerno5, solve systems `(I - c J) x = b` in every step. The sparse LU makes factors of the matrix, which then serve many of them. GMRES needs none: it only multiplies by `J`, a few times for each system. On grids the factors are large and the products cheap, so GMRES wins there. So it does if all states act on all, where the factors take `n^3` operations. If a system is very stiff, it needs too many products, and LU wins.

BDF uses both, and chooses while it solves. The ESDIRK methods use LU, unless you ask for more:

```python
model.solve(t, solver=BDF())                              # whichever takes less work
model.solve(t, solver=BDF(linear_solver="lu"))            # always LU
model.solve(t, solver=BDF(linear_solver="gmres"))         # always GMRES
model.solve(t, solver=Kvaerno5())                         # always LU
model.solve(t, solver=Kvaerno5(linear_solver="auto"))     # whichever takes less work
```

`r.stats["products"]` says how many products there were, and `r.stats["factorisations"]` how many factors.

## How it works

- **The method** (`crates/bde/src/linear/gmres.rs`): Y. Saad and M. H. Schultz, SIAM Journal on Scientific and Statistical Computing 7 (1986), 856.
- **When to stop**: at 0.05 of what Newton's method may leave, in the norm of the error test, as in CVODE. P. N. Brown and A. C. Hindmarsh, Applied Mathematics and Computation 31 (1989), 40.
- **The error estimate of an ESDIRK method** is the solution of one more system. It is solved to 0.05 of the allowed error.
- **No restarts for lack of directions.** After 30 it gives up, and the same step is made with LU. With `"gmres"` the step gets shorter instead.
- **Directions in single precision.** On large grids they do not fit into the cache, and half the memory is read in half the time. All else is in double precision: the products, the right side and the solution. N. Lindquist, P. Luszczek and J. Dongarra, IEEE Transactions on Parallel and Distributed Systems 33 (2022), 1027.
- **What single precision can reach.** One round of directions makes what is left smaller by up to 1e5: single precision has seven digits, and the last ones are lost to rounding. GMRES also adds up how much the rounding can be. If that is more than Newton's method allows, or more than 1e5 is needed, it computes what is left in double precision, for one more product, and starts again from there. This is rare: at 1e-6 it happened for two systems of bcr, in a solve with 26,000 products, and never on brusselator-128, cahn_hilliard, nerve and egfr. If `c J` has entries that single precision cannot hold, from about 1e19 in units of the allowed error, GMRES gives up.
- **Directions that stay perpendicular.** If less than a tenth of a product is new, most of the new direction is rounding. Then what lies along the others is taken away a second time. Without that, 87 of 240,000 random systems were less well solved than GMRES said. J. W. Daniel, W. B. Gragg, L. Kaufman and G. W. Stewart, Mathematics of Computation 30 (1976), 772.
- **Products by `J`**: it is the model's own. A sparse one is made anew every 10 steps instead of 30. A full one is kept for 30, and read column after column, without indices.
- **Products by differences**: `J x` is about `(f(y + s x) - f(y)) / s`. Then nobody makes a `J`, and each product takes one `f`. The change `s x` is as large as the allowed error, as in SUNDIALS (`cvLsDQJtimes` in CVODE). A. C. Hindmarsh and others, ACM Transactions on Mathematical Software 31 (2005), 363.

## The rule

In `crates/bde/src/linear/selector.rs`:

With `"auto"`:

1. GMRES begins, if there are 100 states or more. With a full `J`, 40 are enough.
2. Two accounts say what GMRES has cost since LU would have made its last factors, and what LU would have cost.
3. As soon as GMRES is dearer, LU takes over. So a wrong start costs little more than one factorisation.
4. When `c`, which follows the step size, has fallen to a quarter, GMRES gets another turn. So it does after an event.

Products are by differences if an `f` takes less work than a product by `J` with its share of making `J`. For that the model has to say how much work an `f` is. Large models from Python count the steps in their notes: see [loops.md](loops.md). In Rust it is `OdeProblem::rhs_cost`. Models from C and small ones do not say it, and get products by `J`.

The costs are counts of operations, each with a time measured on an M1 Pro. The clock has no part in it, so the same solve always gives the same digits. On another processor the choice may be less good.

**Always LU:** models with a `constraint` or a mass matrix, derivatives in both directions, a state with an infinite `atol`, the Rosenbrock methods and Radau5.

## What it gains

### BDF

BDF through Python, one thread, M1 Pro, 31 December 2026. Each cell has the median time in ms and the error. `auto` ran first for all models, then `lu`.

| Model | States | `lu`, 1e-9 | `auto`, 1e-9 | `lu`, 1e-6 | `auto`, 1e-6 |
|---|---:|---:|---:|---:|---:|
| brusselator-8 | 128 | 4.1, 9.3e-7 | 1.56, 5.7e-7 | 1.82, 2.9e-4 | 0.64, 2.2e-4 |
| brusselator-16, D | 512 | 19.7, 1.2e-6 | 4.7, 6.4e-7 | 9.1, 3.5e-4 | 1.89, 3.3e-4 |
| brusselator-32, D | 2,048 | 97, 1.3e-6 | 22, 8.0e-7 | 51, 3.8e-4 | 9.1, 3.8e-4 |
| brusselator, D | 8,192 | 539, 1.5e-6 | 111, 8.9e-7 | 252, 4.2e-4 | 51, 4.1e-4 |
| brusselator-128, D | 32,768 | 2,624, 1.4e-6 | 738, 9.4e-7 | 1,466, 4.6e-4 | 403, 4.1e-4 |
| egfr, D | 356 | 15.3, 1.5e-8 | 2.8, 9.3e-9 | 7.6, 4.0e-6 | 1.31, 3.7e-6 |
| lorenz96, D | 1,000 | 12.4, 9.0e-6 | 4.1, 5.8e-6 | 4.9, 2.3e-3 | 1.81, 1.7e-3 |
| cahn_hilliard, D, both in turns | 4,096 | 1,000, 2.7e-7 | 624, 2.4e-8 | 497, 1.8e-4 | 388, 7.5e-5 |
| nerve, both | 4,000 | 240, 1.3e-6 | 234, 1.3e-6 | 96, 2.7e-4 | 85, 2.3e-4 |
| akzo, D, both | 401 | 13.4, 4.1e-7 | 11.2, 5.1e-7 | 5.5, 2.1e-4 | 4.5, 2.2e-4 |
| bcr, D, both | 1,122 | 6,292, 1.8e-7 | 5,407, 1.9e-7 | 3,422, 1.1e-4 | 2,776, 7.2e-5 |
| coagulation, full, D | 500 | 92, 2.0e-8 | 34, 1.7e-8 | 46, 4.6e-6 | 13.9, 4.7e-6 |
| foodweb, a DAE: LU | 5,000 | 240, 7.8e-9 | 221, 7.8e-9 | 125, 1.4e-6 | 111, 1.4e-6 |

This was before the directions were in single precision, which made the brusselators faster: see below. "D" means products by differences. The last row does the same work in both columns, so its difference of 8 to 11 % is the noise between the two runs. The first solve takes longer, as it plans the LU.

### Kvaerno5

Kvaerno5 through Python, one thread, M1 Pro, 2 January 2027. Each cell has the median time in ms and the error against a reference. Other programs ran at the same time, so the times are rough.

| Model | States | `lu`, 1e-9 | `auto`, 1e-9 | `lu`, 1e-6 | `auto`, 1e-6 |
|---|---:|---:|---:|---:|---:|
| brusselator, D | 8,192 | 1,896, 3.9e-8 | 257, 7.0e-8 | 581, 3.4e-6 | 110, 5.9e-5 |
| egfr, D | 356 | 84, 2.7e-9 | 21, 2.7e-9 | 31, 2.2e-6 | 6.6, 2.2e-6 |
| lorenz96, D | 1,000 | 66, 6.8e-7 | 11.8, 5.8e-7 | 22, 1.4e-4 | 4.5, 9.9e-5 |
| coagulation, full, D | 500 | 264, 3.5e-9 | 91, 5.0e-9 | 94, 4.4e-6 | 28, 1.3e-5 |
| akzo, D: soon LU | 401 | 65, 3.3e-7 | 65, 3.3e-7 | 14.6, 6.7e-5 | 14.7, 6.7e-5 |

The steps are nearly the same as with LU, so the gain is in each step.

The error of the brusselator at 1e-6 is larger with GMRES. There LU has luck: what Newton's method leaves with an old Jacobian happens to cancel a part of the error of the step. With 512 states, the median of five tolerances close to 1e-6 was 5e-6 with LU and 3e-5 with GMRES. When Newton's method and GMRES had to be 1,000 times as exact, it was 4e-5 and 7e-5.

## Single precision

The same solves with directions in double and in single precision. Through Python, one thread, M1 Pro, 31 December 2026: median of 9 solves in ms, for brusselator-256 of 3, and the error against a solve at 1e-11, or 1e-10 for brusselator-256.

| Model | States | rtol | double | single | |
|---|---:|---:|---:|---:|---:|
| brusselator | 8,192 | 1e-4 | 32.0, 3.8e-3 | 26.6, 3.4e-3 | 1.20 |
| | | 1e-6 | 49.8, 7.2e-5 | 43.8, 7.4e-5 | 1.14 |
| | | 1e-9 | 111, 1.6e-7 | 99, 1.6e-7 | 1.12 |
| brusselator-128 | 32,768 | 1e-4 | 268, 3.6e-3 | 195, 3.5e-3 | 1.38 |
| | | 1e-6 | 363, 7.2e-5 | 270, 1.1e-4 | 1.35 |
| | | 1e-9 | 653, 1.6e-7 | 543, 1.6e-7 | 1.20 |
| brusselator-256 | 131,072 | 1e-4 | 2,736, 4.7e-3 | 2,352, 4.7e-3 | 1.16 |
| | | 1e-6 | 4,874, 8.8e-5 | 2,717, 1.0e-4 | 1.79 |
| | | 1e-9 | 5,875, 1.4e-7 | 3,970, 1.5e-7 | 1.48 |

The errors at 1e-6 are chance: with tolerances that differ by up to 3 %, both ways give errors from 7e-5 to 1.1e-4 on brusselator-128, with a median of 7.2e-5. On models with fewer than 5,000 states the gain is 0 to 13 %. The second pass for directions that are mostly rounding came after this table. It costs up to 3 % on all but brusselator-256, and 6 % there at 1e-6 (three solves, 1 January 2027).

## What did not pay

- **ILU(0) as preconditioner**, made anew with each Jacobian. It halved the products on the finest grid, but each step cost more. Measured with an earlier version, at 1e-4, 1e-6 and 1e-9: against the better of LU and plain GMRES it gained 4 % on cahn_hilliard at 1e-9 and 2 % on brusselator-128 at 1e-4, and lost everywhere else, by up to 5 times.
- **The inverse blocks of the diagonal as preconditioner**, one block for each point of the grid. The number of products changed by +1 to -8 % on brusselator, cahn_hilliard and nerve, less than the extra work costs. The stiffness is between the points, not in them.
- **Products by differences where `f` is dearer than a product by `J`**: up to 7 % slower on nerve. So the rule looks at the work of `f`.
- **Longer or shorter changes for the differences**, 0.1 to 100 times the allowed error, at tolerances from 1e-3 to 1e-11: the same number of products on coagulation, and no clear winner on cahn_hilliard.
- **Fewer passes over the directions, in double precision**: 3 to 5 % on brusselator-128.
- **Several threads inside one solve**, for the sums of GMRES and the history, on top of single precision: 1.2 times as fast on brusselator-128 with two threads, and not more with six; 1.5 on brusselator-256. `f` stays on one thread.
- **A `J` for every step**: 3 to 76 % slower than one for 10 steps.

## Open

- The rule still counts the work of the directions as in double precision, so it goes to LU a little early on large grids.
- `linear_solver="auto"` as the default of the ESDIRK methods.
- At 1e-6, products by differences leave a larger error on the brusselator, 4.1e-4 instead of 3.2e-4 with 8,192 states. Without an old `J`, Newton's method is content after fewer rounds. At 1e-9 the errors are the same.
- A model without a Jacobian of its own, and with a full pattern, still gets a `J` by differences, one `f` for each state. Products by differences would be far cheaper there.
- The LU is planned even if GMRES does all the work, as the rule needs its size. For brusselator-128 that is most of the first solve.
