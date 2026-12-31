# LU or GMRES

BDF solves systems `(I - c J) x = b` in every step. The sparse LU makes factors of the matrix, which then serve about 20 steps. GMRES needs none: it only multiplies by `J`, a few times for each system. On grids the factors are large and the products cheap, so GMRES wins there. So it does if all states act on all, where the factors take `n^3` operations. If a system is very stiff, it needs too many products, and LU wins.

BDF uses both, and chooses while it solves:

```python
model.solve(t, solver=BDF())                         # whichever takes less work
model.solve(t, solver=BDF(linear_solver="lu"))       # always LU
model.solve(t, solver=BDF(linear_solver="gmres"))    # always GMRES
```

`r.stats["products"]` says how many products there were, and `r.stats["factorisations"]` how many factors.

## How it works

- **The method** (`crates/bde/src/gmres.rs`): Y. Saad and M. H. Schultz, SIAM Journal on Scientific and Statistical Computing 7 (1986), 856.
- **When to stop**: at 0.05 of what Newton's method may leave, in the norm of the error test, as in CVODE. P. N. Brown and A. C. Hindmarsh, Applied Mathematics and Computation 31 (1989), 40.
- **No restarts.** After 30 products for one system it gives up, and the same step is made with LU. With `"gmres"` the step gets shorter instead.
- **Products by `J`**: it is the model's own. A sparse one is made anew every 10 steps instead of 30. A full one is kept for 30, and read column after column, without indices.
- **Products by differences**: `J x` is about `(f(y + s x) - f(y)) / s`. Then nobody makes a `J`, and each product takes one `f`. The change `s x` is as large as the allowed error, as in SUNDIALS (`cvLsDQJtimes` in CVODE). A. C. Hindmarsh and others, ACM Transactions on Mathematical Software 31 (2005), 363.

## The rule

In `crates/bde/src/turns.rs`:

1. GMRES begins, if there are 100 states or more. With a full `J`, 40 are enough.
2. Two accounts say what GMRES has cost since LU would have made its last factors, and what LU would have cost.
3. As soon as GMRES is dearer, LU takes over. So a wrong start costs little more than one factorisation.
4. When `c`, which follows the step size, has fallen to a quarter, GMRES gets another turn. So it does after an event.

Products are by differences if an `f` takes less work than a product by `J` with its share of making `J`. For that the model has to say how much work an `f` is. Models with loops count the steps on their tape: see [loops.md](loops.md). In Rust it is `Problem::work`. Models from C, small ones and those without loops do not say it, and get products by `J`.

The costs are counts of operations, each with a time measured on an M1 Pro. The clock has no part in it, so the same solve always gives the same digits. On another processor the choice may be less good.

**Always LU:** models with a `balance` or a mass matrix, derivatives in both directions, a state with an infinite `atol`, and all methods but BDF.

## What it gains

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

"D" means products by differences. The last row does the same work in both columns, so its difference of 8 to 11 % is the noise between the two runs. The first solve takes longer, as it plans the LU.

## What did not pay

- **ILU(0) as preconditioner**, made anew with each Jacobian. It halved the products on the finest grid, but each step cost more. Measured with an earlier version, at 1e-4, 1e-6 and 1e-9: against the better of LU and plain GMRES it gained 4 % on cahn_hilliard at 1e-9 and 2 % on brusselator-128 at 1e-4, and lost everywhere else, by up to 5 times.
- **The inverse blocks of the diagonal as preconditioner**, one block for each point of the grid. The number of products changed by +1 to -8 % on brusselator, cahn_hilliard and nerve, less than the extra work costs. The stiffness is between the points, not in them.
- **Products by differences where `f` is dearer than a product by `J`**: up to 7 % slower on nerve. So the rule looks at the work of `f`.
- **Longer or shorter changes for the differences**, 0.1 to 100 times the allowed error, at tolerances from 1e-3 to 1e-11: the same number of products on coagulation, and no clear winner on cahn_hilliard.
- **A `J` for every step**: 3 to 76 % slower than one for 10 steps.

## Open

- The ESDIRK methods solve systems of the same kind and could use the same rule. Not built.
- At 1e-6, products by differences leave a larger error on the brusselator, 4.1e-4 instead of 3.2e-4 with 8,192 states. Without an old `J`, Newton's method is content after fewer rounds. At 1e-9 the errors are the same.
- A model without a Jacobian of its own, and with a full pattern, still gets a `J` by differences, one `f` for each state. Products by differences would be far cheaper there.
- The LU is planned even if GMRES does all the work, as the rule needs its size. For brusselator-128 that is most of the first solve.
