# LU or GMRES

BDF solves systems `(I - c J) x = b` in every step. The sparse LU makes factors of the matrix, which then serve about 20 steps. GMRES needs none: it only multiplies by `J`, a few times for each system. On grids the factors are large and the products cheap, so GMRES wins there. If a system is very stiff, it needs too many products, and LU wins.

BDF uses both, and chooses while it solves:

```python
model.solve(t, solver=BDF())                  # whichever takes less work
model.solve(t, solver=BDF(linear="lu"))       # always LU
model.solve(t, solver=BDF(linear="gmres"))    # always GMRES
```

`r.stats["products"]` says how many products there were, and `r.stats["factorisations"]` how many factors.

## How it works

- **The method** (`crates/bde/src/gmres.rs`): Y. Saad and M. H. Schultz, SIAM Journal on Scientific and Statistical Computing 7 (1986), 856.
- **When to stop**: at 0.05 of what Newton's method may leave, in the norm of the error test, as in CVODE. P. N. Brown and A. C. Hindmarsh, Applied Mathematics and Computation 31 (1989), 40.
- **No restarts.** After 30 products for one system it gives up, and the same step is made with LU. With `"gmres"` the step gets shorter instead.
- **`J` is the sparse one of the model**, made anew every 10 steps instead of 30.

## The rule

In `crates/bde/src/turns.rs`:

1. GMRES begins, if there are 100 states or more and less than half of `J` is filled.
2. Two accounts say what GMRES has cost since LU would have made its last factors, and what LU would have cost.
3. As soon as GMRES is dearer, LU takes over. So a wrong start costs little more than one factorisation.
4. When `c`, which follows the step size, has fallen to a quarter, GMRES gets another turn. So it does after an event.

The costs are counts of operations, each with a time measured on an M1 Pro. The clock has no part in it, so the same solve always gives the same digits. On another processor the choice may be less good.

**Always LU:** models with a `balance` or a mass matrix, derivatives in both directions, a state with an infinite `atol`, and all methods but BDF.

## What it gains

BDF through Python, one thread, M1 Pro, 31 December 2026. Each cell has the median time in ms and the error. `auto` and `lu` ran one after the other.

| Model | States | `lu`, 1e-9 | `auto`, 1e-9 | `lu`, 1e-6 | `auto`, 1e-6 |
|---|---:|---:|---:|---:|---:|
| brusselator-8 | 128 | 4.7, 9.3e-7 | 2.1, 5.7e-7 | 2.0, 2.9e-4 | 0.82, 2.2e-4 |
| brusselator-16 | 512 | 21, 1.2e-6 | 6.7, 7.4e-7 | 9.2, 3.5e-4 | 2.6, 2.7e-4 |
| brusselator-32 | 2,048 | 105, 1.3e-6 | 28, 7.9e-7 | 49, 3.8e-4 | 12, 2.9e-4 |
| brusselator | 8,192 | 532, 1.5e-6 | 140, 8.6e-7 | 253, 4.2e-4 | 64, 3.3e-4 |
| brusselator-128 | 32,768 | 2,944, 1.4e-6 | 886, 8.4e-7 | 1,402, 4.6e-4 | 453, 3.2e-4 |
| egfr | 356 | 21, 1.5e-8 | 8.6, 9.3e-9 | 10, 4.0e-6 | 3.9, 3.7e-6 |
| lorenz96 | 1,000 | 13, 9.0e-6 | 5.8, 5.7e-6 | 5.2, 2.3e-3 | 2.5, 1.6e-3 |
| cahn_hilliard, both in turns | 4,096 | 1,077, 2.7e-7 | 856, 2.7e-8 | 508, 1.8e-4 | 473, 9.0e-5 |
| nerve, both | 4,000 | 259, 1.3e-6 | 254, 1.3e-6 | 98, 2.7e-4 | 93, 2.3e-4 |
| akzo, both | 401 | 14.5, 4.1e-7 | 13.5, 5.0e-7 | 5.8, 2.1e-4 | 5.6, 2.1e-4 |
| bcr, both | 1,122 | 7,217, 2.0e-7 | 6,938, 1.8e-7 | 3,613, 1.1e-4 | 3,474, 7.8e-5 |
| foodweb, a DAE: LU | 800 | 258, 7.8e-9 | 241, 7.8e-9 | 123, 1.4e-6 | 123, 1.4e-6 |
| coagulation, full: LU | 500 | 103, 2.0e-8 | 100, 2.0e-8 | 55, 4.6e-6 | 51, 4.6e-6 |

The last two rows do the same work in both columns, so differences of up to 8 % are noise. The first solve takes longer, as it plans the LU.

## What did not pay

- **ILU(0) as preconditioner**, made anew with each Jacobian. It halved the products on the finest grid, but each step cost more. Measured with an earlier version, at 1e-4, 1e-6 and 1e-9: against the better of LU and plain GMRES it gained 4 % on cahn_hilliard at 1e-9 and 2 % on brusselator-128 at 1e-4, and lost everywhere else, by up to 5 times.
- **The inverse blocks of the diagonal as preconditioner**, one block for each point of the grid. The number of products changed by +1 to -8 % on brusselator, cahn_hilliard and nerve, less than the extra work costs. The stiffness is between the points, not in them.
- **Products by differences of `f`**, as CVODE makes them. Level on brusselator, slower on nerve (980 against 572 ms) and egfr. On cahn_hilliard they were faster, 645 ms: more than half of the gain came from a `J` that is never old, which the 10 steps above now give. The product itself then became faster too, and it takes 755 ms.
- **A `J` for every step**: 3 to 76 % slower than one for 10 steps.

## Open

- BDF on models of 2 to 5 states takes 3 % more instructions than before, though they never use GMRES. Keeping the new code out of the loop did not change that.
- The ESDIRK methods solve systems of the same kind and could use the same rule. Not built.
- Full matrices never try GMRES.
- The LU is planned even if GMRES does all the work, as the rule needs its size. For brusselator-128 that is most of the first solve.
