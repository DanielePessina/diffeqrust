# Decisions

What was decided about the design and the public names, newest first. *Open*: may still change.

## 1 January 2027: many names

Trials on an M1 Pro, before and after in turn, median of five. The results are the same to the last digit.

The cause: several steps before and after a solve looked through all names once more for each name, each state or each experiment. That does not show with ten of them, and with thousands it took seconds.

| Decision | | Why |
|---|---|---|
| What a name stands for, such as `bins` for `bins[0]` and `bins[1]`, is found for all asked names in one pass over the names of the model (`inside` in `shape.py`) | | a `Simulator` that observes 2,000 states by name is made in 4.3 instead of 437 ms |
| The pass is made each time, and no dictionary of all names is kept in the model | | it is quick enough, and a model stays as small as it was |
| An unknown number that every experiment uses gets a new column at once. The others are compared with all columns together | | 2,000 unknowns of an array: 7.2 instead of 1,470 ms. Each unknown gets the same column as before |
| Where the columns of the asked parameters are is worked out once, and not for each state | | 10 sensitivities of a model with 500 states and 500 parameters with names take 5.1 instead of 47 ms, with the solve. With 3 parameters and 2 states it costs 0.004 of 0.29 ms |
| `table.read` collects the rows of all experiments in one pass | | 8,000 experiments of ten rows take 78 ms. Before, 1.7 s with names as text, and 6.2 s with objects, as pandas has them |
| `table.read` says so if a row has no experiment (NaN) | | before, the message was that experiment `nan` has no measurement |
| `Misfit` in `workflows/` collects the times of all solves in one pass, and looks for a solve only among those of the same experiment | | 800 conditions of ten measurements take 32 instead of 286 ms |

## 31 December 2026: documentation for the public

| Decision | | Why |
|---|---|---|
| The web pages are made from `docs/` by a small program in Blood, in `site/` | | it builds in seconds, and gives plain files that need no server and no JavaScript |
| Only that folder needs Blood. It is a workspace of its own | | the solver and its tests need Rust and Python only |
| A short first page, one page for each question ("How do I…"), and [python.md](python.md) only for looking things up | | one long page was the way in and the manual at once |
| The pages show what each complete program prints, and a test compares it | | a reader sees the result before installing, and it stays right |
| `cargo test` runs the programs of [rust.md](rust.md), through `crates/models` | | the page cannot say what does not compile |

## 31 December 2026: BDF of order 6

Trials on an M1 Pro, one thread, at equal error. Work is counted in instructions of the processor, and order 5 is 1.

| Decision | | Why |
|---|---|---|
| `BDF(max_order=...)` is a whole number from 1 to 6. In Rust it is `Options.max_order`, and `bdf` has no argument for it any more | *open* | the name stands next to `max_step` and `max_steps` |
| The default stays 5 | *open* | at 1e-9 order 6 takes 0.88 of the work in the mean of 16 models, but at 1e-6 0.97, where ten of them gain at most 1 %. `bcr` takes as long as with order 5, within 3 %. Of 20 stiff models that oscillate, six need 8 to 18 % more steps at one of the two tolerances |
| After a failed step of order 6, BDF goes to order 5 and waits 100 steps, then 200, then 400, and the step becomes at most half as long | *open* | order 6 is stable only close to the negative axis. Without the wait, some models that oscillate take twice the steps. With a first wait of 30 steps and no limit on the step, one of the 16 models needs 7 % more work than with order 5, and with this rule at most 3 % |
| No stricter way up to order 6 | *open* | a gain of 1.6 instead of 1.4, with waits that grow four times each, helps the models that oscillate (at most 11 % more steps), but one of the 16 then needs 6 % more work at 1e-6, and `lorenz96` gains nothing there |
| No other constant in order 5 (`KAPPA[5] = -0.04`) | *open* | 0.93 of the work in the mean of nine small models at 1e-9, but `akzo` needs 11 % more at 1e-6 |

## 31 December 2026: full matrices

Trials on an M1 Pro, one thread. The reasons are in [gmres.md](gmres.md).

| Decision | | Why |
|---|---|---|
| BDF makes no Jacobian where an `f` is cheaper than a product by it: products by differences | *open* | coagulation, with 500 states that all act on all, takes 34 instead of 95 ms at 1e-9, with an error of 1.7e-8 instead of 2.0e-8. Grids gain 9 to 23 %, and egfr, a reaction network, 42 % |
| `Problem::work` says how many operations one `f` takes. Nobody has to give it | *open* | the costs of `f` are not known otherwise, and measuring them by the clock would give other digits in each solve. Only models with loops give it: the steps on their tape |
| A rough count is enough: 5 for a division, 15 for an `exp`, 0.15 ns for each. Differences are taken below 0.8 of the cost of a product by the Jacobian | | the estimate is right within a factor of about 2, and near the limit both ways take about as long. It picked the faster one on all eight models where both were tried |
| Full matrices get GMRES from 40 states on, sparse ones still from 100 | *open* | with 50 states it takes 0.55 to 0.85 of the time of LU, with 30 up to a fifth less, with 20 or fewer nothing changes |
| A full Jacobian is multiplied without indices, and kept for 30 steps as with LU | | 86 to about 36 us for a product with 500 states. So it never makes more Jacobians than LU, whatever they cost |
| A full matrix goes straight into the library for full matrices | | the order of elimination and its copies took 0.4 ms for each factorisation of 500 states, now 0.2. Rodas5P takes 13 % less, Kvaerno5 5 % |

## 31 December 2026: step size and factors

Trials on an M1 Pro, one thread. Work is counted in instructions of the processor.

| Decision | | Why |
|---|---|---|
| All ESDIRK methods choose the next step size by Gustafsson's rule, as Radau5 does, no longer by a PI rule | *open* | in the mean of ten models 0.83 of the work at equal error at 1e-6, and 0.80 at 1e-9: [error-control.md](error-control.md#the-next-step-size). The old rule let a step grow only if its error was below 0.008 of the allowed one |
| Its safety factor is 0.7, not the usual 0.9 | *open* | the work at equal error is the same, and at 1e-6 and 1e-9 a tolerance goes on to mean the same. With 0.9 the errors would be about twice as large |
| A step still grows by up to 8 times | | a limit of 3, 2 or 1.5 makes the errors at 1e-3 smaller, but takes 3 to 12 % more work at equal error there |
| Rosenbrock methods keep the PI rule | | with Gustafsson's rule they need 1.02 to 1.07 times the work at equal error |
| Explicit methods keep the PI rule | *open* | 0.95 to 0.98 of the work, too little to change all results |
| BDF keeps its factors for up to 30 steps, and changes the step size for a gain of 1.5 | | 60 and 120 steps, gains of 1.3 and 1.2, and three pairs of them: the means go from 0.98 to 1.05, and with each of them some model needs 10 % more or worse |
| BDF and Radau5 have loops of their own for up to 8 states too, by `for_size!` | | BDF takes 5 to 13 % fewer instructions there, Radau5 2 to 3 %, for the same steps |
| `Track::defect` gets the exact slope of the polynomial from each method, and no longer estimates it from four states | | less work: with it, BDF takes 1 to 5 % fewer instructions on larger models too. The estimate was not exact for BDF of order 5 and for Rodas6P, so their steps change a little, by up to 2 % |

## 31 December 2026: fast networks

Trials on an M1 Pro, one thread. No public name is new. What was measured: [loops.md](loops.md#networks).

| Decision | | Why |
|---|---|---|
| With `compile="auto"`, large models that read here and there, such as networks, get code with every pass written out. This replaces two rows below, on `compile="auto"` for explicit methods | *open* | egfr with Tsit5: 3.4 ms instead of 15.6, ready as soon as before |
| The rule looks at the places that the loops read: more than half of the passes need a table | *open* | grids and full matrices keep their loops, and no model is known by its name |
| Above 60,000 terms a function keeps its loops: `MOST` in `written.py`. That is the Jacobian of bcr, but not its `f` | *open* | the limit for being ready later was 0.5 s. bcr takes 0.4 s more. Written out, its Jacobian would take 30 us instead of 80, but another second to prepare |
| We write LLVM's language ourselves, and LLVM translates it at level 0 | | level 1 takes fifty times as long for the same speed |
| Terms that always come together are added up first, only in such models | | a third fewer terms in bcr. The last digits change, as the sums have another order |

## 31 December 2026: cheaper steps

Trials on an M1 Pro, one thread.

| Decision | | Why |
|---|---|---|
| A model may let the solver write the state where it reads it: `Problem::rhs_of`. Nobody has to give it | *open* | one copy less for each stage: 3 to 4 % of Tsit5, for 1,000 states as for 5 |
| Models with up to 8 states get code of their own size, chosen in `for_size!` | | Kvaerno5 on 5 states takes half the time. The formulas are written once |
| `compile="auto"` stays as it is for explicit methods | *open* | the right side alone, fully optimised, made a solve faster for one of four large models, egfr, and that takes 2.4 s to prepare |
| If that should change: the place is `Model._handle`, which knows the method. It would give explicit methods a handle of their own, with another function for `f`. `ways.py` would say when: a network, with sums of many different lengths, and up to about 50,000 steps written out | *open* | the model cannot know the method when it is made, and the first solve would wait for the compiler. Until then: `compile="optimized"` |
| The error estimate of the ESDIRK methods stays. Julia's takes a third of the steps on drug, as it lacks a factor `1 / (h gamma)` | *open* | without that factor, the steps depend on the unit of time |

## 31 December 2026: GMRES for BDF

| Decision | | Why |
|---|---|---|
| `BDF(linear_solver=...)` is `"auto"`, `"lu"` or `"gmres"`. In Rust `Options.linear` is `LinearSolver::Auto`, `Lu` or `Gmres` | | one option says how the linear equations are solved. It was `linear` at first, which did not say linear what |
| `accelerate=False` turns Apple's library off, for all implicit methods | | it was `linear="own"`, and nobody could guess what that meant |
| `r.stats["condition_changes"]` counts how often a condition in the model changed side | | it was `switches`, which could also mean events, or a change of the method |
| The default is `"auto"`, so models of 100 states and more now often go without factors | *open* | faster on most of the models, and slower on none: [gmres.md](gmres.md) |
| `r.stats["products"]` counts the products by the Jacobian, `Report.products` in Rust | *open* | shows whether GMRES was used |
| The rule counts operations, not seconds | | the same solve gives the same digits every time |
| No preconditioner | | GMRES with ILU(0) lost to the better of plain GMRES and LU on every model, or gained at most 4 %; blocks of the diagonal saved at most 8 % of the products |
| Products by the sparse Jacobian, not by differences | | exact, and as fast or faster on five of six models. On `cahn_hilliard` differences were about 15 % faster. Changed since: see full matrices |
| DAEs, mass matrices and derivatives stay with LU | | derivatives need the factors anyway |
