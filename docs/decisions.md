# Decisions

What was decided about the design and the public names, newest first. *Open*: may still change.

## 1 January 2027: `f` compiles faster in another order

Trials on an M1 Pro, nothing on disk, 37 models of 20 to 356 states. `f` has formulas in 22 of them and loops in 15, which stay as they were. All errors and steps stay the same. Of 200 random models, 5 gave other last digits than before, by less than 1e-13. No public name is new.

| Decision | | Why |
|---|---|---|
| At level 1, a part that equations share is written just before the first one that needs it: `_when_needed` in `machine.py`. Before, all shared parts came first | *open* | 90 % of the time went to ordering the steps and choosing registers, which takes long if many values wait. First solves of the 22 models, median: BDF 1.28 times as fast, Kvaerno5 1.27, Rodas5P 1.28, Radau5 1.26, Tsit5 1.38. A network of 60 states with BDF takes 52 instead of 114 ms. The smallest models gain nothing, and no later solve or batch is slower |
| An input is read where it is first needed, at every level | | the same reason. The Jacobian of a network also runs up to 1.8 times as fast |
| Sums of more than 16 terms are written last: `LONG` | | such a sum needs most of the shared parts. Written first, it made a call of `f` 1.5 times as long in a network where one species takes part in all reactions |
| Level 2 and loops keep all shared parts first | | there LLVM does equal steps together. In the other order, `f` of two dense models took 10 and 16 % longer |
| `f` does not go to level 0 for implicit methods | | the first solve was twice as fast, but later solves and batches were up to 11 % slower with all four methods, and the last digits would depend on the method |
| `f` is not cut into several functions | | the longest would compile up to 2.5 times as fast once more, but what the pieces share has to be stored: a call took up to a quarter longer |

## 1 January 2027: compiled code stays in memory

Trials on an M1 Pro, nothing on disk, model made and solved again in the same process. All results stay the same to the last bit. No public name is new.

| Decision | | Why |
|---|---|---|
| Code that is ready to run stays in memory, under the formulas it was made from: `cache.remembered` | *open* | a loss function often makes its model at each call. With BDF, 4 states take 1.1 instead of 9.1 ms, and 64 states 4.3 instead of 36. The files on disk do not help here: they have nothing that compiles in less than 0.01 s |
| Loops too, under the hash that their file has | | a ring of 400 states takes 7 instead of 66 ms |
| The key has the formulas and their texts | | SymEngine compares all digits, but takes 0.0 and -0.0 as equal. Its texts tell these apart, but round. Its hashes are the same for some numbers that differ in the last digit, so a hash is no key |
| About 100 MB, then what was not used for the longest time goes. No limit on the number | | LLVM needs 0.1 MB for the smallest function, and that counts, so there are never more than 1,000. A constant that changed 9,000 times left the process at 230 MB, where it stayed |
| One lock while something is compiled | | LLVM has one of its own. So threads that make the same model compile it once |
| The `Model` itself is not kept, so its equations are read and differentiated again: most of the 1 ms that is left | | two functions in Python cannot be compared, and a model belongs to its user |

## 31 December 2026: one writer of machine code

Trials on an M1 Pro, median of 5, in a new process with the import, on top of compiling only what a solve calls. *mixed-20* and *mixed-80* are made-up models of 20 and 80 states, in which every state reads every other. No public name is new.

| Decision | | Why |
|---|---|---|
| `machine.py` writes the code of all formulas, with llvmlite, as it did for loops. SymEngine only derives them | *open* | first solve with BDF: mixed-80 309 instead of 884 ms, mixed-20 110 instead of 211, pleiades 90 instead of 141, at the same errors. Small models, and all with Tsit5, take 1 to 6 ms more |
| `compile="auto"` compiles `f` at level 1 and all other functions at level 0: `SOON` in `ways.py` | *open* | `f` at level 0 made 3,000 solves of pleiades with Tsit5 20 % slower and 10,000 of mixed-80 17 %. With the Jacobian at level 1, the first solve gained nothing. Solves in batches are as fast as before, within 4 %, and those of pleiades with Tsit5 1.13 times as fast |
| Level 1 has none of LLVM's passes that rewrite code | | they take 3 to 80 ms for `f`, and only pleiades ran faster. `compile="optimized"` has them |
| Equal parts of formulas are found while they are written. SymEngine's search for more of them is left to level 1 and 2 | | without that search, the Jacobian of mixed-80 is ready 70 ms sooner and as fast. `f` is up to 13 % faster with it |
| Formulas without loops are written as text, not with llvmlite's builder | | a network of 200 states with `"quick"`: 301 instead of 427 ms. SymEngine took 246 |
| `"optimized"` takes 1.2 to 1.5 times as long to prepare as with SymEngine | *open* | it now has all passes of LLVM's level 2. A solve of pleiades takes 0.16 instead of 0.20 ms, others the same |
| Code that took 0.01 s to compile is saved on disk, no longer from 0.05 s on | | loading takes 2 to 3 ms. With code on disk, pleiades with BDF takes 71 instead of 104 ms |
| The key of saved code has a hash of our own files that make it, as for loops | | code from the writer before is never read |

Other libraries that we tried or read about, to compile or solve faster:

| Library | Why not |
|---|---|
| Cranelift | the first solve of networks was 1.2 to 1.4 times as fast, for 52 more crates, 2.7 MB and a second writer |
| TPDE | makes no object files for a Mac, and needs an LLVM of its own |
| Other settings of LLVM | its fast instruction selection is the default at level 0, and the others were slower |
| dstogov/ir, veclift | C and C++ to build and ship with the package. Not measured |
| SLEEF | all of `f` and the Jacobian is 27 % of a solve of `nerve`, so faster functions gain little |
| faer, sparse LU | 1.1 to 7 times as slow as ours on all 12 matrices |
| rslab | parts follow KLU, and it is not clear from which source. Not read |
| mimalloc | batches 1.00 to 1.04 times as fast, with 11 % more memory |

## 31 December 2026: compile only what a solve calls

Trials on an M1 Pro, import included, nothing on disk. No public name is new, and all results stay the same to the last bit.

| Decision | | Why |
|---|---|---|
| The Jacobian gets its machine code when a solve first needs it: an implicit method, sensitivities or `record=True`. `Model._handle` knows that | *open* | explicit methods never call it. A session with one Tsit5 solve takes 235 instead of 369 ms for egfr, and 164 instead of 295 ms for a random network of 200 states. With the code on disk, 143 instead of 167 and 100 instead of 110 ms |
| Its loops or formulas are still worked out when the model is made | | a warning that there are no loops comes where the model is written, not at some later solve |
| A thread that goes from an explicit to an implicit method gets a new solver, with the Jacobian | | the first one stays as it was made, and Rust needs no way to add one |
| Functions whose values are all numbers, as in most starts, are answered by NumPy: `Numbers`. They get machine code only if the solver calls them, as for an event that sets numbers | | the start of a grid of 128 by 128 took a fifth of a second to compile. With BDF, that model takes 1.07 instead of 1.32 s |
| A lock for each model, held while something of it is made: `once` in `functions.py` | | threads that began on one model compiled its outputs, its start and their derivatives once each. `cached_property` has no lock since Python 3.12 |
| A Jacobian without entries does get code | | the solver takes a missing one as "take differences", and then gives no derivatives |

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
