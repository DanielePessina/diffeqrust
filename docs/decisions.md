# Decisions

What was decided about the design and the public names, newest first. *Open*: may still change.

## 1 January 2027: backwards by itself

Trials on an M1 Pro, after the two changes below to recorded solves. "Random gradients" are of random models with 3 to 30 states, doses, events, balances or a start from parameters, with 1 to 3 experiments and weights. Their error is measured against BDF forward at 1e-10.

| Decision | | Why |
|---|---|---|
| `Simulator(gradient=...)`, `Model.simulator` and the `Misfit` of `workflows/` have the default `"auto"`, no longer `"forward"` | | few users would find the option. On 8 threads, a whole fit of egfr with 62 unknowns takes 2.5 instead of 7.5 s, with the same error of 3e-7. 10 fits of a diffusion with 102 unknowns take 5.4 instead of 38 s at `rtol=1e-6`, and end at the same optimum |
| With `BDF` and `Radau5`, the `Simulator` goes backward at a tenth of the tolerances (`TIGHTER`). Also for `gradient="backward"` and `sim.backward`, so that they give the digits of `"auto"` | | only one column decides on the steps, and not each. At the same tolerance, 24 % of 171 random gradients with BDF were above it, and 8 % forward. At a tenth it was 2 %, at 0.3 of it 9 %. That takes 1.1 to 1.4 times as long as at the full tolerance. Fits of a diffusion at 1e-4 that stopped too early: with BDF 6 of 60 at the full tolerance, 2 at 0.3, none at 0.1; with Radau5 8 of 40, none and none |
| Other methods keep their tolerance | *open* | for 600 random gradients with 25 to 62 unknowns, the error backward was 0.4 times that of forward with BDF and 0.3 times with Radau5 in the median, 1.8 times with Kvaerno5, and 3.2 times with Rodas5P. Above the tolerance were 17 backward and 14 forward, at most by 7 times. Of these 17, 7 of 95 were with Kvaerno5. No fit with it or Rodas5P stopped too early at 1e-4. KenCarp4 is as weak as Kvaerno5, and the methods of order 2 and 3 are above the tolerance both ways |
| `Model.solve(record=True)`, its `backward`, JAX and PyTorch keep the tolerance that they are given | | there the user asks for the solve itself, and sees its values |
| The limits: more than 16 columns, 24 with BDF, 48 with an explicit method | | with BDF at a tenth of the tolerance, the median gain is 0.88 times at 17 columns, 1.19 at 25, 1.5 at 33, and 2 to 4 from 49 on. That is on 11 problems from 3 to 1000 states, with faster forward columns than here (they take 1.2 to 1.3 times as long without that change). The largest loss at 25 is 2.3 times, with 3 states: 1.6 instead of 0.7 ms. From 20 states on it is 1.2 times. Radau5 already gains 2.7 times or more at 17 from 20 states on. With Tsit5 and 3 stiff states the largest loss is 3.1 times |
| "Too many steps" in a recorded solve makes `"auto"` go forward, with any method | | the tighter tolerance needs more steps, and `max_steps` may allow only those of forward. A solve that really needs too many is then tried twice |
| The guide advises `rtol=1e-4` or smaller. The code does not check it | | with BDF at 1e-3, 6 of 60 fits still stopped too early, and at 3e-4 2. At 1e-4 and below none did. The likely cause is small jumps of the loss where the steps change. The parameters were off by at most 0.07 standard deviations |

## 1 January 2027: a faster way back

Trials on an M1 Pro, one thread unless it says so. The error is that of the gradient, as below, on seven problems, with BDF, Kvaerno5, Radau5 and Rodas5P at tolerances of 1e-4, 1e-6 and 1e-9.

The cause: on egfr with 62 unknowns the way back took two thirds of the time. Each step solves one linear system with the factors of a later step, and needed six to seven rounds of correction there.

| Decision | | Why |
|---|---|---|
| The solve with the transposed matrix has a shorter way for blocks of one or two columns, and adds four rows at a time in larger ones | | `solve` had the first already. Together 13 % less time for the gradient on egfr, 20 % on a network with 100 states |
| New factors, once the rounds beyond the third have cost as much as making them | | 5 % less on that network and 22 % on the way back of `nerve`. A fixed limit of five rounds did as well on most, but says nothing about a full matrix, whose factors cost far more. On `brusselator` the rule alone costs 7 % of the way back. The costs are those that choose between LU and GMRES |
| The corrections end at a hundredth of the tolerance, between 1e-10 and 1e-6. Before, always at 1e-10 | | 8 % less on egfr at 1e-6, and the same error everywhere. It has to follow the tolerance: with 1e-7 at a tolerance of 1e-9, the error on egfr grows from 5e-11 to 7e-9 |
| The corrections do not end earlier by looking at how fast they shrink | | BDF carries on what they leave: on egfr at 1e-9 the error grew from 1e-10 to 2e-7 |
| The column of a recorded solve needs `J` at each new state | | with the older `J` of Newton's method, each new `J` looked like an error: 51,000 instead of 300 steps on Boehm's model. Solving the column less exactly saved no time |

Value and gradient with BDF at 1e-6 take 33 instead of 44 ms on egfr, and 6.9 instead of 9.8 ms on the network. Kvaerno5 is 1.5 times as fast on both. On a diffusion with 1,000 cells it is only 1.05: there the time goes into the many steps.

## 31 December 2026: the steps of a recorded solve

Trials on an M1 Pro, 8 threads. An error is the largest one in the gradient, divided by the largest entry of the gradient. How it works: [sensitivities.md](sensitivities.md#the-steps-of-a-recorded-solve).

The cause: a recorded solve chose its steps for the state only. Columns that were forced over the same steps had the same error as the way back, and both agreed to 7e-7. So the steps were wrong, not the way back.

| Decision | | Why |
|---|---|---|
| A recorded solve takes one column along, in a direction with a sign for each parameter, and its error counts for the steps | *open* | BDF at 1e-6 on a diffusion with 100 conductivities, soon after the start: the error falls from 1.5e-3 to 3.4e-7, and forwards has 2.4e-7. The gradient takes 2.4 instead of 1.6 ms, forwards 15 |
| Its error counts 0.3 | *open* | with 1 the gradients are hardly better, for 1.4 to 1.7 times the time of before in the median. With 0.1 a network with 200 rate constants has 41 times the error of forwards |
| One column | | 2 to 8 gain little and cost more. Ten other choices of the signs gave about the same errors |
| No tighter tolerance instead | | 100 times tighter still has 2.6e-5 in that diffusion |
| The direction has the sizes of the parameters, as the error test of the columns does | | parameters of 1e-12 and 1e6 in one model come out as exact as usual ones |
| With `r.backward`, the first state is in the sum too. The `Simulator` leaves it out, and so does JAX if nobody asks for it | *open* | the derivative by the start of a diffusion had an error of 6e-3, now 6e-6. On egfr it was right before, and it costs: 75 ms, and 45 without |
| The signs are those of SplitMix64 (Steele, Lea and Flood, OOPSLA 2014, 453), from the kind of the column and its number | | the same digits every time, in every batch and on any number of threads |
| In Rust it is `Tape::along`, and nothing happens without it. Python has no option | *open* | only the caller can give the start of the column. In Python the gradient should be right without a choice |
| `gradient="forward"` stays the default of the `Simulator` | | a question of its own |

## 31 December 2026: the way to a gradient

Trials on an M1 Pro with `rtol=1e-6`, on random reaction networks of 3 to 300 states and ten other models.

| Decision | | Why |
|---|---|---|
| `Simulator(gradient=...)` can also be `"auto"` | | backward takes 35 instead of 131 ms on egfr with 62 unknowns, but one has to know from where on it pays |
| The default stays `"forward"` | *open* | for `"auto"`: few users will find the option, and all our fits reached the same optimum with it. Against: the gradient is less exact at the same tolerance, sometimes by far. With diffusion through 100 cells and early data its error was 1.5e-3 instead of 2.4e-7, at `rtol=1e-6` |
| It goes backward if a solve needs more than 16 columns of sensitivities | *open* | with BDF, backward takes as long as forward at 8 to 18 columns. At 20 columns it was faster on all models that have so many, by 1.1 to 2.4 times. Small fits, such as that of Boehm, stay as they were |
| More than 48 with an explicit method | *open* | a recorded solve takes shorter steps there. With 3 states both ways take as long at about 48 columns, with 100 states already at 10 |
| The rule counts columns, and not cores or seconds | | a fit gives the same digits everywhere. Only the room for the steps depends on the computer |
| Where there is no way back, `"auto"` goes forward by itself. A solve that failed for another reason is not tried again | | it would mostly fail again, and take longer |
| The tolerance of a recorded solve stays the same | *open* | a recorded solve does not control the errors of the derivatives. A tolerance 100 times smaller took 1.4 times as long on the diffusion model and made the error 60 times smaller, but still 100 times that of forward |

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
