# Decisions

What was decided about the design and the public names, newest first. *Open*: may still change.

## 2 January 2027: the slope of a root at 0

| Decision | Why |
|---|---|
| In `np.sqrt(np.maximum(x, 0))`, the root of exactly 0 is the number 0, without a slope. It is the same for every power whose base has a choice in it | the chain rule gives infinity times 0 for `x` below 0, so implicit methods failed once a tank was empty. |
| It is done where the model is read, and not in the derivatives | there are several ways to them, and each would need it |
| `np.sqrt(x)` alone keeps its infinite slope at 0 | that is its slope |

## 2 January 2027: compiled code is saved only in a folder that the user names

| Decision | Why |
|---|---|
| `Model(..., compilation_cache="compiled")`, and without it nothing is read from disk or written to it | files that nobody asked for appeared in the user's home. The default folder, `DIFFEQRUST_CACHE`, the limit of 1 GB and `diffeqrust.cache.clear()` are gone: a user deletes the folder |
| One argument loads and saves, and there is no "auto" | files are found by a hash of all that the code depends on, so there is no wrong moment to load |
| The path is made full when the model is made | code is compiled at the first solve, and the program may be in another folder by then |
| A folder that cannot be written to is an error, unless it has all the code. So is one of another user | the user asked for these files, and silence would hide that there are none |
| All code is saved, also what compiles in less than 0.01 s | one rule without a number. Reading a file takes 0.06 ms and writing one 0.5 ms, and the 1.2 ms to hand the code to LLVM come after compiling too (small functions, M1 Pro that was busy, so these are upper limits) |
| Code in memory is written too, if the folder does not have it | models share that code. The folder would else miss what another model had compiled |
| `Model.from_c`, `petab.read` and `Network.model` have the argument too, `Model.from_function` does not | that one compiles nothing. A model from C without a folder is compiled each time it is made |

## 2 January 2027: events and rates in SBML

The last three problems of the benchmark collection can be read, which makes all 35.

| Decision | Why |
|---|---|
| A parameter with a `rateRule`, or that an event changes, is a state and not in `model.parameters` | it changes during a solve, and only states do |
| An event of SBML is an `Event` with `when`, also if its trigger reads only the time | the solver finds a time as exactly as it finds a state, and the schedule stays free for the user |
| A trigger that holds at the start makes no event there | that is the default of SBML. A file that asks for the other is an error |
| A delay, a priority, and a trigger of several comparisons are errors | no problem of the collection has one |
| A value in the table of conditions comes before an `initialAssignment` | PEtab says so, and Liu needs it |

## 2 January 2027: tables of measured values

| Decision | Why |
|---|---|
| `np.interp` in the equations, and no name of our own. Only straight lines, and the ends hold | it is what people write in NumPy already |
| The solver stops at each point of a table that the time reads | each line then has steps of its own, and no peak is missed. The points are known before, so the event of the schedule serves for it, and nothing new is in Rust |
| A number that changes otherwise, such as a state, reads the table through `np.where` | the stops are worth it: with one state that falls through 25 points, at a tolerance of 1e-6, the error of Rodas5P was 80,000 times smaller for half the evaluations, and that of Radau5 9 times for two thirds |
| No stops for an array of states | a grid of 100 cells made 1,500 stops, and BDF needed 2,703 steps in place of 242, at the same error. `np.maximum` does not stop either |
| The table is a sum over its lines, and not a search | it works with the loops and the derivatives that are there |

## 2 January 2027: types in the Python package

| Decision | | Why |
|---|---|---|
| The public functions and results have types, and the package says so with `py.typed` | | `Solution.y` was an `object`, so an editor marked `r.y.blood` as a mistake |
| `Arranged` is the type of a state, parameters and outputs, and it allows everything | | only the model knows how they are arranged |
| Pyright checks the package at its level "basic", on GitHub, but not yet `compile/` | | it found a check for models from C that nothing called any more, and so an error that named derivatives these models do not have. Its level "strict" wants about 2,000 more types, most of them on functions of our own |
| The outputs of a model always have a `Shape`, which is empty without any | | callers asked each time whether there was one |

## 2 January 2027: the state at rest as the last time

It is for PEtab, where three more problems of the benchmark collection can be read, which makes 31 of 35.

| Decision | Why |
|---|---|
| Infinity as the last time means the state at rest, in `solve`, `solve_many` and `Experiment` | PEtab writes it like that, and it needs no new name |
| The solve runs 1,000,000 past its last other time and its last event. A second run from there shows whether anything still changes | it is the length and the check of `steady`. The second run begins at rest, so it takes few steps, and the solve keeps its own times and its way back |
| An explicit method is an error, and `steady` leaves its run to `Kvaerno5` | there it is a run of its own. Here it would be another method in the middle of a solve |
| An `integral` is an error | it grows for ever, or nobody knows when it stops |
| An SBML parameter with an `initialAssignment` is worked out in the equations and is not in `model.parameters` | it follows from others, so a value given for it would be a second truth |

## 2 January 2027: limits for long functions, and one loop for all methods

| Decision | | Why |
|---|---|---|
| Ruff refuses functions with more than 15 branches, and runs on GitHub | | every function is below that now, and a new one should be too |
| The same in Clippy, for length and complexity | *open* | six functions are above its usual limits, four of them the loops of the methods |
| Each family of methods keeps its own loop | | a trial put the explicit methods on a loop that all families could share. The steps and errors were the same, but 256 small models with doses took 3.3% more instructions with `Tsit5`, 3.4% with `Dopri5` and 5.1% with `Bs3`. It had 204 more lines with one family, and would save about 300 with all five |

## 2 January 2027: rules for species, and functions in SBML

Four more problems of the benchmark collection can be read, which makes 28 of 35.

| Decision | Why |
|---|---|
| libSBML puts the functions of a file in place of their names | it is one call, and our reader needs to know nothing about them |
| A species that a rule gives is no state, so it is not in `r.y`. Observables can read it | it follows from the others. As a state it would need a constraint, and then only implicit methods could solve the model |
| A species that reactions do not change is a state with the rate 0 | a condition can then set its start like that of any other |

## 2 January 2027: amounts and species in PEtab and SBML

Six more problems of the benchmark collection can be read, which makes 24 of 35.

| Decision | Why |
|---|---|
| A species with `hasOnlySubstanceUnits` is an amount in `r.y`, and every other one a concentration | that is what its name means in the formulas of the file, so a user finds the numbers that the file talks about |
| A species `x` that a PEtab condition sets starts with a parameter `initial_x` | an `Experiment` can give a parameter as a number or as the name of an unknown, and it has derivatives. So nothing new is needed in the simulator |
| The same in a problem that begins at rest is an error | the value would have to be set after the run to rest. No problem of the collection has both |
| No option that keeps states at or above zero | a formula that cannot take a negative number is guarded in the model, with `safe_where`. An option would hide a wrong model |

## 2 January 2027: more of PEtab

Logarithms of measurements, priors and steady starts, which 11 of the 35 problems of the benchmark collection need.

| Decision | Why |
|---|---|
| `petab.read` only hands over `transformation` and `priors`. `workflows/fit_petab.py` computes with them | the package has no misfit of its own, and a user may want another one |
| A `Prior` keeps the name of the distribution in PEtab | `logNormal` is a density of the number and `parameterScaleNormal` one of its logarithm. They have other best fits, so one name for both would be wrong |
| An unknown on the scale `log` is in `log10` too, and its prior is converted | the base changes the unit of the search and nothing else |
| A pair of a condition to rest in and one to measure in is an `Experiment`, with `start=steady(...)` | that is what PEtab means by it, and runs to rest that are alike are shared |
| A column that PEtab does not define gives a warning. It was an error | the format allows more columns, and five problems have some. A misspelt name still shows |
| Another `initializationPrior` than the bounds is an error | `Problem` has no place for it, and no problem of the collection has one |

## 2 January 2027: `direction` of an event

| Decision | | Why |
|---|---|---|
| `Event(way=...)` is now `Event(direction=...)`. The values stay `"up"`, `"down"` and `"both"` | | the word that SciPy has for the same, and it says what it means. The old name is gone, as no version is released yet |

## 2 January 2027: the timings page has 29 models

| Decision | Why |
|---|---|
| 12 more models in `timings.md`: fast swings, steep fronts, grids in three dimensions, a battery, a grid of power lines, many events | the first 17 are those that we worked with, so they say little about a new model |
| An error is now the geometric mean over the saved times, and was the largest one | the largest error often comes from one moment in which a state changes fast, and then moves the whole comparison |
| `shallow_water` counts as lost with `Rodas5P` | diffeqrust did not end in 300 s. A model is not left out because we have no time for it |

## 2 January 2027: a row of a linear solve may be nothing

The test of each row, below, made `Rodas5P` up to 40 % slower at 1e-9 in large sparse models. At `akzo` 46 % of the steps failed it, and at `nerve` 80 %, and then every stage was corrected. Nearly all of these rows had only terms close to zero.

| Decision | | Why |
|---|---|---|
| A row is also good if it leaves less than 1e-7 of the error allowed in its state, divided by the step size and `gamma` | | then even 100,000 steps that all err in the same direction add up to less than a tenth of the allowed error. The time at 1e-9 went from 104 to 73 ms on `akzo` and from 2.42 to 1.61 s on `nerve` (2 January 2027, M1 Pro, one thread). In the air chemistry model the error stays alike at five of six tolerances. At 1e-8 it is 7.5e-8 and was 8e-9 |
| Not in a model with a mass matrix | | there a row may have no rate, and the division says nothing |
| Not the size of the first correction as the test | | in the air chemistry model such errors all point in one direction. With a limit of 1e-5 of the allowed error, its error at 1e-9 was more than 40 times as large |
| `foodweb` still corrects most steps at 1e-9, which costs a quarter of its time | *open* | its solves really are less exact: they leave up to 5e-10 of the terms, and up to a thousandth of the allowed error |

## 2 January 2027: `constraint` and `safety_factor`

| Decision | | Why |
|---|---|---|
| `balance(a, b)` is now `constraint(a, b)`, and `Model.from_c(balances=...)` is `constraints=` | | a mass or energy balance in chemical engineering often has a rate of change, and this has none. "Constraint" is a usual word for DAEs, and the guide had it already. It always means that both sides are equal |
| The option `safety` is now `safety_factor`, in Python and in Rust | | the term of the textbooks. It says that the number multiplies the step size |
| The old names are gone, without a transition | | no version is released yet |

## 2 January 2027: what changes the steps or the accuracy is an option

Newton's method and the step size had fixed limits. The user decided that what has a real effect on a simulation is an option of the method, with the former number as its default.

| Decision | | Why |
|---|---|---|
| `min_newton_iterations` for `BDF`, 1 by default. It holds for every model | | a single iteration, see "BDF in DAEs" below, saves evaluations in most DAEs, but not in all. With 2, each step measures its own speed of convergence, as DAEs did before |
| `max_newton_iterations` and `newton_tol` for `BDF`, `Radau5` and the ESDIRK methods | | "iterations" is the word of SUNDIALS, SciPy, Hairer and Wanner, and most of the literature. We called them rounds. SciPy's code calls the same number `newton_tol` |
| `first_step` for all methods. In Rust it stays `h0` | | the name in SciPy. It also holds after events and doses, where the solver starts afresh |
| `safety` for all methods but `BDF` | | the usual word. `BDF` divides the step by 1.2, 1.3 or 1.4 for the same, a lower and a higher order, and takes 0.85 after an error, so no single number would be true |
| The Rosenbrock methods have only `first_step` and `safety` of these, and so have the explicit ones | | they do not use Newton's method. An option that a method does not have is an error, as before |
| `Auto` takes its methods as classes or as objects: `Auto(stiff=BDF(newton_tol=0.01))`. What all methods have belongs to `Auto`, and is an error in its methods | | else an option could not be given to only one of them, and the two could have different tolerances |
| Not options: what only decides which way is cheaper, such as LU or GMRES, and guards such as the pause of order 6 | | they change the time and not the result |

## 2 January 2027: how much Newton's method may leave, in `Kvaerno3`

Trials on 16 models, 5 of them DAEs, at 1e-4 to 1e-9. Work is the instructions of the processor at equal error, with a limit of 0.01 of the tolerance over that with 0.1, as the geometric mean.

| `TRBDF2` | `Kvaerno3` | `Kvaerno4` | `Kvaerno5` | `KenCarp4` | `KenCarp5` |
|---:|---:|---:|---:|---:|---:|
| 1.07 | 0.79 | 0.99 | 1.13 | 1.12 | 1.11 |

| Decision | | Why |
|---|---|---|
| In `Kvaerno3`, `newton_tol` is 0.01 by default, and no longer 0.1 | | 21 % less work at equal error. At the same tolerance it is 6 % more work, and the error is 0.44 times as large. Of 14 models, a power grid and an amplifier need 14 and 6 % more at equal error |
| | | the coefficients say why. The error estimate belongs to a formula of order 2, and steps are short at that order, so a step makes a far smaller error than it is estimated: with `y' = z y` at 1e-6, 0.002 of the tolerance. The rest in the stages goes into the state 4.5 times, so nearly all of the error was that rest |
| The other methods keep 0.1 | | there the error of a step is a larger part of the tolerance, at 1e-6 from 0.07 in `Kvaerno5` to 1.6 in `KenCarp5`. `Kvaerno4`, with 0.005, would gain as much as it pays. A stricter limit only makes the error smaller, for more work |

## 2 January 2027: each row of a linear solve is checked, for Rosenbrock methods

On an air chemistry model with 66 substances, `Rodas5P` at 1e-9 had an error of 1e-7, whatever the steps were. One of its states is constant, and large rates read it: a switch for the sun, as an infusion rate would be. Our LU swapped its equation for that of an abundant substance, whose numbers are larger. Rounding in numbers of 1e12 then moved the switch a little in each step. Now the error is 8e-11.

| Decision | | Why |
|---|---|---|
| After the first stage, each row has to be solved to a thousandth of `rtol`, next to the sizes of its own terms. If one is not, every stage of the step is corrected once. This replaces the test of the residual below | | one number for all states cannot see it: what is nothing in a large state is much in a small one. The test costs about as much as the old one. This is the componentwise backward error of Arioli, Demmel and Duff (1989) |
| The limit follows `rtol`, and is not that of rounding | | with 1e-12 for all tolerances, a food web took 30 to 50 % more work for nothing |
| Of four solves at once, one that fails the test makes its step again alone. It no longer tries a correction first | | rare, and one rule less |
| BDF, Radau5 and the ESDIRK methods stay without a test | | Newton's method solves for what is left again in each round, and so corrects it |
| LU that weighs the rows before it swaps them | *open* | it would remove the cause, at a price for all methods. The correction is enough so far |

## 2 January 2027: BDF in DAEs, one round of Newton's method where that is safe

In a DAE, each step of BDF had at least two rounds. Without that, a food web had 127 rejected steps in place of 8 at 1e-9, and an amplifier 6,016 in place of 465. In all of these, most of the error was in a constraint, and three of four came after a step with one round. L. Petzold and P. Lötstedt (SIAM J. Sci. Stat. Comput. 7 (1986), 720) say why: what Newton's method leaves in a constraint is in the next error estimate too, and a shorter step does not make it smaller.

| Decision | | Why |
|---|---|---|
| A step can have one round, if the speed of convergence is known from an earlier step with the same factors and the same `c` | | as in DASSL and IDA |
| Not if the factors are now twice as old, or more | | the speed is best just after new factors, and gets worse as the Jacobian ages. With the rule of IDA alone, the food web took 870 steps in place of 478, and small DAEs with bent constraints up to 1.9 times as long |
| After one round, 0.03 of what is usual may be left | | the error estimate takes differences of up to six states before, which make unrelated errors up to 30 times as large. Without this limit, 2,158 steps of the amplifier were rejected at 1e-9, with it 665 |
| Not: another scale for the equations with a rate than for the constraints, when old factors are used with another `c` | | alone it removed four of five rejected steps of the amplifier, but with the rules above only 3 % of the evaluations |
| Not: constraints left out of the error estimate | | IDA can do that. But then nothing watches the error of these states |

Evaluations and times before and after, means of three tolerances close together. The errors are alike. 2 January 2027, M1 Pro, one thread, not a quiet machine, so only the evaluations are exact:

| | 1e-6 | 1e-8 | 1e-10 | Time at 1e-10 |
|---|---:|---:|---:|---:|
| Power grid, 3,230 states | 736, 511 | 1,427, 945 | 2,957, 1,939 | 251, 182 ms |
| Lithium cell, 461 | 770, 698 | 1,565, 1,332 | 3,116, 2,347 | 39, 32 ms |
| Amplifier, 8 | 7,261, 6,991 | 13,957, 13,786 | 27,684, 26,011 | 7.3, 7.3 ms |
| Food web, 5,000 | 412, 377 | 742, 749 | 1,433, 1,372 | 332, 352 ms |

It loses where constraints are strongly bent: the food web takes 4 to 9 % longer from 1e-8 on, and DAEs of two to five states between 8 % less and 11 % more.

## 2 January 2027: how exact a linear solve has to be, for Rosenbrock methods

With `y' = -y^2` and `u' = K (y^2 - u (1 + y))`, `Rodas5P` at 1e-12 needed 887 steps for `K = 1e7` and 3,990 for `K = 1e11`, many of them repeated. Now it is 880.

| Decision | | Why |
|---|---|---|
| If the residual of a stage looks too large, the stage is corrected, and the size of the correction decides | | the residual was turned into an error of the state with the step size alone. Rounding in a fast rate then looked like a large error, although the state was right to the last digit, and only a much shorter step passed |
| The cheap test with the residual stays first | | it costs no solve, and what passes there is good |
| The same for four solves at once, and for derivatives | | they had the same rule |

## 2 January 2027: what it costs to watch for events

| Decision | | Why |
|---|---|---|
| Regula falsi halves the value at one end of a bracket only if the other end moved twice in a row, as M. Dowell and P. Jarratt describe it for the method of Illinois | | it was halved after every look, which spoils a straight line that is already good. An event took about 40 looks at the event functions, and now takes 6 to 9 for smooth ones |
| Not the factor of N. Anderson and A. Bjorck, BIT 13 (1973), 253 | | 1 to 3 looks fewer, which is hardly seen in a solve |
| Only the states that event functions read are worked out inside a step, if they are at most about a tenth of all | | nobody reads the others. One state alone takes as long as about ten of a whole state |
| An event is located right after the search, before the error between the steps is known | | there a state can be worked out alone, in all loops. If the step is then thrown away, that was in vain |
| The points where the solver looks stay the same | | no event that was found may be missed |

## 2 January 2027: states inside a step of a DAE, with ESDIRK methods

A power grid with 1,354 nodes, a DAE, needed 1,140 steps with 495 repeated ones at 1e-10, and once ended with NaN at a saved time. Now Kvaerno5 takes 800, with 20 repeated.

| Decision | | Why |
|---|---|---|
| `bind_slope` measures how fast the constraints change over a thousandth of the step, to both sides, and no longer over a millionth ahead | | the difference enlarged rounding a million times, however short the step. So at a tight tolerance no step with a saved time or an event in it was good enough, and steps shrank to nothing there. What the new one leaves out is a millionth of `h^3`, for as many calls |
| At the start of a solve it only looks forwards, with one call more | | the model may have no value before, as `sqrt(t)` at 0 |

## 2 January 2027: grids, and the steps of explicit methods

| Decision | | Why |
|---|---|---|
| A grid gets a loop for the cells inside, without tables, and one for those at the edges | | LLVM then sees that the states of a cell are neighbours and reads them together. The interior and boundary clones of Y. Tang et al., The Pochoir stencil compiler, SPAA 2011, are the same idea |
| A loop with fewer than 64 passes whose places come from a table is not written out pass by pass | | LLVM did so once the loop had fewer tables. That took 6 ms for each event of a model with 200 events, so its first solve took 3.1 and not 1.9 s. No solve got faster |
| No copy of the grid with a margin around it | | it would be one more pass over the state in each evaluation, and the loops would have to know what a grid is |
| At the edges, places that are always as far apart share a table | | two thirds of the tables of a grid with two states in a cell |
| After a good step the new state and the old one change places | | nobody reads the old one again. The copy was 1% of a solve with 8,192 states, and 3% with 1,000 |
| The step size still comes from two powers | | one logarithm and one `exp` gain about 1% in models with 2 and 28 states. They change the last digits of each step size |

## 2 January 2027: sums over pairs with weights

Measured on 500 sizes of particles that stick together, where each pair is shared between two sizes. M1 Pro, one thread.

| Decision | | Why |
|---|---|---|
| A choice between zeros is 0 in `gradient`, `compile/formulas.py` | | SymEngine's derivative of `max(x, 0)` by another symbol is `0 if x > 0 else 0`. If growth has a limiter, all that this multiplied stayed in the loops over the pairs, and one `J` took 2.7 ms. Now it takes 0.4 |
| Such choices are found in a walk of our own, which looks at each different part once | | SymEngine's `atoms` goes through a part again wherever it occurs. A limiter model with 32 states and a formula for each value took 19 s to prepare, and now 1.5 |
| The weights of a loop that follows no rule are kept in the order in which it reads them | | each is read once, so nobody needs a table of their places. `J` takes 0.39 ms in place of 0.44, for 4 more bytes for each weight |
| Long sums are four that take turns, `AT_ONCE` | | with LLVM's two, each addition waited for the one before. With the row above, one `f` takes 89 us in place of 147. Eight were not faster |
| Only stored values that are added to begin at zero | | nobody read the zeros under all others |
| Short sums are still added up before they are written | | added to the matrix one by one, `J` took twice as long |
| Products are not stored in the order in which the sums read them | | in C, both took the same time |

## 2 January 2027: large models with few equal formulas

A full Jacobian whose steps read each other took time with about the fifth power of its size: 1.3 s for a beam of 9 parts, and no end for 40.

| Decision | | Why |
|---|---|---|
| A large model without equal formulas gets code from the notes, with each step once, and its Jacobian is made there by the chain rule | | the notes grow with the steps of the model. A formula for each value repeats what the formulas share, and its derivatives repeat it again |
| This is also the way for a derivative that loops cannot do | | before, it was done with formulas, which for such models is the slowest way |
| Small models, up to 2,000 steps written out, keep a formula for each value | | with the care that LLVM takes for them, their `f` is a little faster |
| LLVM only translates this code | | the next level made the Jacobian of 40 parts up to twice as fast, but took 1.8 s in place of 0.6 |
| Up to 512 stored values are on the stack | | to ask for memory took 50 ns in each call, a third of the `f` of a small model |
| `ByNotes`, `TracedFunction`, `TracedDerivatives` in place of `ByLoops`, `LoopFunction`, `LoopSlopes` | | they no longer always have loops |

## 2 January 2027: steps shorter than the rounding of the time

`y' = -k (y - 1)` from 100 with `k = 1e8` worked from `t = 0`, and failed from `t = 14,400` at its first step.

| Decision | | Why |
|---|---|---|
| The solver counts the time from the last start, and adds that to the time of the start | | a step is then never lost in rounding. What a model is given is still the usual `t`, rounded |
| The other way was to forbid steps that are too short | | it works only if the method forgives a first step that is far too long, and the error there is not known |
| An event in such a step is found by its state | | its time is rounded, but the state at it still counts. The tape notes the point of the step for the way back |

## 1 January 2027: descriptive names

Only names changed, so steps and results are the same. Older entries on this page keep the names of their time.

| Decision | | Why |
|---|---|---|
| A type is named by its role, with the usual words of the field. The rule is in `AGENTS.md` | | names such as `Stiff`, `Track`, `Turns` and `Plan` did not say what they were for, which also hides duplicates |
| `Problem` is `OdeProblem`, `Pattern` is `SparsityPattern`, `Saves` is `SavedStates`, `Options` is `SolverOptions`, `Report` is `SolveReport`, `Solved` is `BatchResult`, `Start` is `BatchInput` | | public names of the Rust crate |
| `Stiff` is `SolverCache`, and `Work` is `ExplicitCache` | | the explicit methods use the first one too when they come through `integrate`, so it is not a cache of implicit solves only |
| `Track` is `EventTracker`, `Turns` is `LinearSolverSelector`, `Linear` is `LinearSystem`, and the `Plan` of the LU is `SymbolicLu` | | |
| In `OdeProblem`: `jac`, `jac_pattern`, `mass_matrix`, `time_derivative`, `param_jac`, `param_jac_pattern`, `n_states`, `n_params`, `param_scale`, `rhs_cost` | | before: `jacobian`, `pattern`, `mass`, `time_slope`, `by_parameters`, `parameter_pattern`, `size`, `parameters`, `parameter`, `work` |
| `hessian_product` and `param_hessian_product`, for `curve` and `curve_by_parameters` | | second derivatives times a vector. They also contain the part with `tau`, as their comment says |
| `n_events`, `event_values`, `event_gradient`, `event_sensitivities`, `event_adjoint`, and the same for `stop_` | | before: `events`, `event`, `event_slope`, `after_event`, `back_event` |
| `n_switches`, `save_switches`, `restore_switches`, for `memory_size`, `memory` and `recall` | | |
| No two types of the Rust crates share a name that means different things: there were two `Plan`, `Batch`, `Columns`, `Slopes` and `Model` | | |
| In the C file of a model, `by_parameters` is `param_jac` | | the same name as in `OdeProblem`, and before the first release nobody has to change a file |
| The other names in Python, in the C interface and in the C file stay | | users have them in their programs |

## 1 January 2027: wheels for PyPI

Nothing is published yet. Until the first release, the guides and `python/README.md` install from GitHub. They change to `pip install diffeqrust` with it.

| Decision | | Why |
|---|---|---|
| The name on PyPI is `diffeqrust`, and the first release is 0.1.0. Decided by Daniele | | it says what the package is, and the repository and the site have it already. `diffeqr`, for R, is close, but another language |
| Wheels for macOS on Apple silicon, and for Linux on x86-64 and Arm | | users then need neither Rust nor a C compiler |
| The wheel for x86-64 is for `x86-64-v3` | | without these instructions the solver is several times slower. An older processor gets an error at import that says how to compile it there |
| No source package | | the Rust code is outside `python/`, which a source package cannot reach. Where there is no wheel, the install from GitHub compiles it |
| A tag `v...` publishes, by PyPI's trusted publishing | | no token has to be kept |

## 1 January 2027: `atol="auto"`

Trial with `BDF` at `rtol = 1e-6`, on four models whose states have very different sizes. Steps, and the worst error of any state at any saved time as a multiple of `rtol`, relative to the largest value of that state:

| `atol` | Robertson | Astrochemistry | Coagulation | Food web |
|---|---|---|---|---|
| 1e-9, the default | 647, 1.9 | 102, 5,900 | 155, 310 | 180, 2.7 |
| largest so far × `rtol`, as in Julia | 534, 2.1 | 263, 9.6 | 365, 17 | 162, 4.2 |
| largest so far × `rtol` / 1000 | 805, 0.4 | 268, 3.0 | 637, 2.2 | 176, 2.6 |
| mean of 20 steps × `rtol` / 1000 | 1,040, 0.5 | 279, 3.0 | 637, 2.2 | 176, 2.6 |
| sizes from a rough solve before | 976, 0.7 | 372, 1.3 | 358, 1.8 | 209, 2.6 |

| Decision | | Why |
|---|---|---|
| The largest value of each state so far, learned during the solve. Decided by Daniele | | we saw this in `AutoAbstol` of DiffEqCallbacks.jl. A rough solve before costs more, and it stepped over a place where a model becomes infinite |
| Times `rtol / 1000`, and not `rtol` | | with `rtol`, Robertson at 1e-3 and 1e-4 ended with states of 1e10. A thousandth is also what the default tolerances mean for a state around 1 |
| The largest, and not the mean of the last steps | | the mean follows a state down, and takes more steps for digits that few need |
| Each loop is compiled twice, for a fixed and for a learned tolerance (`StepAtol`) | | with one loop for both, Robertson's model with a fixed tolerance took 5% longer with `Tsit5`, and 2% with `BDF` and `Radau5`. Now `Tsit5` takes 0.7% longer and `BDF` the same, `Radau5` and `Rodas3P` 2% and `Rosenbrock23` 3% (1 January 2027, M1 Pro, one thread). The library grows from 2.3 to 2.8 MB |
| 1e-9 stays the default | | steps and results would change for every model, and six models are too few to decide that |
| The first step has 1e-9, but its size is chosen by the sizes at the start | | a state that starts at zero has no size yet. Without 1e-9, three of six models failed. With it alone, a model whose states are all around 1e-12 got a first step that was far too long |
| A state counts as at least 1e-9 large | | a state that stays at zero would otherwise need `atol = 0`, and rounding would fail every step |
| `steady` with `"auto"` can solve once more, to see how large the states got | | a state that had a short peak and faded seems to be moving if only its end is known |
| With `"auto"`, `Rodas5P` solves a batch one by one, not four at once | *open* | the four would each need their own tolerances |

## 1 January 2027: one `atol` in Rust

| Decision | | Why |
|---|---|---|
| `atol: 1e-9.into()` or `atol: (&list).into()`, and no `atols` | | as in Python, what is given says what is meant. With two fields, a list that was empty by mistake meant the other one. It is an error now |
| The C interface keeps two arguments | | C has no such type, and only our Python calls it |

## 1 January 2027: starts at rest

| Decision | | Why |
|---|---|---|
| `start=steady({"dose": 0.0}, t_max=1e6)` | | it stands where a start stands, so it is the same in `solve`, `solve_many`, fits, JAX and PyTorch. A state worked out by a call of its own would be wrong in a fit, where it changes with the unknowns |
| What `steady` is not given is as in the solve, not the usual value | | in a fit, the unknowns have to be the same before and after |
| The model runs for the whole `t_max`, and is at rest if nothing changes by more than the tolerance over the last half | | to stop when all rates are small needs a limit in the unit of time of the model, and takes a part that has hardly begun to move for one at rest. The whole run costs little: from 100 to 1e6, nine small models mostly took 5 to 100 steps more |
| 1e6, in the unit of the model | | no number suits all. Too short is an error and never a wrong start |
| Not Newton's method on `rhs = 0` | | with a total that never changes, as in most networks, that has many solutions and a singular matrix. Derivatives go through the run for the same reason |
| An explicit method leaves the run to `Kvaerno5` | | its own steps would stay short up to `t_max`. `BDF` needs a tighter tolerance for gradients, and this does not |
| `g.start` is by the parameters given to `steady` | | they are what was given for the start |
| Equations that read the time see that before the start. The others run from zero | | the times near zero have more digits, which fast models need in their first steps |
| A loose tolerance can damp an oscillation that should never end, and then there seems to be a rest: the prey and hunters of Lotka and Volterra, `Kvaerno5` at 1e-4 | *open* | the eigenvalues of the Jacobian would show it, at the price of a full matrix |
| On the way back, each solve of a batch goes through the shared run by itself | *open* | a fit needs only the sum, so once would do. It is worth it if many experiments share a run |

## 1 January 2027: `Auto`, which changes to a stiff method by itself

Trial on an M1 Pro, one thread: 15 of the models in [Timings](timings.md) and two of diffusion, at 1e-3, 1e-6 and 1e-9. At the same tolerance, `Auto` takes 0.75 of the time of `BDF` in the geometric mean. On the four models that are not stiff it takes 0.09 to 0.70, on the others mostly 0.9 to 1.2, and 1.29 at worst. The errors are mostly alike, but that of `cahn_hilliard` at 1e-6 was nine times as large.

| Decision | | Why |
|---|---|---|
| `Auto(rtol=1e-6, nonstiff=Tsit5, stiff=BDF)`: both methods are classes, and the tolerances belong to `Auto` | | two objects could have different tolerances |
| `BDF` stays the default | *open* | the models of the trial helped to find the test for stiffness. Others have to confirm it |
| After the change it stays with the stiff method | | a way back needs a second test, and a model that is stiff once mostly stays so |
| Derivatives, `balance` and a mass matrix get the stiff method from the start | | the explicit methods cannot do the last two, and their derivatives need shorter steps |
| A model is stiff where step times largest eigenvalue is above 2.4 for 8 steps, and that part of the solution fades | | the methods are stable up to 3.3 and 3.5. What only turns is as hard for the stiff methods |
| The eigenvalue comes from products by the Jacobian, as differences of `f`, and at most one evaluation in 20 is for that | | it bounds the cost for every model. Comparing two stages, as other codes do, costs nothing, but saw up to nine times too little at tight tolerances |
| `Bs3` is not a first method | | it is for low accuracy, and its limit of stability is another |
| No change if fewer steps are left than were made | | a start of `BDF` has to pay off. Staying at most doubles the steps |
| `BDF` begins at order 1 after the change, as after a dose | *open* | in `cahn_hilliard` small errors grow, and `BDF` started there from an almost exact state has the same error. `Radau5` and `Kvaerno5` do not. The last steps of `Tsit5` could give `BDF` a start at a higher order |

## 1 January 2027: files by subject

| Decision | | Why |
|---|---|---|
| Folders in `crates/bde/src`, in `python/diffeqrust` (`compile/`) and for the Python tests | | 41 and 31 files next to each other did not show where to begin. Public names stay as they were |
| The crates stay apart | | the compiler then makes sure that `lu` knows nothing of solvers, and `bde` nothing of C. Python gets one file anyway |
| A Rust file names its imports | | with `use super::*` nobody could see what a file depends on |
| Python loads `libbde_capi`, and not `libbde` | | two crates built a library of the same name. The functions in it keep theirs |
| The steps of a Python model are `Notes`, in `compile/notes.py`, and no `Tape` | | a tape is what a solve records for the way back. `lanes.py` became `arithmetic.py`, as lanes are four solves at once |
| No PyO3 | | nearly all that crosses the border are arrays and addresses of compiled functions, so it would save little |

## 1 January 2027: benchmarks move out

| Decision | | Why |
|---|---|---|
| `bench/` and `crates/quick` are in a repository of their own | | they time this package against its older versions and against other packages, with data and programs that no user needs. The tests here keep small copies of eleven models, in `python/loop_models.py` |

## 1 January 2027: a second cleanup

The methods and the public names are the same. Only the derivatives of a solve that starts from a slope are rounded in another order.

| Decision | | Why |
|---|---|---|
| The way back of each method asks `Slopes` for J and for the product with df/dp at a point, and `Back` knows how exact it has to be | | each method worked out the same offsets, and handed on the same four arguments |
| `plan` of the LU finds the blocks and sorts the entries in functions of their own | | it was one function of 190 lines |
| The LU for real and that for complex numbers stay two | | a shared loop over the panels needs about as much code to connect it as it saves |
| `model.py`, `prepared.rs` and `track.rs` became files with one subject each | | they had 890, 1,230 and 1,000 lines. Reading one subject now takes one file of a few hundred |
| `Step` has the ends of a step and the state inside it. `Track` knows the direction of the solve | | ten functions handed on the same five arguments |
| `ready` in `solve.rs` is what every loop has first, and the LU puts a block together in one way for one matrix and for four | | five loops began with the same lines, and the LU had them twice |

## 1 January 2027: a gradient without the check

Trials on an M1 Pro in use, so the times are rough, one thread. 14 models, with `BDF` at 1e-4, 1e-6 and 1e-8. A recorded solve without the check takes 0.54 of the time and has 5 times the error. At a tenth of the tolerance it takes 0.73 of the time, and has 0.6 times the error.

| Decision | | Why |
|---|---|---|
| `check_gradient=False` in any method leaves out the column of a recorded solve | | the check is most of the cost of many gradients, and most models do not need it |
| The check stays on by default | | heat in a rod, soon after the start: without it the gradient is off by 2 % at a tolerance of 1e-6, and still by 0.5 % at 1e-7. Nothing tells the user. CVODES, IDAS and diffsol do not test the derivatives by default |
| A `Simulator` still goes backwards at a tenth of the tolerance with `BDF` and `Radau5`, also without the check | | that is where the gradient without the check is as exact as now |

## 1 January 2027: gradients of solves with many doses

Trials on an M1 Pro, one thread, `rtol=1e-6`, the best of 15. The model has two states and 800 doses in one solve, so 1,602 derivatives: each dose has one for its time and one for its amount.

| Decision | | Why |
|---|---|---|
| The column of a recorded solve goes through a dose in one call of the model: `Problem::after_stop_along` | | the model got a column for every derivative at every dose, all but one of them zeros. The time grew with the square of the doses. Solve and gradient take 20 instead of 122 ms with BDF, and 13 instead of 128 ms with Tsit5. The steps are the same |
| The tape keeps only those derivatives of the time of an event or a dose that are not zero | | for 800 doses these were 1.3 million numbers, nearly all zeros |
| Loops over the columns of df/dp end at the last one with entries: `Pattern::filled` | | the times and amounts of doses have none, and they come last |

## 1 January 2027: the column of a recorded solve

Trials on an M1 Pro, one thread, `rtol=1e-6`, before and after in turn, the best of many.

| Decision | | Why |
|---|---|---|
| An explicit method asks the model for `df/dy k + df/dp v` in one call at each stage: `Problem::moved`, `bde_model_moved` | | it had every entry of both matrices worked out, to add them up. A recorded solve of egfr with Tsit5 takes 13 instead of 44 ms, with 251 instead of 250 steps. One call takes 2.4 us, the two matrices 15 |
| The implicit methods do not | | they need `df/dy` in any case, and most of their time goes into the linear systems of the column. Trials gave 3 to 14 % on small models and nothing on egfr and bcr, for 10 to 150 ms more before the first solve |
| The guide for fits asks for `rtol=1e-5` or smaller, no longer `1e-4` | | with BDF backwards, 6 of 60 fits stopped too early at 1e-4, and none at 1e-5 |

## 1 January 2027: a cleanup, and four faults

The methods are the same. The first step after a start or an event is worked out with other rounding, so the steps can differ a little: in the quick check, BDF takes 0.1 % more of them on `dosing` and 128 instead of 129 on `bruss2048`, and no case got worse.

| Decision | | Why |
|---|---|---|
| `solve_fixed`, `Euler`, `Heun`, `Rk4` and `Status::NoErrorEstimate` are gone from Rust | | only their own tests used them. The tests of the order now take equal steps with `solve` itself |
| `Plan::entries` of the LU is gone | | nothing used it |
| The numbers of `Status` are those of the C interface | | they stood in two lists, which had to agree |
| In the C interface, an unknown name of a method is a trap | | Python gives only known names, so such a name is a fault of ours and no result of a solve |
| With an absolute tolerance of zero, a state that is exactly zero no longer stops the solve: the tolerance is at least the smallest normal number | | its error was 0/0, and every method failed at the first step |
| A state that becomes infinite gives `NonFinite` | | the explicit methods called it a success |
| A model with parameters that gives no `parameter_pattern` says that they are in no equation | | asking for its derivatives was a panic |
| `solve_batch_with` with lanes always takes Rodas5P | | with an explicit method it was a panic |
| The mark *open* is gone from 47 rows of this page | | their code is in use and measured, and nothing speaks against them. It stays where a user notices the choice, or where the work on gradients and `Auto` may change it |
| Clippy and Ruff also look for errors that are dropped, unused code and exceptions without a reason | | the cleanup found some of each by hand |

## 1 January 2027: new documentation

Agreed with mock-ups before it was written.

| Decision | | Why |
|---|---|---|
| Five sections: Guide, Examples, Timings, Reference, Inside. Each has its own menu | | one menu of 20 pages mixed what a user needs with how the code works |
| Every guide stands on its own, with a complete first program and what it prints | | the examples went on from a model on another page |
| What is missing is said once, on the page for installing | | it was repeated on many pages, where it does not help |
| The front page solves its model in the browser, with our solver as WebAssembly. Its numbers can be dragged | | it shows what the package does before one installs it. The solver compiles for the browser without a change, to 135 kB compressed |
| The site has JavaScript of its own, without a library, and needs a server on the own computer | | for the plots, the search, copying, and choices that stay. It was "no server and no JavaScript". The text can be read without it |
| The search comes from [blood-web](https://github.com/anomalyco/blood-web), at a fixed commit | | it runs in the browser with an index made from our pages, so no service gets what people search for |
| The times have a page of their own, drawn from a table in Markdown | | the same numbers can be read on GitHub, and compared at a glance on the web |
| `docs/timings.md` compares each method with the same method of six other packages, at equal error, and lists every model where another package was faster | | a ratio between different methods says nothing about the packages |
| The guides use two water tanks, and call an event or a switch a discontinuity. One example has doses of a drug | | the solver is for every field. Drug models were on nearly all pages |

## 1 January 2027: a model is read with fewer calls

No public name is new. The steps, and so the code, are the same as before.

| Decision | | Why |
|---|---|---|
| A single number on the tape is one entry of one list, and is compared with 0 and 1 only if one of its arguments is a 0 or a 1 | | models that are written with Python loops spend most of this time on single numbers. One of 160 states that each read all others is made in 330 ms instead of 545, a network of 3,200 states in 160 instead of 227, with the row below. Before the first solve of a new process, that is most of the wait |
| Whether the results are conditions or balances is looked up for all results of a function at once | | it was up to five calls for each state |
| A condition among them is still named. The names are only worked out then | | they were written out for each event, and hardly ever read |

## 1 January 2027: gradients of fits with many experiments

Trials on an M1 Pro with 8 threads and `BDF()`, before and after in turn, median of five. The model has two states and a dose. The fits are whole ones with L-BFGS.

The cause: with a `ke` and a `v` for each of 1,600 experiments, the solver took less than a tenth of the time of `value_and_gradient`. The rest went into a Jacobian of 16,000 x 3,201 numbers, nearly all zero. And where one experiment had 4,000 times and 999 had ten, each of those got 3,990 empty rows, for which the outputs were worked out too.

| Decision | | Why |
|---|---|---|
| `value_and_gradient` with columns makes no Jacobian. Each solve adds up its rows times the weights, and then each unknown number its solves | | the gradient of those 1,600 experiments takes 46 instead of 354 ms. A fit of 1,000 with 2,001 unknowns takes 1.4 instead of 5.5 s, and 4.0 instead of 8.1 s on one thread. The losses differ by 3e-11 of their size, and there are as many calls |
| The `Simulator` works with the rows that exist, and not with a table of solves x times | | 52 instead of 555 ms for the gradient with the long experiment, and 30 instead of 180 ms for the values. Both are the same to the last digit in values and Jacobians |
| A fit with 20 experiments and 10 shared unknowns has no way of its own | | it takes as long as before |
| If a measurement or a solve is NaN, only the unknown numbers of that experiment have NaN in the gradient | | so it is with `gradient="backward"`. Before, zero times NaN spoilt all of them. The value of the loss is NaN as before |
| The rows are copied if experiments have different numbers of times | | with 400 states, two of them observed, and experiments with 50 and 51 times, that costs 0.25 of 3.9 ms |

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

## 1 January 2027: `f` compiles faster in another order

Trials on an M1 Pro, nothing on disk, 37 models of 20 to 356 states. `f` has formulas in 22 of them and loops in 15, which stay as they were. All errors and steps stay the same. Of 200 random models, 5 gave other last digits than before, by less than 1e-13. No public name is new.

| Decision | | Why |
|---|---|---|
| At level 1, a part that equations share is written just before the first one that needs it: `_when_needed` in `machine.py`. Before, all shared parts came first | | 90 % of the time went to ordering the steps and choosing registers, which takes long if many values wait. First solves of the 22 models, median: BDF 1.28 times as fast, Kvaerno5 1.27, Rodas5P 1.28, Radau5 1.26, Tsit5 1.38. A network of 60 states with BDF takes 52 instead of 114 ms. The smallest models gain nothing, and no later solve or batch is slower |
| An input is read where it is first needed, at every level | | the same reason. The Jacobian of a network also runs up to 1.8 times as fast |
| Sums of more than 16 terms are written last: `LONG` | | such a sum needs most of the shared parts. Written first, it made a call of `f` 1.5 times as long in a network where one species takes part in all reactions |
| Level 2 and loops keep all shared parts first | | there LLVM does equal steps together. In the other order, `f` of two dense models took 10 and 16 % longer |
| `f` does not go to level 0 for implicit methods | | the first solve was twice as fast, but later solves and batches were up to 11 % slower with all four methods, and the last digits would depend on the method |
| `f` is not cut into several functions | | the longest would compile up to 2.5 times as fast once more, but what the pieces share has to be stored: a call took up to a quarter longer |

## 1 January 2027: compiled code stays in memory

Trials on an M1 Pro, nothing on disk, model made and solved again in the same process. All results stay the same to the last bit. No public name is new.

| Decision | | Why |
|---|---|---|
| Code that is ready to run stays in memory, under the formulas it was made from: `cache.remembered` | | a loss function often makes its model at each call. With BDF, 4 states take 1.1 instead of 9.1 ms, and 64 states 4.3 instead of 36. The files on disk do not help here: they have nothing that compiles in less than 0.01 s |
| Loops too, under the hash that their file has | | a ring of 400 states takes 7 instead of 66 ms |
| The key has the formulas and their texts | | SymEngine compares all digits, but takes 0.0 and -0.0 as equal. Its texts tell these apart, but round. Its hashes are the same for some numbers that differ in the last digit, so a hash is no key |
| About 100 MB, then what was not used for the longest time goes. No limit on the number | | LLVM needs 0.1 MB for the smallest function, and that counts, so there are never more than 1,000. A constant that changed 9,000 times left the process at 230 MB, where it stayed |
| One lock while something is compiled | | LLVM has one of its own. So threads that make the same model compile it once |
| The `Model` itself is not kept, so its equations are read and differentiated again: most of the 1 ms that is left | | two functions in Python cannot be compared, and a model belongs to its user |

## 31 December 2026: one writer of machine code

Trials on an M1 Pro, median of 5, in a new process with the import, on top of compiling only what a solve calls. *mixed-20* and *mixed-80* are made-up models of 20 and 80 states, in which every state reads every other. No public name is new.

| Decision | | Why |
|---|---|---|
| `machine.py` writes the code of all formulas, with llvmlite, as it did for loops. SymEngine only derives them | | first solve with BDF: mixed-80 309 instead of 884 ms, mixed-20 110 instead of 211, pleiades 90 instead of 141, at the same errors. Small models, and all with Tsit5, take 1 to 6 ms more |
| `compile="auto"` compiles `f` at level 1 and all other functions at level 0: `SOON` in `ways.py` | | `f` at level 0 made 3,000 solves of pleiades with Tsit5 20 % slower and 10,000 of mixed-80 17 %. With the Jacobian at level 1, the first solve gained nothing. Solves in batches are as fast as before, within 4 %, and those of pleiades with Tsit5 1.13 times as fast |
| Level 1 has none of LLVM's passes that rewrite code | | they take 3 to 80 ms for `f`, and only pleiades ran faster. `compile="optimized"` has them |
| Equal parts of formulas are found while they are written. SymEngine's search for more of them is left to level 1 and 2 | | without that search, the Jacobian of mixed-80 is ready 70 ms sooner and as fast. `f` is up to 13 % faster with it |
| Formulas without loops are written as text, not with llvmlite's builder | | a network of 200 states with `"quick"`: 301 instead of 427 ms. SymEngine took 246 |
| `"optimized"` takes 1.2 to 1.5 times as long to prepare as with SymEngine | | it now has all passes of LLVM's level 2. A solve of pleiades takes 0.16 instead of 0.20 ms, others the same |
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
| In Rust it is `Tape::along`, and nothing happens without it | | only the caller can give the start of the column |
| `gradient="forward"` stays the default of the `Simulator` | | a question of its own |

## 31 December 2026: single precision in GMRES

Trials on an M1 Pro, one thread, at equal error. The table and the paper are in [gmres.md](gmres.md).

| Decision | | Why |
|---|---|---|
| The directions of GMRES are in single precision, the products, the right side and the solution in double | | 1.35 times as fast on brusselator-128 at 1e-6, and 1.8 on brusselator-256. Fewer passes over the memory alone, in double precision, gave 1.03 |
| It adds up what the rounding can be. If that is too much, or more than five digits are asked for, it computes what is left in double precision and starts again from there | | so the solution is as good as asked, and no option is needed. It costs one more product, and hardly ever happens |
| A direction of which less than a tenth is new is made perpendicular twice | | of 240,000 random systems, 87 were less well solved than GMRES said, up to 4.6 times. Now none is. In double precision there were 112, all far from normal |
| No second try with directions in double precision | | a system that is too hard for single precision goes to LU, in the same step. Two versions of each loop would be needed |
| No LU in single precision | | on top of this 1.15 to 1.27 on bcr and cahn_hilliard, but mostly nothing on foodweb, and nothing on nerve. It needs all kernels twice, and three more functions of Accelerate |
| No threads inside one solve | | on top of this 1.2 on brusselator-128 and 1.5 on brusselator-256. In the LU, the longest path through the tree allows at most 1.5 on cahn_hilliard and 1.25 on bcr |
| `_LARGE`, from which blocks go to Accelerate, stays 32 | | the best choice for each block would save 1 to 4 % of the factorisation on bcr and cahn_hilliard, 6 to 10 % on foodweb and the brusselators |

## 31 December 2026: Jacobians in PyTorch

Trials on an M1 Pro with 8 threads and BDF at 1e-6, for diffusion with a conductivity in each cell and for a stiff network.

| Decision | | Why |
|---|---|---|
| `torch.func.jacrev` works, and goes back for all numbers of the result at once, on all cores. Before, it was an error, and `torch.autograd.functional.jacobian` went back for one after another | | 20 numbers by 300 parameters take 13 ms instead of 49 for diffusion, and 37 instead of 179 for the network, with the same bits |
| The way back is an operation of its own for PyTorch, `_Back`, with a rule for `vmap` | | this is how `jacrev` hands over all rows. An ordinary `backward` calls the same function directly, without an operation, as that is 0.03 ms faster. PyTorch's newer form of `_Solve`, which `vmap` needs, still costs every gradient about 0.04 ms, 6 % for 30 states |
| A second derivative is always an error | | `torch.autograd.functional.hessian` of a sum of states gave zeros |
| `vectorize=True`, `jacfwd` and `vmap` of a solve stay errors | | the first uses an older `vmap` of PyTorch that takes no rules. The others need more code, and nobody asked for them yet |

## 31 December 2026: results go straight to the caller

Trials on an M1 Pro with `solve_many`, 8 threads. The results have the same bits as before.

| Decision | | Why |
|---|---|---|
| Each thread writes its results into the arrays of the caller as soon as a solve is done | | before, all results were held twice, and one thread copied them. 1000 solves of 1000 states at 100 times took 104 of 503 ms for that, and twice the memory |
| `bde_model_solve` fills the states that a solve did not come to with NaN | | Python did it before for all states, on one thread, which took another 60 ms |
| Each code is -1 until a solve has all its results, and the places of solves that a fault of the library stopped are filled with NaN | | the arrays of the caller are not filled before, so old numbers in them could look like results |
| A lock for each solve hands out its part of the arrays, in safe Rust | | as fast as pointers in `unsafe` code. One common lock cost 7 % with 100,000 small solves |
| `solve_in_lanes` gives each system to a function `finish` | | the caller need not hold all models and states until the last solve ends |
| Outputs are worked out for 2^18 numbers at a time | | that needs no second copy of all states. 2^14 was up to 40 % slower, 2^24 took 11 % longer and 270 MB more. Several Python threads were not faster |

## 31 December 2026: Python work of a batch

Trials on an M1 Pro, 8 threads, median of 10 calls.

| Decision | | Why |
|---|---|---|
| `solve_many` works out the schedules, the event times and the error texts of all solves together, as arrays, and no longer one solve after another | | 10,000 solves with two doses each take 104 instead of 224 ms. 10,000 that all fail after 20 steps take 27 instead of 280 ms. No result and no text changes |
| Failed solves are looked at in groups of about a million numbers: `MOST_CHECKED` | | the values of a large Jacobian for 10,000 solves would not fit into memory |
| A list that is wrong goes the old way, one solve after another | | that way knows which solve is wrong, and explains it |

## 31 December 2026: compile only what a solve calls

Trials on an M1 Pro, import included, nothing on disk. No public name is new, and all results stay the same to the last bit.

| Decision | | Why |
|---|---|---|
| The Jacobian gets its machine code when a solve first needs it: an implicit method, sensitivities or `record=True`. `Model._handle` knows that | | explicit methods never call it. A session with one Tsit5 solve takes 235 instead of 369 ms for egfr, and 164 instead of 295 ms for a random network of 200 states. With the code on disk, 143 instead of 167 and 100 instead of 110 ms |
| Its loops or formulas are still worked out when the model is made | | a warning that there are no loops comes where the model is written, not at some later solve |
| A thread that goes from an explicit to an implicit method gets a new solver, with the Jacobian | | the first one stays as it was made, and Rust needs no way to add one |
| Functions whose values are all numbers, as in most starts, are answered by NumPy: `Numbers`. They get machine code only if the solver calls them, as for an event that sets numbers | | the start of a grid of 128 by 128 took a fifth of a second to compile. With BDF, that model takes 1.07 instead of 1.32 s |
| A lock for each model, held while something of it is made: `once` in `functions.py` | | threads that began on one model compiled its outputs, its start and their derivatives once each. `cached_property` has no lock since Python 3.12 |
| A Jacobian without entries does get code | | the solver takes a missing one as "take differences", and then gives no derivatives |

## 31 December 2026: four systems at once from Python

Trials on an M1 Pro with `solve_many`, `rtol = 1e-6`. The errors are the same with and without.

| Decision | | Why |
|---|---|---|
| From 64 solves on, `solve_many` and `Simulator` take four systems at once with Rodas5P, as `solve_batch` in Rust. No option | | 256 solves on one thread take 0.40 to 0.67 of the time on five small models, and 64 solves of `brusselator-16`, with 512 states, 0.64. A single solve has nothing to share |
| The results differ from those of `solve` in the rounding | *open* | four at once cannot swap rows. It was so in Rust already |
| Not if a full block of the LU has more than 100 columns | | a full matrix of 100 states takes as long either way, one of 200 states 1.5 times as long with lanes, and one of 400 twice. `brusselator-32`, with a block of 161, would still gain a quarter |
| Not with sensitivities or `record=True` | | lanes have no columns and no tape |

## 31 December 2026: Jacobians backwards on all cores

Trials on an M1 Pro with 8 threads, for diffusion with a conductivity in each cell.

| Decision | | Why |
|---|---|---|
| `jax.jacrev` goes back for all numbers of the result at once, on all cores. Before, one after another | | 20 numbers by 300 parameters take 10.5 ms instead of 35, and 100 numbers 43 instead of 162, with the same bits |
| `bde_model_back` may get a recorded solve several times, each with its own weights | | no new function and no new argument. Each thread has its own copy of what changes on the way back, and all read the same steps |
| The ways back do not share their factors | | going back with all weights at once took only 1.2 to 1.3 times less on models of 100 to 400 states, for about 30 more lines |

## 31 December 2026: directions in JAX

Trials on an M1 Pro with BDF at 1e-6, for diffusion with a conductivity in each cell.

| Decision | | Why |
|---|---|---|
| If more than 30 numbers move, `jax.jvp` solves for one sensitivity along its direction, and `jacfwd` for one for each number that it is by. Before, each number that moves had its own | | for 500 conductivities, `jvp` takes 8.7 ms instead of 685, and `jacfwd` by five numbers that make them 17 instead of 686 |
| The times and amounts of doses keep one sensitivity for each number | | the library has no direction for them, and they are few |
| The absolute tolerance of a direction is that of the parameter in it that changes fastest for its size. It was the sum over all of them. This also holds for `Solution.forward` and `Simulator.forward` | | with the sum, the tolerance grows with the number of parameters: the error was 2.0e-5 for 1,000 of them, and is 3.0e-7 now. That takes up to twice as many steps. A direction of one parameter stays as it was |
| `FEW` stays 30, for `jvp` and `grad` | | the best limit depends on the model: more than 30 numbers with 4 states, 10 to 20 with 40 states, and about 5 with 300. One other number would only move the loss |

## 31 December 2026: a Jacobian with few solves uses more cores

Trials on an M1 Pro with `BDF(rtol=1e-6)`.

| Decision | | Why |
|---|---|---|
| For `Simulator.jacobian`, fewer than five solves with 41 columns or more are made several times, each with a part of the columns. There are at most eight solves in all | | one experiment kept one core busy: 100 states with 200 unknowns take 30 instead of 118 ms on eight threads |
| How many parts there are follows from the problem, not from the number of cores | | a fit gives the same digits everywhere. On one thread, 97 trials with 16 to 356 states took between 15 % less time and 7 % more |
| Explicit methods, and models with fewer than 16 states, keep one solve for each experiment | | there the state costs as much as many columns. In parts, one thread took up to 2.4 times as long with Tsit5, and up to 1.4 times with Rodas5P on 3 states |
| A part has at least 24 columns, and is split only where nearly all parts are full, in blocks of eight | | with parts of 16, one thread takes up to 17 % longer. With parts that are not full, up to 37 %: 50 columns stay together for this reason |
| The values are the mean over the parts | | each part has steps and values of its own. In 391 random Jacobians the error of the mean was 1.03 times that of one solve with all columns in the median, and mostly a third of that of `values`. The values of the first part alone had 1.11 times the error, and more often three times |
| A part chooses its steps for its own columns only | | so the error of the Jacobian was 1.16 times that of one solve in the median, up to 3 times in 95 % of them, and 11 times at most. 14 instead of 12 of the 391 were above the tolerance |

## 31 December 2026: the way to a gradient

Trials on an M1 Pro with `rtol=1e-6`, on random reaction networks of 3 to 300 states and ten other models.

| Decision | | Why |
|---|---|---|
| `Simulator(gradient=...)` can also be `"auto"` | | backward takes 35 instead of 131 ms on egfr with 62 unknowns, but one has to know from where on it pays |
| The default stays `"forward"`. Replaced: it is `"auto"` since 1 January | | for `"auto"`: few users will find the option, and all our fits reached the same optimum with it. Against: the gradient is less exact at the same tolerance, sometimes by far. With diffusion through 100 cells and early data its error was 1.5e-3 instead of 2.4e-7, at `rtol=1e-6` |
| It goes backward if a solve needs more than 16 columns of sensitivities | | with BDF, backward takes as long as forward at 8 to 18 columns. At 20 columns it was faster on all models that have so many, by 1.1 to 2.4 times. Small fits, such as that of Boehm, stay as they were |
| More than 48 with an explicit method | | a recorded solve takes shorter steps there. With 3 states both ways take as long at about 48 columns, with 100 states already at 10 |
| The rule counts columns, and not cores or seconds | | a fit gives the same digits everywhere. Only the room for the steps depends on the computer |
| Where there is no way back, `"auto"` goes forward by itself. A solve that failed for another reason is not tried again | | it would mostly fail again, and take longer |
| The tolerance of a recorded solve stays the same | *open* | a recorded solve does not control the errors of the derivatives. A tolerance 100 times smaller took 1.4 times as long on the diffusion model and made the error 60 times smaller, but still 100 times that of forward |

## 1 January 2027: faster columns

Forward sensitivities with BDF on an M1 Pro, one thread, 1e-6, medians of five. Every bit of the results stays. egfr has 62 parameters, and the network has 100 states and 200 parameters.

Before, egfr took 128 ms: 47 % solved columns, 17 % multiplied them by `J`, 12 % was their history, 9 % the rest of the residual, the corrections and their norms, and 4 % factors. `J` and df/dp took 1 %. The network took 116 ms: 35, 11, 24, 15 and at most 1 %. So there was no work to leave out, only loops to make faster.

| Decision | | Why |
|---|---|---|
| `solve_many` takes 4, 8 or 16 right sides, and the columns come in sixteens. The last eight or four come in a block of that size | | alone: egfr 115 ms, the network 104. With eight places for the three columns of `robertson`, it took 3 % longer than before |
| `J` times the columns goes by rows | | alone: 118 and 108 ms. Each row is summed up in registers, and written once |
| The differences of BDF move on 256 numbers at a time | | alone: 123 and 108 ms. All columns together do not fit into the first cache |
| The correction of a column is copied out first, then added and measured | | alone: 126 and 112 ms. The sum of squares waited for one addition after the other. All four together: 94 and 84 ms |
| No factors in single precision | | alone they give 97 and 96 ms, and with the rest about 83 and 82. But that takes a second solver, and care with the range: states near 1e-50 gave wrong columns until each column was scaled |
| The change of the step size in the differences, and the prediction, stay as they were | | going through the columns in parts gave at most 1 % there |
| Columns that are zero are solved too | | with 200 parameters 1 % of the numbers are zero, in egfr none. Only the network with 50 parameters has many, 61 % |

## 1 January 2027: fast instructions on x86-64

Rust's default for x86-64 has no instruction for a multiply-add, so each one was a call of a function, one number at a time. With the instruction, and four numbers at once, these solves are 1.5 to 15 times as fast, at the same errors. 1 January 2027, one thread of an AMD EPYC 7763, a machine of GitHub with Linux, medians of three rounds in turns:

| Solve | before, ms | now, ms |
|---|---:|---:|
| robertson, BDF 1e-6 | 0.14 | 0.092 |
| egfr, BDF 1e-4 | 9.8 | 3.5 |
| egfr, BDF 1e-6, all sensitivities | 2,350 | 155 |
| brusselator, 2,048 states, BDF 1e-4 | 43 | 6.5 |
| the same, Radau5 1e-4 | 2,940 | 192 |

| Decision | | Why |
|---|---|---|
| `build.sh` takes `target-cpu=x86-64-v3` where the processor has it | | the package is always compiled on the computer of the user, and few read that they should set an option |
| Not `native` | | 14 solves were 0.89 to 1.08 times as fast with it, on an AMD EPYC 7763, an EPYC 9V45 and an Intel Xeon 8573C. With vectors of eight numbers allowed (AVX-512), 11 of them were 0.84 to 1.08 times as fast. And a wheel in a cache or an image would run on few other computers |
| `RUSTFLAGS`, if set, is used as it is | | for anybody who needs something else |
| `import diffeqrust` is an error on a processor without these instructions | | otherwise the first solve would end Python without a word |
| No choice while it runs, with the code for both | | every loop would exist twice, and nobody ships wheels yet |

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

## 1 January 2027: tests on Linux

| Decision | | Why |
|---|---|---|
| `.github/workflows/tests.yml` runs the checks before a commit on Linux with x86-64, for `main` and each pull request | | they ran only on a Mac with Arm, and the package also promises Linux. The first run found one test that depended on rounding, and no fault in the package |
| Without the quick benchmark | | it counts instructions only on a Mac, and the machines of GitHub differ from run to run |
| No job for macOS or Linux on Arm | *open* | the first is where we work |

## 1 January 2027: the plan of the LU, for large models

Trials on an M1 Pro, one thread, median of 3. No public name is new, and every plan is the same as before.

| Decision | | Why |
|---|---|---|
| The gaps in the scratch memory are kept in a list, in place of a search through all parts in use | | each block searched all of them, so twice the states took four times as long. For two fields on a ring of 65,536 states, the plan takes 11 ms instead of 736 |
| Children are put in order by lists of the columns with the same count | | each was put into its place among all its siblings: for 16,000 states of cells that share ten substances, the plan takes 10 ms instead of 514, with the row above |
| The places themselves stay as they are, also where others would need less memory | | so every result keeps its digits. A test compares them with the simple rules |
| No sorting and no tree of gaps | | they took 1.1 to 1.3 times as long as now for chains, where there is nothing to gain |

## 31 December 2026: documentation for the public

| Decision | | Why |
|---|---|---|
| The web pages are made from `docs/` by a small program in Blood, in `site/` | | it builds in seconds, and gives plain files that need no server and no JavaScript |
| Only that folder needs Blood. It is a workspace of its own | | the solver and its tests need Rust and Python only |
| A short first page, one page for each question ("How do I…"), and [python.md](python.md) only for looking things up | | one long page was the way in and the manual at once |
| The pages show what each complete program prints, and a test compares it | | a reader sees the result before installing, and it stays right |
| `cargo test` runs the programs of [rust.md](rust.md), through `crates/models` | | the page cannot say what does not compile |

## 31 December 2026: many event functions

Trials on an M1 Pro, median of 10 solves. The model has 2,000 states and 1,000 conditions that are never met, unless another one is named.

| Decision | | Why |
|---|---|---|
| Event functions that read different states share a call when a step is searched, each at its own point. The groups are made as for Jacobians by differences | | each look was a state of 2,000 numbers and a call of all functions, for one value. Tsit5 takes 9.1 instead of 61 ms, BDF 25 instead of 79. The events are the same to the last bit, which a random trial tests |
| `Problem::event_reads` says what each function reads, and `bde_model_event_reads` in the C interface. Nobody has to give it | | the solver cannot find it out: a state may count only for some values |
| Python finds what a condition reads by the places in the one array that the compiled conditions get. What does not fit the model is not used | | a condition has no other way to see a state or the time. The names of the user's states were not enough: a switch can read an integral of `outputs`, which is a state that the user does not see. Flags of other switches and parameters stay the same in a step |
| Functions that clearly stay on one side, without a dip, are left out first: `is_plain` | | with the groups alone it takes 14 ms, and BDF gets 10 % slower with 100 conditions on 200 states. With this alone it takes 63 ms |
| No rule that leaves out dips which look too far from zero | | it could miss an event |
| Python says nothing if a condition reads more than 50 states: `FEW` | | there is little to share then, and the lists could get as large as the square of the model |

## 31 December 2026: BDF of order 6

Trials on an M1 Pro, one thread, at equal error. Work is counted in instructions of the processor, and order 5 is 1.

| Decision | | Why |
|---|---|---|
| `BDF(max_order=...)` is a whole number from 1 to 6. In Rust it is `Options.max_order`, and `bdf` has no argument for it any more | | the name stands next to `max_step` and `max_steps` |
| The default stays 5 | *open* | at 1e-9 order 6 takes 0.88 of the work in the mean of 16 models, but at 1e-6 0.97, where ten of them gain at most 1 %. `bcr` takes as long as with order 5, within 3 %. Of 20 stiff models that oscillate, six need 8 to 18 % more steps at one of the two tolerances |
| After a failed step of order 6, BDF goes to order 5 and waits 100 steps, then 200, then 400, and the step becomes at most half as long | | order 6 is stable only close to the negative axis. Without the wait, some models that oscillate take twice the steps. With a first wait of 30 steps and no limit on the step, one of the 16 models needs 7 % more work than with order 5, and with this rule at most 3 % |
| No stricter way up to order 6 | | a gain of 1.6 instead of 1.4, with waits that grow four times each, helps the models that oscillate (at most 11 % more steps), but one of the 16 then needs 6 % more work at 1e-6, and `lorenz96` gains nothing there |
| No other constant in order 5 (`KAPPA[5] = -0.04`) | | 0.93 of the work in the mean of nine small models at 1e-9, but `akzo` needs 11 % more at 1e-6 |

## 1 January 2027: many events in one step

Trials on an M1 Pro, one solve, at 1e-6. Errors are the same before and after, and so is every bit of the results.

| Decision | | Why |
|---|---|---|
| Of several events in a step, the one is located first that a straight line puts first. One look just behind it then tells which others come later, and only what is left is located too | | every event of the step was located, about 7 calls of all event functions for each, and again after each restart: the work grew with the cube of their number. 300 cells with a switch each take 7.9 instead of 160 ms with Tsit5 (error 4.1e-10), 22.9 instead of 212 with Rodas5P (3.9e-10), and 15.4 instead of 17.4 with BDF (2.0e-6), whose steps are shorter |
| The look is 12 times the rounding error of a place in the step behind the event | | "the same instant" ends at 8 times that. So a function that has not crossed zero there does not belong to it |
| A step with one event goes another way, without a list | | with the list, a bouncing ball took 2 to 4 % more instructions. Two or three events at exactly the same instant still take 2 % longer, or up to 4 %: the look finds nothing there |
| The sign at that point is trusted, also of a function that goes back and forth within a quarter of a step | | which of its zeros is found was never certain: [events.md](events.md#crossings-close-together) |

## 31 December 2026: full matrices

Trials on an M1 Pro, one thread. The reasons are in [gmres.md](gmres.md).

| Decision | | Why |
|---|---|---|
| BDF makes no Jacobian where an `f` is cheaper than a product by it: products by differences | | coagulation, with 500 states that all act on all, takes 34 instead of 95 ms at 1e-9, with an error of 1.7e-8 instead of 2.0e-8. Grids gain 9 to 23 %, and egfr, a reaction network, 42 % |
| `Problem::work` says how many operations one `f` takes. Nobody has to give it | | the costs of `f` are not known otherwise, and measuring them by the clock would give other digits in each solve. Only models with loops give it: the steps on their tape |
| A rough count is enough: 5 for a division, 15 for an `exp`, 0.15 ns for each. Differences are taken below 0.8 of the cost of a product by the Jacobian | | the estimate is right within a factor of about 2, and near the limit both ways take about as long. It picked the faster one on all eight models where both were tried |
| Full matrices get GMRES from 40 states on, sparse ones still from 100 | | with 50 states it takes 0.55 to 0.85 of the time of LU, with 30 up to a fifth less, with 20 or fewer nothing changes |
| A full Jacobian is multiplied without indices, and kept for 30 steps as with LU | | 86 to about 36 us for a product with 500 states. So it never makes more Jacobians than LU, whatever they cost |
| A full matrix goes straight into the library for full matrices | | the order of elimination and its copies took 0.4 ms for each factorisation of 500 states, now 0.2. Rodas5P takes 13 % less, Kvaerno5 5 % |

## 1 January 2027: some names of many

Trials on an M1 Pro, Tsit5 on two states, best of some thousand calls.

| Decision | | Why |
|---|---|---|
| A dictionary with some of the names is written over a copy of the usual values. The same function answers for `parameters`, `start` and a tolerance for each part | | a solve with one of 512 parameters takes 78 instead of 1,472 us, with one of 2,048 it takes 78 instead of 5,688. Before, each name of the model got a small array of its own, given or not |
| The short way for single numbers stays, for all names and now for some | | without it, a dictionary with all of 512 names would take 155 instead of 130 us |
| Of several mistakes, the first in the order of the model is reported, as before | | the message does not depend on how the dictionary is written |

## 31 December 2026: step size and factors

Trials on an M1 Pro, one thread. Work is counted in instructions of the processor.

| Decision | | Why |
|---|---|---|
| All ESDIRK methods choose the next step size by Gustafsson's rule, as Radau5 does, no longer by a PI rule | | in the mean of ten models 0.83 of the work at equal error at 1e-6, and 0.80 at 1e-9: [error-control.md](error-control.md#the-next-step-size). The old rule let a step grow only if its error was below 0.008 of the allowed one |
| Its safety factor is 0.7, not the usual 0.9 | | the work at equal error is the same, and at 1e-6 and 1e-9 a tolerance goes on to mean the same. With 0.9 the errors would be about twice as large |
| A step still grows by up to 8 times | | a limit of 3, 2 or 1.5 makes the errors at 1e-3 smaller, but takes 3 to 12 % more work at equal error there |
| Rosenbrock methods keep the PI rule | | with Gustafsson's rule they need 1.02 to 1.07 times the work at equal error |
| Explicit methods keep the PI rule | | 0.95 to 0.98 of the work, too little to change all results |
| BDF keeps its factors for up to 30 steps, and changes the step size for a gain of 1.5 | | 60 and 120 steps, gains of 1.3 and 1.2, and three pairs of them: the means go from 0.98 to 1.05, and with each of them some model needs 10 % more or worse |
| BDF and Radau5 have loops of their own for up to 8 states too, by `for_size!` | | BDF takes 5 to 13 % fewer instructions there, Radau5 2 to 3 %, for the same steps |
| `Track::defect` gets the exact slope of the polynomial from each method, and no longer estimates it from four states | | less work: with it, BDF takes 1 to 5 % fewer instructions on larger models too. The estimate was not exact for BDF of order 5 and for Rodas6P, so their steps change a little, by up to 2 % |

## 1 January 2027: small solves from Python

Trials on an M1 Pro: two states, four saved times, best of 15,000 solves. The solver itself takes about 11 us of it with Tsit5.

| Decision | | Why |
|---|---|---|
| What is the same in every solve is made once: the default `BDF()`, "no derivatives asked", and empty arrays | | a solve without a `solver` takes 50 instead of 89 us. Checking the default method took 5 of them |
| Small steps without general NumPy functions: no `tile`, `diff` of a list, or `where` for one row, and plain Python numbers for the statistics of one solve | | each such call takes 0.5 to 5 us, whatever its size. With Tsit5 a solve takes 44 instead of 74 us, with outputs 56 instead of 92. 100,000 saved times take half as long too |
| `schedules.in_order` fills one table and looks at its times once, for all events together. Columns of derivatives are only looked up if some are asked for | | on 2 January, M1 Pro: a solve of seven states with one dose and one event takes 221 instead of 236 us with BDF and 127 instead of 141 with Tsit5, and one with 14 doses 831 instead of 847. 10,000 schedules take a tenth less. The order and the messages are the same |
| An array goes to the library by trying the quick way, and not by asking first whether it can | | 0.28 instead of 0.43 us for each of about 13 arrays. Arrays with gaps are refused as before |
| No separate way for one solve, and no results that are made late | | one solve and many share all code, and nothing has to stay in memory for a result that somebody may read later |

## 1 January 2027: C models on Linux, and what does not help there

Times of `Model.from_c` with Tsit5 at 1e-6, on an AMD EPYC 7763, a machine of GitHub with Linux. clang 18, one thread, the best of five:

| A loop over 400 to 2,000 states with | before, ms | now, ms | error, both |
|---|---:|---:|---:|
| two `exp` of the temperature, the same for all states | 4.9 | 0.62 | 3e-6 |
| a `cos` that the inner loop does not change | 104 | 14.2 | 6e-9 |
| a `sqrt` for each state | 2.7 | 1.1 | 3e-4 |

| Decision | | Why |
|---|---|---|
| C models are compiled with `-fno-math-errno` | | on Linux, clang otherwise keeps each call in its place, as it may set `errno`. On a Mac this is the default. The results have the same bits. Four other models and all models with gcc take as long as before |
| `-lm` comes behind the source | | before it, the linker left the library out, and `CC="gcc -ffast-math"` ended in "undefined symbol" |
| Not `-ffast-math` by default | | it changes the results, and who wants it has `CC` |
| No threads that stay between two calls | | 1.4 times as fast for 8 solves that take 0.2 ms together, 1.1 times for a small fit, and nothing for more. A process after `fork` would wait for threads that it does not have |
| No other allocator, no huge pages | | jemalloc, mimalloc and other limits of glibc gain at most 1.15 times, huge pages nothing |
| Written-out code stays at LLVM's level 0 on x86-64 too | | levels 1 and 2 take 4 to 14 times as long to compile, for the same speed |

## 31 December 2026: fast networks

Trials on an M1 Pro, one thread. No public name is new. What was measured: [loops.md](loops.md#networks).

| Decision | | Why |
|---|---|---|
| With `compile="auto"`, large models that read here and there, such as networks, get code with every pass written out. This replaces two rows below, on `compile="auto"` for explicit methods | | egfr with Tsit5: 3.4 ms instead of 15.6, ready as soon as before |
| The rule looks at the places that the loops read: more than half of the passes need a table | | grids and full matrices keep their loops, and no model is known by its name |
| Above 60,000 terms a function keeps its loops: `MOST` in `written.py`. That is the Jacobian of bcr, but not its `f` | | the limit for being ready later was 0.5 s. bcr takes 0.4 s more. Written out, its Jacobian would take 30 us instead of 80, but another second to prepare |
| We write LLVM's language ourselves, and LLVM translates it at level 0 | | level 1 takes fifty times as long for the same speed |
| Terms that always come together are added up first, only in such models | | a third fewer terms in bcr. The last digits change, as the sums have another order |

## 31 December 2026: cheaper steps

Trials on an M1 Pro, one thread.

| Decision | | Why |
|---|---|---|
| A model may let the solver write the state where it reads it: `Problem::rhs_of`. Nobody has to give it | | one copy less for each stage: 3 to 4 % of Tsit5, for 1,000 states as for 5 |
| Models with up to 8 states get code of their own size, chosen in `for_size!` | | Kvaerno5 on 5 states takes half the time. The formulas are written once |
| `compile="auto"` stays as it is for explicit methods | *open* | the right side alone, fully optimised, made a solve faster for one of four large models, egfr, and that takes 2.4 s to prepare |
| If that should change: the place is `Model._handle`, which knows the method. It would give explicit methods a handle of their own, with another function for `f`. `ways.py` would say when: a network, with sums of many different lengths, and up to about 50,000 steps written out | *open* | the model cannot know the method when it is made, and the first solve would wait for the compiler. Until then: `compile="optimized"` |
| The error estimate of the ESDIRK methods stays. Julia's takes a third of the steps on drug, as it lacks a factor `1 / (h gamma)` | | without that factor, the steps depend on the unit of time |

## 31 December 2026: GMRES for BDF

| Decision | | Why |
|---|---|---|
| `BDF(linear_solver=...)` is `"auto"`, `"lu"` or `"gmres"`. In Rust `Options.linear` is `LinearSolver::Auto`, `Lu` or `Gmres` | | one option says how the linear equations are solved. It was `linear` at first, which did not say linear what |
| `accelerate=False` turns Apple's library off, for all implicit methods | | it was `linear="own"`, and nobody could guess what that meant |
| `r.stats["condition_changes"]` counts how often a condition in the model changed side | | it was `switches`, which could also mean events, or a change of the method |
| The default is `"auto"`, so models of 100 states and more now often go without factors | *open* | faster on most of the models, and slower on none: [gmres.md](gmres.md) |
| `r.stats["products"]` counts the products by the Jacobian, `Report.products` in Rust | | shows whether GMRES was used |
| The rule counts operations, not seconds | | the same solve gives the same digits every time |
| No preconditioner | | GMRES with ILU(0) lost to the better of plain GMRES and LU on every model, or gained at most 4 %; blocks of the diagonal saved at most 8 % of the products |
| Products by the sparse Jacobian, not by differences | | exact, and as fast or faster on five of six models. On `cahn_hilliard` differences were about 15 % faster. Changed since: see full matrices |
| DAEs, mass matrices and derivatives stay with LU | | derivatives need the factors anyway |

## 1 January 2027: `exp` and others in loops

| Decision | | Why |
|---|---|---|
| Long loops of the equations, outputs and events have `exp`, `log`, `sin`, `cos` and `tanh` as our own arithmetic, `python/diffeqrust/lanes.py` | | a call of the system's function keeps a loop from doing two or more passes at once. Numbers in the pull request |
| No library for it, such as SLEEF or Apple's Accelerate | | the code must stay free of addresses to be saved on disk, and a model then needs no other library. A call for two numbers also gains less than steps that LLVM can mix with the rest of the loop |
| A rare argument sends the whole function of the model to the system's functions, not its own lane | | the loop stays without a branch. The equations have no memory, so they can be worked out twice |
| Derivatives keep the system's functions | | the Jacobian of a grid took 27 ms longer to compile, and solves gained little from it |
| Not without FMA | | our steps need products that are rounded only once. Without it each one would be a slow call |
| `pow` keeps the system's function | *open* | ours took one `f` of 1,000 Hill equations from 9.1 to 8.8 us on an M1 Pro, and its first solve from 75 to 84 ms. With four lanes it may pay: it was not measured on x86. The first commit of the pull request has it |
| Only loops that read neighbours, or every second number | | LLVM does one pass at a time elsewhere. `nerve` then took 10 ms longer to compile, and gained nothing |

## 1 January 2027: neighbouring sums together

| Decision | | Why |
|---|---|---|
| The sums of a convolution are added up 32 at a time, `python/diffeqrust/neighbours.py` | | coagulation with 500 sizes takes 8.7 ms with BDF instead of 15.0, with the same steps and errors. Numbers in [loops.md](loops.md) |
| 32 sums, not 16 | | with 16, each addition waits for the one before: one `f` of 1,000 sizes took 88 us, and 69 with 32. 12, 20 and 24 were slower than one sum at a time, as LLVM splits such vectors badly |
| Found in the places that the loops read, not in `np.convolve` | | a sum written in another way gains too |
| The last digits may change | | the terms of a sum were always allowed in any order, `SUMS` in `machine.py` |

## 2 January 2027: fewer loops over large arrays

| Decision | | Why |
|---|---|---|
| Loops with the same passes become one, and a value that only one pass reads is not stored: `compile/fusing.py` | | loads and stores were most of the work of a grid with limiters. Numbers in [loops.md](loops.md#fewer-loops) |
| No step is done twice to save a load | | then no rule about costs is needed, and no formula gets slower |
| A pass keeps such a value under a name, `Loop.own`. It is not put into the formulas that read it | | with `x = g(x, x)` in 30 rounds, one formula would have 2^30 parts. And the arithmetic stays the same |
| A loop that calls `exp` or another function stays as it is | | joined to one that writes every fourth number, it lost our own `exp` for the system's |
| A formula keeps its own symbols when it moves | | SymEngine orders a sum by their names. So the results are the same bit for bit, until LLVM makes one instruction of a product and a sum |
| Sums keep their loops | *open* | sums of neighbours need a simple form. Derivatives kept theirs too, until [later the same day](#2-january-2027-loops-of-derivatives-become-one) |
| Steps on an array go along its nearest neighbours, if those of the last axis are more than 8 numbers apart | | `h.T` gave loops that took each place from a table. NumPy orders its axes by distance too |
| The smaller and the larger of two numbers are two formulas | | as one formula, each loop read a mix of values from two others, which then had to be stored |

## 2 January 2027: work that nobody reads in the implicit methods

| Decision | | Why |
|---|---|---|
| `evals` of an ESDIRK method no longer counts one evaluation for each Jacobian that the model gives | | only differences need `f` at the start of them, so it is no longer evaluated. The results are the same bit for bit |
| A sum over the history of BDF is written once for all orders, with the number of differences as a constant | | the history is read and written once per step instead of once per difference. Products with that constant are what LLVM makes vectors of |

## 2 January 2027: one function for all events

Trials on an M1 Pro, one thread, nothing on disk, first solve with BDF, without the import. Steps, events and results are the same to the last bit, and later solves take as long as before.

| Decision | | Why |
|---|---|---|
| The changes of all events are compiled together: `Changes` in `compile/functions.py` | | LLVM took 1 to 7 ms for each event alone. 200 neurons are ready and solved in 377 instead of 2,561 ms, 100 thermostats in 163 instead of 519. |
| Their derivatives are compiled together too, when sensitivities first need them, and zeros and ones are copied | | each event has four. The neurons with two parameters call LLVM 10 instead of 1,008 times. Import and two solves take 23.0 instead of 83.4 billion instructions, and without sensitivities 7.4 instead of 26.0 |
| Only states that an event changes have code, and the others are copied | | a neuron that fires changes 22 of 400 states. The copies were most of the code |
| One function with the number of the event in its data, and not one function for each | | the solver in Rust stays as it is, and a call of any function of a model still has the same form |
| An event with more than 2,000 steps keeps a function of its own | | loops suit it better. It is the limit that was there for small models, `SMALL` |
| The code of a function is made when it is first asked for, also in small models | | large models did so already, and a model that is only read needs none |

## 2 January 2027: which form long formulas get

| Decision | | Why |
|---|---|---|
| Code is written out if most passes look up more places than they have operations: `irregular` in `written.py`. Before, it was enough that they needed a table | | writing out only saves the looking up. The arithmetic is the same, and is there once more for each pass. A Jacobian with limiters in two directions, 1,152 states, was 224 MB of text for LLVM: 14.2 s until ready. With loops it takes 1.2 s, and one `J` 0.36 instead of 4.8 ms |
| No limit on the length of a formula | | it would hide the reason, and be one more number to choose. Random networks with rates of 2 to 67 operations cross where the rule says: numbers in [loops.md](loops.md#networks) |
| Of 18 models, two functions changed: the Jacobian above, and `df/dp` of a power grid, 3.9 instead of 4.9 us | | egfr and bcr do 0.1 to 0.4 operations for each place, and keep what they had |

## 2 January 2027: loops of derivatives become one

| Decision | | Why |
|---|---|---|
| Loops of derivatives that read the same numbers become one, also if their passes come in another order: `_side_by_side` in `loops.py` | | each derivative of a flux worked out the limiters again. Shallow water with 1,152 states: 3.1 to 0.72 million operations, a fifth of the time in LLVM, a quarter of the time for one Jacobian. No model that we measured got slower |
| Not each step once for all derivatives, as `along.py` does it for second derivatives | | it comes as near for the limiters, but a Jacobian of coagulation took 2.7 times as long, and one of Cahn and Hilliard's equation 1.7 times: values that are stored and loaded cost more than the few operations that they save |
| A flux is still worked out by both of its cells | *open* | 0.41 million operations would be enough. It needs stored values that only the Jacobian reads |

## 2 January 2027: less of our own work before the first answer

| Decision | | Why |
|---|---|---|
| Rows are ordered by their bits, and not by comparing them: `ordering.py` | | rows are whole numbers, and up to a million of them have to be put in groups. NumPy compares numbers of 64 bits, and orders those of 16 bits without. 250,000 rows in random order: 25 -> 3.6 ms |
| What a function reads is looked up in the notes, without a second `Trace` | | for a model where all states act on all, that was a sixth of the time until ready |
| The loops that show whether loops are any use are kept for the code. A formula that reads a value in many places is worked out once | | both were done again and again |
| No other form for the table, and no code in Rust for it | | what is left is spread over some fifty lines, none with more than a tenth of the time |

Model and first BDF solve at a tolerance of 1e-6 with both changes of this day, the loops of derivatives and our own work. 2 January 2027, M1 Pro, one thread, the smaller of two runs, old and new in turn:

| | first answer | a later solve |
|---|---:|---:|
| Shallow water, a large grid with limiters | 4.13 -> 1.77 s | 678 -> 546 ms |
| Coagulation, 500 sizes that all act on all | 0.66 -> 0.37 s | 8.5 -> 8.6 ms |
| A lithium cell | 0.75 -> 0.41 s | 10.1 -> 8.4 ms |
| Chromatography | 0.47 -> 0.42 s | 215 -> 211 ms |
| Predators and prey on a grid | 0.30 -> 0.26 s | 96 -> 96 ms |

## 2 January 2027: GMRES for the ESDIRK methods

| Decision | | Why |
|---|---|---|
| `linear_solver` is an option of the ESDIRK methods too, with the same three words, the same rule and the same limits as in BDF | | their systems are of the same kind, and one rule is enough. Numbers in [gmres.md](gmres.md#kvaerno5) |
| Their default is `"lu"`. In Rust `SolverOptions.linear` is an `Option`, and `None` is the usual choice of each method | *open* | a new way of solving is not the default before its numbers were looked at |
| Each stage is solved to 0.05 of what Newton's method may leave, the error estimate to 0.05 of the allowed error | | the same number as in BDF. What is left of the estimate only changes the step size |
| The code for 1 to 8 states knows no GMRES. If it was asked for there, the code for any size runs | | with the branch in it, LU on such models took 5 to 8 % more instructions |
