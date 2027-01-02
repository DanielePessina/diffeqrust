# Models from Python

A user writes one Python function. SymEngine derives the formulas, and LLVM makes machine code of them in memory. The solver runs that code many times without going back to Python.

**[The Python package](python.md) shows how to use the package.** This page has the details behind it: the exact rules, and the contract with the solver. The code is in `python/diffeqrust/` and `crates/capi/src/`: `prepared.rs` and `model.rs`.

## Where things are

| File in `python/diffeqrust/` | What |
|---|---|
| `model.py` | `Model`: from a function to machine code, and the solves |
| `columns.py`, `schedules.py` | what a solve differentiates by; the times and amounts of events in the order of the solver |
| `handle.py`, `failures.py` | the solver of a model in Rust; which equations were not finite when a solve failed |
| `c_model.py` | `Model.from_c`: a `Model` whose equations and derivatives are functions of a C file |
| `plain.py` | `Model.from_function`: functions that are only called |
| `events.py`, `solvers.py`, `solution.py` | `Event` and `add`; `BDF` and the others; `Solution` |
| `cache.py` | compiled code in memory, and in the folder that the user names |
| `shape.py` | how a dictionary of numbers and arrays becomes one long row, and back |
| `steady.py` | starts at rest: the runs before the solves, and the derivatives through them |
| `simulator.py` | plain tables for an optimiser |
| `jax.py`, `torch.py`, `sbml.py`, `petab.py` | the ways to and from other packages |
| `_core.py` | calls the library in Rust |

| File in `python/diffeqrust/compile/` | What |
|---|---|
| `reading.py`, `ways.py` | runs the user's functions once; the choice between a formula for each value and loops |
| `symbols.py`, `formulas.py` | a formula for each value: what NumPy sees instead of numbers; derivatives and machine code |
| `machine.py` | machine code, for formulas and for loops |
| `notes.py`, `ordering.py`, `arrays.py`, `loops.py`, `along.py` | loops: [loops.md](loops.md) |
| `together.py`, `written.py` | the same without loops, for [networks](loops.md#networks) and for models with [few equal formulas](loops.md#each-step-once) |
| `functions.py` | the functions of a model with their derivatives, made in either way |
| `arithmetic.py`, `neighbours.py` | `exp` and others inside loops; neighbouring sums together: [loops.md](loops.md) |

`workflows/` has scripts that only use what is public: `misfit.py` and `fit_petab.py`.

## The rules in detail

### Models

- In `rhs`, `y.gut` and `y[0]` are the same. It may also return a list in the order of the states.
- `start` may be a function of the parameters: `start=lambda p: {...}`. It names every state.
- **The start value gives the shape.** Nothing else declares it: `y` looks as `start` does, and `rhs` returns the same arrangement. Diffrax (JAX "pytrees") and ComponentArrays in Julia work in a similar way. Another number of bins is another model.
- One number may stand for a whole array, as in an event with `{"bins": 0.0}`. To fill in an array, begin with `np.zeros_like(y)`.
- NumPy functions work, because a small wrapper around the symbols answers NumPy's calls. The same function also runs on numbers, so SciPy can solve it as a check: `model.plain(t, y, p)`.
- `if`, `==` and unknown functions raise an error that says what to write instead.
- `compile="auto"` is the default: large models with equal formulas keep their loops, see [loops.md](loops.md), and small ones get a formula for each value. The compiler takes care with `f`, which is called most. It only translates the Jacobian and the other functions, as careful code for them would make a solve hardly faster.
- `compile="optimized"` asks for all that LLVM can do (level 2) and a search for shared subexpressions, in every function. "quick" only translates (level 0), without that search. Both work out equal parts of formulas once.

**Compiled functions stay in memory.** A model that is made again, such as in a function that a fit calls, compiles nothing (`cache.remembered`). Its equations are still read and differentiated.

- Two functions share their code only if their formulas are the same to the last digit, and the inputs and the option too. `1` is not `1.0`, and `0.0` is not `-0.0`. A large model with loops is found by the hash that its file has.
- A constant that changes at each call gives new code at each call, so make it a parameter. Beyond about 100 MB, what was not used for the longest time goes. Models that are in use keep their code.
- Threads that make the same model at once compile it once.

**With `compilation_cache`, the code is also in a folder** (`cache.py`). The same model in another session loads it from there, and only runs and differentiates the function. Without `compilation_cache`, nothing is read from disk or written to it.

- Code is found by a hash of the formulas with all digits of their numbers, the option, the processor, our own files that make the code, and the versions of Python, SymEngine and llvmlite. So a changed model never gets old code.
- Only what a solve calls is compiled. The Jacobian is, at the first solve with an implicit method, with sensitivities or with `record=True`. A start that is only numbers never is.
- Each compiled function is a file, and nothing is ever deleted. Code that is in memory already is written too, so the folder has all that the model used.
- A relative path is relative to the working directory at the time the model is made.
- A missing folder is made. One that cannot be written to is an error, unless it has all the code that is needed. A damaged file is compiled again and replaced.
- The files are machine code that is run as it is. So a folder that belongs to another user is an error, and you should not copy files from others into it.

Parts can be ordinary functions, which do not know where they are used:

```python
def body(t, y, p):
    into = lambda part: p.q * (y.blood - part.drug)
    return {"blood": -into(y.gut) - into(y.liver),
            "gut": organ(t, y.gut, p.gut, into(y.gut)),
            "liver": organ(t, y.liver, p.liver, into(y.liver))}
```

### Many solves

- Each result is that of `solve`, to the last bit. Only `Rodas5P` differs in the rounding: from 64 solves on, each core solves four systems at once. All solves have the same output times.
- What has the same size for every solve is stacked in one array. The times of events differ in number, so `r.event_times.dose` is a list with one array for each solve.
- All parameters can also be one row of numbers, or a table of solves x parameters.
- A solve that fails has NaN from where it ended, and so has one that an event ended early.

### Events

All events say *when* and *what changes*. That is the common pattern: condition and affect in SciML, trigger and assignments in SBML, period and target values in PEtab 2.

- New values are all computed from the state **just before**, as in PEtab 2 and with `Pre` in ModelingToolkit.
- One at the start is part of the start. One at the last time or later is not given, so that the next solve can give it. Before the start is an error; the delay counts here.
- Events at one instant happen in the order of the model, and those of one schedule in the order of the list. The rest is in [events.md](events.md).

### Switches

A **switch** is a comparison inside `np.where`. The formula may jump there, although the state does not.

- Each comparison gets a **flag**, true or false, that stays fixed while the solver steps. The solver finds where the two sides become equal, stops, changes the flag and goes on. AMICI does the same.
- So the solver never steps over a kink, and `f` just before and just after can both be computed at exactly the same instant. The sensitivity formula needs that.
- At one instant, switches come before events. After an event all comparisons are read again, because the state has moved.
- A comparison that is exactly equal at the start does not say which side comes next. The solver sees the side in the first step, and makes that step again if the flag was wrong ([events.md](events.md)).
- `max`, `min` and `abs` are continuous, so they make no stop.
- `safe_where(condition, a, b)` is an `np.where` without a stop, for protecting a formula, as in `safe_where(y.x > 0, np.log(y.x), 0.0)`.

### Tables

`np.interp(x, points, values)` becomes the first value, plus the rise of each line times the part of it that lies below `x` (`compile/tables.py`). These are steps that the notes have anyway, so a long table is one loop, and its derivatives need no rule of their own.

- **Read by `t`:** the points are known when a solve begins. They become an event of our own in its schedule, which changes nothing. The user does not see it in `r.event_times`.
- **Read by another number,** such as a state or `t - p.lag`: each line is chosen with `np.where`, so there is a switch at each point.
- **Read by an array,** or in `outputs`, outside an integral: no stops.

### States that follow from an equation

With `constraint(a, b)` the model is a DAE, a differential-algebraic equation. The solver keeps `a - b` at zero.

- The `start` of such a state is a first guess. The solver finds the value that fits, also after every event. The first saved state is the one that fits.
- An event changes the other states. If several happen at one instant, the constraints are solved after the last one.
- `at_events="before"` gives NaN for these states before an event at the start, as only a guess is known there.
- A `when` may read them. As always, an event that moves the state *over* zero is no crossing.
- `np.where` may compare them too. If finding their value turns a switch, the solver finds it again with the new equations. Where each side leads back to the other, no state is possible, and the solve ends with an error that says so.
- The constraints have to determine these states as they are written (index 1). `Rosenbrock23` cannot solve such models.
- Sensitivities work as elsewhere. The start of such a state is only a guess, so the derivative by it is 0. One case has no derivative: an event that turns a switch just after it, through a constraint or because it puts a state exactly on the threshold. If its time moves with a parameter, `sensitivities=` fails and says so. A recorded solve goes on: the time of such a dose in `schedule` gets NaN, and everything else is right.

### Sensitivities

Three words, each with one meaning. A **sensitivity** says how the solution changes with a parameter, at each time. A **Jacobian** is a table of all derivatives of many numbers by many parameters. A **gradient** belongs to a single number, such as the misfit of a fit.

- They are arranged as the result, with the parameters inside, as in JAX. If both are arrays, `r.sensitivities.y.liver.layers.liver.d` is times x layers x `d`. Every axis of the result comes first, then those of the parameter. For many solves, the solve comes before all.
- They are solved next to the state, not by small changes of the parameters. [sensitivities.md](sensitivities.md) says how.
- Delays of doses, ends of infusions, limits in `when` and the start may all depend on parameters. What is given as `start` in a solve depends on none.
- With every method. The Rosenbrock methods, such as `Rodas5P`, have the Jacobian in their formula, so their derivatives need second derivatives of the model. SymEngine derives those too, exactly. That happens at the first solve that needs them; nobody else pays. A second derivative can be infinite where the first is not, as that of `x**1.5` at zero. The error says so, and other methods, such as `BDF`, do not need it.
- Where a delay is zero at the first time, the sensitivity is that for a longer delay.
- Parameters that only `outputs` uses get no column in the solver. The steps are the same as without them.

Checks: exact solutions with doses, delays, an infusion that ends, events and switches that the state causes; Boehm against small changes. EGFR signalling, with 356 states and 44 rate constants, was compared with a separate program that has its own model and derivatives, with an earlier version of this solver: they agreed to 5e-8 at `rtol = 1e-9`, relative for large columns.

**In one direction.** The `Simulator` needs only one column for each unknown, also where that is the logarithm of a parameter. Inside the package, `Directions` says how fast each parameter moves in each column.

- The column follows `s' = df/dy · s + df/dp · v`, where `v` is the direction. Events, delays and the start use `v` in the same way.
- For the step size, the column is measured per change of the parameters by about their own size: `1 / Σ |v_j / p_j|`. With one parameter that is the rule for sensitivities. A parameter close to zero makes this test loose for the whole column: in a small model with `p = (1, 1e-12)` and `v = (1, 1)`, the error at `rtol = 1e-6` was 3e-6 instead of 6e-7.

### Outputs

`integral(rate)` in `outputs` is one more state, behind those of the user, with that rate and the start 0. No equation reads it, so it adds almost nothing to the sparse factors. The solver treats it as any state, also in the error test and in every derivative. `outputs` runs twice then. In the second run each `np.where` becomes a switch, and only those that an integral needs are kept. If a solve fails there, the message calls it "integral 1 in outputs".

`outputs` may return a dictionary, an array or one number, like a start value. For an output `o(t, y, p)`, the sensitivity is `do/dy · S + do/dp`, where `S` holds those of the states. Both derivatives come from the formulas.

Outputs are worked out after the solve, at the times asked for. So they do not change the steps, and an `np.where` in them makes no stop.

### The `Simulator`

[Fit a model to data](fitting.md) shows how to use it. How it works:

- All experiments are one call of the solver, each with its own times, doses, start and parameters. A thread takes the next one when it is done.
- A row of `x` becomes one row of parameters for each experiment. A name in `log10` means that `x` has the logarithm, and all derivatives are by that logarithm.
- The Jacobian needs one column of sensitivities for each unknown. Unknowns that never occur in the same experiment, such as `ke_mouse` and `ke_human`, share a column. So ten experiments with an own rate each cost one column and not ten.
- `value_and_gradient` adds up the columns of each experiment and does not make the Jacobian, which would be mostly zeros there.
- One solve keeps one core busy. So a Jacobian with fewer than five solves and 41 columns or more makes each solve several times, with a part of the columns in each. Explicit methods and models with fewer than 16 states do not. The number of parts depends only on the problem. The values are the mean of those that the parts found.
- `forward` needs one column, and `backward` one recorded solve. With `BDF` and `Radau5` that has a tenth of the tolerances.
- With `gradient="auto"`, the default, `value_and_gradient` takes a recorded solve if there are more than 16 columns, 24 with `BDF`, or 48 with an explicit method. If that solve has no way back or takes too many steps, it solves again with columns. A solve that failed for another reason is not tried again.
- `sim.index` has three arrays, `experiment`, `time` and `name`, each as long as the values. As a data frame: `pandas.DataFrame(sim.index._asdict())`.
- A solve that fails gives NaN, so that the optimiser turns back. pyPESTO does the same with its own simulator.
- With `start=steady(...)`, the parameters for the run to rest stand behind those of the solve in each row, so an unknown can be in both. Experiments with the same run share it.

`python/examples/boehm2014_fit.py` fits Boehm's six rates to its 48 measurements with SciPy's `least_squares`, from random starts on several threads. The best of 40 fits is the best one known, with a minus log-likelihood of 138.222. Two found it; 20 ended in another valley at 147.5, so one start is not enough.

### A misfit with its noise, as a script

`workflows/misfit.py` has minus the logarithm of how likely the measurements are, with its gradient. It is not a part of the package. For each observable, `outputs` returns its value and its noise. Each measurement can say what a scale or a noise is for it: a number, or the name of an unknown.

```python
def outputs(t, y, p):
    return {"blood": {"value": p.scale * y.blood, "noise": p.sd}}     # this noise is for measurements without their own

data = [Measurement("blood", 1.0, 0.82, {"scale": "scale_A"}, noise=0.1), ...]
misfit = Misfit(model, [Experiment([0], schedule=plan)], data, unknown=["ka", "ke", "scale_A"], log10=True)
minimize(misfit.value_and_gradient, x0, jac=True)     # of SciPy
```

If two measurements in one experiment have different scales, that experiment is solved twice. Boehm and Fujita have none of these.

### Problems from PEtab files

[PEtab](https://petab.readthedocs.io) describes a fit in files: a model in SBML, and tables. The extra `[petab]` brings the packages that read them, see [Install](getting-started.md#install).

`petab.read("fujita/problem.yaml")` returns the `model`, an `Experiment` for each condition, the unknown numbers with their bounds and published values, and the measurements as plain dictionaries. A condition can name an unknown of its own. `workflows/fit_petab.py` makes a misfit of these and of the priors, and fits it. What is not supported raises an error that names it.

- **Steady starts.** Each pair of a `preequilibrationConditionId` and a `simulationConditionId` is an experiment with `start=steady(...)`.
- **States in the conditions.** A species or another state `x` that the table of conditions sets starts with a parameter `initial_x`, which each `Experiment` gives. For an empty entry it starts as in the model.
- **Amounts.** A state is what the name of the species means in the formulas of the file: a concentration, or an amount with `hasOnlySubstanceUnits`. A species that a rule gives is no state, and observables can read it. One that reactions do not change stays as it starts.
- **Measurements at infinite time** are in the state at rest, and the experiment has [infinity](steady-starts.md#measure-at-rest) as its last time.
- **Parameters worked out at the start.** With an `initialAssignment`, a parameter follows from others and from the start of the species, and then stays as it is. It is not in `model.parameters`.
- **Rates and events of the file.** A parameter that a `rateRule` gives a rate, or that an event changes, is a state. An event happens where its trigger begins to hold. The trigger is one comparison, and the event has no delay.
- **Functions of the file** are put in place of their names, by libSBML.
- **Logarithms.** A measurement says in `transformation` whether its noise is that of a logarithm. Unknowns with the scale `log` are in `log10` too, as the base only changes the unit of the search. Priors on that scale are converted.
- **Other columns.** A column that PEtab does not define gives a warning and is ignored.

All 35 problems in the [benchmark collection](https://github.com/Benchmarking-Initiative/Benchmark-Models-PEtab) can be read and solved. Where the likelihood at the published parameters is known from AMICI's tests, ours agrees to 0.002 or better, except for Chen. That one and the others agree with the simulations in the collection, except Perelson, whose file belongs to other parameters, and Okuonghae and Oliveira, which have none. Oliveira agrees with the same equations written by hand and solved by SciPy. For Chen, minus the log-likelihood is 130,592 here, 130,669 from the simulations in the collection, and 115,700 in AMICI's tests (2 January 2027).

### Inside JAX

```python
import jax
jax.config.update("jax_enable_x64", True)     # needed: the solver works with 64-bit numbers
jmodel = model.to_jax()                       # needs the extra [jax]

def loss(p):
    r = jmodel.solve(t, p, schedule={"dose": plan})
    return jnp.sum((r.outputs["effect"] - data) ** 2)

jax.jit(jax.value_and_grad(loss))(p)
jax.vmap(loss)(many_p)                        # one batch, on all threads
```

- The model is an ordinary `Model`. The rest of the program can be anything that JAX knows.
- `r` has `y`, `outputs` and `ok`. A solve that fails has `ok` false and NaN from where it ended; the others go on.
- Name only the parameters and start values that differ. The others keep their usual values, and cost nothing.
- Derivatives by `parameters` and `start`, with `jacfwd`, `jacrev` or `grad`. `jacfwd` needs one solve with a column for each number that moves. So do `jvp` and `grad` for up to 30 numbers. If more move, all three solve twice: `jvp` with one column along its direction, `jacfwd` with one for each number that it is by, however many parameters are made of these, and `grad` with a record, to go back through the steps. If a time or an amount of a dose is among them, `jvp` and `jacfwd` keep a column for each number that moves. `jacrev` goes back once for each number in the result, on all cores.
- Derivatives by the amounts and times of doses. Each number costs as much as a parameter. In a list, as in `schedule={"dose": [(0.0, a), (12.0, b)]}` or `list(zip(times, amounts))`, only what depends on JAX is computed. In one array, times and amounts both are.
- `jax.hessian` through a solve is an error, see [the limits](jax-and-pytorch.md#what-can-be-in-the-program).
- `solver=` takes any method of `Model.solve`. `BDF` is the default.
- `t` is fixed when JAX compiles. So is the number of doses: give those that are not used the time `inf`. An event before the start makes the solve fail, as JAX cannot raise an error there.

**When a dose meets something else at the same instant**, moving it a little earlier or later can give two different derivatives. JAX gets the one for the order in which the solver did things:

| At one instant | The derivative by the time of the dose is that for |
|---|---|
| Two doses | the first one moving earlier, and the second one later. The first is the one that comes first in the model's `events`, or in the list for the same event. If both move together, the result is right in both directions |
| A dose and a saved time, `at_events="after"` | the dose moving earlier: the saved state has the dose in it |
| The same with `at_events="before"` | the dose moving later: the saved state does not have it yet, so its derivative is 0 |
| A dose and the first time | the dose moving later. Before the first time it would be an error |
| A dose and the last time | the dose moving later: it is not given, so the derivative is 0. The same for all doses after the end |

An optimiser that moves the times of doses should keep them apart, and away from the saved times.

`python/examples/boehm2014_jax.py` is the fit of above with JAX: the misfit with its noise is one ordinary function, `jax.value_and_grad` gives the gradient, and SciPy's `minimize` goes downhill. From 400 random starts, 12 found the best known fit. The version with `least_squares` found it from 2 of 40.

### Inside PyTorch

```python
tmodel = model.to_torch()                           # needs the extra [torch]

ke = torch.tensor(0.1, requires_grad=True)
r = tmodel.solve(t, {"ke": ke}, schedule={"dose": [(0.0, 100.0), (when, 50.0)]})     # `when` can be a tensor too
torch.sum((r.y.blood - data) ** 2).backward()
```

- If a tensor needs a gradient, the solve is recorded, and PyTorch's `backward` calls that of the solution. Otherwise it is a plain solve. The record lives as long as PyTorch keeps the result.
- `solve` raises an error if it fails, `solve_many` has `ok` and `error`, as in `Model`.
- In `solve_many`, a tensor that is given once for all solves gets the sum of their derivatives.
- `torch.func.jacrev` goes back for all numbers in the result at once, on all cores.
- Only first derivatives.

## The contract with the solver

Every function has the same form, `void f(double *out, const double *x, void *code)`. It keeps no memory, so threads can share it. `x` holds `t`, the states, the parameters, the flags and, for an event, its amount.

What the events do to the state is one function for all of them: `Changes` in `compile/functions.py`. It copies the state and then runs the lines of one event, whose number is in its data. So each event has the same address and data of its own, and only the states that it changes have code. The derivatives of all events are a second such function, which copies zeros and ones. An event that changes much of a large state, with more than 2,000 steps, has functions of its own, with loops.

In Python, `model.f`, `model.conditions`, `model.start`, `model.changes[name]` and `model.delays[name]` are these functions. Each has its derivatives as `by_t`, `by_y` and `by_p`.

| Function | Values | Needed by |
|---|---|---|
| `f` | n | every method |
| `df/dy` | sparse, by columns, rows sorted | stiff methods |
| `df/dt` | n | Rosenbrock methods |
| `df/dp` | sparse, by columns, rows sorted | sensitivities |
| `dD/dy`, `dD/dp` of `D = df/dy k + tau df/dt` | sparse, by columns, rows sorted | sensitivities with Rosenbrock methods. `k`, one number for each state, and `tau` come behind the other inputs |
| start `y0(p)`, `dy0/dp` | n, sparse | every solve, sensitivities |
| conditions `g`: switches, then events | one each | finding events |
| `dg/dt`, `dg/dy`, `dg/dp` | sparse | sensitivities |
| new state `h` of each event | n | events |
| `dh/dt`, `dh/dy`, `dh/dp` | sparse | sensitivities |
| delay of an event, and its `d/dp` | one, sparse | events, sensitivities |

A pattern may hold an entry that happens to be zero, and never misses one. Functions that only sensitivities need are made at their first use.

At an event at time `τ`, the sensitivities `S` jump with the state: `S⁺ = dh/dy S⁻ + dh/dp + (dh/dt + dh/dy f⁻ − f⁺) dτ/dp`, where `f⁻` and `f⁺` are the rates just before and just after. At a switch `h` is the state itself, so this becomes `S⁺ = S⁻ + (f⁻ − f⁺) dτ/dp`.

**In the C interface:** `bde_model_new` studies the pattern once and returns a handle; `bde_model_solve` solves it once or many times; `bde_model_free` releases it; `bde_model_jumps` tells when events happened. The threads write each result straight into the arrays of the caller, which need not be filled before: a state that a solve did not come to is NaN, also after a solve that failed. Should the library itself meet a fault in a batch, solves that did not end have the code -1 and NaN. A solve that is recorded gets a number of its own, for `bde_model_back`, until `bde_recorded_free`. `bde_model_event_reads` tells which states each event function reads, so that many are searched at once. `bde_model_slopes` adds the derivatives that sensitivities need, and `bde_model_curves` the second ones for Rosenbrock methods. A column of sensitivities is given as a list of parameters with weights: one parameter with weight 1, or a direction. Python also gives the size of each column, which the test of the step size divides by. A column without parameters belongs to a start value, or to the time or amount of an event: each planned event comes with the numbers of these two columns. One handle serves one solve at a time. Python keeps one for each thread.

## Derivatives

1. Every added term of an equation is differentiated once, by the symbols in it, and the result is kept. A rate that occurs in several equations is therefore derived once, without the user listing rates. A sum inside a product, as in `n[k] * (w @ n)`, is differentiated term by term too, by the product rule. SymEngine's `diff` would read the whole sum again for each symbol in it.
2. `max`, `min` and `abs` become a choice between two formulas first, because SymEngine cannot differentiate them.
3. For a power `b^e` with a symbolic exponent, `d/de` is `b^e log(b)` where `b > 0`, and 0 at `b = 0`. SymEngine's own rule gives NaN there. This holds for `e > 0`.
4. All equations go in one compiled function. SymEngine's search for shared subexpressions takes time with the square of the size, so the Jacobian does without, unless you ask for `compile="optimized"`. Parts that are equal as they stand are found while the code is written, for every function. In `f`, what the equations share is written just before the first one that needs it, as values that wait fill the registers.

A slope that really is infinite, such as that of `sqrt(x)` at 0, is reported with the name of the equation. So is a formula that is NaN by itself, such as `0 * log(0)`. No small constants are added.

## The way back

`solve(..., record=True)` keeps what the solver noted at each step, in the library, until the solution is no longer used. `r.backward(y, outputs)` takes the derivatives of a number by each saved value:

1. Weights of outputs become weights of the states at the same times, by `do/dy`, and a part of the gradient, by `do/dp`.
2. The solver goes back. It gives the derivatives by the first state, by the parameters in `f`, conditions, changes and delays, and by each time and amount in the schedules. At an event it asks for `h_y' w`, `h_p' w` and `w · h_t`; Python has compiled these for the sensitivities already.
3. Where the model works out its start from parameters, `dy0/dp` carries the derivatives by the first state on to them. A start that was given ends there.

- All steps stay in memory. If that would take more than half of the memory of the computer, for all solves of a call together, the solve ends with an error that says so.
- `g.start` is by the first state as a number, also if the model worked it out.
- It is the derivative of the very steps that were taken, so with loose tolerances it still fits the values.
- These steps are shorter than those of a plain solve where the derivatives change faster than the state: [The steps of a recorded solve](sensitivities.md#the-steps-of-a-recorded-solve).
- A weight at a time that the solve did not come to, because an event ended it, gives an error, or NaN in `solve_many`; a weight of 0 there is fine.
- All times in the schedules count as movable. Where a dose turns a switch just after it, that time has no derivative, and gets NaN.
- `r.forward(speeds)` solves again with one direction.

## Known difficulties

- **Conditions that hover around zero** make many stops. `safe_where` avoids it, and `r.stats["condition_changes"]` counts them. A formula that leads back over its own switch ends with "too many steps".
- **Slightly negative concentrations** make `x^2.5` NaN. The solver then takes a smaller step.
- **`exp` of a large number** can make a derivative NaN although the formula is finite: `1 / (1 + exp(-x))` at `x = -800`.
