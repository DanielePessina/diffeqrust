# Sensitivities

A **sensitivity** says how the solution changes with a parameter: `s = dy/dp`. Fitting needs it. This page is about **forward** sensitivities, which are solved next to the state. They suit few parameters. For many, from about 20 on, `crates/bde/src/derivatives/tape.rs` goes **backward**: one way back gives the derivative of one number by all parameters. Both work with every method of `integrate`: BDF, the six ESDIRK methods, Radau, the eight Rosenbrock methods, and the explicit Bs3, Dopri5 and Tsit5. From Python they are `sensitivities=` and `record=True`, see [Derivatives](derivatives.md). The code of this page is in `crates/bde/src/derivatives/sens.rs`.

## How to ask for them

The state array gets one column for each parameter behind it: first the `n` states, then `dy/dp` of the first parameter, and so on. At the start the columns hold `dy0/dp`. Saved states have the columns too. The model gives these functions, see `crates/bde/src/problem.rs`:

| Function | What | Needed |
|---|---|---|
| `jac` | df/dy, exact | always |
| `n_params`, `param_jac_pattern`, `param_jac` | how many, and df/dp | always |
| `param_scale` | the size of each parameter, for the error test | if it is far from 1 |
| `event_gradient` | dg/dt, dg/dy, dg/dp of an event function | if there are events |
| `event_sensitivities`, `stop_sensitivities` | how the columns change when the state jumps | if it does |
| `stop_time_gradient` | the derivatives of the time of a dose | if that depends on a parameter |
| `stop_sensitivity_along` | the same as `stop_sensitivities`, for the one column of a recorded solve | never; it saves time if there are many doses |
| `hessian_product`, `hessian_product_pattern`, `param_hessian_product`, `param_hessian_product_pattern` | second derivatives | for the Rosenbrock methods |
| `time_derivative` | df/dt, exact | for the Rosenbrock methods, if `f` depends on the time |

A Jacobian made by differences is refused. With one, the columns of Robertson's problem had an error of 1e-4 at a tolerance of 1e-9; with the exact one it was 5e-9.

If one of these is missing, the solve ends with `NoSensitivities`. The explicit methods need the Jacobian too, but only for derivatives.

**DAEs**, with a diagonal mass matrix. A state without a rate has no start of its own: its sensitivity comes from the constraint, at the start and after each event or dose. On the way back, its weight moves to the other states and the parameters. So the derivative by its start is 0. One case has no derivative, see below: a dose switches the equations *through a constraint*, and its time can move.

## How it works

The column of a parameter follows `s' = J s + df/dp`. This is linear, and its matrix is that of the state. So one factorisation serves the state and all columns.

1. BDF makes its step for the state alone. Only if that is good enough come the columns.
2. The Jacobian is computed at the new state. The columns are then corrected with the factors that the state used, although these belong to a slightly older Jacobian. The residual has the exact one, so the result is right, and mostly one or two rounds do. If not, new factors are made. This is the *staggered corrector* of Feehery, Tolsma and Barton, Applied Numerical Mathematics 25 (1997), 41.
3. The error of every column counts for the step size, each by itself. Otherwise a state that rests would allow huge steps while its columns grow. The absolute tolerance of a column is that of the state divided by the size of the parameter, as in CVODES.

Sixteen columns are solved at once (`crates/lu/src/many.rs`), and the last ones eight or four at once if they fit, because one solve alone leaves most of the processor waiting. Their products by `J` go row by row, so that each sum stays in a register.

### ESDIRK

The code is in `crates/bde/src/derivatives/dirk_sens.rs`. Each implicit stage has the state `Y = base + h gamma k` with `M k = f(Y)`, so a change of `base` and of the parameters moves it by the solution of one linear system, with `J` at that stage. The same corrector solves it, with the factors that the state used. The tape needs `J` and df/dp of every implicit stage, so it is larger than that of BDF for the same number of steps.

**In a DAE, a saved state inside a step is moved onto the constraints**, if derivatives are asked for. A plain solve corrects the slopes there with old factors instead, which has no exact derivative. So the saved values of the two differ a little, within the tolerance.

### Radau

The code is in `crates/bde/src/derivatives/radau_sens.rs`. The three stages of a step depend on each other, so their derivatives come from one system three times as large as the state, with `J` at each stage. Nobody factors it: the real and the complex factors that the state used solve it nearly, and a few rounds of correction with the exact `J` do the rest. The way back does the same with the transposed system. The way back needs `J` and df/dp of the three stages.

Inside a step the state is a polynomial through its start and the three stages. That is a fixed sum, also in a DAE, so there saved states need no move onto the constraints.

### Rosenbrock

The code is in `crates/bde/src/derivatives/rosenbrock_sens.rs`, with the formulas at the top. These methods have `J` in the formula of the step itself. So the derivative of a step has the derivative of `J` in it, a second derivative of the model. Without it the order falls to 1 or 2, so a model that lacks it is refused.

The second derivatives are needed only along known numbers. For `k`, one number for each state, and `tau`, let `D = df/dy k + tau df/dt`. The model gives dD/dy (`hessian_product`) and dD/dp (`param_hessian_product`). For the reaction A + B -> C with the rate constant `p`, the speed is `v = p A B`, and

    D      = p (k_A B + A k_B)
    dD/dA  = p k_B      dD/dB = p k_A      dD/dp = k_A B + A k_B

Forward, one factorisation serves the state and all columns. On the way back each step gets new factors, because all its stages have the same matrix. The way back needs `J`, df/dp and both second derivatives of every stage.

Systems with columns are solved one by one, not four at a time in SIMD lanes.

### Explicit Runge-Kutta

The loop is in `crates/bde/src/methods/explicit.rs`. A stage of these methods is one of ESDIRK with `gamma = 0`: its slope is `f` at a known state, and nothing is solved. So the polynomial inside a step, the tape and the way back are those of ESDIRK. They take no mass matrix, and refuse one with `NotForDaes`.

**A recorded solve of a model that is a little stiff takes shorter steps.** If a part of the solution fades fast, a plain solve ends up with steps at the edge of where the method is stable. The state does not suffer: whenever an error grows, the step size gives way. But the derivative takes the step sizes as given, so it does grow. Without a limit, with a decay at rate 900, it was off by 1e38 and more, although it was exact for the steps taken. So a step times the largest eigenvalue of `J` stays below 1.5. The eigenvalue is estimated from `J` at the end of each step, which costs one Jacobian and three products. On that model it takes about 3000 steps instead of 1300. Solves with columns do not need the limit, as the errors of the columns keep the steps short enough.

## The steps of a recorded solve

A derivative can have fast parts that the state has not. Steps that suit only the state are then too long for it. This happens soon after the start of a diffusion with a conductivity in each cell: with 100 cells and `BDF(rtol=1e-6)`, the gradient was off by 1.5e-3 of its largest entry, while the state was right. The way back is exact for the steps that were taken, so it cannot repair this.

So a recorded solve from Python takes one column along: the derivative by all parameters at once, each times its size and a sign, `sum_j ± |p_j| dy/dp_j`. Its error counts for the steps, times 0.3. What is wrong in any of the derivatives most likely shows in this sum. That a random direction tells the size of many derivatives comes from Kenney and Laub, SIAM Journal on Scientific Computing 15 (1994), 36; Cao and Petzold, the same journal 26 (2004), 359, estimate the error of a finished solve with it. To choose the steps with it is our adaptation. The code is in `crates/bde/src/derivatives/along.rs`.

- **It is a column like the others.** It starts with `dy0/dp` in this direction. It jumps at events and doses, also with their times and amounts, and in a DAE it starts on the constraints. If the derivatives by the first state are wanted, as always with `r.backward` and PyTorch, they are in the sum too. For all of them, the size is the largest number in the first state.
- **The signs only look random.** The same solve gives the same digits every time, on any number of threads, and in a batch as alone.
- **A sum can hide a small part.** If one parameter changes the solution far less than the others, its own derivative can be less exact than forwards. This also holds for the gradient by sensors that see little of the change. At `rtol=1e-4` the gradient near a dose or event was still about 20 times less exact than forwards. With a smaller tolerance the difference shrinks.
- **It costs time.** The steps are up to five times as many where the derivatives are fast, and up to a fifth more elsewhere. A derivative by the start needs more of them.
- **The saved states differ a little** from those of a plain solve, within the tolerance, as the steps are others.
- **Numbers that are not finite** are left out of the sum. The way back finds them again, and says so. Only an explicit method ends the solve if the slope of an equation is infinite.
- **An event function that only touches zero** has no derivative. The column then goes on as if the time of the event were fixed, and the way back says so.

In Python, `check_gradient=False` in the method leaves the column out. In Rust the direction is `saves.tape.along`, with one number for each parameter, and the column stands behind the state. Without it, the steps suit only the state. The time and the errors: [decisions.md](decisions.md).

## How a simulator chooses

A [`Simulator`](fitting.md#what-a-simulator-gives) in Python has both ways, and `gradient="auto"` chooses for `value_and_gradient`. It goes backwards if one solve needs more than 16 sensitivities, more than 24 with `BDF`, or more than 48 with an explicit method. An unknown that only `outputs` uses needs none, and unknowns that never occur in the same experiment share one. Where there is no way back, such as without room for the steps, it goes forwards. The choice depends on the problem and not on the number of cores. Only the room for the steps depends on the memory of the computer.

Backwards needs, with `BDF`, about 8 bytes for each state and step. So 1,000 steps of 100 states need about 1 MB.

Backwards, `rtol` should be `1e-5` or smaller. With a looser tolerance, a fit that goes backwards can stop a little too early: with `BDF` and `rtol=1e-4`, 6 of 60 fits did, and none with `1e-5`.

Backwards, `BDF` and `Radau5` solve at a tenth of the tolerance that you give. Otherwise their gradient would be less exact than forwards, as only one sensitivity decides on the steps and not each of them. So the values that `loss` gets are also more exact than those of `sim.values`. In our trials the gradient was then more exact than forwards in most cases. With the other methods its error was two to four times as large as forwards, but seldom above the tolerance.

`jacobian` always goes forwards. Where there are fewer than five experiments with many unknowns, it also spreads the unknowns over the cores, with implicit methods and from 16 states on.

## At events and doses

The time `T` of an event can depend on the parameters. Then the columns jump, even if the state does not. With `f-` and `f+` just before and just after, both exactly at `T`, and the state going to `h(t, y, p)`:

    s+ = dh/dy (s- + f- dT/dp) + dh/dt dT/dp + dh/dp - f+ dT/dp

    dT/dp = - (dg/dy s- + dg/dp) / (dg/dy f- + dg/dt)        for an event where g = 0

So a column is moved along with the instant, then through the change of the state, and then back with the new equations. For a dose with a lag time the model gives `dT/dp` itself; for a dose at a fixed time it is zero. A switch in the equations, such as the end of an infusion, does not change the state, and only `(f- - f+) dT/dp` is left.

- **Several at one instant** are answered one after the other, in the order of [events.md](events.md). If a small change of a parameter would swap their order, the derivative is that for this order.
- **Doses at the same time with different lag parameters** must be given one by one: `on_stop` is called again while `next_stop` still says this time.
- **A dose that turns a switch just after it**, while its time can move with a parameter: it puts an event function exactly at zero, or in a DAE it turns the switch only through a constraint. The formula above then has the wrong `f+`. So the derivative by the time of the dose is not known. With columns, the solve ends with `NoDerivative`. A recorded solve goes on, and `Tape.back` gives NaN for the parameters that move this dose; all others are right. If an event does the same, both kinds of solve end with `NoDerivative`, because the time of an event depends on the states and so on everything.
- **An event function that only touches zero** has no `dT/dp`. The solve ends with `NoDerivative`.
- **A saved time that is exactly at an event** has two derivatives, one for each side. It gets the one after, as the state does; with `before: true` the one before. If the event moves with a parameter, compare with small changes of it only away from the event.
- **If an event ends the solve**, the columns are the derivatives at that fixed time, not along with the moving end.

## Checks

For every method that has derivatives, `crates/bde/src/tests/all_sens_tests.rs` checks:

- On a model that is linear in its start and parameters, the derivatives times those give the saved state, to 1e-11, at tolerances from 1e-3 to 1e-7. That holds only for the derivative of the very steps that were taken.
- Forward and back agree to 1e-8 on Robertson's problem, Van der Pol's oscillator and a DAE with events and doses.
- Both agree with exact solutions or small changes, with adaptive steps.
- With equal steps, the derivatives have the order of the method. If the problem is very stiff, only order 2 is left for the derivative by the start.
- Without second derivatives, a Rosenbrock method refuses.

`crates/bde/src/tests/sens_tests.rs`, against exact solutions: a dose with a lag time and an infusion whose end is a parameter, also both at the same instant; events that the state causes; a state that rests while its column grows by 20,000. Robertson's problem agrees with small changes of the parameters to 1e-6.

### What the tape keeps

For BDF and ESDIRK, each step solves linear systems with the transposed matrix. The factors of a later step serve for several steps, and rounds of correction with the exact `J` do the rest. They end when the last correction is below a hundredth of the relative tolerance, between 1e-10 and 1e-6, so what they leave does not show in the gradient. New factors are made when the extra rounds have cost as much.

The way back needs `J` and df/dp at many points of the solve: for BDF one per step, for the other methods one per stage. There are two ways to have them.

- **Computed again.** The tape keeps the time and the state of each point, and the way back asks the model for `J` and df/dp there. The state is stored to the last bit, so both are the same as they were.
- **Stored.** The tape keeps the matrices themselves. That takes much more memory.

If you go back several times over one solve, storing can be faster, because the matrices are then computed only once.

Every method does the first wherever it can. Rosenbrock methods also need second derivatives, along the slopes `k` of their stages. So the tape keeps those slopes too, and the second derivatives are computed again as well.

It can do so only if the model can be put back as it was at that time, for an event may have changed its equations since. A model in Rust says so with three functions of `OdeProblem`:

```rust
fn n_switches(&self) -> Option<usize>   // how many numbers tell all that can change: 0 if nothing does, None if the model does not say
fn save_switches(&self, out: &mut [f64])  // writes them down
fn restore_switches(&mut self, from: &[f64])  // puts the equations back
```

For a pump that an event stops:

```rust
fn n_switches(&self) -> Option<usize> { Some(1) }
fn save_switches(&self, out: &mut [f64]) { out[0] = if self.runs { 1.0 } else { 0.0 } }
fn restore_switches(&mut self, from: &[f64]) { self.runs = from[0] > 0.0 }
```

| Model | Tape |
|---|---|
| In Rust, no events and no stops | computed again: it has no occasion to change |
| In Rust, with events or stops, and says its `n_switches` | computed again |
| In Rust, with events or stops, and does not say | stored |
| From Python, prepared: the flags of its switches are its memory | computed again |
| Any other that is not in Rust, and does not say | stored |

A dose that only changes the state is no memory: such a model says 0. After the way back the model is as it was before.

`crates/bde/src/tests/tape_tests.rs` goes back with both kinds of tape over the same steps and wants gradients that agree to 1e-12: with events, doses, lag times, a DAE, and a valve that the state opens and shuts.
