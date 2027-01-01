# How it works

A tour of the code, for those who want to read or change it. You do not need it to use the package. Each file starts with a comment that says what it does and which paper it follows.

## The parts

```text
Python function                       Rust model
      |                                    |
python/diffeqrust    formulas and          |
      |              machine code          |
crates/capi          the C interface       |
      |                                    |
      +---------> bde::Problem <-----------+
                        |
               crates/bde      one loop per family of methods
                        |
               crates/lu       sparse linear solver
```

Everything meets in `bde::Problem`, the list of questions that a solver may ask a model: its rates, Jacobian, events and so on. A solver does not know where a model comes from.

## One solve

`integrate` in `crates/bde/src/choose.rs` picks the loop for the method. The loops differ in how they make a step, and share the rest:

1. **Start.** In a DAE, move the state onto the constraints (`start.rs`). Choose a careful first step.
2. **Try a step**, but never beyond the next stop, such as a dose. An implicit method solves its equations here, with the matrix `c M - J` (`linear.rs`), and BDF often without factors (`gmres.rs`).
3. **Estimate the error.** If it is too large, throw the step away and go back to 2 with a smaller one.
4. **Look inside the step** (`track.rs`, `events.rs`): save the states that were asked for, and find events. The step ends at the first event.
5. **Answer the event or the stop.** The model may change the state. The method then starts afresh, as in 1.
6. Go on with 2 until the end.

## Where to read

| Question | File |
|---|---|
| What does a model provide? | `crates/bde/src/problem.rs` |
| The simplest solver, for a first read | `solve` in `crates/bde/src/solve.rs` |
| How does BDF work? | `crates/bde/src/bdf.rs` |
| LU or GMRES? | `crates/bde/src/turns.rs`, and [LU or GMRES](gmres.md) |
| Rosenbrock, ESDIRK, Radau, explicit | `rosenbrock.rs`, `dirk.rs`, `radau.rs`, `explicit.rs` in `crates/bde/src/` |
| Where are the coefficients? | `crates/bde/src/*_tableaus.rs`, generated once from the sources in the README |
| Events and saved times | `crates/bde/src/track.rs`, `events.rs` for where the events are, and [Events](events.md) |
| Many solves on all cores | `crates/bde/src/batch.rs`; four at once per core: `crates/bde/src/lanes.rs`; where the results go: `crates/capi/src/places.rs` |

## The linear solver

An implicit method solves linear systems with the same pattern of zeros again and again. So `crates/lu` splits the work:

- **Once per model:** choose an order of elimination that keeps the factors sparse (`order.rs`, `dissect.rs`), and plan the work (`plan.rs`).
- **For each new matrix:** compute the factors (`factor.rs`).
- **For each right side:** solve, which is cheap.

`complex.rs` is for Radau, `batch.rs` for four matrices at once, `many.rs` for up to sixteen right sides, and `transpose.rs` for going backwards. More: [Sparse LU](sparse-lu.md).

BDF can also solve them without factors, by GMRES. `crates/bde/src/turns.rs` decides, and may change its mind during a solve: [LU or GMRES](gmres.md).

## Derivatives

| | How | Files |
|---|---|---|
| Forwards | columns `dy/dp` stand behind the state, and each step solves for them too, with the same factors | `sens.rs`, `*_sens.rs` |
| Backwards | the solve notes each step on a tape. `Tape::back` then goes from the last step to the first. One column for all parameters at once goes along, so that the steps suit the derivatives too. For explicit methods the model gives its slope in one call, `Problem::moved` | `tape.rs`, `along.rs`, `*_sens.rs` |

Forwards costs more with each parameter, backwards hardly. More: [Sensitivities](sensitivities.md).

## From Python

1. `symbols.py` calls the user's function once, with symbols instead of numbers. That gives formulas.
2. `formulas.py` derives the Jacobian and the other derivatives with SymEngine, and `machine.py` makes machine code of all formulas in memory, with LLVM. Large models take another way: `loops.py` finds equal formulas, and `machine.py` makes loops of them, or `written.py` long code without loops for networks. See [loops.md](loops.md).
3. `_core.py` passes the addresses of that code to the Rust library, `libbde`.
4. `crates/capi/src/model.rs` makes a `bde::Problem` of them, and `prepared.rs` next to it solves one or many. The solver then runs without going back to Python.

More: [Models from Python](models-from-python.md).
