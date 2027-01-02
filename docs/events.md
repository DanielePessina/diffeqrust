# Events, stops and DAEs

An **event** happens where an event function crosses zero. A **stop** is a time known beforehand, such as a dose. Both may change the state and the model, and the method then starts again from there. The code is in `crates/bde/src/stepping/events.rs`, which finds the events, and `track.rs`, which answers them.

## What counts

- **Direction.** `crossing` says whether going up, going down, or both count. Up means up along the solve, also when it goes back in time, as in SciPy.
- **Coming to zero** counts as crossing it, if a point where the solver looks is exactly zero.
- **A jump** over zero does not count. If a dose lifts a concentration over a threshold, that is no event; falling below it later is one.
- **Starting at zero**, at the start of a solve or right after its own event, is no event. The solver waits until it sees on which side the function goes on. After an event it first has to get further away than the error it had there. SciPy does count a zero at the start.

## Order at one instant

1. All events at that instant are answered, in the order of their numbers. Each answer starts from the state the last one left; in a DAE, that state is moved onto the constraints first. One that ends the solve does not keep the others from being answered.
2. The dose is given, unless an event ended the solve. A stop exactly at the end is left to the next solve, and one exactly at the start is given before the first step.
3. In a DAE, the state is moved back onto the constraints. This also happens between two doses at one time, if the model gives them one by one.
4. The state is saved, if that time was asked for. So a saved state is the one **after** events and doses. With `SolverOptions { before: true }` it is the one before them.

**Two changes that fit only together** have to be one event, or one dose. Otherwise there may be no state on the constraints after the first of them, and the solve ends as `Inconsistent`. An example: one event empties a tank below what its valve allows, and the next one closes the valve. Julia's solvers do the same.

"The same instant" means within rounding of the time, about `1e-14` of it. Events that should coincide but are read from different states can differ by the error of the solve. They then come one after the other, and the answer to the first may keep the second from happening.

## Equations that switch

Some models use other equations on each side of zero, such as an infusion that runs while `t < stop`. The model keeps a flag, which stays fixed during a step, and an event function where the two sides meet.

- Where the function crosses zero, `on_event` changes the flag.
- A function that is **zero at the start**, or after an event or a stop, makes no event. The model may guess its side. In the first step, the solver sees the side and calls `on_side(i, above, ...)`. If the model has to change its flag it returns true. The step is thrown away and made again with the right equations, so no error is left.
- **No finite slope there**, as with `log(x)` at 0: then the solve goes on from where the side was seen, at 1% of the step or later. The part before that was made with the old equations.
- **Each side leads back to the other**, as in a thermostat with one threshold: the solve goes on in many small steps, and may end with `MaxSteps`. Two thresholds avoid that.
- In a DAE, the guess has to allow a consistent start.
- **Moving onto the constraints** can carry a function over zero: a dose raises `x`, and `z = x^2` follows over a threshold. That is no event, but the model is told by `on_side`, and if it changes a flag, the state is moved again with the new equations. If each side leads back to the other, 8 times over, the status is `Inconsistent`. A function that is just at zero is not asked about here, as rounding would decide.

## Crossings close together

In each step the event functions are looked at in 5 points at equal distances. Between points on the same side, parabolas are followed to where the function comes closest to zero, so two crossings close together are normally found, such as 0.002 apart in a step of length 1.

Each such look needs a state between the steps and a call of all event functions. If a model tells which states each of them reads, functions that read different states are looked at in one call, each at its own point of the step. And if they read few of the states, only those are worked out. Models from Python tell this by themselves. In Rust it is `OdeProblem::event_reads`, which nobody has to give. The events found are the same to the last bit.

What can be missed: functions that go back and forth within a quarter of a step, and dips right after an event, in the first hundredth of a step. A largest step (`h_max`, in Python `max_step`) sets a limit to that. With `sin(40 pi t)` on a model that needs few steps, some methods found 12 of 40 crossings, and all of them with steps of at most 0.02.

A ball that bounces ever faster falls through the floor when its flights get shorter than rounding, after about 48 bounces that each halve the speed. The model should end the solve before that.

## DAEs

After each event and dose, `SolverCache.settle` finds the states that belong to the equations without a derivative, and keeps what has one. If the last answer comes at the end of the solve, that state is made consistent too. The first saved state is the consistent start.

The food web of SUNDIALS (`crates/models/src/foodweb.rs`, 800 states, half of them without a derivative) agrees with SciPy to `1e-5` at `rtol = 1e-7` (BDF: `1e-4`), and with the digits that SUNDIALS prints. SciPy solves it as an ODE, with the predators found by Newton's method.
