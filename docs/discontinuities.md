# Events and discontinuities

At a discontinuity, the solution of a model jumps or bends. There are three kinds:

| What jumps | Examples | Write |
|---|---|---|
| a state | an amount is added, a ball bounces | an `Event` |
| a rate of change | a valve closes, a heater turns on | `np.where` in the equations |
| the slope of a rate | a rate follows measured values | `np.interp` in the equations |

In each case the solver stops at the discontinuity and begins a new step there, so the result stays accurate.

## Events at times that you give

Water runs from an upper tank into a lower one, and out of it. `Event(add("upper"))` adds an amount to `upper`. The times and amounts are in the `schedule` of each solve:

```python
import numpy as np
from diffeqrust import Event, Model, add

def rhs(t, y, p):
    flow = p.k1 * y.upper
    return {"upper": -flow, "lower": flow - p.k2 * y.lower}

model = Model(
    rhs,
    start={"upper": 0.0, "lower": 0.0},
    parameters={"k1": 1.0, "k2": 0.1},
    events={"pour": Event(add("upper"))},
)
t = np.linspace(0, 48, 97)

# 100 at the start, and 50 after 24 hours
r = model.solve(t, schedule={"pour": [(0, 100), (24, 50)]})
print("two pours:", r.y.lower[-1])

# 100 every 12 hours
r = model.solve(t, schedule={"pour": [(12 * i, 100) for i in range(4)]})
print("four pours:", r.y.lower[-1])
```

```text
two pours: 5.954301714730002
four pours: 47.49549921154289
```

- At the time of an event, the result holds the value just after it. `at_events="before"` gives the one before.
- An event at the last time in `t` or later does not happen, so that a next solve can start with it. To see its effect, add a later time to `t`.
- A time before the start is an error.

### A part of the amount, or a delay

If a part of the water is lost, and the rest takes some time to arrive, both can be parameters:

```python
slow = Model(
    rhs,
    start={"upper": 0.0, "lower": 0.0},
    parameters={"k1": 1.0, "k2": 0.1, "part": 0.5, "lag": 2.0},
    events={
        "pour": Event(add("upper", fraction=lambda p: p.part), delay=lambda p: p.lag)
    },
)
r = slow.solve(t, schedule={"pour": [(0, 100), (24, 50)]})
print("arrives at:", r.event_times.pour)
```

```text
arrives at: [ 2. 26.]
```

## Events at a threshold

With `when`, the solver looks for the time at which a function crosses zero. Here the upper tank is filled again whenever less than 1 litre is left:

```python
refilled = Model(
    rhs,
    start={"upper": 50.0, "lower": 0.0},
    parameters={"k1": 1.0, "k2": 0.1},
    events={
        "refill": Event(
            add("upper", 50.0), when=lambda t, y, p: y.upper - 1.0, direction="down"
        )
    },
)
r = refilled.solve(np.linspace(0, 12, 25))
print("refilled at:", r.event_times.refill)
```

```text
refilled at: [ 3.91203564  7.84387979 11.77572679]
```

`direction="down"` means that only a fall through zero counts, and `direction="up"` only a rise. Without `direction`, both do.

An event without a change only notes its times. Here it notes when less than 20 litres are left in the lower tank:

```python
low = Model(
    rhs,
    start={"upper": 100.0, "lower": 0.0},
    parameters={"k1": 1.0, "k2": 0.1},
    events={
        "low": Event(when=lambda t, y, p: y.lower - 20.0, direction="down"),
    },
)
print("below 20 at:", low.solve([0, 24]).event_times.low)
```

```text
below 20 at: [17.1479823]
```

With `stop=True` an event also ends the solve. `r.t_end` and `r.y_end` then say where.

## Other changes

To do something other than adding, give a function that returns the new values. It gets the state just before the event, and states that it does not name stay as they are. Here a ball falls from 10 metres. When it reaches the ground, its speed changes sign and loses a fifth:

```python
ball = Model(
    lambda t, y, p: {"height": y.speed, "speed": -p.g},
    start={"height": 10.0, "speed": 0.0},
    parameters={"g": 9.81},
    events={
        "bounce": Event(
            lambda t, y, p: {"speed": -0.8 * y.speed},
            when=lambda t, y, p: y.height,
            direction="down",
        )
    },
)
print("bounces at:", ball.solve([0, 6]).event_times.bounce)
```

```text
bounces at: [1.42784205 3.71238934 5.54002717]
```

| What changes | Write | The schedule has |
|---|---|---|
| a different amount is added each time | `Event(add("upper"))` | times and amounts |
| always the same amount is added | `Event(add("upper", 50.0))` | times |
| anything else | `Event(lambda t, y, p: {"lower": 0.5 * y.lower})` | times |
| anything else, with an amount | `Event(lambda t, y, p, amount: {"upper": amount}, amount=True)` | times and amounts |

An event with `when` needs no schedule.

## Rates that switch

A rate that changes at once, such as a tap that is open for three hours, is written with `np.where`. The solver finds its time and begins a new step there:

```python
def with_tap(t, y, p):
    tap = np.where(t < p.stop, p.rate, 0.0)
    return {"lower": tap - p.k2 * y.lower}

filled = Model(
    with_tap,
    start={"lower": 0.0},
    parameters={"rate": 20.0, "stop": 3.0, "k2": 0.1},
)
print("when the tap closes:", filled.solve([0, 3, 24]).y.lower[1])
```

```text
when the tap closes: 51.83637094551771
```

Use `np.where` for every choice that depends on the time, a state or a parameter. A Python `if` on them is an error, since the function is called only once, with symbols in place of numbers. If a choice only protects a formula from a value that it cannot take, as in `safe_where(y.x > 0, np.log(y.x), 0.0)`, use `safe_where` from this package, and the solver does not stop there.

## Rates from measured values

Often a rate depends on something that was measured, such as an inflow that was logged every few hours. `np.interp` reads it from the table, with a straight line from each point to the next. Before the first point and after the last one, the first or the last value holds, as in NumPy:

```python
def with_log(t, y, p):
    inflow = np.interp(t, p.hours, p.measured)
    return {"lower": inflow - p.k2 * y.lower}

logged = Model(
    with_log,
    start={"lower": 0.0},
    parameters={
        "hours": np.array([0.0, 6.0, 12.0, 24.0]),
        "measured": np.array([2.0, 8.0, 3.0, 3.0]),
        "k2": 0.1,
    },
)
r = logged.solve([0, 12, 24], sensitivities=["measured"])
print(r.y.lower)
print("by each value:", r.sensitivities.y.lower.measured[-1])
```

```text
[ 0.         36.81340151 32.05215755]
by each value: [0.33583606 1.0219066  3.55845855 4.17661899]
```

- The solver stops at each point, where the line bends, so a short peak is not missed.
- As parameters, the table can be another one in each solve, and there are derivatives by its values, such as for a fit of an unknown inflow. All tables have as many points then: a shorter one repeats its last point. A table that never changes can be plain arrays.
- A state can be read from a table too: `np.interp(y.temperature, temps, densities)`. The solver also stops when the temperature passes a point. It does not for an array of states, such as the cells of a grid, where that would happen all the time.
- For a table that begins later, move its points: `np.interp(t, p.hours + p.delay, p.measured)`.
- The points go up. For a value that jumps, use `np.where`.

What counts as a crossing, and what happens first if two events fall together: [Events](events.md).
