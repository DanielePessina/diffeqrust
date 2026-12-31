# Doses and events

An event changes the state at some instant. It needs two things: **what** changes, and **when**. A dose is nothing special: it is an event that adds to a state.

The examples go on from the model in [Getting started](getting-started.md#a-first-model): `model`, `rhs`, `t` and `plan` are those from there.

## Doses

`Event(add("gut"))` adds an amount to `gut`. The amounts and times come with each solve:

```python
model.solve(t, schedule={"dose": [(0, 100), (24, 50)]})                 # times and amounts
model.solve(t, schedule={"dose": [(12 * i, 100) for i in range(4)]})    # every 12 hours
```

- A dose before the start is an error.
- A dose at the last time in `t` or later is not given, so that a next solve can start with it.
- At the time of a dose, the results hold the value just after it. `at_events="before"` gives the one before.

## All kinds of events

```python
events = {
    # An amount at times that each solve gives. A part of it is absorbed, after a delay.
    "dose": Event(add("gut", fraction=lambda p: p.f), delay=lambda p: p.lag),
    # At times that each solve gives, without an amount.
    "wash": Event(lambda t, y, p: {"blood": 0.5 * y.blood}),
    # Where a function crosses zero.
    "limit": Event(lambda t, y, p: {"blood": 0.0}, when=lambda t, y, p: y.blood - p.limit, way="up"),
    # The same, but adding: a refill of 50 whenever the gut is nearly empty.
    "refill": Event(add("gut", 50.0), when=lambda t, y, p: y.gut - 1.0, way="down"),
}
model = Model(rhs, start, parameters, events=events)
model.solve(t, schedule={"dose": [(0, 100), (24, 50)], "wash": [12.0, 36.0]})
```

- **What:** `add(state)`, `add(state, amount)`, or a function that returns the new values.
- **When:** where `when` crosses zero, or else at the times in the `schedule`.
- `add(state)` leaves the amount open, so its schedule has pairs of a time and an amount. All other schedules have times only.
- A change is worked out from the state just before. States that it does not name stay as they are. Without a change, `Event(when=...)` only notes when it happened.
- `stop=True` ends the solve there.
- An amount can also do something else than being added: `Event(lambda t, y, p, amount: {"bound": y.bound + amount * p.share}, amount=True)`. Its schedule has pairs too.

`r.event_times.limit` has the times at which an event happened.

## Rates that switch

An infusion that ends is a rate that switches. Write it with `np.where`. The solver finds the switch and does not step over it:

```python
infusion = np.where(t < p.stop, p.rate, 0.0)
```

Use `np.where` for every choice in a model: `if` is an error, because the function is called only once, with symbols. If a choice only protects a formula, as in `safe_where(y.x > 0, np.log(y.x), 0.0)`, use `safe_where` of this package. The solver does not stop there.

A complete program with a delay, an alarm and a stop: [Examples](examples.md#doses-and-events). What counts as a crossing, what can be missed, and what happens first: [Events](events.md).
