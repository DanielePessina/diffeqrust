# Words

## State

One of the quantities that the model follows over time, such as the temperature of a room or the amount of a substance.

## Stiff

A model is stiff if some parts of it change much faster than others, such as a reaction that takes milliseconds next to one that takes hours.

## DAE

A model in which some equations, called constraints, always hold, next to those that say how fast things change. The letters stand for differential-algebraic equation.

## Event

Something that happens at one instant, at a given time or when a quantity crosses a limit. It can change the state, such as when an amount is added.

## Discontinuity

A point in time at which a state or a rate of change jumps, such as when a valve closes.

## Tolerance

How large the estimated error of one step may be: `atol + rtol * |y|` for a state `y`, on average over the states. `rtol` is relative to the state, and `atol` counts when the state is close to zero.

## Explicit

An explicit method computes each step from values that it already has. Its steps are cheap, and it suits models that are not stiff.

## Implicit

An implicit method solves a system of equations in each step. Its steps cost more, and they stay long in stiff models.

## Jacobian

The table of how the rate of each state changes with each state. Implicit methods need it, and diffeqrust derives it from your equations.

## Sensitivity

How much a result changes with a parameter: the derivative of the result by that parameter.
