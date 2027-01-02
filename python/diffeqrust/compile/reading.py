"""The functions that a user wrote for a model, run once with symbols: what they say about the equations, events and outputs."""

from ..events import TABLES, Event, add, of
from ..shape import Shape
from .symbols import noting


class Reading:
    """What `Model` needs to know. All formulas are in the form of `way`, `BySymbols` or `ByNotes` in ways.py.

    `states` has the position of each state by name, and `constrained` those without a rate of change: their equations have to be zero.
    Behind the states come what `outputs` integrates, `integrals` of them. `switches` are the comparisons at which the solver stops:
    functions that are above zero where they hold, and `at_equal`, whether they also hold at zero. It also stops at the times in `tables`, lists of
    formulas of the parameters.
    """

    def __init__(self, way, rhs, start, p_shape, events, outputs):
        self.way = way
        t = way.inputs("t", 1)[0]
        p = p_shape.split(way.inputs("p", p_shape.size))
        amount = way.inputs("amount", 1)[0]
        with noting(None):
            first = start(p) if callable(start) else start
        self.shape = Shape(first)
        self.states = positions(self.shape)
        flat = way.inputs("y", self.shape.size)
        y = self.shape.split(flat)
        with noting(way.switches()) as switches:
            try:
                equations = self.shape.join(rhs(t, y, p), "rhs")
            except TypeError as e:
                if "no supported conversion" in str(e):  # From SciPy.
                    raise TypeError("a sparse matrix cannot multiply symbols: write diffeqrust.sparse_dot(matrix, y) instead of matrix @ y") from e
                raise
        constraints, equations = way.constraints(equations)
        self.constrained = {name: i for name, i in self.states.items() if constraints[i]}
        equations = self._formulas(equations, self.shape, "rhs")
        given, rates, more = None, [], []
        if outputs is not None:
            integrals = way.integrals(self.shape.size)
            given = integrals.find(lambda: outputs(t, y, p), switches)
            rates, more = integrals.rates, integrals.states
        self.integrals = len(more)
        self.equations = equations + rates
        self.switches, self.at_equal = way.found_switches(self.equations)
        self.tables = way.tables
        with noting(None):
            self.whens = self._whens({name: e.when for name, e in events.items() if e.when is not None}, t, y, p)
            self.start = self._listed(first, "start") + way.formulas([0.0] * len(more))[0]
            self.changes = {name: self._changed(name, e, t, flat, p, amount) + more for name, e in events.items()}
            if self.tables:
                self.changes[TABLES] = self._changed(TABLES, Event(), t, flat, p, amount) + more
            self.delays = {name: way.formulas([of(e.delay, p)])[0] for name, e in events.items() if e.delay is not None}
            self.outputs, self.o_shape = None, None
            if outputs is not None:
                self.o_shape = Shape(given, "output")
                self.outputs = self._listed(given, "outputs", shape=self.o_shape)

    def _formulas(self, values, shape, what):
        """The formula of each number that a function of the user returned."""
        listed, conditions = self.way.formulas(values)
        if any(conditions):
            raise TypeError(f"{what} returned a condition for {shape.names()[conditions.index(True)]!r}: write np.where(condition, 1.0, 0.0)")
        return listed

    def _whens(self, functions, t, y, p):
        """The formulas that are zero when an event happens, from the functions `when` by event."""
        listed, conditions = self.way.formulas(when(t, y, p) for when in functions.values())
        for name, condition in zip(functions, conditions):
            if condition:
                raise TypeError(f"`when` of event {name!r} has to cross zero: write y.x - p.limit instead of y.x > p.limit")
        return listed

    def _listed(self, out, what, otherwise=None, shape=None):
        """The same for what is arranged as the state, or as `shape`. `otherwise` has the values of states left out."""
        shape = shape or self.shape
        return self._formulas(shape.join(out, what, otherwise), shape, what)

    def _changed(self, name, event, t, y, p, amount):
        """The formulas of the state after an event. `y` has the symbols of the state before it."""
        before, what = list(y), f"event {name!r}"
        new = list(before)
        if isinstance(event.change, add):
            i = one_state(event.change.state, name, self.states)
            new[i] = event.change.to(y[i], amount, p)
        elif event.change is not None:
            new = self.shape.join(event.change(t, self.shape.split(y), p, *[amount] * event.amount), what, new)
        new = self._formulas(new, self.shape, what)
        old = self.way.formulas(before[i] for i in self.constrained.values())[0] if self.constrained else []
        for (s, i), same in zip(self.constrained.items(), old):
            if new[i] != same:
                raise ValueError(f"{what} changes {s!r}, which has a constraint: change the states that it follows from")
        return new


def one_state(state, event, states):
    """The position of the one number that `add` adds to."""
    at = [state] if isinstance(state, int) and 0 <= state < len(states) else [i for name, i in states.items() if name == state]
    if not at:
        inside = [name for name in states if name.startswith((f"{state}.", f"{state}["))]
        raise ValueError(f"event {event!r} adds to {state!r}, which " + (f"has several numbers: name one, such as {inside[0]!r}" if inside else "is no state of the model"))
    return at[0]


def positions(shape):
    """The position of every number, by its full name."""
    if shape.what == "state" and not shape.size:
        raise ValueError("the start has no numbers")
    names = {name: i for i, name in enumerate(shape.names())}
    if len(names) != shape.size:
        raise ValueError(f"two {shape.what}s have the same full name")
    return names
