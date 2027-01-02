"""`Event`: an instant at which the state changes at once, such as a dose, a reset or a bounce."""
from dataclasses import KW_ONLY, dataclass
from typing import Callable

TABLES = "np.interp"  # An event of our own, which changes nothing: the solver stops at the points of each table that is read by the time.
CROSSINGS = {"up": 1, "down": -1, "both": 0}


@dataclass(frozen=True)
class add:
    """A change that adds to one state: `Event(add("gut"))` is a dose.

    state     The name of a number in the state, such as "gut", "liver.drug" or "layers[0]". Or its position.
    amount    How much. Left out, the schedule of each solve has it, in pairs of a time and an amount.
    fraction  How much of the amount arrives.
    `amount` and `fraction` are numbers, or functions of the parameters: `fraction=lambda p: p.f`.
    """
    state: str | int
    amount: float | Callable | None = None
    fraction: float | Callable = 1.0

    def to(self, before, amount, p):
        """The number `before`, with the amount added."""
        amount = amount if self.amount is None else of(self.amount, p)
        return before + (amount if isinstance(self.fraction, (int, float)) and self.fraction == 1 else of(self.fraction, p) * amount)


@dataclass(frozen=True)
class Event:
    """An instant at which the state changes at once.

    change     `add(...)`, or `change(t, y, p)`, which returns the new values of the states that change, from those just
               before: `{"blood": 0.5 * y.blood}`. If the state is one array, all of it. Left out: nothing changes.
    when       It happens where `when(t, y, p)` crosses zero. Without it, at the times in the `schedule` of each solve.
    direction  "up", "down" or "both": how `when` has to cross zero, as the solve goes along.
    delay      A number or `delay(p)`, which is added to the times in the schedule.
    stop       The solve ends there. Only with `when`.
    amount     True: the change is `change(t, y, p, amount)`, and the schedule has pairs of a time and an amount.
    """
    change: Callable | add | None = None
    _: KW_ONLY
    when: Callable | None = None
    direction: str = "both"
    delay: float | Callable | None = None
    stop: bool = False
    amount: bool = False

    def __post_init__(self):
        if self.change is not None and not callable(self.change) and not isinstance(self.change, add):
            raise TypeError(f"the change of an event is add(...) or a function, not {self.change!r}")
        if self.direction not in CROSSINGS:
            raise ValueError(f"direction is 'up', 'down' or 'both', not {self.direction!r}")
        if self.amount and not callable(self.change):
            raise ValueError("`amount=True` is for a change that is a function; add(state) takes its amount from the schedule by itself")
        if self.when is not None and self.delay is not None:
            raise ValueError("an event with `when` has no delay")
        if self.when is not None and self.takes_amount:
            raise ValueError("an event with `when` has no schedule that could give an amount: write add(state, amount)")
        if self.when is None and (self.stop or self.direction != "both"):
            raise ValueError("`stop` and `direction` need `when`")

    @property
    def takes_amount(self):
        """Whether its schedule has pairs of a time and an amount."""
        return self.amount or isinstance(self.change, add) and self.change.amount is None


def of(value, p):
    """A number, or what a function of the parameters gives."""
    return value(p) if callable(value) else value
