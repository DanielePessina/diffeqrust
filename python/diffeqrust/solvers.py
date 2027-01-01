"""The methods of the solver, each an object with its accuracy and limits: `BDF(rtol=1e-8)`. Without one, every solve uses `BDF()`."""
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from .shape import flat


@dataclass(frozen=True, kw_only=True)
class Solver:
    """What all methods take.

    rtol       How large the error of a step may be, relative to the state.
    atol       The same as a number of its own, for states close to zero. One for all, or arranged as the state; those left
               out have 1e-9. `np.inf` leaves a state out of the error control. "auto": for each state a thousandth of `rtol` times its
               largest value so far, found during the solve.
    max_step   The largest step. Two events closer than a quarter of a step can be missed; this makes steps shorter.
    max_steps  More steps than this are an error.
    check_gradient  Whether the steps of a recorded solve must also be short enough for its gradient. False is faster, but for some models the gradient
                    is then far off without any sign of it. Other solves do not change.
    """
    rtol: float = 1e-6
    atol: object = 1e-9
    max_step: float = np.inf
    max_steps: int = 100_000
    check_gradient: bool = True
    code: ClassVar[str]  # What the library calls it.

    def __post_init__(self):
        name = type(self).__name__
        if not (np.isfinite(self.rtol) and self.rtol >= 0):
            raise ValueError(f"{name}: rtol is a number from 0 on, not {self.rtol!r}")
        if isinstance(self.atol, str):
            if self.atol != "auto" or self.rtol == 0:
                raise ValueError(f"{name}: atol is a number, one for each state, or 'auto' with an rtol above 0, not {self.atol!r}")
        elif not np.all(flat(self.atol, 0) >= 0):
            raise ValueError(f"{name}: atol cannot be negative or NaN")
        if not self.max_step > 0:
            raise ValueError(f"{name}: max_step is a time above 0, not {self.max_step!r}")
        if not self.max_steps >= 1:
            raise ValueError(f"{name}: max_steps is a number from 1 on, not {self.max_steps!r}")
        if not isinstance(self.check_gradient, bool):
            raise ValueError(f"{name}: check_gradient is True or False, not {self.check_gradient!r}")

    def for_all(self):
        """The method for what not every method can do: derivatives, and models with a `balance` or a mass matrix. Only `Auto` has another one for that."""
        return self


@dataclass(frozen=True, kw_only=True)
class _Implicit(Solver):
    """Methods that solve linear equations in every step.

    accelerate  Whether Apple's Accelerate library may work on large full blocks of the matrix, on a Mac, where it is faster.
                False: only our own code, for the same rounding on every computer.
    """
    accelerate: bool = True

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.accelerate, bool):
            raise ValueError(f"{type(self).__name__}: accelerate is True or False, not {self.accelerate!r}")


@dataclass(frozen=True, kw_only=True)
class _KeepsJacobian(_Implicit):
    """Methods that can use the same Jacobian again.

    keep_jacobian  For how many steps they may. 0 makes a new one for each. 50 is a good value for a Jacobian in plain
                   Python, which is slow. None: the solver decides.
    """
    keep_jacobian: int | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.keep_jacobian is not None and self.keep_jacobian < 0:
            raise ValueError(f"{type(self).__name__}: keep_jacobian is a number of steps, or None")


# The papers are named next to the coefficients, in bde/.

@dataclass(frozen=True, kw_only=True)
class BDF(_KeepsJacobian):
    """Backward differences of order 1 to 5, or to 6 with `max_order=6`: for stiff models of any size.

    linear_solver  How the linear equations of each step are solved. "auto": elimination (LU) or GMRES, whichever takes less work; that can
                   change during a solve. GMRES makes no factors, only products by the Jacobian, which is often faster for 100 states and
                   more, or 40 if all act on all. "lu" and "gmres": always that one, but models with a `balance` or a mass matrix, derivatives, and an infinite
                   `atol` always use LU.
    max_order      The highest order that a step may have, from 1 to 6.
    """
    linear_solver: str = "auto"
    max_order: int = 5
    code = "bdf"

    def __post_init__(self):
        super().__post_init__()
        if self.linear_solver not in ("auto", "lu", "gmres"):
            raise ValueError(f"BDF: linear_solver is one of 'auto', 'lu', 'gmres', not {self.linear_solver!r}")
        if not isinstance(self.max_order, int) or not 1 <= self.max_order <= 6:
            raise ValueError(f"BDF: max_order is a whole number from 1 to 6, not {self.max_order!r}")


@dataclass(frozen=True, kw_only=True)
class Radau5(_Implicit):
    """Radau IIA, order 5: for high accuracy."""
    code = "radau5"


@dataclass(frozen=True, kw_only=True)
class Rosenbrock23(_Implicit):
    """Rosenbrock, order 2: for low accuracy."""
    code = "rosenbrock23"


@dataclass(frozen=True, kw_only=True)
class Rodas3P(_Implicit):
    """Rosenbrock, order 3."""
    code = "rodas3p"


@dataclass(frozen=True, kw_only=True)
class Rodas4(_Implicit):
    """Rosenbrock, order 4."""
    code = "rodas4"


@dataclass(frozen=True, kw_only=True)
class Rodas4P(_Implicit):
    """Rosenbrock, order 4."""
    code = "rodas4p"


@dataclass(frozen=True, kw_only=True)
class Rodas4P2(_Implicit):
    """Rosenbrock, order 4."""
    code = "rodas4p2"


@dataclass(frozen=True, kw_only=True)
class Rodas5(_Implicit):
    """Rosenbrock, order 5."""
    code = "rodas5"


@dataclass(frozen=True, kw_only=True)
class Rodas5P(_Implicit):
    """Rosenbrock, order 5: for small stiff models."""
    code = "rodas5p"


@dataclass(frozen=True, kw_only=True)
class Rodas6P(_Implicit):
    """Rosenbrock, order 6."""
    code = "rodas6p"


@dataclass(frozen=True, kw_only=True)
class TRBDF2(_KeepsJacobian):
    """Diagonally implicit Runge-Kutta, order 2."""
    code = "trbdf2"


@dataclass(frozen=True, kw_only=True)
class Kvaerno3(_KeepsJacobian):
    """Diagonally implicit Runge-Kutta, order 3."""
    code = "kvaerno3"


@dataclass(frozen=True, kw_only=True)
class Kvaerno4(_KeepsJacobian):
    """Diagonally implicit Runge-Kutta, order 4."""
    code = "kvaerno4"


@dataclass(frozen=True, kw_only=True)
class Kvaerno5(_KeepsJacobian):
    """Diagonally implicit Runge-Kutta, order 5."""
    code = "kvaerno5"


@dataclass(frozen=True, kw_only=True)
class KenCarp4(_KeepsJacobian):
    """Diagonally implicit Runge-Kutta, order 4."""
    code = "kencarp4"


@dataclass(frozen=True, kw_only=True)
class KenCarp5(_KeepsJacobian):
    """Diagonally implicit Runge-Kutta, order 5."""
    code = "kencarp5"


# The explicit methods solve no equations. That makes a step cheap, but in a stiff model they need very many. They cannot solve a
# model with a `balance` or a mass matrix.

@dataclass(frozen=True, kw_only=True)
class Bs3(Solver):
    """Explicit Runge-Kutta, order 3: for low accuracy, in models that are not stiff."""
    code = "bs3"


@dataclass(frozen=True, kw_only=True)
class Dopri5(Solver):
    """Explicit Runge-Kutta, order 5, for models that are not stiff. SciPy calls it RK45."""
    code = "dopri5"


@dataclass(frozen=True, kw_only=True)
class Tsit5(Solver):
    """Explicit Runge-Kutta, order 5, for models that are not stiff."""
    code = "tsit5"


@dataclass(frozen=True, kw_only=True)
class Auto(Solver):
    """Begins with a method for models that are not stiff, and goes on with one for stiff models if the steps show that the model is stiff. It then stays with that.

    nonstiff  The first method: `Tsit5` or `Dopri5`.
    stiff     The second one: any implicit method. It solves everything if derivatives are asked for, or if the model has a `balance` or a mass matrix.

    Both are classes, as the tolerances and limits are those of `Auto`. `stats["stiff_from"]` is the time of the change, or None.
    """
    nonstiff: type = Tsit5
    stiff: type = BDF
    accelerate = True  # As the implicit methods have it by themselves.

    def __post_init__(self):
        super().__post_init__()
        if self.nonstiff not in (Tsit5, Dopri5):
            raise ValueError(f"Auto: nonstiff is Tsit5 or Dopri5, without brackets, not {self.nonstiff!r}")
        if self.stiff not in STIFF:
            raise ValueError(f"Auto: stiff is an implicit method such as BDF, without brackets, not {self.stiff!r}")

    @property
    def code(self):
        return f"{self.nonstiff.code}+{self.stiff.code}"

    def for_all(self):
        return self.stiff(rtol=self.rtol, atol=self.atol, max_step=self.max_step, max_steps=self.max_steps, check_gradient=self.check_gradient)


STIFF = (BDF, Radau5, Rosenbrock23, Rodas3P, Rodas4, Rodas4P, Rodas4P2, Rodas5, Rodas5P, Rodas6P, TRBDF2, Kvaerno3, Kvaerno4, Kvaerno5, KenCarp4, KenCarp5)

EXPLICIT = (Bs3, Dopri5, Tsit5)

ALL = (*STIFF, *EXPLICIT)

ONLY_ODES = (Rosenbrock23, *EXPLICIT)  # They cannot solve a model with a `balance`.

ROSENBROCK = (Rosenbrock23, Rodas3P, Rodas4, Rodas4P, Rodas4P2, Rodas5, Rodas5P, Rodas6P)


_USUAL = BDF()  # Made once, as its checks took a tenth of a small solve. Nobody can change it.


def checked(solver):
    """`solver`, or the default one."""
    if solver is None:
        return _USUAL
    if not isinstance(solver, Solver):
        raise TypeError(f"solver is an object such as BDF(rtol=1e-8), not {solver!r}")
    return solver
