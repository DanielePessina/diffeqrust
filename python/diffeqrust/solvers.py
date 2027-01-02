"""The methods of the solver, each an object with its accuracy and limits: `BDF(rtol=1e-8)`. Without one, every solve uses `BDF()`."""
from dataclasses import dataclass, fields, replace
from typing import ClassVar

import numpy as np

from .shape import Arranged, flat


@dataclass(frozen=True, kw_only=True)
class Solver:
    """What all methods take.

    rtol       How large the error of a step may be, relative to the state.
    atol       The same as a number of its own, for states close to zero. One for all, or arranged as the state; those left
               out have 1e-9. `np.inf` leaves a state out of the error control. "auto": for each state a thousandth of `rtol` times its
               largest value so far, found during the solve.
    max_step   The largest step. Two events closer than a quarter of a step can be missed; this makes steps shorter.
    max_steps  More steps than this are an error.
    first_step  The first step, at the start and after each event or dose. None: the solver chooses it.
    check_gradient  Whether the steps of a recorded solve must also be short enough for its gradient. False is faster, but for some models the gradient
                    is then far off without any sign of it. Other solves do not change.
    """
    rtol: float = 1e-6
    atol: Arranged = 1e-9
    max_step: float = np.inf
    max_steps: int = 100_000
    first_step: float | None = None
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
        if self.first_step is not None and not 0 < self.first_step < np.inf:
            raise ValueError(f"{name}: first_step is a time above 0, or None, not {self.first_step!r}")
        if not isinstance(self.check_gradient, bool):
            raise ValueError(f"{name}: check_gradient is True or False, not {self.check_gradient!r}")

    def for_all(self):
        """The method for what not every method can do: derivatives, and models with a `constraint` or a mass matrix. Only `Auto` has another one for that."""
        return self


def _check_part(solver, option):
    """Raises if this option is given and is no number above 0 and up to 1."""
    value = getattr(solver, option)
    if value is not None and not 0 < value <= 1:
        raise ValueError(f"{type(solver).__name__}: {option} is a number above 0 and up to 1, or None, not {value!r}")


@dataclass(frozen=True, kw_only=True)
class _HasSafetyFactor(Solver):
    """Methods that take a fixed part of the longest step that the error estimate allows.

    safety_factor  That part. Smaller: shorter steps, of which fewer have to be repeated. None: 0.9, or 0.7 in the diagonally implicit methods.
    """
    safety_factor: float | None = None

    def __post_init__(self):
        super().__post_init__()
        _check_part(self, "safety_factor")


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
class _Iterates(_Implicit):
    """Methods that solve the equations of a step with Newton's method.

    max_newton_iterations  After so many iterations without success, the step is tried again with a new Jacobian, or is shorter. None: 4 in `BDF`,
                           7 in `Radau5`, and 6 for each stage of the diagonally implicit methods.
    newton_tol             Newton's method may leave this part of the error that `rtol` and `atol` allow. None: 0.1, in `Kvaerno3` 0.01, and in
                           `Radau5` about 0.03.
    """
    max_newton_iterations: int | None = None
    newton_tol: float | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.max_newton_iterations is not None and not (isinstance(self.max_newton_iterations, int) and self.max_newton_iterations >= 1):
            raise ValueError(f"{type(self).__name__}: max_newton_iterations is a whole number from 1 on, or None, not {self.max_newton_iterations!r}")
        _check_part(self, "newton_tol")


@dataclass(frozen=True, kw_only=True)
class _KeepsJacobian(_Iterates):
    """Methods that can use the same Jacobian again.

    keep_jacobian  For how many steps they may. 0 makes a new one for each. 50 is a good value for a Jacobian in plain
                   Python, which is slow. None: the solver decides.
    linear_solver  How the linear equations of each step are solved. "lu": elimination, the default of all but `BDF`. "gmres": only products by the
                   Jacobian, and no factors, which is often faster for 100 states and more, or 40 if all act on all. "auto", the default of
                   `BDF`: whichever takes less work; that can change during a solve. Models with a `constraint` or a mass matrix, derivatives,
                   and an infinite `atol` always use LU.
    """
    keep_jacobian: int | None = None
    linear_solver: str = "lu"

    def __post_init__(self):
        super().__post_init__()
        if self.keep_jacobian is not None and self.keep_jacobian < 0:
            raise ValueError(f"{type(self).__name__}: keep_jacobian is a number of steps, or None")
        if self.linear_solver not in ("auto", "lu", "gmres"):
            raise ValueError(f"{type(self).__name__}: linear_solver is one of 'auto', 'lu', 'gmres', not {self.linear_solver!r}")


# The papers are named next to the coefficients, in bde/.

@dataclass(frozen=True, kw_only=True)
class BDF(_KeepsJacobian):
    """Backward differences of order 1 to 5, or to 6 with `max_order=6`: for stiff models of any size.

    max_order      The highest order that a step may have, from 1 to 6.
    min_newton_iterations  Each step has at least so many iterations of Newton's method. With 2, the speed of convergence is measured in each step,
                   which helps with constraints that are strongly curved.
    """
    linear_solver: str = "auto"
    max_order: int = 5
    min_newton_iterations: int = 1
    code = "bdf"

    def __post_init__(self):
        super().__post_init__()
        if not isinstance(self.max_order, int) or not 1 <= self.max_order <= 6:
            raise ValueError(f"BDF: max_order is a whole number from 1 to 6, not {self.max_order!r}")
        most = self.max_newton_iterations or 4  # As in `bdf.rs`.
        if not isinstance(self.min_newton_iterations, int) or not 1 <= self.min_newton_iterations <= most:
            raise ValueError(f"BDF: min_newton_iterations is a whole number from 1 to max_newton_iterations, here {most}, not {self.min_newton_iterations!r}")


@dataclass(frozen=True, kw_only=True)
class Radau5(_HasSafetyFactor, _Iterates):
    """Radau IIA, order 5: for high accuracy."""
    code = "radau5"


@dataclass(frozen=True, kw_only=True)
class Rosenbrock23(_HasSafetyFactor, _Implicit):
    """Rosenbrock, order 2: for low accuracy."""
    code = "rosenbrock23"


@dataclass(frozen=True, kw_only=True)
class Rodas3P(_HasSafetyFactor, _Implicit):
    """Rosenbrock, order 3."""
    code = "rodas3p"


@dataclass(frozen=True, kw_only=True)
class Rodas4(_HasSafetyFactor, _Implicit):
    """Rosenbrock, order 4."""
    code = "rodas4"


@dataclass(frozen=True, kw_only=True)
class Rodas4P(_HasSafetyFactor, _Implicit):
    """Rosenbrock, order 4."""
    code = "rodas4p"


@dataclass(frozen=True, kw_only=True)
class Rodas4P2(_HasSafetyFactor, _Implicit):
    """Rosenbrock, order 4."""
    code = "rodas4p2"


@dataclass(frozen=True, kw_only=True)
class Rodas5(_HasSafetyFactor, _Implicit):
    """Rosenbrock, order 5."""
    code = "rodas5"


@dataclass(frozen=True, kw_only=True)
class Rodas5P(_HasSafetyFactor, _Implicit):
    """Rosenbrock, order 5: for small stiff models."""
    code = "rodas5p"


@dataclass(frozen=True, kw_only=True)
class Rodas6P(_HasSafetyFactor, _Implicit):
    """Rosenbrock, order 6."""
    code = "rodas6p"


@dataclass(frozen=True, kw_only=True)
class TRBDF2(_HasSafetyFactor, _KeepsJacobian):
    """Diagonally implicit Runge-Kutta, order 2."""
    code = "trbdf2"


@dataclass(frozen=True, kw_only=True)
class Kvaerno3(_HasSafetyFactor, _KeepsJacobian):
    """Diagonally implicit Runge-Kutta, order 3."""
    code = "kvaerno3"


@dataclass(frozen=True, kw_only=True)
class Kvaerno4(_HasSafetyFactor, _KeepsJacobian):
    """Diagonally implicit Runge-Kutta, order 4."""
    code = "kvaerno4"


@dataclass(frozen=True, kw_only=True)
class Kvaerno5(_HasSafetyFactor, _KeepsJacobian):
    """Diagonally implicit Runge-Kutta, order 5."""
    code = "kvaerno5"


@dataclass(frozen=True, kw_only=True)
class KenCarp4(_HasSafetyFactor, _KeepsJacobian):
    """Diagonally implicit Runge-Kutta, order 4."""
    code = "kencarp4"


@dataclass(frozen=True, kw_only=True)
class KenCarp5(_HasSafetyFactor, _KeepsJacobian):
    """Diagonally implicit Runge-Kutta, order 5."""
    code = "kencarp5"


# The explicit methods solve no equations. That makes a step cheap, but in a stiff model they need very many. They cannot solve a
# model with a `constraint` or a mass matrix.

@dataclass(frozen=True, kw_only=True)
class Bs3(_HasSafetyFactor):
    """Explicit Runge-Kutta, order 3: for low accuracy, in models that are not stiff."""
    code = "bs3"


@dataclass(frozen=True, kw_only=True)
class Dopri5(_HasSafetyFactor):
    """Explicit Runge-Kutta, order 5, for models that are not stiff. SciPy calls it RK45."""
    code = "dopri5"


@dataclass(frozen=True, kw_only=True)
class Tsit5(_HasSafetyFactor):
    """Explicit Runge-Kutta, order 5, for models that are not stiff."""
    code = "tsit5"


@dataclass(frozen=True, kw_only=True)
class Auto(Solver):
    """Begins with a method for models that are not stiff, and goes on with one for stiff models if the steps show that the model is stiff. It then stays with that.

    nonstiff  The first method: `Tsit5` or `Dopri5`.
    stiff     The second one: any implicit method. It solves everything if derivatives are asked for, or if the model has a `constraint` or a mass matrix.

    Both are classes, or objects if they need options of their own, such as `BDF(max_order=6)`. What all methods take, such as the tolerances,
    belongs to `Auto`, and `first_step` is for the method that begins. `stats["stiff_from"]` is the time of the change, or None.
    """
    nonstiff: type[Solver] | Solver = Tsit5
    stiff: type[Solver] | Solver = BDF

    def __post_init__(self):
        super().__post_init__()
        self._make("nonstiff", (Tsit5, Dopri5), "Tsit5 or Dopri5")
        self._make("stiff", STIFF, "an implicit method such as BDF")

    def _make(self, role, allowed, words):
        """Puts an object in place of a class, and raises if it is another method, or has what belongs to `Auto`."""
        given = getattr(self, role)
        method = given() if given in allowed else given
        if not isinstance(method, allowed):
            raise ValueError(f"Auto: {role} is {words}, not {given!r}")
        for field in fields(Solver):
            if not np.array_equal(getattr(method, field.name), getattr(Solver, field.name)):
                raise ValueError(f"Auto: {field.name} belongs to Auto itself, as in Auto({field.name}=...), not to its method {type(method).__name__}")
        object.__setattr__(self, role, method)

    @property
    def code(self):  # pyright: ignore[reportIncompatibleVariableOverride]  The others have a constant.
        return f"{self.nonstiff.code}+{self.stiff.code}"

    def for_all(self):
        assert isinstance(self.stiff, Solver)  # `_make` has put an object there.
        return replace(self.stiff, **{field.name: getattr(self, field.name) for field in fields(Solver)})


STIFF = (BDF, Radau5, Rosenbrock23, Rodas3P, Rodas4, Rodas4P, Rodas4P2, Rodas5, Rodas5P, Rodas6P, TRBDF2, Kvaerno3, Kvaerno4, Kvaerno5, KenCarp4, KenCarp5)

EXPLICIT = (Bs3, Dopri5, Tsit5)

ALL = (*STIFF, *EXPLICIT)

ONLY_ODES = (Rosenbrock23, *EXPLICIT)  # They cannot solve a model with a `constraint`.

ROSENBROCK = (Rosenbrock23, Rodas3P, Rodas4, Rodas4P, Rodas4P2, Rodas5, Rodas5P, Rodas6P)


_USUAL = BDF()  # Made once, as its checks took a tenth of a small solve. Nobody can change it.


def checked(solver):
    """`solver`, or the default one."""
    if solver is None:
        return _USUAL
    if not isinstance(solver, Solver):
        raise TypeError(f"solver is an object such as BDF(rtol=1e-8), not {solver!r}")
    return solver
