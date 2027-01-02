"""The library in Rust, or another with the same interface, and what its codes mean."""
import ctypes
import os
import platform
import sys
from functools import cache
from pathlib import Path

import numpy as np


def _array(dtype):
    """An array argument: its address and its length. `np.ctypeslib.ndpointer` checks the same, but takes much longer, and a small solve is over
    in 50 microseconds."""
    dtype, byref, one = np.dtype(dtype), ctypes.byref, ctypes.c_char

    class Array:
        @staticmethod
        def from_param(a):
            if isinstance(a, np.ndarray) and a.dtype == dtype:
                if not a.size:
                    return None
                try:  # The quick way: a third of the time. It refuses arrays with gaps, and those that nobody may write to.
                    return byref(one.from_buffer(a))
                except (TypeError, ValueError):
                    if a.flags.c_contiguous:
                        return ctypes.c_void_p(a.__array_interface__["data"][0])
            raise TypeError(f"the library needs an array of {dtype} without gaps")

    return [Array, ctypes.c_size_t]


def _library():
    own = Path(__file__).parent / ("libbde_capi.dylib" if sys.platform == "darwin" else "libbde_capi.so")
    path = Path(os.environ.get("DIFFEQRUST_LIBRARY") or own)
    try:
        library = ctypes.CDLL(str(path))
    except OSError as e:
        why = f"{path.name} does not run here" if path.exists() else f"this copy has no {path.name}"
        raise ImportError(f"diffeqrust has no solver for this system ({sys.platform}, {platform.machine()}): {why}. "
                          "It supports macOS 15 or later on Apple silicon, and Linux on x86-64 and Arm processors") from e
    if library.bde_needs_v3() and (missing := _missing(Path("/proc/cpuinfo"))):
        raise ImportError(f"diffeqrust was built for a newer processor: this one has no {', '.join(missing)}. Compile it on this computer: "
                          "pip install --force-reinstall --no-cache-dir \"diffeqrust @ git+https://github.com/DanielePessina/diffeqrust#subdirectory=python\". "
                          "With RUSTFLAGS=\"-C target-cpu=x86-64\" the library runs on all")
    return library


def _missing(info):
    """Which instructions of x86-64-v3 the processor does not have, by the file where Linux lists them. Without them, the first solve would end Python."""
    try:
        flags = next((line for line in info.read_text().splitlines() if line.startswith("flags")), None)
    except OSError:
        return []
    return [] if flags is None else [name for name in ("avx2", "fma", "bmi1", "bmi2", "f16c", "abm", "movbe") if name not in flags.split()]


lib = _library()
lib.bde_solve.argtypes = [
    ctypes.c_char_p, ctypes.c_size_t,  # method
    ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p,  # f, jac, event, on_event, context
    *_array(np.uint64), *_array(np.uint64), *_array(np.float64), *_array(np.int32),  # pattern, mass, ways
    *_array(np.float64),  # stops
    *_array(np.float64), ctypes.c_double, ctypes.c_double,  # y, t0, t1
    ctypes.c_double, ctypes.c_double, *_array(np.float64), ctypes.c_double, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int64,  # tolerances, limits, max_order, keep_jacobian
    ctypes.c_double, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_double, ctypes.c_double, ctypes.c_double,  # first_step, iterations of Newton's method, newton_tol, safety_factor and that of the stiff method
    ctypes.c_int32, ctypes.c_int32, *_array(np.uint64),  # before, linear, library
    *_array(np.float64), *_array(np.float64), *_array(np.float64), *_array(np.uint64),  # times; states, end, counters
]
lib.bde_solve.restype = ctypes.c_int32
lib.bde_model_new.argtypes = [
    ctypes.c_uint64, ctypes.c_double, *_array(np.uint64), *_array(np.uint64), *_array(np.float64),  # size, work, pattern, mass
    *_array(np.uint64), *_array(np.int32), *_array(np.int32), *_array(np.uint64), *_array(np.int32),  # functions, at_equal, ways, caused, ends
]
lib.bde_model_new.restype = ctypes.c_uint64
lib.bde_model_free.argtypes = [ctypes.c_uint64]
lib.bde_model_slopes.argtypes = [ctypes.c_uint64, ctypes.c_uint64, *_array(np.uint64), *_array(np.uint64), *_array(np.uint64)]  # handle, parameters, functions, starts, rows
lib.bde_model_slopes.restype = None
lib.bde_model_event_reads.argtypes, lib.bde_model_event_reads.restype = [ctypes.c_uint64, *_array(np.uint64), *_array(np.uint64)], None  # handle, starts, rows
lib.bde_model_moved.argtypes, lib.bde_model_moved.restype = [ctypes.c_uint64, *_array(np.uint64)], None  # handle, function
lib.bde_model_curves.argtypes, lib.bde_model_curves.restype = lib.bde_model_slopes.argtypes, None
_floats, _numbers = _array(np.float64), _array(np.uint64)
lib.bde_model_solve.argtypes = [
    ctypes.c_uint64, ctypes.c_char_p, ctypes.c_size_t, *_floats,  # handle, method, parameters
    *_numbers, *_numbers, *_floats, *_floats,  # columns of sensitivities: starts, parameters, weights, sizes
    *_numbers, *_floats, *_numbers, *_floats, *_numbers, *_numbers,  # plan_at, stops, which, amounts, by_time, by_amount
    *_floats, *_floats, *_floats,  # y, t0s, t1s
    ctypes.c_double, ctypes.c_double, *_floats, ctypes.c_double, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_int64,  # tolerances, limits, max_order, keep_jacobian
    ctypes.c_double, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_double, ctypes.c_double, ctypes.c_double,  # first_step, iterations of Newton's method, newton_tol, safety_factor and that of the stiff method
    ctypes.c_int32, ctypes.c_int32, *_array(np.uint64),  # before, linear, library
    *_numbers, *_floats, *_floats, *_floats, *_numbers, *_array(np.int32), *_numbers,  # time_counts, times; states, ends, counters, codes, recorded
]
lib.bde_model_solve.restype = None
lib.bde_model_back.argtypes = [ctypes.c_uint64, *_numbers, *_numbers, *_floats, *_floats, *_floats, *_array(np.int32)]  # handle, library, recorded, weights; first, gradient, codes
lib.bde_model_back.restype = None
lib.bde_recorded_free.argtypes = [ctypes.c_uint64]
lib.bde_model_jumps.argtypes = [ctypes.c_uint64, *_array(np.uint64), *_array(np.float64)]
lib.bde_model_jumps.restype = None
lib.bde_last_trap_code.restype = ctypes.c_int32
lib.bde_last_trap_msg.restype = ctypes.c_char_p

TOO_MANY_STEPS, NOT_AT_REST, STOPPED = 2, 5, 8  # A start that is not at rest is a bad input.
COUNTERS = {"evals": 0, "accepted": 1, "rejected": 2, "jacobians": 3, "factorisations": 4, "condition_changes": 6, "products": 8}  # And their places.
STIFF_FROM = 9  # And here a time, as the bits of a float: since when `Auto` used its stiff method. NaN: never.
PLACES = 10
_STATUS = {
    2: "too many steps",
    3: "no step was short enough: the solution may go to infinity or jump here, or the tolerance is too tight",
    4: "the state or derivative became NaN or infinite",
    5: "bad input: empty or non-finite state, times or tolerances",
    7: "the matrix of the method is singular",
    9: "the mass matrix is singular, and this method is only for equations that all have a rate of change",
    10: "no state in which every constraint holds was found near the start or after an event. If two events or doses at one time only fit together, put both changes in one event",
    11: "this method or model cannot give sensitivities",
    12: "a condition only touches zero, or an event whose time can move puts it exactly there, so this has no derivative",
    13: "remembering every step for `backward` takes more than half of the memory of this computer. Try a larger tolerance, a shorter time, fewer solves at once, or `sensitivities=`, which remembers nothing",
}
THROUGH_CONSTRAINT = "an event whose time depends on what the derivatives are for turned a switch through a state with a `constraint`: derivatives of that are not built yet"


@cache
def room():
    """How many numbers all solves of a call may remember together. Lists grow by doubling, so a quarter of the memory may become half."""
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 4 // 8


class SolveError(RuntimeError):
    pass


def arrays(*all):
    """The arguments for some arrays: each one and its length."""
    return [x for a in all for x in (a, a.size)]


def _accelerate() -> list[int | None] | None:
    """The addresses of `dgetrf`, `dtrsm` and `dgemm` in Apple's library for full matrices, which every Mac has. None elsewhere."""
    if sys.platform != "darwin":
        return None
    try:
        library = ctypes.CDLL("/System/Library/Frameworks/Accelerate.framework/Accelerate")
        return [ctypes.cast(getattr(library, f"{name}$NEWLAPACK"), ctypes.c_void_p).value for name in ("dgetrf", "dtrsm", "dgemm")]
    except (OSError, AttributeError):
        return None


_LAPACK = _accelerate()
# From the work of a full matrix of this size on, it is faster than our own code. Measured on an M1 Pro, with blocks from 12 to 200.
_LARGE = 32


_OWN, _LIBRARY = np.empty(0, np.uint64), np.array([_LARGE, *_LAPACK] if _LAPACK else [], np.uint64)


def dense(solver):
    """Who eliminates the large blocks of the matrix: see `accelerate` in `solvers.py`."""
    return _LIBRARY if getattr(solver, "accelerate", False) else _OWN


_LINEAR = {"lu": 1, "gmres": 2, "auto": 3}  # As the library calls them. 0, for methods without the option: what is usual for the method.


def options(solver, tolerances, before):
    """The arguments that say how to solve. `tolerances` are one number, and one for each state or none."""
    atol, atols = tolerances
    first, stiff = getattr(solver, "nonstiff", solver), getattr(solver, "stiff", solver)  # Two methods only in `Auto`.
    keep = getattr(stiff, "keep_jacobian", None)
    return (
        solver.rtol, atol, *arrays(atols), 0.0 if solver.max_step == np.inf else solver.max_step, solver.max_steps,
        getattr(stiff, "max_order", 5), -1 if keep is None else keep,
        solver.first_step or 0.0, getattr(stiff, "min_newton_iterations", 1), getattr(stiff, "max_newton_iterations", None) or 0,
        getattr(stiff, "newton_tol", None) or 0.0, getattr(first, "safety_factor", None) or 0.0, getattr(stiff, "safety_factor", None) or 0.0,
        before, _LINEAR.get(getattr(stiff, "linear_solver", "auto"), 0), *arrays(dense(stiff)),
    )


def failed(code):
    return (code != 0) & (code != STOPPED)


def reason(code, t, through_constraint=False):
    """Why a solve failed. `through_constraint`: a derivative is missing, although no condition only touches zero."""
    return f"{THROUGH_CONSTRAINT if code == 12 and through_constraint else _STATUS.get(int(code), f'status {code}')} (at t = {t:g})"


def raise_trap():
    """Raises if the last call met a fault in the library itself."""
    if lib.bde_last_trap_code():
        raise SolveError(f"internal error: {lib.bde_last_trap_msg().decode(errors='replace')}")
