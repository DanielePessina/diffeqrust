"""The solver of one model in Rust."""
import numpy as np

from . import _core
from .events import CROSSINGS


class Handle:
    """A prepared solver in Rust, freed with this object."""

    def __init__(self, model, with_jacobian):
        self.has_jacobian, self.has_derivatives, self.has_curves, self.has_moved = with_jacobian, False, False, False
        self._codes = []  # They have to live as long as the solver.
        functions = [v for f in model._functions for v in self._addresses(f if with_jacobian or f is not model.f.by_y else None)]
        caused = [(i, e) for i, e in enumerate(model.events.values()) if e.when is not None]
        self.number = _core.lib.bde_model_new(len(model._y), model.f.work, *_core.arrays(
            *model.f.by_y.pattern, model._mass(), np.array(functions, np.uint64), model._at_equal, np.array([CROSSINGS[e.direction] for _, e in caused], np.int32),
            np.array([i for i, _ in caused], np.uint64), np.array([e.stop for _, e in caused], np.int32)))
        _core.raise_trap()
        if model._condition_reads is not None:
            _core.lib.bde_model_event_reads(self.number, *_core.arrays(*model._condition_reads))
            _core.raise_trap()

    def _addresses(self, function):
        """Those of its code and of its data. None: the model does not have it, or the method does not need it."""
        if function is None:
            return 0, 0
        self._codes.append(function.code)
        return self._codes[-1].address, self._codes[-1].data

    def add_derivatives(self, model):
        """Gives the solver the derivatives that sensitivities need, in the order that `bde_model_slopes` says."""
        m = len(model._parameters)
        functions, starts, rows = [], [], []

        def add(function, matrix):
            functions.extend(self._addresses(function))
            if matrix:
                pattern = function.pattern if function else (np.zeros(m + 1, np.uint64), np.empty(0, np.uint64))
                starts.append(pattern[0])
                rows.append(pattern[1])

        add(model.f.by_p, True)
        for name, f in [(None, model.conditions), *model.changes.items()]:
            add(f.by_t, False)
            add(f.by_y, True)
            add(f.by_p, True)
            if name is not None:
                add(model.delays[name].by_p if name in model.delays else None, True)
                add(f.by_amount, False)
        _core.lib.bde_model_slopes(self.number, m, *_core.arrays(np.array(functions, np.uint64), np.concatenate(starts), np.concatenate(rows)))
        _core.raise_trap()
        self.has_derivatives = True

    def add_curves(self, model):
        """The same for second derivatives, which only Rosenbrock methods need."""
        by_y, by_p = model._curve.by_y, model._curve.by_p
        functions = np.array([v for f in (by_y, by_p) for v in self._addresses(f)], np.uint64)
        starts, rows = (np.concatenate(both) for both in zip(by_y.pattern, by_p.pattern))
        _core.lib.bde_model_curves(self.number, len(model._parameters), *_core.arrays(functions, starts, rows))
        _core.raise_trap()
        self.has_curves = True

    def add_moved(self, model):
        """The same for recorded solves with explicit methods."""
        _core.lib.bde_model_moved(self.number, *_core.arrays(np.array(self._addresses(model._moved), np.uint64)))
        _core.raise_trap()
        self.has_moved = True

    def events(self, count):
        """The numbers and times of the events in the last solve or batch."""
        if not count:
            return np.empty(0, np.uint64), np.empty(0)
        which, at = np.empty(count, np.uint64), np.empty(count)
        _core.lib.bde_model_jumps(self.number, *_core.arrays(which, at))
        return which, at

    def __del__(self):
        if getattr(self, "number", 0):
            _core.lib.bde_model_free(self.number)
