"""`model.to_torch()`: solves for programs in PyTorch. Tensors go in and come out, and `backward` works.

PyTorch wants of an operation its result, and the way back from the derivatives by the result to those by the input
(https://docs.pytorch.org/docs/stable/notes/extending.html). That is `solve(..., record=True)` and `backward` of a `Solution`, so this
only passes arrays on. Another framework can be connected in the same way.
"""
# pyright: reportIncompatibleMethodOverride=false
# PyTorch wants other arguments of each operation.
from dataclasses import replace
from typing import NamedTuple

import numpy as np
try:
    import torch
except ImportError as e:
    raise ImportError('this needs more packages: pip install "diffeqrust[torch]"') from e

from .shape import Arranged, flat
from .steady import Steady


class Solution(NamedTuple):
    """`y` and `outputs` are arranged as in `Model.solve`, with tensors of 64-bit numbers on the CPU. `ok` and `error` as there."""
    y: Arranged
    outputs: Arranged
    ok: bool | np.ndarray
    error: str | None | list[str | None]


class TorchModel:
    """A `Model` for programs in PyTorch, made by `model.to_torch()`."""

    def __init__(self, model):
        self._model = model

    def solve(self, t, parameters=None, *, start=None, t0=None, schedule=None, solver=None, sensitivities=False, record=False, at_events="after"):
        """As `Model.solve`. Everything in `parameters`, `start` and `schedule` can be a tensor, on any device, and has exact
        derivatives. They are of the first order only. If a tensor needs a gradient, the solve is recorded.

        sensitivities, record  Not here: call `backward` on what you make of the result.
        """
        return self._solve(self._model.solve, t, parameters, start, schedule, sensitivities or record, t0=t0, solver=solver, at_events=at_events)

    def solve_many(self, t, parameters=None, *, start=None, t0=None, schedule=None, solver=None, sensitivities=False, record=False, at_events="after"):
        """The same for `Model.solve_many`: many solves at once, on all cores. What is given once serves all, and gets the sum of the derivatives.
        A solve that fails has NaN, also in the derivatives, if its values count."""
        return self._solve(self._model.solve_many, t, parameters, start, schedule, sensitivities or record, t0=t0, solver=solver, at_events=at_events)

    def _solve(self, run, t, parameters, start, schedule, derivatives, **options):
        if derivatives:
            raise TypeError("`sensitivities` and `record` are not for PyTorch: call `backward` on what you make of the result")
        model, tensors = self._model, {}
        given = [_taken(part, (name,), tensors) for name, part in (("parameters", parameters), ("start", start), ("schedule", schedule))]
        found = []  # The solution, for what is not a tensor.
        record = torch.is_grad_enabled() and any(a.requires_grad for a in tensors.values())
        y, outputs = _Solve.apply(lambda values: found.append(_run(run, t, given, values, options, record)) or found[0], lambda: found[0], list(tensors), *tensors.values())
        return Solution(model.shape.arrange(y), None if model.outputs is None else model._o_shape.arrange(outputs), found[0].ok, found[0].error)


def _run(run, t, given, values, options, record):
    """`given` has places in the list `values` instead of tensors."""
    def put(tree):
        if isinstance(tree, _Place):
            return values[tree.at]
        if isinstance(tree, Steady):
            return replace(tree, parameters=put(tree.parameters))
        if isinstance(tree, dict):
            return {name: put(part) for name, part in tree.items()}
        return [put(part) for part in tree] if isinstance(tree, list) else tree

    parameters, start, schedule = map(put, given)
    return run(t, parameters, start=start, schedule=schedule, record=record, **options)


class _Place(NamedTuple):
    at: int


def _taken(tree, path, tensors):
    """The same tree with a `_Place` for each tensor. These go to `tensors`, by their path. A list with tensors in it becomes one tensor."""
    if isinstance(tree, Steady):
        return replace(tree, parameters=_taken(tree.parameters, path, tensors))
    if isinstance(tree, dict):
        return {name: _taken(part, (*path, name), tensors) for name, part in tree.items()}
    if path == ("schedule",) and isinstance(tree, (list, tuple)):  # One for each solve.
        return [_taken(part, (*path, k), tensors) for k, part in enumerate(tree)]
    if not _has_tensor(tree):
        return tree
    tensors[path] = _joined(tree)
    return _Place(len(tensors) - 1)


def _has_tensor(tree):
    return isinstance(tree, torch.Tensor) or isinstance(tree, (list, tuple)) and any(map(_has_tensor, tree))


def _joined(tree):
    if _has_tensor(tree) and not isinstance(tree, torch.Tensor):
        return torch.stack([_joined(part) for part in tree])
    return torch.as_tensor(tree).to("cpu", torch.float64, copy=True)  # The program may change its tensor before the way back.


class _Solve(torch.autograd.Function):
    """What PyTorch sees as one operation: tensors to all states and outputs, with the numbers in the last axis. `run` solves, and `solution` then gives what it found."""

    @staticmethod
    def forward(run, solution, paths, *tensors):
        r = run([a.detach().numpy() for a in tensors])
        lead = 1 + np.ndim(r.ok)
        outputs = np.zeros((*np.shape(r.ok), len(r.t), 0)) if r.outputs is None else flat(r.outputs, lead)
        return torch.from_numpy(np.array(flat(r.y, lead))), torch.from_numpy(np.array(outputs))

    @staticmethod
    def setup_context(ctx, inputs, result):
        _, solution, paths, *tensors = inputs
        ctx.solution = solution()
        ctx.places = [(path, a.shape) for path, a in zip(paths, tensors)]
        ctx.save_for_backward(*tensors)

    @staticmethod
    def backward(ctx, by_y, by_outputs):
        needed = ctx.needs_input_grad[3:]
        # An ordinary `backward` needs no operation of PyTorch, which takes longer. `vmap` and a second derivative do.
        back = _Back.apply if torch.is_grad_enabled() or torch._C._are_functorch_transforms_active() else _Back.forward
        found = iter(back(ctx.solution, [place for place, need in zip(ctx.places, needed) if need], by_y, by_outputs, *ctx.saved_tensors))
        return None, None, None, *(next(found) if need else None for need in needed)


class _Back(torch.autograd.Function):
    """The way back, as an operation of its own. For the rows of a Jacobian, PyTorch puts axes in front of the weights with its `vmap`.
    They are flattened to one, and all rows go back at once, on all cores. `tensors` are what went into the solve. They are only here so that
    a second derivative by them is an error, and not zero."""

    @staticmethod
    def forward(solution, places, by_y, by_outputs, *tensors):
        many = np.ndim(solution.ok)
        front = by_y.shape[:by_y.ndim - 2 - many]
        rows = [w.numpy().reshape(-1, *np.shape(solution.ok) or (1,), *w.shape[-2:]) if w.shape[-1] else None for w in (by_y, by_outputs)]
        found = solution._past.backward_all(*rows)
        # What was given once for many solves gets the sum over them.
        own = lambda gradient, path, shape: torch.from_numpy(np.array(_by(gradient, path, many))).sum_to_size(shape)
        return tuple(torch.stack([own(gradient, *place) for gradient in found]).reshape((*front, *place[1])) for place in places)

    @staticmethod
    def setup_context(ctx, inputs, result):
        pass

    @staticmethod
    def backward(ctx, *weights):
        raise RuntimeError("a solve in PyTorch has only first derivatives")

    @staticmethod
    def vmap(info, axes, solution, places, by_y, by_outputs, *tensors):
        rows = [w.expand(info.batch_size, *w.shape) if axis is None else w.movedim(axis, 0) for w, axis in zip((by_y, by_outputs), axes[2:])]
        return _Back.apply(solution, places, *rows, *tensors), (0,) * len(places)


def _by(gradient, path, many):
    """The part of a `Gradient` for the tensor at a path, with one row for each solve if there are many."""
    kind, *names = path
    if kind == "schedule":
        rows = gradient.schedule[names[-1]]
        if not many or len(names) == 1:
            return np.stack(rows) if many else rows
        return rows[names[0]]
    part = getattr(gradient, kind)
    for name in names:
        part = part[name]
    return flat(part, many) if isinstance(part, dict) else part
