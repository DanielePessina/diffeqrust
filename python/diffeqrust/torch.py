"""`model.to_torch()`: solves for programs in PyTorch. Tensors go in and come out, and `backward` works.

PyTorch wants of an operation its result, and the way back from the derivatives by the result to those by the input
(https://docs.pytorch.org/docs/stable/notes/extending.html). That is `solve(..., record=True)` and `backward` of a `Solution`, so this
only passes arrays on. Another framework can be connected in the same way.
"""
from typing import NamedTuple

import numpy as np
try:
    import torch
except ImportError as e:
    raise ImportError('this needs more packages: pip install "diffeqrust[torch]"') from e

from .shape import flat


class Solution(NamedTuple):
    """`y` and `outputs` are arranged as in `Model.solve`, with tensors of 64-bit numbers on the CPU. `ok` and `error` as there."""
    y: object
    outputs: object
    ok: object
    error: object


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
        y, outputs = _Solve.apply(lambda values, record: found.append(_run(run, t, given, values, options, record)) or found[0], model, list(tensors), *tensors.values())
        return Solution(model.shape.arrange(y), None if model.outputs is None else model._o_shape.arrange(outputs), found[0].ok, found[0].error)


def _run(run, t, given, values, options, record):
    """`given` has places in the list `values` instead of tensors."""
    def put(tree):
        if isinstance(tree, _Place):
            return values[tree.at]
        if isinstance(tree, dict):
            return {name: put(part) for name, part in tree.items()}
        return [put(part) for part in tree] if isinstance(tree, list) else tree

    parameters, start, schedule = map(put, given)
    return run(t, parameters, start=start, schedule=schedule, record=record, **options)


class _Place(NamedTuple):
    at: int


def _taken(tree, path, tensors):
    """The same tree with a `_Place` for each tensor. These go to `tensors`, by their path. A list with tensors in it becomes one tensor."""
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
    return torch.as_tensor(tree).to("cpu", torch.float64)


class _Solve(torch.autograd.Function):
    """What PyTorch sees as one operation: tensors to all states and outputs, with the numbers in the last axis."""

    @staticmethod
    def forward(ctx, run, model, paths, *tensors):
        r = run([a.detach().numpy() for a in tensors], any(ctx.needs_input_grad))
        ctx.solution, ctx.model, ctx.paths, ctx.shapes = r, model, paths, [a.shape for a in tensors]
        lead = 1 + np.ndim(r.ok)
        outputs = np.zeros((*np.shape(r.ok), len(r.t), 0)) if r.outputs is None else flat(r.outputs, lead)
        return torch.from_numpy(np.array(flat(r.y, lead))), torch.from_numpy(np.array(outputs))

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, by_y, by_outputs):
        model, r = ctx.model, ctx.solution
        found = r.backward(model.shape.arrange(by_y.numpy()), None if r.outputs is None else model._o_shape.arrange(by_outputs.numpy()))
        many = np.ndim(r.ok)
        # What was given once for many solves gets the sum over them.
        return None, None, None, *(torch.from_numpy(np.array(_by(found, path, many))).sum_to_size(shape) if needed else None
                                   for path, shape, needed in zip(ctx.paths, ctx.shapes, ctx.needs_input_grad[3:]))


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
