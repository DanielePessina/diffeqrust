"""For the tests: results as tables, with every number of the state in a column, whatever its arrangement. And solvers."""
import numpy as np
import pytest

from diffeqrust import BDF
from diffeqrust.shape import flat

TIGHT = dict(solver=BDF(rtol=1e-9, atol=1e-9))


def tight(method, rtol=1e-9, atol=1e-9):
    return dict(solver=method(rtol=rtol, atol=atol))


def each(methods):
    """The test runs with each of these methods."""
    return pytest.mark.parametrize("method", methods, ids=lambda m: m.__name__)


def moved_inputs(model):
    """Points for `model._moved`: the inputs of the model, then how fast each state and each parameter moves."""
    random = np.random.default_rng(5)
    return random.uniform(0.2, 1.5, (4, len(model._inputs) + len(model._y) + len(model._p)))


def from_matrices(model, x):
    """`df/dy k + df/dp v` at these points, with every entry of the matrices."""
    own, k = len(model._inputs), len(model._y)
    out = np.zeros((len(x), k))
    for matrix, speeds in ((model.f.by_y, x[:, own:own + k]), (model.f.by_p, x[:, own + k:])):
        for row, column, values in matrix.entries(x[:, :own]):
            out[:, row] += values * speeds[:, column]
    return out


def lead(r):
    """The number of axes before that of the time."""
    return np.ndim(r.ok)


def table(r, what="y"):
    """Times x numbers of a result, or solves x times x numbers."""
    return flat(getattr(r, what), 1 + lead(r))


def end(r):
    return flat(r.y_end, lead(r))


def by_p(r, what="y"):
    """All sensitivities: times x numbers x parameters."""
    front = 1 + lead(r)

    def leaves(value, slopes):
        if isinstance(value, dict):
            assert list(value) == list(slopes)
            return [found for name in value for found in leaves(value[name], slopes[name])]
        parts = list(_arrays(slopes))
        assert all(a.shape[:value.ndim] == value.shape for a in parts)
        count = int(np.prod(value.shape[front:]))
        return [np.concatenate([a.reshape(*value.shape[:front], count, int(np.prod(a.shape[value.ndim:]))) for a in parts], axis=-1)]

    return np.concatenate(leaves(getattr(r, what), getattr(r.sensitivities, what)), axis=front)


def _arrays(tree):
    return [a for part in tree.values() for a in _arrays(part)] if isinstance(tree, dict) else [tree]
