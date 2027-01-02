"""Models whose formulas are short as steps and very long if each is written out: a step that reads the one before it, many times in a row. See docs/loops.md."""
import numpy as np
import pytest

from diffeqrust import BDF, Model, Rodas5P
from diffeqrust.compile import loops, ways
from diffeqrust.compile.functions import TracedFunction
from test_loops import dense

pytestmark = pytest.mark.filterwarnings("ignore:.*without loops")


def chain(n):
    """`M(y) x = y`, where `M` has three diagonals, solved by one sweep up and one down. The rate is `-x`. Written out, the formulas of 40 states have
    about a million steps, and those of the Jacobian far more."""
    def rhs(t, y, p):
        side = [np.sin(y[i + 1] - y[i]) for i in range(n - 1)]
        middle, right = [3.0 + y[0] ** 2], [y[0]]
        for i in range(1, n):
            part = side[i - 1] / middle[-1]
            middle.append(3.0 + y[i] ** 2 - part * side[i - 1])
            right.append(y[i] - part * right[-1])
        x = [right[-1] / middle[-1]]
        for i in range(n - 2, -1, -1):
            x.append((right[i] - side[i] * x[-1]) / middle[i])
        return [-p[0] * v for v in reversed(x)]
    return rhs


def by_matrices(y):
    """The same rates and their Jacobian with NumPy: d(M^-1 y) = M^-1 (dy - dM x)."""
    n = len(y)
    side, slope = np.sin(np.diff(y)), np.cos(np.diff(y))
    inverse = np.linalg.inv(np.diag(3.0 + y ** 2) + np.diag(side, 1) + np.diag(side, -1))
    x = inverse @ y
    change = np.eye(n) - np.diag(2 * y * x)
    for i in range(n - 1):
        for state, sign in ((i, -1), (i + 1, 1)):
            change[i, state] -= sign * slope[i] * x[i + 1]
            change[i + 1, state] -= sign * slope[i] * x[i]
    return -x, -inverse @ change


@pytest.mark.parametrize("n", [6, 40])
def test_two_sweeps(n):
    """The steps of the full Jacobian are at most a few for each step of the equations and each state."""
    model = Model(chain(n), np.linspace(0.2, 1, n), [1.0])
    y = np.random.default_rng(0).uniform(-1, 1, n)
    f, jac = by_matrices(y)
    np.testing.assert_allclose(model.f(0.0, y, [1.0]), f, rtol=1e-12)
    np.testing.assert_allclose(dense(model.f.by_y, model._pack(0.0, y, [1.0], 0.0)), jac, atol=1e-12)
    np.testing.assert_allclose(model.f.by_p(0.0, y, [1.0]), f, rtol=1e-12)
    if n == 40:
        assert isinstance(model.f, TracedFunction) and not model.f._way.loops
        steps, _ = model.f._way.slopes(model.f._trace, 1, n, [])
        assert len(steps.op) < 4 * n * len(model.f._trace.op)


def test_many_chains_at_once():
    """Loops can do the equations, but each step reads the one before twice, so the ways back to a state double with each step."""
    n = 50
    def rhs(t, y, p):
        found = y
        for _ in range(40):
            found = found * np.cos(found) + y
        return found
    model = Model(rhs, np.ones(n))
    y = np.linspace(-1, 1, n)
    value, change = y, np.ones(n)
    for _ in range(40):
        value, change = value * np.cos(value) + y, (np.cos(value) - value * np.sin(value)) * change + 1.0
    assert model.f._way.loops
    np.testing.assert_allclose(model.f(0.0, y, []), value, rtol=1e-12)
    np.testing.assert_allclose(dense(model.f.by_y, model._pack(0.0, y, [], 0.0)), np.diag(change), rtol=1e-11)


def test_it_solves():
    """With a full matrix in each step, and second derivatives for the gradient."""
    model = Model(chain(30), np.linspace(0.2, 1, 30), [1.0])
    times = np.linspace(0, 3, 4)
    exact = model.solve(times, solver=BDF(rtol=1e-10, atol=1e-10))
    found = model.solve(times, solver=Rodas5P(rtol=1e-8, atol=1e-8), record=True)
    np.testing.assert_allclose(found.y, exact.y, atol=1e-6)
    # The rates have the factor p, so a change of p is one of the time: dy/dp = t dy/dt at p = 1.
    weights = np.zeros((4, 30))
    weights[-1] = 1.0
    np.testing.assert_allclose(found.backward(weights).parameters, [3.0 * model.f(0.0, exact.y[-1], [1.0]).sum()], rtol=1e-5)


def test_a_long_recurrence():
    """More steps in a row than Python lets functions call each other."""
    def rhs(t, y, p):
        found = [y[0]]
        for i in range(1, 2000):
            found.append(np.sin(found[-1]) + y[i % 3])
        return found[-3:]
    model = Model(rhs, np.ones(3), compile="auto")
    y, d = np.array([0.3, 0.8, 0.5]), np.array([0.1, -0.4, 0.2])
    value, change = y[0], d[0]
    for i in range(1, 2000):
        value, change = np.sin(value) + y[i % 3], np.cos(value) * change + d[i % 3]
    assert model.f(0.0, y, [])[-1] == pytest.approx(value, rel=1e-13)
    assert (dense(model.f.by_y, model._pack(0.0, y, [], 0.0)) @ d)[-1] == pytest.approx(change, rel=1e-12)


def test_a_derivative_that_loops_cannot_do(monkeypatch):
    """The equations keep their loops, and only the Jacobian is written step by step."""
    monkeypatch.setattr(ways, "SMALL", 0)
    monkeypatch.setattr(loops, "MOST_DERIVATIVES", 1)
    rhs = lambda t, y, p: -np.exp(y) * np.roll(y, 1) + np.sin(y) * y.sum()
    mine, right = Model(rhs, np.ones(50)), Model(rhs, np.ones(50), compile="quick")
    x = mine._pack(0.0, np.linspace(0.1, 1, 50), [], 0.0)
    assert mine.f._way.loops
    np.testing.assert_allclose(dense(mine.f.by_y, x), dense(right.f.by_y, x), rtol=1e-13, atol=1e-14)
