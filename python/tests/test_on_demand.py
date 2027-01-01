"""Machine code is only made for what a solve calls, and that never changes a result."""
from threading import Barrier, Thread

import numpy as np
import pytest

from diffeqrust import BDF, Event, Kvaerno5, Model, Rodas5P, SolveError, Tsit5, add, cache
from diffeqrust.compile import formulas, functions
from test_written import network

TIMES = np.linspace(0, 1, 5)


def small():
    return Model(lambda t, y, p: {"a": -p.k * y.a * y.b, "b": p.k * y.a * y.b - y.b + np.sin(t)}, {"a": 1.0, "b": 0.5}, {"k": 2.0},
                 events={"dose": Event(add("a")), "low": Event(lambda t, y, p: {"b": y.b + 1}, when=lambda t, y, p: y.a - 0.5)})


MODELS = {"formulas": small, "loops": lambda: Model(*network())}


def numbers(m, solver, **more):
    r = m.solve(TIMES, solver=solver, **more)
    found = [m.shape.join(r.y_end, "y"), list(r.stats.values())]
    return np.concatenate([np.ravel(np.asarray(v, float)) for v in found])


def has_code(function):
    return "code" in vars(function)


@pytest.mark.parametrize("make", MODELS.values(), ids=MODELS)
def test_the_jacobian_waits_for_a_method_that_needs_it(make):
    alone = {solver: numbers(make(), solver) for solver in (Tsit5(), BDF(), Rodas5P(), Kvaerno5())}
    m = make()
    np.testing.assert_array_equal(numbers(m, Tsit5()), alone[Tsit5()])
    assert not has_code(m.f.by_y)
    for solver in (BDF(), Tsit5(), Rodas5P(), Kvaerno5(), Tsit5()):
        np.testing.assert_array_equal(numbers(m, solver), alone[solver])
    assert has_code(m.f.by_y)


@pytest.mark.parametrize("make", MODELS.values(), ids=MODELS)
def test_derivatives_after_an_explicit_solve(make):
    fresh, used = make(), make()
    used.solve(TIMES, solver=Tsit5())
    name = list(fresh._parameters)[0].split("[")[0]
    for solver in (Tsit5(), BDF()):
        a, b = (m.solve(TIMES, solver=solver, sensitivities=[name]) for m in (fresh, used))
        np.testing.assert_array_equal(np.asarray(m_values(a.sensitivities.y)), np.asarray(m_values(b.sensitivities.y)))
    fresh, used = make(), make()
    used.solve(TIMES, solver=Tsit5())
    a, b = (m.solve(TIMES, solver=Tsit5(), record=True) for m in (fresh, used))
    a, b = (r.backward(r.y) for r in (a, b))
    np.testing.assert_array_equal(m_values(a.parameters), m_values(b.parameters))


def m_values(part):
    """All numbers in a dictionary or an array."""
    return np.concatenate([m_values(v) for v in part.values()]) if hasattr(part, "values") else np.ravel(part)


@pytest.mark.parametrize("make", MODELS.values(), ids=MODELS)
def test_two_threads_with_one_model(make):
    solvers = (Tsit5(), BDF())
    right = [numbers(make(), solver) for solver in solvers]
    m, both, found = make(), Barrier(2), [None, None]

    def run(k):
        both.wait()
        found[k] = [numbers(m, solvers[k]) for _ in range(5)]

    threads = [Thread(target=run, args=(k,)) for k in (0, 1)]
    [t.start() for t in threads], [t.join() for t in threads]
    for k in (0, 1):
        for one in found[k]:
            np.testing.assert_array_equal(one, right[k])


@pytest.mark.parametrize("make", MODELS.values(), ids=MODELS)
def test_threads_compile_nothing_twice(make, monkeypatch):
    """Not even what Python asks for itself: outputs, the start and their derivatives, and df/dy after a solve that failed."""
    made = []
    for kind in (formulas.Code, functions.Machine):
        compiled = kind.__init__
        monkeypatch.setattr(kind, "__init__", lambda self, *given, compiled=compiled, **more: made.append(1) or compiled(self, *given, **more))
    monkeypatch.setenv("DIFFEQRUST_CACHE", "off")

    def work(m, barrier):
        barrier.wait()
        m.solve(TIMES, solver=Tsit5(), sensitivities=True)
        with pytest.raises(SolveError):
            m.solve(TIMES, solver=Tsit5(max_steps=1))

    counts = []
    for count in (1, 6):
        made.clear(), cache.recent.clear()
        m, barrier = make(), Barrier(count)
        threads = [Thread(target=work, args=(m, barrier)) for _ in range(count)]
        [t.start() for t in threads], [t.join() for t in threads]
        counts.append(len(made))
    assert counts[0] == counts[1] > 0


def test_a_failed_explicit_solve_names_derivatives_too():
    m = Model(lambda t, y, p: {"a": y.a ** 2 + 0 * np.sqrt(y.b), "b": np.sqrt(y.b) * 0 + 1 / y.b}, {"a": 1.0, "b": 0.0})
    with pytest.raises(SolveError, match="the derivative of db/dt with respect to b"):
        m.solve(TIMES, solver=Tsit5())


def test_numbers_get_no_machine_code(monkeypatch):
    made = []
    compiled = formulas.Code.__init__
    monkeypatch.setattr(formulas.Code, "__init__", lambda self, inputs, rows, *more: made.append(len(rows)) or compiled(self, inputs, rows, *more))
    m = Model(lambda t, y, p: [-y[0], y[0] - y[1], y[1]], [1.0, 2, 3.5])
    assert isinstance(m.start.code, functions.Numbers) and isinstance(m.conditions.code, functions.Numbers) and made == [3]
    np.testing.assert_array_equal(m.start.code(np.zeros((2, 5))), [[1, 2, 3.5]] * 2)
    np.testing.assert_allclose(m.solve([0, 1]).y[-1][0], np.exp(-1), rtol=1e-5)
    assert made == [3, 4]  # The equations and their Jacobian.


def test_a_jacobian_without_entries():
    """The solver has to be told that there is one, or it takes differences and gives no derivatives."""
    m = Model(lambda t, y, p: {"x": p.speed}, {"x": 3.0}, {"speed": 2.0})
    for solver in (BDF(), Rodas5P(), Tsit5()):
        r = m.solve([0, 1], solver=solver, sensitivities=True)
        np.testing.assert_allclose(r.sensitivities.y.x.speed, [0, 1], atol=1e-12)


def test_an_event_may_set_numbers():
    """The solver calls these, so they need code after all."""
    m = Model(lambda t, y, p: [-y[0]], [1.0], events={"again": Event(lambda t, y, p: [2.0])})
    assert m.solve([0, 1, 1.5], schedule={"again": [1.0]}).y[1][0] == 2.0
