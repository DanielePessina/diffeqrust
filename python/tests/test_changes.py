"""What events do to the states is compiled together, and only the states that an event changes have code. See `Changes` in compile/functions.py."""
import numpy as np
import pytest

from diffeqrust import BDF, Event, Model, cache
from diffeqrust.compile import functions, machine

CELLS = 300


def cells(compile="auto"):
    """Cells that leak. Events fill one of them and take from its neighbours, one fills all, and one changes nothing."""
    def fill(i):
        def after(t, y, p):
            new = [*y]
            new[i] = p.full + t
            for k in (i - 1, i + 1):
                new[k] = y[k] - 0.1 * y[i]
            return np.array(new)
        return Event(after)

    events = {f"fill{i}": fill(i) for i in range(1, 21)} | {"fill all": Event(lambda t, y, p: np.exp(-y) + p.full * y), "nothing": Event(lambda t, y, p: y)}
    return Model(lambda t, y, p: -p.leak * y * np.roll(y, 1), np.linspace(1, 2, CELLS), {"leak": 0.3, "full": 2.0}, events=events, compile=compile)


@pytest.fixture
def modules(monkeypatch):
    """How often LLVM was called."""
    calls, before = [], machine._compiled
    monkeypatch.setattr(machine, "_compiled", lambda *args, **more: (calls.append(len(args[0])), before(*args, **more))[1])
    monkeypatch.setenv("DIFFEQRUST_CACHE", "off")
    cache.recent.clear()
    return calls


@pytest.mark.parametrize("compile", ["auto", "quick", "optimized"])
def test_each_event_gives_the_numbers_of_the_python_function(compile):
    m = cells(compile)
    y, p = np.linspace(1, 3, CELLS), type("P", (), {"leak": 0.3, "full": 2.0})
    for name, event in m.events.items():
        want = event.change(0.7, y.copy(), p)
        np.testing.assert_allclose(m.changes[name](0.7, y, [0.3, 2.0]), want, rtol=1e-15, err_msg=name)


def test_all_events_are_one_module_and_their_derivatives_another(modules):
    m = cells()
    for f in m.changes.values():
        f.code
    assert len(modules) == 1
    for f in m.changes.values():
        f.by_t.code, f.by_y.code, f.by_p.code, f.by_amount.code
    assert len(modules) == 2
    assert max(modules) < 300_000  # Letters. With a line for every state and event it would be far more.


@pytest.mark.parametrize("compile", ["auto", "optimized"])
def test_the_derivatives_of_each_event(compile):
    """Against differences of the Python function."""
    m = cells(compile)
    y, p, given = np.linspace(1, 3, CELLS), [0.3, 2.0], lambda p: type("P", (), {"leak": p[0], "full": p[1]})
    for name in ("fill1", "fill7", "fill all", "nothing"):
        f, after = m.changes[name], lambda t, y, p: np.asarray(m.events[name].change(t, np.array(y), given(p)))
        d = 1e-6
        np.testing.assert_allclose(f.by_t(0.7, y, p), (after(0.7 + d, y, p) - after(0.7 - d, y, p)) / (2 * d), atol=1e-8)
        assert not f.by_amount(0.7, y, p).any()
        for by, count, moved in ((f.by_y, CELLS, lambda e: after(0.7, y + e, p)), (f.by_p, 2, lambda e: after(0.7, y, p + e))):
            matrix, (rows, columns) = np.zeros((CELLS, count)), functions.places_of(by.pattern)
            matrix[rows, columns] = by(0.7, y, p)
            np.testing.assert_allclose(matrix, np.stack([(moved(e) - moved(-e)) / (2 * d) for e in d * np.eye(count)], axis=1), atol=1e-8)
            assert (np.diff(columns * CELLS + rows) > 0).all()


def test_a_long_change_keeps_its_loops():
    """It is not part of the module of the others."""
    def after(t, y, p):
        return y * np.exp(-y) / (1 + y**2) + np.sin(y) * np.roll(y, 1)

    few = Event(lambda t, y, p: np.concatenate([[1.0], y[1:]]))
    m = Model(lambda t, y, p: -y * np.roll(y, 1), np.ones(1000), {}, events={"all": Event(after), "one": few})
    assert not isinstance(m.changes["all"], functions.Change) and isinstance(m.changes["one"], functions.Change)
    y = np.linspace(0, 1, 1000)
    np.testing.assert_allclose(m.changes["all"](0.0, y, []), after(0.0, y, None), rtol=1e-14)
    assert m.changes["one"](0.0, y, []).tolist() == [1.0, *y[1:]]


def test_a_solve_with_events_that_share_their_code():
    m = cells()
    s = m.solve([0.0, 1.0, 2.0], schedule={"fill5": [0.5], "fill9": [0.5, 1.5], "fill all": [1.2]}, solver=BDF(rtol=1e-10, atol=1e-10))
    one = lambda a, b, y: m.solve([a, b], start=y, solver=BDF(rtol=1e-10, atol=1e-10)).y[-1]
    p = type("P", (), {"leak": 0.3, "full": 2.0})
    after = lambda name, t, y: m.events[name].change(t, y.copy(), p)
    y = one(0.0, 0.5, np.linspace(1, 2, CELLS))
    y = one(0.5, 1.2, after("fill9", 0.5, after("fill5", 0.5, y)))
    y = one(1.2, 1.5, after("fill all", 1.2, y))
    np.testing.assert_allclose(s.y[-1], one(1.5, 2.0, after("fill9", 1.5, y)), rtol=1e-7)
