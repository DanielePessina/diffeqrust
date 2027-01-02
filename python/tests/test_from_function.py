"""`Model.from_function`: functions that are only called, against exact solutions and SciPy."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from scipy import sparse
from scipy.integrate import solve_ivp

from diffeqrust import BDF, Event, KenCarp4, KenCarp5, Kvaerno3, Kvaerno4, Kvaerno5, Model, Radau5, Rodas5P, Rosenbrock23, SolveError, TRBDF2, Tsit5, add
from diffeqrust.solvers import ALL, STIFF
from tables import TIGHT, each, tight

FOR_DAES = [m for m in STIFF if m is not Rosenbrock23]
make = Model.from_function


def turn(t, y):
    return [y[1], -y[0]]


@each(ALL)
def test_python_function_in_both_directions(method):
    s = make(turn, [1.0, 0.0]).solve([0, 5], **tight(method, 1e-8, 1e-8))
    np.testing.assert_allclose(s.y, [[1, 0], [np.cos(5), -np.sin(5)]], atol=1e-5)
    assert s.ok and s.t_end == 5.0 and not s.stopped and s.stats["accepted"] > 0
    np.testing.assert_array_equal(s.y[1], s.y_end)
    back = make(turn, s.y_end).solve([0], t0=5, **tight(method, 1e-8, 1e-8))
    np.testing.assert_allclose(back.y, [[1, 0]], atol=1e-5)


def test_the_start_keeps_its_shape_and_its_values():
    start = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    s = make(lambda t, y: y @ np.diag([-1.0, -2.0, 0.0]), start).solve([0, 1], **TIGHT)
    np.testing.assert_allclose(s.y[1], start * np.exp([-1, -2, 0]), atol=1e-7)
    assert start[0].tolist() == [1, 2, 3]


def test_counters_count_the_calls():
    calls = []
    s = make(lambda t, y: calls.append(t) or turn(t, y), [1.0, 0.0]).solve([0, 1])
    assert s.stats["evals"] == len(calls)


def test_many_solves_and_one_that_fails():
    m = make(lambda t, y: y * y, [1.0], events={"dose": Event(add(0))})
    r = m.solve_many([0, 0.5], start=[[1.0], [3.0], [0.5]], schedule=[{"dose": [(0.25, 0.1)]}, {}, {}])
    assert r.ok.tolist() == [True, False, True] and "t = " in r.error[1] and r.y.shape == (3, 2, 1) and np.isnan(r.y[1, 1])
    np.testing.assert_allclose(r.y[[0, 2], 1, 0], [1 / (1 / (4 / 3 + 0.1) - 0.25), 1 / 1.5], rtol=1e-4)
    np.testing.assert_array_equal(r.y[2], m.solve([0, 0.5], start=[0.5]).y)
    assert [t.tolist() for t in r.event_times.dose] == [[0.25], [], []]


def raise_mine(*_):
    raise KeyError("mine")


@each(ALL)
def test_exception_in_the_function_is_raised(method):
    def f(t, y):
        return raise_mine() if t > 0.5 else -y

    with pytest.raises(KeyError, match="mine"):
        make(f, [1.0]).solve([0, 1], solver=method())


@pytest.mark.parametrize("extra", [
    dict(jacobian=raise_mine),
    dict(events={"e": Event(when=raise_mine)}),
    dict(events={"e": Event(raise_mine, when=lambda t, y: t - 0.5)}),
    dict(events={"e": Event(when=lambda t, y: "text")}),
    dict(events={"e": Event(raise_mine)}),
])
def test_exception_in_any_callback_is_raised(extra):
    m = make(lambda t, y: -y, [1.0], **extra)
    for time in (0.0, 0.5):  # Also in an event at the start.
        with pytest.raises((KeyError, ValueError)):
            m.solve([0, 1], schedule={"e": [time]} if extra == dict(events={"e": Event(raise_mine)}) else None)


def test_failures_raise():
    for call, message in [
        (lambda: make(lambda t, y: y, [np.nan]).solve([0, 1]), "bad input"),
        (lambda: make(lambda t, y: y * y, [1.0]).solve([0, 2]), "t = "),
        (lambda: make(lambda t, y: y, [0.0, 0.0], mass=np.diag([1.0, 0.0])).solve([0, 1], solver=Rosenbrock23()), "only for equations that all have a rate of change"),
        (lambda: make(turn, [1.0, 0.0]).solve([0, 100], solver=BDF(max_steps=5)), "too many steps"),
    ]:
        with pytest.raises(SolveError, match=message):
            call()


def test_wrong_input_raises():
    m = make(turn, [1.0, 0.0], events={"dose": Event(add(0))})
    for call, message in [
        (lambda: m.solve([0, 1], solver="euler"), "euler"), (lambda: make(turn, [1.0, 0.0], mass=np.eye(2)).solve([0, 1], solver=Tsit5()), "Tsit5 cannot solve a model with a mass"),
        (lambda: m.solve([0, 0.5, 0.2]), "one direction"), (lambda: m.solve([0, np.nan]), "one direction"),
        (lambda: m.solve([0, 1], solver=BDF(atol=[1e-8])), "1 values for 2 states"), (lambda: make(turn, [1.0, 0.0], pattern=sparse.eye(3)), "must be 2 by 2"),
        (lambda: make(lambda t, y: [1.0, 2.0, 3.0], [1.0, 0.0]).solve([0, 1]), "3"), (lambda: m.solve([0, 1], {"k": 1.0}), "no parameter 'k'"),
        (lambda: m.solve([0, 1], sensitivities=True), "no sensitivities"), (lambda: make(turn, {"x": 1.0}), "is an array"), (lambda: make(turn, []), "no numbers"),
        (lambda: make(turn, [1.0, 0.0], events={"dose": Event(add(0), delay=lambda p: 1.0)}), "no parameters"), (lambda: make(turn, [1.0, 0.0], events={"dose": Event(add(5))}), "adds to 5"),
    ]:
        with pytest.raises((ValueError, TypeError), match=message):
            call()


def test_native_function_on_many_threads():
    numba = pytest.importorskip("numba")
    from numba import types

    p = types.CPointer(types.double)

    @numba.cfunc(types.void(types.double, p, types.size_t, p, types.size_t, types.voidptr))
    def decay(t, y, n, dy, m, ctx):
        for i in range(n):
            dy[i] = -y[i]

    @numba.cfunc(types.void(types.double, p, types.size_t, p, types.size_t, types.voidptr))
    def decay_jac(t, y, n, out, m, ctx):
        for i in range(m):
            out[i] = -1.0

    def one(k):
        method = (Tsit5, Rodas5P, BDF, Radau5)[k % 4]
        sparse_jacobian = {} if method is Tsit5 else dict(jacobian=decay_jac.address, pattern=sparse.eye(20))
        return make(decay.address, np.full(20, float(k)), **sparse_jacobian).solve([0, 1], **tight(method, 1e-10, 1e-12))

    with ThreadPoolExecutor(8) as pool:
        for k, s in enumerate(pool.map(one, range(400))):
            np.testing.assert_allclose(s.y_end, k * np.exp(-1), atol=1e-7 * (k + 1))


def test_a_tolerance_for_each_state():
    def f(t, y):
        return [-y[0], np.sin(100 * t)]

    m = make(f, [1.0, 0.0])
    for method in (Tsit5, Rodas5P, BDF):
        s = m.solve([0, 1], solver=method(rtol=0.0, atol=[1e-8, np.inf]))
        assert abs(s.y_end[0] - np.exp(-1)) < 1e-6
        assert m.solve([0, 1], solver=method(rtol=0.0, atol=1e-8)).stats["accepted"] > 2 * s.stats["accepted"]


# Heat in a rod of 60 points with a source that depends on the state, against SciPy.
POINTS = 60
ROD = sparse.diags([np.ones(POINTS - 1), -2 * np.ones(POINTS), np.ones(POINTS - 1)], [-1, 0, 1]).tocsc() * POINTS**2


def rod(t, y):
    return ROD @ y + y * (1 - y)


def rod_jacobian(t, y):
    return (ROD + sparse.diags(1 - 2 * y)).tocsc().data


@each(STIFF)
def test_sparse_jacobian_against_scipy(method):
    x = np.linspace(0, 1, POINTS)
    times = [0.01, 0.05, 0.2]
    exact = solve_ivp(rod, (0, 0.2), np.sin(3 * x), "Radau", times, rtol=1e-11, atol=1e-12, jac=lambda t, y: ROD + sparse.diags(1 - 2 * y)).y.T
    evals = []
    for extra in (dict(pattern=ROD, jacobian=rod_jacobian), dict(pattern=ROD), dict(jacobian=lambda t, y: ROD + sparse.diags(1 - 2 * y)), {}):
        s = make(rod, np.sin(3 * x), **extra).solve(times, t0=0.0, **tight(method, 1e-7, 1e-7))
        np.testing.assert_allclose(s.y, exact, atol=2e-5)
        evals.append(s.stats["evals"])
    # A Jacobian saves evaluations, and so does a pattern for the differences.
    assert evals[0] < evals[1] < evals[3]
    if method is not BDF:  # It solves with the full matrix by GMRES, and with this sparse one by LU.
        assert evals[0] == evals[2]


@each(STIFF)
def test_mass_matrix(method):
    # `y' = (y1, -y0)`, multiplied by a matrix that is not in the pattern of the derivative.
    mass = np.array([[2.0, 0.0], [1.0, 3.0]])
    for extra in (dict(mass=mass), dict(mass=sparse.csc_matrix(mass), pattern=np.array([[0, 1], [1, 1]]), jacobian=lambda t, y: [-3.0, 2.0, 1.0])):
        s = make(lambda t, y: mass @ turn(t, y), [0.0, 1.0], **extra).solve([0, 2], **tight(method, 1e-8, 1e-8))
        np.testing.assert_allclose(s.y_end, [np.sin(2), np.cos(2)], atol=1e-5)


@each(FOR_DAES)
def test_dae_is_consistent_after_doses_and_events(method):
    # `x' = -x` and `z = x^2 + t`. An event sets `x` to 2 where it is 1/2, and a dose at `t = 1` adds 1 to it.
    s = make(lambda t, y: [-y[0], y[1] - y[0] ** 2 - t], [1.0, 9.0], mass=np.diag([1.0, 0.0]), events={
        "dose": Event(add(0)), "reset": Event(lambda t, y: [2.0, y[1]], when=lambda t, y: y[0] - 0.5)}).solve([0, 0.5, 0.8, 1.2, 1.5], schedule={"dose": [(1.0, 1.0)]}, **tight(method))
    x = np.array([1.0, np.exp(-0.5), 4 * np.exp(-0.8), 4 * np.exp(-1.2) + np.exp(-0.2), 4 * np.exp(-1.5) + np.exp(-0.5)])
    np.testing.assert_allclose(s.y, np.column_stack([x, x**2 + s.t]), atol=1e-5)
    np.testing.assert_allclose(s.event_times.reset, [np.log(2)], atol=1e-6)


@each(ALL)
def test_repeated_doses_in_two_compartments(method):
    # From the gut into the blood at rate 1.5, and out at rate 0.3: a dose every 6 hours, by the Bateman function.
    a, k = 1.5, 0.3
    at = np.arange(8) * 6.0
    # One dose is after the end, and two are at the same time.
    doses = [(s, 4.0) for s in at[::-1]] + [(s, 6.0) for s in at] + [(99.0, 1e9)]
    times = np.linspace(0, 50, 26)
    s = make(lambda t, y: [-a * y[0], a * y[0] - k * y[1]], [0.0, 0.0], events={"dose": Event(add(0))}).solve(times, schedule={"dose": doses}, **tight(method))
    since = np.maximum(times[:, None] - at, 0)
    exact = np.sum(10 * a / (a - k) * (np.exp(-k * since) - np.exp(-a * since)), axis=1)
    np.testing.assert_allclose(s.y[:, 1], exact, atol=2e-5)


def test_doses_at_the_ends_and_backwards():
    m = make(lambda t, y: -y, [1.0], events={"dose": Event(add(0)), "own": Event(lambda t, y, amount: y + amount, amount=True)})
    whole = m.solve([0, 1, 2], schedule={"dose": [(0, 1.0), (1, 1.0), (2, 1.0)]}, **TIGHT)
    np.testing.assert_allclose(whole.y[:, 0], [2, 2 * np.exp(-1) + 1, 2 * np.exp(-2) + np.exp(-1)], atol=1e-7)
    # The one at the end is left to the next solve.
    first = m.solve([0, 1], schedule={"dose": [(0, 1.0), (1, 1.0)]}, **TIGHT)
    np.testing.assert_allclose(first.y_end, [2 * np.exp(-1)], atol=1e-7)
    both = m.solve([1, 2], start=first.y_end, schedule={"own": [(1, 1.0)]}, **TIGHT)
    np.testing.assert_allclose(both.y_end, whole.y_end, atol=1e-7)
    before = m.solve([0, 1, 2], schedule={"dose": [(0, 1.0), (1, 1.0)]}, at_events="before", **TIGHT)
    np.testing.assert_allclose(before.y[:, 0], [1, 2 * np.exp(-1), whole.y_end[0]], atol=1e-7)
    back = m.solve([2, 0], start=whole.y_end, schedule={"dose": [(1, -1.0)]}, **TIGHT)
    np.testing.assert_allclose(back.y_end, [2.0], atol=1e-6)


@each(ALL)
def test_bouncing_ball(method):
    def bounce(t, y):
        y[:] = [0.0, -0.8 * y[1]]

    fall = np.sqrt(2 / 9.81)
    ball = lambda t, y: [y[1], -9.81]
    bounces = fall * (1 + 2 * np.cumsum([0, 0.8, 0.64, 0.512]))
    bouncing = Event(bounce, when=lambda t, y: y[0], direction="down")
    s = make(ball, [1.0, 0.0], events={"bounce": bouncing}).solve([0, 2.5], **tight(method))
    np.testing.assert_allclose(s.event_times.bounce, bounces, atol=1e-7)
    # The top of a flight counts in one direction only. The second function ends the solve.
    s = make(ball, [1.0, 0.0], events={"bounce": bouncing, "top": Event(when=lambda t, y: y[1], direction="down", stop=True)}).solve([0.1, 0.5, 2.0], t0=0, **tight(method))
    assert s.stopped and s.event_times.top.size == 1
    np.testing.assert_allclose(s.t_end, 1.8 * fall, atol=1e-7)
    np.testing.assert_allclose(s.y_end, [0.64, 0.0], atol=1e-7)
    assert s.y.shape == (3, 2) and np.isfinite(s.y[:2]).all() and np.isnan(s.y[2]).all()


@each(ALL)
def test_two_events_at_one_instant_and_a_dose(method):
    order = []
    s = make(lambda t, y: -y, [1.0], events={
        "dose": Event(add(0)), "add": Event(lambda t, y: order.append("add") or y + 1, when=lambda t, y: t - 1),
        "double": Event(lambda t, y: order.append("double") or 2 * y, when=lambda t, y: 1 - t)}).solve([1, 2], t0=0, schedule={"dose": [(1.0, 1.0)]}, **tight(method))
    assert order == ["add", "double"]
    assert {name: e.tolist() for name, e in s.event_times.items()} == {"dose": [1.0], "add": [1.0], "double": [1.0]}
    np.testing.assert_allclose(s.y[0], [2 * (np.exp(-1) + 1) + 1], atol=1e-7)  # After all of them.
    np.testing.assert_allclose(s.y_end, [(2 * (np.exp(-1) + 1) + 1) * np.exp(-1)], atol=1e-6)


@each(ALL)
def test_events_of_lotka_volterra_against_scipy(method):
    def f(t, y):
        return [1.5 * y[0] - y[0] * y[1], y[0] * y[1] - 3 * y[1]]

    # One function of the state alone, and one that also depends on the time.
    whens = [lambda t, y: y[0] - 2.5, lambda t, y: y[1] - 1.2 - 0.1 * t]
    for direction, way in ((1, "up"), (-1, "down"), (0, "both")):
        for t0, t1 in ((0.0, 8.0), (8.0, 0.0)):
            for w in whens:
                w.direction = direction
            exact = solve_ivp(f, (t0, t1), [1.0, 1.0], "DOP853", rtol=1e-12, atol=1e-12, events=whens)
            s = make(f, [1.0, 1.0], events={str(i): Event(when=w, direction=way) for i, w in enumerate(whens)}).solve([t0, t1], **tight(method, 1e-7, 1e-7))
            for mine, theirs in zip(s.event_times.values(), exact.t_events):
                np.testing.assert_allclose(mine, theirs, atol=2e-4)


@each([BDF, TRBDF2, Kvaerno3, Kvaerno4, Kvaerno5, KenCarp4, KenCarp5])
def test_keeping_the_jacobian(method):
    # Robertson's reactions: H. H. Robertson (1966).
    def f(t, y):
        a, b, c = 0.04 * y[0], 1e4 * y[1] * y[2], 3e7 * y[1] ** 2
        return [b - a, a - b - c, c]

    def jac(t, y):
        calls.append(t)
        return [[-0.04, 1e4 * y[2], 1e4 * y[1]], [0.04, -1e4 * y[2] - 6e7 * y[1], -1e4 * y[1]], [0, 6e7 * y[1], 0]]

    count, ends = [], []
    for keep in (None, 0, 50):
        calls = []
        s = make(f, [1.0, 0.0, 0.0], jacobian=jac).solve([0, 1e4], solver=method(rtol=1e-7, atol=1e-10, keep_jacobian=keep))
        assert s.stats["jacobians"] == len(calls)
        count.append(len(calls))
        ends.append(s.y_end)
    # An exact one is not kept unless asked for.
    assert count[0] == count[1]
    # Kvaerno3 needs many iterations here, and slow ones ask for a new Jacobian: 172 instead of 159.
    assert count[2] < (1.2 if method is Kvaerno3 else 0.7) * count[1]
    np.testing.assert_allclose(ends[2], ends[1], rtol=1e-4)
    with pytest.raises(ValueError, match="keep_jacobian"):
        make(f, [1.0, 0.0, 0.0]).solve([0, 1], solver=method(keep_jacobian=-1))
