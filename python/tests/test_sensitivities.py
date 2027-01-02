"""`Model.solve(..., sensitivities=...)`: the derivatives by the parameters, against exact solutions and small changes."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from scipy.optimize import brentq

from diffeqrust import Event, Model, Radau5, Rodas5P, SolveError, Tsit5, add
from diffeqrust.solvers import ALL
from tables import TIGHT, by_p, each, end, table
from test_events import DOSES, DRUG, GIVEN, drug_by_hand
from test_model import BOEHM, boehm
from test_shapes import OWN, OWN_START, own_body


def changes(exact, p, relative=1e-5):
    """The derivatives of `exact(p)` by each parameter, the last axis, by differences of fourth order."""
    p = np.asarray(p, float)
    out = []
    for j in range(p.size):
        h = relative * max(abs(p[j]), 0.1) * np.eye(p.size)[j]
        out.append((8 * (exact(p + h) - exact(p - h)) - (exact(p + 2 * h) - exact(p - 2 * h))) / (12 * h[j]))
    return np.stack(out, axis=-1)


P = np.array(list(GIVEN.values()))
TIMES = np.array([0.0, 0.1, 1.0, 3.0, 4.0, 8.0, 14.0])


def test_doses_with_a_delay_and_an_infusion_that_ends():
    r = DRUG.solve(TIMES, GIVEN, schedule={"dose": DOSES}, sensitivities=True, **TIGHT)
    exact = changes(lambda p: drug_by_hand(TIMES, DOSES, *p), P)
    np.testing.assert_allclose(table(r), drug_by_hand(TIMES, DOSES, *P), atol=1e-6)
    np.testing.assert_allclose(by_p(r), exact, atol=2e-6)
    np.testing.assert_array_equal(r.sensitivities.y["blood"]["lag"], by_p(r)[:, 1, 5])
    # Some of them. They come in the order of the model.
    some = DRUG.solve(TIMES, GIVEN, schedule={"dose": DOSES}, sensitivities=["stop", "ke"], **TIGHT)
    np.testing.assert_allclose(by_p(some), exact[:, :, [1, 3]], atol=2e-6)
    np.testing.assert_array_equal(some.sensitivities.y["gut"]["ke"], by_p(some)[:, 0, 0])


def test_two_doses_at_the_very_moment_the_infusion_ends():
    p = [1.5, 0.3, 2.0, 3.0, 0.7, 0.0]
    doses = [(3.0, 5.0), (3.0, 7.0)]
    r = DRUG.solve([0, 2.5, 5], p, schedule={"dose": doses}, sensitivities=True, **TIGHT)
    np.testing.assert_allclose(by_p(r), changes(lambda q: drug_by_hand(np.array([0, 2.5, 5]), doses, *q), p), atol=2e-6)


def test_events_at_one_instant_with_their_own_delays():
    m = Model(lambda t, y, p: {"x": -p.k * y.x}, lambda p: {"x": p.a}, {"k": 1.0, "a": 1.0, "b": 1.0}, events={
        "first": Event(lambda t, y, p, amount: {"x": y.x + amount * p.k}, delay=lambda p: p.a, amount=True),
        "second": Event(add("x"), delay=lambda p: p.b)})
    p, times = [0.4, 0.5, 0.5], np.array([0.0, 0.2, 2.0])

    def exact(q):
        k, a, b = q
        late = lambda amount, at: np.where(times > at, amount * np.exp(-k * (times - at)), 0)
        return a * np.exp(-k * times) + late(3 * k, 0.5 + a) + late(2.0, 0.5 + b)

    r = m.solve(times, p, schedule={"first": [(0.5, 3.0)], "second": [(0.5, 2.0)]}, sensitivities=True, **TIGHT)
    np.testing.assert_allclose(r.y["x"], exact(p), atol=1e-7)
    np.testing.assert_allclose(by_p(r)[:, 0], changes(exact, p), atol=1e-7)


def test_a_dose_at_the_start_whose_delay_is_zero():
    p = np.array([1.5, 0.3, 2.0, 3.3, 0.7, 0.0])
    r = DRUG.solve(TIMES, p, schedule={"dose": [(0.0, 10.0)]}, sensitivities=True, **TIGHT)
    exact = lambda q: drug_by_hand(TIMES, [(0.0, 10.0)], *q)
    np.testing.assert_allclose(by_p(r)[1:, :, :5], changes(exact, p)[1:, :, :5], atol=2e-6)
    # The delay can only grow, so its derivative is the one for that.
    h = 1e-5 * np.eye(6)[5]
    np.testing.assert_allclose(by_p(r)[1:, :, 5], ((4 * exact(p + h) - exact(p + 2 * h) - 3 * exact(p)) / 2e-5)[1:], atol=1e-5)


# `x` falls, and each time it meets a line that rises, it is lifted, by an amount that depends on everything.
LIFT = Model(lambda t, y, p: {"x": -p.k * y.x}, {"x": 2.0}, {"k": 1.0, "low": 1.0, "rise": 1.0, "b": 1.0, "d": 1.0, "e": 1.0}, events={
    "lift": Event(lambda t, y, p: {"x": p.b * y.x + p.d + p.e * t}, when=lambda t, y, p: y.x - p.low - p.rise * t, direction="down")})
LIFTED = np.array([0.9, 0.5, 0.05, 1.5, 0.8, 0.1])


def lifted_by_hand(times, k, low, rise, b, d, e):
    out = []
    for end in times:
        t, x = 0.0, 2.0
        while True:
            gap = lambda s: x * np.exp(-k * (s - t)) - low - rise * s
            if gap(end) > 0:
                break
            hit = brentq(gap, t, end, xtol=1e-15, rtol=1e-14)
            x, t = b * (low + rise * hit) + d + e * hit, hit
        out.append(x * np.exp(-k * (end - t)))
    return np.array(out)


def test_events_that_the_state_causes():
    times = np.array([0.0, 1.0, 2.5, 6.0])
    r = LIFT.solve(times, LIFTED, sensitivities=True, **TIGHT)
    assert len(r.event_times["lift"]) >= 3
    np.testing.assert_allclose(r.y["x"], lifted_by_hand(times, *LIFTED), atol=1e-6)
    np.testing.assert_allclose(by_p(r)[:, 0], changes(lambda p: lifted_by_hand(times, *p), LIFTED, 1e-4), atol=1e-5)


def test_a_switch_that_the_state_causes():
    # Fast above `limit`, slow below.
    m = Model(lambda t, y, p: {"x": -np.where(y.x > p.limit, p.fast, p.slow)}, {"x": 3.0}, {"limit": 1.0, "fast": 1.0, "slow": 1.0})
    p, times = [1.0, 2.0, 0.5], np.array([0.0, 0.5, 2.0])
    exact = lambda q: np.where(3 - q[1] * times > q[0], 3 - q[1] * times, q[0] - q[2] * (times - (3 - q[0]) / q[1]))
    r = m.solve(times, p, sensitivities=True, **TIGHT)
    assert r.stats["condition_changes"] == 1
    np.testing.assert_allclose(by_p(r)[:, 0], changes(exact, p), atol=1e-7)


def test_boehm_against_small_changes():
    p, times = np.array(list(boehm.PARAMETERS.values())), [0, 5, 60, 240]
    r = BOEHM.solve(times, p, sensitivities=True, **TIGHT)
    # Per relative change of each parameter, as their sizes differ by 10 decades.
    one = lambda q: table(BOEHM.solve(times, p * q, solver=Radau5(rtol=1e-12, atol=1e-11)))
    np.testing.assert_allclose(by_p(r) * p, changes(one, np.ones(7), 1e-3), atol=2e-4)


def test_arrays_and_parts():
    m = Model(own_body, start=OWN_START, parameters=OWN)
    r = m.solve([0, 1, 3], sensitivities=["liver.d", "q"], **TIGHT)
    s = r.sensitivities.y
    assert s["liver"]["layers"]["liver"]["d"].shape == (3, 3, 3) and s["blood"]["liver"]["d"].shape == (3, 3)
    # Only what was asked for.
    assert list(s) == ["blood", "gut", "liver"] and list(s["blood"]) == ["q", "liver"] and list(s["blood"]["liver"]) == ["d"]
    row = np.array([0.8, 1.5, 0.3, 0.2, 0.1, 0.5, 0.4, 0.4, 0.4])
    exact = changes(lambda q: table(m.solve([0, 1, 3], q, solver=Radau5(rtol=1e-12, atol=1e-12))), row, 1e-3)
    np.testing.assert_allclose(by_p(r), exact[:, :, [0, 6, 7, 8]], atol=1e-6)
    np.testing.assert_allclose(s["liver"]["layers"]["liver"]["d"], exact[:, 6:9, 6:9], atol=1e-6)
    # Without names, there is one array: times x state x parameters.
    grid = Model(lambda t, y, p: -p * y, start=np.ones((2, 2)), parameters=np.array([[1.0, 2.0], [3.0, 4.0]]))
    r = grid.solve([0, 1], sensitivities=True, **TIGHT)
    np.testing.assert_allclose(r.sensitivities.y[1].reshape(4, 4), np.diag(-np.exp(-np.arange(1.0, 5))), atol=1e-7)
    assert r.sensitivities.y.shape == (2, 2, 2, 2, 2)


def test_batch_equals_single_solves():
    p = np.tile(P, (9, 1))
    p[:, 1] += np.linspace(0, 0.2, 9)
    plans = [DOSES if i % 2 else [(0.0, 3.0)] for i in range(9)]
    for at_events in ("after", "before"):
        extra = dict(sensitivities=["ke", "lag", "stop"], at_events=at_events)
        r = DRUG.solve_many(TIMES, p, schedule=[{"dose": plan} for plan in plans], **extra)
        assert r.ok.all() and by_p(r).shape == (9, 7, 2, 3) and table(r).shape == (9, 7, 2) and end(r).shape == (9, 2)
        with ThreadPoolExecutor(3) as pool:
            for i, one in enumerate(pool.map(lambda i: DRUG.solve(TIMES, p[i], schedule={"dose": plans[i]}, **extra), range(9))):
                np.testing.assert_array_equal(table(r)[i], table(one))
                np.testing.assert_array_equal(by_p(r)[i], by_p(one))
        np.testing.assert_array_equal(r.sensitivities.y["blood"]["lag"], by_p(r)[:, :, 1, 2])


@each(ALL)
def test_a_solve_with_them_leaves_the_next_one_alone(method):
    alone = DRUG.solve(TIMES, P, schedule={"dose": DOSES}, solver=method())
    DRUG.solve(TIMES, P, schedule={"dose": DOSES}, sensitivities=True)
    again = DRUG.solve(TIMES, P, schedule={"dose": DOSES}, solver=method())
    np.testing.assert_array_equal(table(again), table(alone))
    assert again.sensitivities is None and again.stats == alone.stats


def test_before_a_jump_and_a_given_start():
    p = [1.5, 0.3, 0.0, 3.3, 0.7, 0.0]
    r = DRUG.solve([0, 2, 3], p, start=[1.0, 0.0], schedule={"dose": [(0, 4.0), (2, 5.0)]}, at_events="before", sensitivities="fraction", **TIGHT)
    np.testing.assert_allclose(r.sensitivities.y["gut"]["fraction"], [0, 4 * np.exp(-3), (4 * np.exp(-3) + 5) * np.exp(-1.5)], atol=1e-7)


def test_mistakes_are_explained():
    touch = Model(lambda t, y, p: {"x": 1.0}, {"x": 0.0}, {"a": 1.0}, events={"j": Event(lambda t, y, p: {"x": y.x}, when=lambda t, y, p: (y.x - p.a)**3)})
    own = Model(own_body, start=OWN_START, parameters=OWN)
    root = Model(lambda t, y, p: {"x": -y.x}, lambda p: {"x": np.sqrt(p.a)}, {"a": 1.0})
    for call, message in [
        (lambda: DRUG.solve([0, 1], P, sensitivities=["kx"]), "sensitivities names 'kx'"),
        (lambda: own.solve([0, 1], sensitivities=["q", "gut.d[1]"]), "ask for all of 'gut.d'"),
        (lambda: touch.solve([0, 2], [1.0], sensitivities=True), "only touches zero"),
        (lambda: root.solve([0, 2], [0.0], sensitivities=True), "the derivative of x by a is inf"),
    ]:
        with pytest.raises((ValueError, SolveError), match=message):
            call()


@pytest.mark.parametrize("solver", [Radau5, Rodas5P, Tsit5])
def test_parameters_without_an_effect(solver):
    """Alone, and as more columns than the solver takes at a time. The library must not write where there are no entries."""
    usual = {"k": 0.7, **{f"idle{i}": 1.0 + i for i in range(9)}}
    model = Model(lambda t, y, p: {"a": -p.k * y.a, "b": p.k * y.a - 0.1 * y.b}, {"a": 2.0, "b": 0.0}, usual)
    r = model.solve([0.0, 1.5], solver=solver(rtol=1e-9, atol=1e-11), sensitivities=["idle3"])
    np.testing.assert_array_equal(r.sensitivities.y["a"]["idle3"], 0.0)
    r = model.solve([0.0, 1.5], solver=solver(rtol=1e-9, atol=1e-11), sensitivities=list(usual))
    np.testing.assert_allclose(r.sensitivities.y["a"]["k"][-1], -3.0 * np.exp(-1.05), rtol=1e-6)
    np.testing.assert_array_equal(r.sensitivities.y["b"]["idle8"], 0.0)
