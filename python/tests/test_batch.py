"""`Model.solve_many` against `Model.solve`, to the last bit."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from diffeqrust import BDF, Event, Experiment, Model, Rodas5P, SolveError, Tsit5, add, constraint, failures, schedules
from diffeqrust.solvers import ALL
from tables import TIGHT, each, end, table
from test_events import DRUG, GIVEN, drug_by_hand

T = [0, 1.25, 7, 20]
DOSES = [[(0.0, 10.0), (6.0, 20.0)], [], [(1.0, 3.0)], [(k, 1.0) for k in range(9)]]
PLANS = [{"dose": doses} for doses in DOSES]


def parameters(count):
    """Other rates and another end of the infusion for each solve."""
    p = np.tile(list(GIVEN.values()), (count, 1))
    p[:, 1] += np.linspace(0, 0.2, count)
    p[:, 3] = 1 + np.arange(count) % 7
    return p


@each(ALL)
@pytest.mark.parametrize("at_events", ["after", "before"])
def test_batch_equals_single_solves(method, at_events):
    p = parameters(12)
    plans = PLANS * 3
    extra = dict(solver=method(), at_events=at_events)
    r = DRUG.solve_many(T, p, schedule=plans, **extra)
    assert table(r).shape == (12, 4, 2) and r.y["blood"].shape == (12, 4) and r.ok.all() and r.error == [None] * 12 and not r.stopped.any()
    for i in range(12):
        one = DRUG.solve(T, p[i], schedule=plans[i], **extra)
        np.testing.assert_array_equal(table(r)[i], table(one))
        np.testing.assert_array_equal(end(r)[i], end(one))
        np.testing.assert_array_equal(r.event_times["dose"][i], one.event_times["dose"])
        assert {k: v[i] for k, v in r.stats.items()} == one.stats and r.t_end[i] == one.t_end


def test_four_at_once_equal_single_solves_but_for_the_rounding():
    """From 64 solves on, Rodas5P takes four systems at once: with doses, switches and a solve that fails."""
    p, plans = parameters(70), (PLANS * 18)[:70]
    p[5, 0] = np.nan
    r = DRUG.solve_many(T, p, schedule=plans, solver=Rodas5P())
    assert np.flatnonzero(~r.ok).tolist() == [5] and "nan" in r.error[5]
    for i in np.flatnonzero(r.ok):
        one = DRUG.solve(T, p[i], schedule=plans[i], solver=Rodas5P())
        np.testing.assert_allclose(table(r)[i], table(one), rtol=1e-7, atol=1e-9)
        np.testing.assert_array_equal(r.event_times["dose"][i], one.event_times["dose"])
        assert r.stats["condition_changes"][i] == one.stats["condition_changes"]


def test_four_at_once_with_times_of_their_own():
    model = Model(lambda t, y, p: {"x": -p.k * y.x}, {"x": 1.0}, {"k": 1.0})
    ends = 1 + np.arange(70) % 7
    sim = model.simulator([Experiment(np.linspace(0, end, 2 + end)) for end in ends], ["k"], solver=Rodas5P(rtol=1e-9, atol=1e-12))
    want = np.concatenate([np.exp(-0.7 * np.linspace(0, end, 2 + end)) for end in ends])
    np.testing.assert_allclose(sim.values([0.7]), want, rtol=1e-7)


@pytest.fixture
def used_memory(monkeypatch):
    """New arrays have old numbers in them, so that one which nobody fills would show."""
    empty = np.empty

    def used(*shape, **options):
        out = empty(*shape, **options)
        out.fill(7)
        return out

    monkeypatch.setattr(np, "empty", used)


# Of three solves in a row, one comes to the end, an event ends the next one at t = 5/9, and the state of the last is infinite at t = 1/3.
GROWS = Model(lambda t, y, p: {"x": p.k * y.x**2, "s": p.s}, {"x": 1.0, "s": 0.0}, {"k": 0.1, "s": 0.0},
              events={"full": Event(lambda t, y, p: {}, when=lambda t, y, p: y.s - 1, stop=True)}, outputs=lambda t, y, p: {"k_x": p.k * y.x})
RATES, GROWN = np.array([[0.1, 0.0], [0.1, 1.8], [3.0, 0.0]]), np.linspace(0, 1, 9)


@pytest.mark.parametrize("method", [BDF, Rodas5P, Tsit5])
@pytest.mark.parametrize("count", [6, 99])  # With and without four at once.
def test_nan_from_where_a_solve_ended(method, count, used_memory):
    kind = np.arange(count) % 3
    r = GROWS.solve_many(GROWN, RATES[kind], solver=method(rtol=1e-8, atol=1e-8))
    assert np.array_equal(r.ok, kind != 2) and np.array_equal(r.stopped, kind == 1)
    came = GROWN <= np.array([1.0, 5 / 9, 1 / 3])[kind][:, None]
    k = RATES[kind, 0][:, None]
    with np.errstate(divide="ignore"):
        x = np.where(came, 1 / (1 - k * GROWN), np.nan)
    # Just before the state is infinite, its error is large.
    np.testing.assert_allclose(r.y.x, x, rtol=1e-5)
    np.testing.assert_allclose(r.outputs.k_x, k * x, rtol=1e-5)


@pytest.mark.parametrize("method", [BDF, Rodas5P])
def test_recorded_solves_that_end_early(method, used_memory):
    solver = method(rtol=1e-8, atol=1e-8)
    r = GROWS.solve_many(GROWN, RATES, solver=solver, record=True)
    plain = GROWS.solve_many(GROWN, RATES, solver=solver)
    np.testing.assert_allclose(r.y.x, plain.y.x, rtol=1e-5)
    assert np.isnan(r.y.x).sum(axis=1).tolist() == [0, 4, 6]
    by_k = r.backward({"x": ~np.isnan(r.y.x) * 1.0}).parameters.k
    came = GROWN[GROWN <= 5 / 9]
    np.testing.assert_allclose(by_k[:2], [(t / (1 - 0.1 * t) ** 2).sum() for t in (GROWN, came)], rtol=1e-5)
    assert np.isnan(by_k[2])


@pytest.mark.parametrize("method, record", [(BDF, False), (Rodas5P, False), (BDF, True)])
def test_a_fault_in_a_batch_gives_no_results(method, record, monkeypatch):
    """Here one solve makes a jump that the model does not have."""
    m = Model(lambda t, y, p: -p.k * y, np.ones(2), {"k": 1.0}, events={"dose": Event(add(0))})
    solve = lambda: m.solve_many([0, 1], {"k": np.linspace(1, 2, 99)}, schedule={"dose": [(0.5, 1.0)]}, solver=method(), record=record)
    before, in_order = solve(), schedules.in_order

    def wrong(*all):
        begin, stops, which, *more = in_order(*all)
        which[50] = 7
        return begin, stops, which, *more

    with monkeypatch.context() as patched:
        patched.setattr(schedules, "in_order", wrong)
        with pytest.raises(SolveError, match="internal error: index out of bounds"):
            solve()
    np.testing.assert_array_equal(solve().y, before.y)


def test_outputs_in_pieces(monkeypatch):
    """Of one solve, or of several at once."""
    p = np.array([[0.1, 0.0], [0.2, 1.8]])
    solve = lambda: GROWS.solve_many(GROWN, p, sensitivities=True)
    whole = solve()
    for rows in (1, 5, 13):
        monkeypatch.setattr("diffeqrust.model._PIECE", rows * len(GROWS._inputs))
        r = solve()
        np.testing.assert_array_equal(r.outputs.k_x, whole.outputs.k_x)
        np.testing.assert_array_equal(r.sensitivities.outputs.k_x.k, whole.sensitivities.outputs.k_x.k)


def test_large_batches_with_derivatives():
    """These go one by one, forwards and backwards."""
    p = parameters(70)
    r = DRUG.solve_many(T, p, solver=Rodas5P(), sensitivities=["ke"], schedule=PLANS[0])
    back = DRUG.solve_many(T, p, solver=Rodas5P(), record=True, schedule=PLANS[0])
    slopes = back.backward({"blood": np.ones_like(back.y.blood)}).parameters.ke
    np.testing.assert_allclose(slopes, r.sensitivities.y.blood.ke.sum(1), rtol=1e-6)


def test_batch_against_the_exact_solution():
    p = parameters(8)
    r = DRUG.solve_many(T, p, schedule=PLANS * 2, **TIGHT)
    for i in range(8):
        np.testing.assert_allclose(table(r)[i], drug_by_hand(np.array(T, float), (DOSES * 2)[i], *p[i]), atol=2e-6)


def test_what_serves_all_solves():
    p = parameters(5)
    want = table(DRUG.solve_many(T, p, schedule=[PLANS[0]] * 5))
    np.testing.assert_array_equal(table(DRUG.solve_many(T, p, schedule=PLANS[0])), want)
    named = {"ke": p[:, 1], "stop": p[:, 3]}
    np.testing.assert_array_equal(table(DRUG.solve_many(T, named, schedule=PLANS[0])), want)
    # One set of parameters, with other starts or schedules.
    y0 = np.array([[0.0, 1.0], [2.0, 3.0], [4.0, 5.0]])
    r = DRUG.solve_many(T, GIVEN, start=y0)
    np.testing.assert_array_equal(table(r)[:, 0], y0)
    np.testing.assert_array_equal(table(r)[2], table(DRUG.solve(T, GIVEN, start=y0[2])))
    assert table(DRUG.solve_many(T, GIVEN, schedule=PLANS)).shape == (4, 4, 2)
    assert table(DRUG.solve_many(T, GIVEN)).shape == (1, 4, 2)


def test_a_failed_solve_leaves_the_others():
    # `x' = x^2` reaches infinity at `1 / x(0)`.
    blow = Model(lambda t, y, p: {"x": p.k * y.x**2}, {"x": 1.0}, {"k": 1.0})
    r = blow.solve_many([0, 0.4, 2], [[0.1], [1.0], [np.nan], [-1.0]])
    assert r.ok.tolist() == [True, False, False, True]
    np.testing.assert_allclose(r.y["x"][[0, 3]], [[1, 1 / 0.96, 1 / 0.8], [1, 1 / 1.4, 1 / 3]], rtol=1e-4)
    np.testing.assert_allclose(r.y["x"][1, :2], [1, 1 / 0.6], rtol=1e-4)
    assert np.isnan(r.y["x"][1, 2]) and 0.99 < r.t_end[1] < 1.01 and "at t = " in r.error[1] and "dx/dt is nan" in r.error[2]


def one_by_one(m, t, p, plans, r, **extra):
    """Every solve of the batch `r` is what `solve` gives alone, also the text of its error."""
    for i, plan in enumerate(plans):
        own = {name: values[i] for name, values in p.items()}
        try:
            one = m.solve(t, own, schedule=plan, **extra)
        except SolveError as e:
            assert r.error[i] == str(e) and not r.ok[i]
            continue
        assert r.ok[i] and r.error[i] is None
        np.testing.assert_array_equal(r.y["x"][i], one.y["x"])
        for name, times in one.event_times.items():
            np.testing.assert_array_equal(r.event_times[name][i], times)


@pytest.mark.parametrize("together", [1, 2**20])
def test_failed_solves_and_schedules_of_their_own(monkeypatch, together):
    """Solves that fail in different ways between others that work, with schedules of any length, shared or not, as lists or arrays."""
    monkeypatch.setattr(failures, "MOST_CHECKED", together)
    m = Model(lambda t, y, p: {"x": np.where(y.x > 2, p.a * y.x**2, p.b * y.x) + np.sqrt(p.c), "z": constraint(y.z, 2 * y.x)}, {"x": 1.0, "z": 2.0}, {"a": 0.0, "b": -1.0, "c": 0.0, "late": 0.0}, events={
        "dose": Event(add("x"), delay=lambda p: p.late), "half": Event(lambda t, y, p: {"x": y.x / 2}), "low": Event(when=lambda t, y, p: y.x - 0.5)})
    p = {"a": [0.0, 1.0, np.nan, 0.0, np.nan, 1.0, 0.0, 0.0], "b": [-1.0] * 8, "c": [0.0, 0.0, 0.0, -1.0, 0.0, 0.0, np.inf, 0.0], "late": [0.0, 0.5, 0.0, 0.0, 0.25, 0.0, 0.0, 1.0]}
    shared = {"dose": [(1.0, 2.0), (0.5, 1.0), (1.0, 3.0)], "half": [1.0]}
    plans = [shared, {"dose": [(0.0, 4.0)]}, {"dose": ((0.5, 5.0),)}, {}, shared, {"half": [0.1, 0.2]}, {"half": []}, {"dose": [(9.0, 1.0), (0.5, 1.0)]}]
    for some in (plans, plans[:7] + [{"dose": np.array([[0.5, 1.0]])}]):
        r = m.solve_many([0, 1, 2], p, schedule=some)
        assert r.ok.tolist() == [True, False, False, False, False, True, False, True]
        one_by_one(m, [0, 1, 2], p, some, r)
    assert "the derivative of dx/dt with respect to x is nan" in r.error[2] and r.error[3].endswith("(at t = 0)\n  dx/dt is nan")


@pytest.mark.parametrize("solver", [BDF(), Rodas5P()])
def test_failed_solves_with_sensitivities(solver):
    # The slope of `sqrt(k)` is infinite at 0, that of `|k|^1.5` only its own.
    m = Model(lambda t, y, p: {"x": p.a * y.x**2 + np.sqrt(p.k) + y.x**1.5}, {"x": 0.0}, {"a": 1.0, "k": 1.0})
    p = {"a": [1.0, np.nan, 1.0], "k": [1.0, 1.0, 0.0]}
    r = m.solve_many([0, 0.1], p, solver=solver, sensitivities=True)
    assert not r.ok[1] and not r.ok[2] and "with respect to k is inf" in r.error[2]
    one_by_one(m, [0, 0.1], p, [{}] * 3, r, solver=solver, sensitivities=True)


def test_the_first_wrong_schedule_is_explained():
    for wrong, message in [([(1.0,)], "pairs"), ([1.0, 2.0], "pairs"), ([(np.nan, 1.0)], "not finite"), ([(-5.0, 1.0)], "'dose' at t = -4.75 is before the start at t = 0"), ([("x", 1.0)], "pairs")]:
        with pytest.raises(ValueError, match=message):
            DRUG.solve_many(T, GIVEN, schedule=[{}, {"dose": wrong}, {"dose": [(-7.0, 2.0)]}])


def test_events_with_a_condition_and_a_stop():
    saw = Model(lambda t, y, p: {"x": p.v}, {"x": 0.0}, {"v": 1.0}, events={
        "reset": Event(lambda t, y, p: {"x": 0.0}, when=lambda t, y, p: y.x - 1, direction="up"),
        "late": Event(lambda t, y, p: {}, when=lambda t, y, p: t * p.v - 3.5, stop=True)})
    r = saw.solve_many([0, 1, 5], {"v": [0.5, 1.0, 2.0]}, **TIGHT)
    assert r.stopped.tolist() == [False, True, True] and r.ok.all()
    for got, want in zip(r.event_times["reset"], [[2, 4], [1, 2, 3], [0.5, 1, 1.5]]):
        np.testing.assert_allclose(got, want, atol=1e-7)
    np.testing.assert_allclose(r.t_end, [5, 3.5, 1.75], atol=1e-7)
    assert np.isnan(r.y["x"][1:, 2]).all() and np.isfinite(r.y["x"][:, :1]).all()


def test_batches_from_many_threads():
    p = parameters(20)
    want = table(DRUG.solve_many(T, p, schedule=PLANS[0]))
    with ThreadPoolExecutor(4) as pool:
        for y in pool.map(lambda _: table(DRUG.solve_many(T, p, schedule=PLANS[0])), range(12)):
            np.testing.assert_array_equal(y, want)


def test_wrong_input_is_explained():
    p = parameters(3)
    for call, message in [
        (lambda: DRUG.solve_many(T, p, start=np.ones((2, 2))), "parameters has 3, start has 2"), (lambda: DRUG.solve_many(T, p, schedule=PLANS), "schedule has 4"),
        (lambda: DRUG.solve_many(T, p[:, :2]), r"shape \(3, 2\)"), (lambda: DRUG.solve_many(T, p[:0]), "parameters has 0"),
        (lambda: DRUG.solve_many(T, {**GIVEN, "ka": [1, 2], "ke": [1, 2, 3]}), "for 2 and 3 solves"),
        (lambda: DRUG.solve(T, GIVEN, schedule=PLANS), "schedule has 4: use solve_many"),
    ]:
        with pytest.raises(ValueError, match=message):
            call()
