"""Events and switches of a `Model`, against solutions by hand."""
import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
import pytest

from diffeqrust import BDF, Event, KenCarp4, Model, Radau5, Rodas5P, SolveError, Tsit5, add, constraint, integral, safe_where
from diffeqrust.compile import functions, ways
from diffeqrust.solvers import ALL
from tables import TIGHT, each, end, table, tight


def drug(t, y, p):
    absorbed = p.ka * y.gut
    return {"gut": -absorbed, "blood": absorbed + np.where(t < p.stop, p.rate, 0.0) - p.ke * y.blood}


GIVEN = dict(ka=1.5, ke=0.3, rate=2.0, stop=3.3, fraction=0.7, lag=0.25)
DRUG = Model(drug, {"gut": 0.0, "blood": 1.0}, GIVEN, events={"dose": Event(add("gut", fraction=lambda p: p.fraction), delay=lambda p: p.lag)})
DOSES = [(12.0, 5.0), (0.0, 10.0), (6.0, 20.0)]


def drug_by_hand(t, doses, ka, ke, rate, stop, fraction, lag):
    """The sum of what each dose, the infusion and the start give: H. Bateman (1910)."""
    since = [(np.maximum(t - s - lag, 0), t >= s + lag, fraction * a) for s, a in doses]
    gut = 0 * t + sum(there * a * np.exp(-ka * d) for d, there, a in since)
    blood = sum(a * ka / (ka - ke) * (np.exp(-ke * d) - np.exp(-ka * d)) for d, _, a in since)
    end = np.minimum(t, stop)
    return np.column_stack([gut, blood + np.exp(-ke * t) + rate / ke * (np.exp(-ke * (t - end)) - np.exp(-ke * t))])


@each(ALL)
def test_doses_and_an_infusion(method):
    times = np.linspace(0, 20, 41)
    r = DRUG.solve(times, GIVEN, schedule={"dose": DOSES}, **tight(method))
    np.testing.assert_allclose(table(r), drug_by_hand(times, DOSES, **GIVEN), atol=2e-5)
    assert r.event_times["dose"].tolist() == [0.25, 6.25, 12.25] and r.stats["condition_changes"] == 1


def test_another_schedule_and_none_with_the_same_model():
    for doses in ([], [(1.0, 3.0)], DOSES):
        r = DRUG.solve([0, 5, 9], GIVEN, schedule={"dose": doses}, **TIGHT)
        np.testing.assert_allclose(table(r), drug_by_hand(r.t, doses, **GIVEN), atol=1e-6)
    np.testing.assert_allclose(table(DRUG.solve([0, 5, 9], GIVEN, **TIGHT)), drug_by_hand(r.t, [], **GIVEN), atol=1e-6)


def test_before_and_after_an_event():
    p, plan = {**GIVEN, "lag": 0.0, "fraction": 1.0}, {"dose": [(0, 4), (2, 5), (2, 6), (3, 100)]}
    after = DRUG.solve([0, 2, 3], p, schedule=plan, **TIGHT)
    before = DRUG.solve([0, 2, 3], p, schedule=plan, at_events="before", **TIGHT)
    left = 4 * np.exp(-3)
    np.testing.assert_allclose(before.y["gut"], [0, left, (left + 11) * np.exp(-1.5)], atol=1e-7)
    # The dose at the end is left to the next solve.
    np.testing.assert_allclose(after.y["gut"], [4, left + 11, (left + 11) * np.exp(-1.5)], atol=1e-7)
    on = DRUG.solve([3, 4], p, start=end(after), schedule={"dose": [(3, 100)]}, **TIGHT)
    np.testing.assert_allclose(on.y["gut"], np.array([1, np.exp(-1.5)]) * (end(after)[0] + 100), atol=1e-6)


def test_backwards():
    r = Model(lambda t, y, p: [-y.x], {"x": 0.0}, events={"add": Event(lambda t, y, p, amount: [y.x + amount], amount=True)}).solve(
        [2, 1, 0], start=[1.0], schedule={"add": [(1, -1.0)]}, **TIGHT)
    np.testing.assert_allclose(r.y["x"], [1, np.e - 1, (np.e - 1) * np.e], atol=1e-6)


@each(ALL)
def test_bouncing_ball(method):
    ball = Model(lambda t, y, p: {"height": y.speed, "speed": -p.g}, {"height": 1.0, "speed": 0.0}, {"g": 1.0, "kept": 1.0}, events={
        "bounce": Event(lambda t, y, p: {"height": 0.0, "speed": -p.kept * y.speed}, when=lambda t, y, p: y.height, direction="down"),
        "top": Event(lambda t, y, p: {}, when=lambda t, y, p: y.speed, direction="down", stop=True)})
    r = ball.solve([0, 0.1, 5], [9.81, 0.8], **tight(method))
    fall = np.sqrt(2 / 9.81)
    assert r.stopped and r.t.tolist() == [0, 0.1, 5] and np.isnan(table(r)[2]).all() and np.isfinite(table(r)[:2]).all()
    np.testing.assert_allclose([*r.event_times["bounce"], *r.event_times["top"], r.t_end], [fall, 1.8 * fall, 1.8 * fall], atol=1e-7)
    np.testing.assert_allclose(end(r), [0.64, 0], atol=1e-7)


@each(ALL)
def test_switches_in_the_state(method):
    # `x` grows at 2 up to 1, then at 0.5, and `y` starts at the switch: at first nothing says on which side it goes.
    m = Model(lambda t, y, p: {"x": np.where(y.x <= 1, 2.0, 0.5), "y": np.where(y.y > 0, 3.0, 1.0)}, {"x": 0.0, "y": 0.0})
    r = m.solve([0, 0.25, 0.5, 2.5], **tight(method))
    np.testing.assert_allclose(table(r), [[0, 0], [0.5, 0.75], [1, 1.5], [2, 7.5]], atol=1e-7)
    assert r.stats["condition_changes"] == 1


@each([BDF, Rodas5P, Radau5, KenCarp4])
def test_an_event_and_a_switch_at_the_same_instant(method):
    # `x` is set back where it reaches 1. Beyond 1 it would race away, so the switch must end on the old side.
    for limits in ((lambda y: y.x < 1), (lambda y: y.x <= 1), (lambda y: ~(y.x > 1))):
        saw = Model(lambda t, y, p: {"x": np.where(limits(y), 1.0, 1e6)}, {"x": 0.0}, events={
            "reset": Event(lambda t, y, p: {"x": 0.0}, when=lambda t, y, p: y.x - 1, direction="up")})
        r = saw.solve([0, 0.5, 4.25], **tight(method))
        np.testing.assert_allclose(r.y["x"], [0, 0.5, 0.25], atol=1e-6)
        np.testing.assert_allclose(r.event_times["reset"], [1, 2, 3, 4], atol=1e-7)


@each([BDF, Rodas5P, Radau5, KenCarp4])
def test_a_switch_that_depends_on_another(method):
    # The inflow drops at t = 1 from 3 to 1, and `x` grows only while the inflow is above 2, or late.
    def rhs(t, y, p):
        inflow = np.where(t < 1, 3.0, 1.0)
        return {"x": np.where((inflow > 2) | (t > 2), inflow, 0.0)}

    r = Model(rhs, {"x": 0.0}).solve([0, 1, 2, 3], **tight(method))
    np.testing.assert_allclose(r.y["x"], [0, 3, 3, 4], atol=1e-7)


def test_a_dose_across_a_switch():
    # Above 10 the drug leaves at the constant rate 1. The dose jumps over the limit, and no event tells of it.
    m = Model(lambda t, y, p: {"x": np.where(y.x > 10, -1.0, 0.0)}, {"x": 0.0}, events={"dose": Event(lambda t, y, p, a: {"x": y.x + a}, amount=True)})
    r = m.solve([0, 1, 2, 5], schedule={"dose": [(1, 12)]}, **TIGHT)
    np.testing.assert_allclose(r.y["x"], [0, 12, 11, 10], atol=1e-6)


def test_short_pulse_is_not_missed():
    m = Model(lambda t, y, p: {"x": np.where((t > 50) & (t < 50.001), 1000.0, 0.0)}, {"x": 0.0})
    np.testing.assert_allclose(end(m.solve([0, 100], **TIGHT)), [1.0], atol=1e-7)


def test_no_stop_for_safe_where_or_a_maximum():
    m = Model(lambda t, y, p: {"x": np.cos(t), "y": safe_where(y.x > 0, np.sqrt(np.maximum(y.x, 1e-300)), 0.0) + abs(y.x)}, {"x": 0.0, "y": 0.0})
    assert m.solve([0, 10]).stats["condition_changes"] == 0 and m.conditions.formulas == []
    assert safe_where(np.float64(0.0) > 0, np.log(np.float64(1.0)), 7.0) == 7.0
    # A comparison of parameters is the same for the whole solve.
    fixed = Model(lambda t, y, p: {"x": np.where(p.k > 1, 1.0, 2.0)}, {"x": 0.0}, {"k": 1.0})
    assert fixed.conditions.formulas == [] and end(fixed.solve([0, 1], [0.5]))[0] == pytest.approx(2)


def test_an_event_reads_all_values_before_it():
    m = Model(lambda t, y, p: {"a": 0, "b": 0}, {"a": 0.0, "b": 0.0}, events={"swap": Event(lambda t, y, p: {"a": y.b, "b": y.a})})
    assert table(m.solve([0, 1, 2, 3], start=[1, 2], schedule={"swap": [1, 2]})).tolist() == [[1, 2], [2, 1], [1, 2], [1, 2]]


def test_derivatives_that_sensitivities_need():
    m = Model(lambda t, y, p: {"x": np.where(y.x * p.a < t, y.y, p.b), "y": 0.0}, lambda p: {"x": p.a * p.b, "y": 0.0}, {"a": 1.0, "b": 1.0}, events={
        "dose": Event(lambda t, y, p, amount: {"x": y.x + amount * p.b**2 * y.y + t}, delay=lambda p: p.a * p.b, amount=True),
        "cut": Event(lambda t, y, p: {"y": y.x * p.a}, when=lambda t, y, p: y.x**2 - p.b * t)})
    at = (2.0, [3.0, 5.0], [0.5, 7.0])

    def matrix(f, columns, **extra):
        starts, rows = (v.astype(int) for v in f.pattern)
        out = np.zeros((len(f.formulas) and max(rows.max(initial=0) + 1, 1), columns))
        out[rows, np.repeat(np.arange(columns), np.diff(starts))] = f(*at, **extra)
        return out.tolist()

    g, dose, cut = m.conditions, m.changes["dose"], m.changes["cut"]
    assert g(*at).tolist() == [0.5, -5] and g.by_t(*at).tolist() == [1, -7]
    assert matrix(g.by_y, 2) == [[-0.5, 0], [6, 0]] and matrix(g.by_p, 2) == [[-3, 0], [0, -2]]
    assert dose(*at, amount=2).tolist() == [3 + 2 * 49 * 5 + 2, 5] and dose.by_t(*at, amount=2).tolist() == [1, 0]
    assert matrix(dose.by_y, 2, amount=2) == [[1, 98], [0, 1]] and matrix(dose.by_p, 2, amount=2) == [[0, 140]]
    assert matrix(cut.by_y, 2) == [[1, 0], [0.5, 0]] and matrix(cut.by_p, 2) == [[0, 0], [3, 0]]
    assert matrix(m.delays["dose"].by_p, 2) == [[7, 0.5]] and matrix(m.start.by_p, 2) == [[7, 0.5]]
    # The equations on both sides of the switch.
    assert m.f(*at).tolist() == [5, 0] and m.f(1.0, *at[1:]).tolist() == [7, 0]
    assert m.f.by_y.pattern[1].tolist() == [0] and m.f.by_y(*at).tolist() == [1] and m.f.by_y(1.0, *at[1:]).tolist() == [0]


def timed(conditions, change=lambda name, t, y: y, **start):
    """`x` is the time since 0, also back in time, where `way` is -1. It never limits a step, so many of the `conditions` on it are met in the same one."""
    events = {name: Event(lambda t, y, p, name=name: change(name, t, y), when=lambda t, y, p, when=when: when(y.x)) for name, when in conditions.items()}
    return Model(lambda t, y, p: {"x": p.way, **{name: 0.0 for name in start}}, {"x": 0.0, **start}, {"way": 1.0}, events=events)


@each(ALL)
def test_many_events_in_a_step_are_answered_in_their_order(method):
    # Three at the same instant, or within rounding of it: in the order of their numbers. Each answer depends on those before it.
    after = [0.0, 3e-3, 1e-3, 0.0, 2e-3, 1e-16, 0.5]
    m = timed({f"e{i}": lambda x, c=c: x - 0.4 - c for i, c in enumerate(after)}, lambda name, t, y: {"z": 2 * y.z + int(name[1:])}, z=1.0)
    z = 1
    for i in (0, 3, 5, 2, 4, 1, 6):
        z = 2 * z + i
    for way in (1.0, -1.0):
        r = m.solve([0, way], {"way": way}, solver=method(), record=True)
        assert r.y_end.z == z
        np.testing.assert_allclose([r.event_times[f"e{i}"] for i in range(7)], way * (0.4 + np.reshape(after, (7, 1))), atol=1e-12)
        # In a batch, and the derivatives, backwards and forwards.
        np.testing.assert_array_equal(m.solve_many([0, way], {"way": way}, start={"z": [1.0, 2.0]}, solver=method()).y_end.z, [z, z + 2**7])
        np.testing.assert_allclose(r.backward({"z": [0.0, 1.0]}).start["z"], 2**7)
        slopes = m.solve([0, way], {"way": way}, solver=method(), sensitivities=True).sensitivities.y
        np.testing.assert_allclose([slopes.x.way[-1], slopes.z.way[-1]], [way, 0], atol=1e-12)


@each(ALL)
def test_an_event_can_cause_the_next_in_a_step_or_prevent_it(method):
    # The first lifts `x` over the threshold of the second, which is no event, and lets `w` grow to that of the third.
    of = lambda state, c: lambda t, y, p: y[state] - c
    m = Model(lambda t, y, p: {"x": 1.0, "v": 0.0, "w": y.v}, {"x": 0.0, "v": 0.0, "w": 0.0}, events={
        "fourth": Event(when=of("x", 0.42)), "third": Event(when=of("w", 0.5)), "second": Event(when=of("x", 0.405)),
        "first": Event(lambda t, y, p: {"x": y.x + 0.01, "v": 100.0}, when=of("x", 0.4))})
    r = m.solve([0, 1], solver=method())
    for name, times in {"first": [0.4], "second": [], "third": [0.405], "fourth": [0.41]}.items():
        np.testing.assert_allclose(r.event_times[name], times, atol=1e-12)


@each(ALL)
def test_events_in_a_step_whose_functions_are_curved(method):
    conditions = {
        # A straight line through the ends of the step puts the first of these too early, and the second, which comes before it, too late.
        "looks early": (lambda x: np.expm1(20 * (x - 0.2)), [0.2]), "looks late": (lambda x: -np.expm1(-20 * (x - 0.1)), [0.1]),
        # There and back again, with others in between. And one that comes very close to zero.
        "twice": (lambda x: (x - 0.4) * (x - 0.45), [0.4, 0.45]), "between": (lambda x: x - 0.42, [0.42]), "close": (lambda x: (x - 0.43) ** 2 + 1e-12, []),
        "flat": (lambda x: (x - 0.44) ** 3, [0.44]), "after": (lambda x: 0.46 - x, [0.46])}
    for way in (1.0, -1.0):
        r = timed({name: when for name, (when, _) in conditions.items()}).solve([0, way], {"way": way}, solver=method())
        for name, (_, times) in conditions.items():
            np.testing.assert_allclose(r.event_times[name], way * np.array(times), atol=1e-4 if name == "flat" else 1e-12, err_msg=name)


def test_many_threads_with_events():
    one = lambda k: table(DRUG.solve([0, 7, 20], {"stop": 1 + k % 5}, schedule={"dose": DOSES[:k % 4]}, solver=(BDF(), Rodas5P())[k % 2]))
    alone = [one(k) for k in range(20)]
    with ThreadPoolExecutor(8) as pool:
        for k, y in enumerate(pool.map(one, range(200))):
            np.testing.assert_array_equal(y, alone[k % 20])


def test_mistakes_are_explained():
    still = lambda t, y, p: {"x": 0.0}
    for make, message in [
        (lambda: Event(lambda t, y, p: {}, direction="left"), "direction is"), (lambda: Event(lambda t, y, p: {}, stop=True), "need `when`"),
        (lambda: Event(lambda t, y, p, a: {}, when=lambda t, y, p: t, amount=True), "no schedule that could give an amount"),
        (lambda: Model(still, {"x": 0.0}, events={"j": Event(lambda t, y, p: {}, when=lambda t, y, p: y.x > 1)}), "cross zero"),
        (lambda: Model(still, {"x": 0.0}, events={"j": Event(lambda t, y, p: {"q": 1})}), "unknown 'q'"),
        (lambda: DRUG.solve([0, 1], GIVEN, schedule={"meal": []}), "no event 'meal'"), (lambda: DRUG.solve([0, 1], GIVEN, schedule={"dose": [1, 2]}), "amount"),
        (lambda: DRUG.solve([0, 1], GIVEN, schedule={"dose": [(np.nan, 2)]}), "not finite"), (lambda: DRUG.solve([0, 1], GIVEN, at_events="both"), "at_events"),
    ]:
        with pytest.raises((ValueError, TypeError), match=message):
            make()


def test_sides_that_lead_back_to_each_other_do_not_hang():
    with pytest.raises(SolveError, match="too many steps|too small"):
        Model(lambda t, y, p: {"x": np.where(y.x > 0, -1.0, 1.0)}, {"x": 0.5}).solve([0, 2], solver=BDF(max_steps=2000))


def test_what_add_and_event_can_be():
    """The same event, written in all ways."""
    start, p = {"x": 1.0, "part": {"many": np.zeros(2)}}, {"much": 3.0, "part": 0.5, "lag": 1.0}
    still = lambda t, y, p: {"x": 0.0, "part": {"many": 0.0}}
    r = Model(still, start, p, events={
        "open": Event(add("x")), "part": Event(add("x", fraction=0.5)), "fixed": Event(add("x", 2.0)), "own": Event(add("x", lambda p: p.much, lambda p: p.part)),
        "inside": Event(add("part.many[1]")), "place": Event(add(2), delay=1.5), "note": Event(), "function": Event(lambda t, y, p, amount: {"x": y.x * amount}, amount=True),
    }).solve([0, 1, 2, 3, 4, 5, 6, 7], schedule={"open": [(1, 10)], "part": [(2, 10)], "fixed": [3], "own": [4], "inside": [(5, 7)], "place": [(5, 1)], "note": [2.5], "function": [(6, 2)]})
    np.testing.assert_allclose(r.y.x, [1, 11, 16, 18, 19.5, 19.5, 39, 39], rtol=1e-12)
    np.testing.assert_allclose(r.y.part.many[:, 1], [0, 0, 0, 0, 0, 7, 7, 8], rtol=1e-12)
    assert r.event_times.note.tolist() == [2.5] and r.event_times.place.tolist() == [6.5]


def test_an_event_before_the_start_is_an_error():
    for t, times, extra in [([1, 5], [0.5], {}), ([2, 5], [0.5], {"t0": 1.0}), ([5, 1], [6.0], {})]:
        with pytest.raises(ValueError, match="event 'dose' at t = .* is before the start"):
            DRUG.solve(t, {"lag": 0.0}, schedule={"dose": [(s, 1.0) for s in times]}, **extra)
    # The delay counts: this one arrives after the start.
    assert DRUG.solve([1, 5], schedule={"dose": [(0.9, 1.0)]}).event_times.dose.tolist() == [1.15]


def test_mistakes_in_an_event_are_explained():
    make = lambda event: Model(drug, {"gut": 0.0, "blood": 1.0}, GIVEN, events={"e": event})
    for call, message in [
        (lambda: Event(3.0), "add"), (lambda: Event(add("gut"), when=lambda t, y, p: t), "write add"), (lambda: Event(add("gut"), amount=True), "amount=True"),
        (lambda: Event(when=lambda t, y, p: t, delay=1.0), "no delay"), (lambda: make(add("gut")), "is not an `Event`"),
        (lambda: make(Event(add("gutt"))), "adds to 'gutt'"), (lambda: DRUG.solve([0, 1], schedule={"dose": [1.0]}), r"pairs \(time, amount\)"),
        (lambda: make(Event(lambda t, y, p: {})).solve([0, 1], schedule={"e": [(0.5, 1.0)]}), "is a list of times"),
    ]:
        with pytest.raises((ValueError, TypeError), match=message):
            call()


@pytest.mark.parametrize("way", [ways.BySymbols, ways.ByNotes])
def test_many_conditions_searched_at_once(monkeypatch, way):
    """The solver is told what each condition reads. Without that it searches one after another, and must find the same."""
    monkeypatch.setattr(ways, "SMALL", 0 if way is ways.ByNotes else 10**6)
    n, w = 60, np.linspace(1, 2, 60)

    def when(i):
        # Peaks that just reach the threshold or just do not, of one state, of two, and with the time.
        return lambda t, y, p: y[i] + (y[i + 1] if i % 4 == 1 else 0) + (0.1 * np.cos(t) if i % 4 == 2 else 0) - (1 - 1e-4 * (i % 3 - 1)) * p.top

    def model():
        rates = lambda t, y, p: np.concatenate([y[n:], -w**2 * np.sin(y[:n])]) * np.where(y[0] > 0.5, 1.1, 1.0)
        return Model(rates, np.concatenate([np.zeros(n), w]), {"top": 1.0}, events={f"e{i}": Event(when=when(i)) for i in range(n - 1)})

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # It would say so if there were no loops.
        told, untold = model(), model()
    assert isinstance(told.conditions, functions.TracedFunction) == (way is ways.ByNotes)
    starts, rows = (a.tolist() for a in told._condition_reads)
    reads = [rows[a:b] for a, b in zip(starts, starts[1:])]
    assert reads[:5] == [[0], [0], [1, 2], [2, 2 * n], [3]]  # First the switch in the equations.
    untold._condition_reads = None
    for solver in (BDF(rtol=1e-4), Tsit5(rtol=1e-4), Rodas5P(rtol=1e-4), KenCarp4(rtol=1e-4), Radau5(rtol=1e-4)):
        a, b = (m.solve([0, 3, 9], solver=solver) for m in (told, untold))
        np.testing.assert_array_equal(a.y, b.y)
        assert a.stats == b.stats and sum(map(len, a.event_times.values())) > 20
        for name, times in a.event_times.items():
            np.testing.assert_array_equal(times, b.event_times[name])


def test_a_condition_that_reads_many_states_is_not_told():
    m = Model(lambda t, y, p: -y, np.ones(60), events={"all": Event(when=lambda t, y, p: np.sum(y) - 6), "one": Event(when=lambda t, y, p: y[0] - 0.5)})
    assert m._condition_reads is None
    np.testing.assert_allclose([m.solve([0, 5], solver=BDF(rtol=1e-8, atol=1e-10)).event_times[name][0] for name in ("all", "one")], np.log([10, 2]), rtol=1e-6)


def random_model(r):
    """Waves, switches that read each other, an integral or a constraint, and conditions of every kind: many just reach zero, or just do not."""
    n, w, top = 6, r.uniform(1, 4, 6), r.uniform(0.5, 2, 6)
    kinds = [
        lambda i, j, c, t, y, p: y[i % n] - (1 + 1e-3 * c) * top[i % n] * p.one,
        lambda i, j, c, t, y, p: y[i] + y[j] - c,
        lambda i, j, c, t, y, p: np.where(y[i] > y[j], y[i - 1], np.sin(t)) - c,
        lambda i, j, c, t, y, p: y[i] * np.cos(3 * t) + np.maximum(y[j], 0) - c,
        lambda i, j, c, t, y, p: np.sin(5 * t + c) - 0.99,
    ]
    conditions = [partial(kinds[r.integers(5)], *r.integers(0, 2 * n + 1, 2).tolist(), r.uniform(-1, 1)) for _ in range(20)]
    constrained, last = r.random() < 0.5, lambda y: y[2 * n]

    def rhs(t, y, p):
        first = np.where(conditions[0](t, y, p) > 0, 0.2, 0.0)
        second = np.where(conditions[1](t, y, p) + first > 0, 0.1, 0.0)  # A switch that another one turns.
        rates = np.concatenate([w * y[n:2 * n], -w * y[:n]]) + second
        return np.append(rates, constraint(last(y) + last(y) ** 3, y[0] + y[1]) if constrained else -last(y) + first)

    def outputs(t, y, p):  # Here a switch reads an integral, which is a state that the user does not see.
        return [integral(np.where(integral(y[i]) > c, 1.0, y[i])) for i, c in enumerate(0.3 * top[:3] / w[:3])]

    events = {f"e{i}": Event(lambda t, y, p: 0.99 * y if i % 9 == 0 and not constrained else y, when=f, direction=("up", "down", "both")[i % 3]) for i, f in enumerate(conditions[2:])}
    return Model(rhs, np.concatenate([np.zeros(n), top, [0.0]]), {"one": 1.0}, events=events, outputs=outputs)


@pytest.mark.parametrize("way", [ways.BySymbols, ways.ByNotes])
@pytest.mark.parametrize("seed", range(4))
def test_random_conditions_read_what_the_solver_is_told(monkeypatch, way, seed):
    monkeypatch.setattr(ways, "SMALL", 0 if way is ways.ByNotes else 10**6)
    monkeypatch.setattr(ways, "ALIKE", 0)
    r = np.random.default_rng(seed)
    m = random_model(r)
    starts, rows = told = m._condition_reads
    # With NaN in every other place, the compiled function gives the same.
    n, x = len(m._y), r.uniform(0, 1, (1, len(m._inputs)))
    for i, (a, b) in enumerate(zip(starts, starts[1:])):
        other = np.setdiff1d(np.arange(n + 1), rows[int(a):int(b)])
        hidden = x.copy()
        hidden[0, (other + 1) % (n + 1)] = np.nan
        assert m.conditions.code(hidden)[0, i] == m.conditions.code(x)[0, i]
    # And a solver that is not told finds the same events.
    for solver in (BDF(rtol=1e-3), KenCarp4(rtol=1e-4), Radau5(rtol=1e-4), Rodas5P(rtol=1e-3)):
        for end in (6, -6):
            found = []
            for m._condition_reads in (told, None):
                m._ready.__dict__.clear()  # A new solver.
                found.append(m.solve([0, end / 2, end], solver=solver))
            a, b = found
            np.testing.assert_array_equal(table(a), table(b))
            assert a.stats == b.stats and sum(map(len, a.event_times.values())) > 20
            for name, times in a.event_times.items():
                np.testing.assert_array_equal(times, b.event_times[name])
