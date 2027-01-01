"""`Model.simulator`: experiments and a row of unknown numbers go in, and the plain arrays that a fit needs come out."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from diffeqrust import Event, Experiment, Kvaerno5, Model, add, balance
from diffeqrust.table import read
from tables import TIGHT, by_p, table
from test_events import DOSES, GIVEN
from test_outputs import MODEL
from test_sensitivities import TIMES
from test_shapes import OWN, OWN_START, own_body

DRUG = Model(lambda t, y, p: {"gut": -p.ka * y.gut, "blood": p.ka * y.gut / p.weight - p.ke * y.blood}, {"gut": 0.0, "blood": 0.0},
             {"ka": 1.0, "ke": 0.1, "weight": 1.0, "scale": 2.0}, events={"dose": Event(add("gut"))}, outputs=lambda t, y, p: {"seen": p.scale * y.blood})
# Different times, doses and starts. `ke` differs between the two, `ka` is shared, and only one of them has its own scale.
TWO = [Experiment([1, 4, 12], schedule={"dose": [(0, 50.0)]}, parameters={"weight": 0.5, "ke": "ke_mouse"}, t0=0, name="mouse"),
       Experiment([0, 2], schedule={"dose": [(0, 200.0), (1, 10.0)]}, parameters={"weight": 70.0, "ke": "ke_human", "scale": "scale_human"}, start={"blood": 3.0}, name="human")]
UNKNOWN = ["ke_human", "ka", "scale_human", "ke_mouse"]
X = np.array([np.log10(0.2), 1.3, 1.7, np.log10(0.4)])


def two(**more):
    return DRUG.simulator(TWO, UNKNOWN, ["seen", "gut"], log10=["ke_mouse", "ke_human"], **{**TIGHT, **more})


def by_change(f, x, h=1e-5):
    return np.stack([(f(x + d) - f(x - d)) / (2 * h) for d in h * np.eye(len(x))], axis=-1)


def test_one_experiment_with_outputs_and_a_logarithm():
    sim = MODEL.simulator(Experiment(TIMES, schedule={"dose": DOSES}), ["lag", "ke", "ka"], log10=["ke"], **TIGHT)
    x = np.array([GIVEN["lag"], np.log10(GIVEN["ke"]), GIVEN["ka"]])
    one = MODEL.solve(TIMES, GIVEN, schedule={"dose": DOSES}, sensitivities=True, **TIGHT)
    assert sim.names == ["lag", "ke", "ka"] and sim.values(x).shape == (35,) and sim.jacobian(x).shape == (35, 3)
    np.testing.assert_allclose(sim.values(x), table(one, "outputs").ravel(), atol=1e-6)
    want = by_p(one, "outputs")[..., [5, 1, 0]] * [1, GIVEN["ke"] * np.log(10), 1]
    np.testing.assert_allclose(sim.jacobian(x), want.reshape(35, 3), atol=1e-6)


def test_each_experiment_has_its_own_times_doses_start_and_unknowns():
    sim, given = two(), {"ka": 1.3}
    mouse = DRUG.solve([1, 4, 12], {**given, "weight": 0.5, "ke": 0.4}, schedule=TWO[0].schedule, t0=0, **TIGHT)
    human = DRUG.solve([0, 2], {**given, "weight": 70.0, "ke": 0.2, "scale": 1.7}, schedule=TWO[1].schedule, start={"blood": 3.0}, **TIGHT)
    want = np.concatenate([np.stack([r.outputs.seen, r.y.gut], axis=1).ravel() for r in (mouse, human)])
    np.testing.assert_allclose(sim.values(X), want, rtol=1e-6)
    assert sim.names == UNKNOWN and sim.errors == [None, None]
    assert sim.index.experiment.tolist() == ["mouse"] * 6 + ["human"] * 4
    assert sim.index.time.tolist() == [1, 1, 4, 4, 12, 12, 0, 0, 2, 2] and sim.index.name.tolist() == ["seen", "gut"] * 5


def test_the_four_kinds_of_derivatives_agree():
    sim, rng = two(), np.random.default_rng(1)
    j, v, w = sim.jacobian(X), rng.normal(size=4), rng.normal(size=10)
    np.testing.assert_allclose(j, by_change(sim.values, X), atol=2e-5)
    assert not j[:6, [0, 2]].any() and not j[6:, 3].any()  # What an experiment does not have is exactly zero.
    np.testing.assert_allclose(sim.forward(X, v), j @ v, atol=1e-5)
    np.testing.assert_allclose(sim.backward(X, w), w @ j, rtol=1e-5)


@pytest.mark.parametrize("gradient", ["forward", "backward"])
@pytest.mark.parametrize("solver", [TIGHT["solver"], Kvaerno5(rtol=1e-8, atol=1e-8)], ids=["BDF", "Kvaerno5"])
def test_value_and_gradient(gradient, solver):
    sim = two(gradient=gradient, solver=solver)
    loss = lambda values: (np.sum((values - 1) ** 2), 2 * (values - 1))
    value, slope = sim.value_and_gradient(X, loss)
    np.testing.assert_allclose(value, loss(sim.values(X))[0], rtol=1e-6)
    np.testing.assert_allclose(slope, by_change(lambda x: loss(sim.values(x))[0], X, 1e-4), rtol=1e-4)


def test_a_dose_that_turns_a_switch_through_a_balance():
    # Its time does not move here, so the way back exists, although `solve(..., record=True)` has none.
    m = Model(lambda t, y, p: {"a": -p.k * y.a + np.where(y.b > 2, -1.0, 0.0), "b": balance(y.b, p.c * y.a)}, {"a": 1.0, "b": 1.0}, {"k": 0.3, "c": 1.0}, events={"dose": Event(add("a"))})
    e = Experiment([0, 2, 4], schedule={"dose": [(1.0, 3.0)]})
    sums = lambda v: (v.sum(), np.ones(6))
    (_, one), (_, other) = (m.simulator([e], ["k", "c"], gradient=g, **TIGHT).value_and_gradient([0.3, 1.0], sums) for g in ("forward", "backward"))
    np.testing.assert_allclose(one, other, rtol=1e-5)


def test_unknowns_that_never_meet_share_a_column(monkeypatch):
    seen, own = [], Model._run
    monkeypatch.setattr(Model, "_run", lambda self, task, wanted, *a: seen.append(wanted.count) or own(self, task, wanted, *a))
    two().jacobian(X)
    assert seen == [3]  # For four unknowns: the one of the mouse shares.


def test_arrays_and_states_instead_of_outputs():
    m = Model(own_body, start=OWN_START, parameters=OWN)
    sim = m.simulator([Experiment([0, 1, 3])], ["liver.d", "q"], log10=True, **TIGHT)  # The rest is as in the model.
    x = np.log10([0.4, 0.4, 0.4, 0.8])
    assert sim.names == ["liver.d[0]", "liver.d[1]", "liver.d[2]", "q"]
    np.testing.assert_allclose(sim.values(x), table(m.solve([0, 1, 3], **TIGHT)).ravel(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(sim.jacobian(x), by_change(sim.values, x, 1e-4), atol=1e-4)
    # One number of an array, a part of the state, and parameters that are one array.
    some = m.simulator([Experiment([0, 1, 3])], ["liver.d[1]"], "liver", log10=True, **TIGHT)
    assert some.index.name[:4].tolist() == ["liver.drug", "liver.layers[0]", "liver.layers[1]", "liver.layers[2]"]
    np.testing.assert_allclose(some.jacobian(x[1:2])[:, 0], sim.jacobian(x)[np.char.startswith(sim.index.name.astype(str), "liver"), 1], atol=1e-6)
    grid = Model(lambda t, y, p: -p * y, start=np.ones((2, 2)), parameters=np.array([[1.0, 2.0], [3.0, 4.0]]))
    np.testing.assert_allclose(grid.simulator([Experiment([0, 1])], ["[0, 1]"], **TIGHT).jacobian([2.0])[4:, 0], [0, -np.exp(-2), 0, 0], atol=1e-8)


def test_a_failed_solve_is_nan_and_says_why():
    blow = Model(lambda t, y, p: {"x": p.k * y.x**2}, {"x": 1.0}, {"k": 1.0})
    for gradient in ("forward", "backward"):
        sim = blow.simulator([Experiment([0, 0.4, 2]), Experiment([0, 0.5])], ["k"], gradient=gradient)
        assert np.isnan(sim.values([1.0])).tolist() == [False, False, True, False, False] and np.isnan(sim.jacobian([1.0])[2])
        assert sim.errors[0] and sim.errors[1] is None
        assert np.isnan(sim.value_and_gradient([1.0], lambda v: (v.sum(), np.ones(5)))[1]).all()
        assert np.isfinite(sim.values([0.1])).all() and sim.errors == [None, None]


def population():
    """Experiments with one, seven and two times. Each has its own `ke`, and all share `ka`. One does not use `scale`, and the unknowns are not in order."""
    more = [{"ke": "ke_0", "scale": 3.0}, {"ke": "ke_1"}, {"ke": "ke_2"}]
    each = [Experiment(t, schedule={"dose": [(0, 50.0)]}, parameters=p, t0=0) for t, p in zip(([3.0], np.linspace(0, 6, 7), [1.0, 2.0]), more)]
    return lambda **options: DRUG.simulator(each, ["ke_2", "scale", "ke_0", "ka", "ke_1"], **options)


@pytest.mark.parametrize("observe", [None, ["gut", "seen"], "blood"])
def test_the_gradient_is_the_jacobian_times_the_weights(observe):
    sim, x = population()(observe=observe, log10=["ke_0", "ka"], **TIGHT), np.array([0.3, 1.5, -0.5, 0.1, 0.2])
    w = np.random.default_rng(1).normal(size=len(sim.values(x)))
    np.testing.assert_allclose(sim.value_and_gradient(x, lambda v: (w @ v, w))[1], w @ sim.jacobian(x), rtol=1e-12)
    np.testing.assert_allclose(sim.jacobian(x), by_change(sim.values, x), atol=2e-5)


def test_short_experiments_get_no_rows_for_the_times_of_a_long_one(monkeypatch):
    seen, own = [], DRUG.outputs.code
    monkeypatch.setattr(DRUG.outputs, "code", lambda x: seen.append(len(x)) or own(x))
    population()().value_and_gradient(np.ones(5), lambda v: (v.sum(), np.ones_like(v)))
    assert seen == [1 + 7 + 2]


@pytest.mark.parametrize("gradient", ["forward", "backward"])
def test_a_missing_number_spoils_only_the_unknowns_of_its_experiment(gradient):
    sim, data = population()(gradient=gradient), np.ones(10)
    data[0] = np.nan  # The only measurement of the first experiment, which has `ke_0` and `ka`.
    value, slope = sim.value_and_gradient(np.ones(5), lambda v: (np.sum((v - data) ** 2), 2 * (v - data)))
    assert np.isnan(value) and np.isnan(slope).tolist() == [False, False, True, True, False]


def test_several_threads_use_one_simulator():
    sim = two()
    xs = [X + 0.01 * k for k in range(16)]
    with ThreadPoolExecutor(4) as pool:
        found = list(pool.map(sim.jacobian, xs))
    for x, j in zip(xs, found):
        np.testing.assert_array_equal(j, sim.jacobian(x))


def test_mistakes_are_explained():
    one = lambda unknown=("ke",), e=Experiment([0, 1]), **more: DRUG.simulator([e], list(unknown), **more)
    for call, message in [
        (lambda: one(["kx"]), "nothing uses the unknown 'kx'"),
        (lambda: one(["ke", "ke"]), "occurs twice"),
        (lambda: one(["ka"], Experiment([0, 1], parameters={"ke": "ke_x"})), "experiment 0 names 'ke_x', which is not unknown"),
        (lambda: one(["ke"], Experiment([0, 1], parameters={"ke": 0.3})), "every experiment has a number for it"),
        (lambda: one(e=Experiment([0, 1], parameters={"kx": 1.0})), "no parameter 'kx'"),
        (lambda: one(e=Experiment([0, 1], parameters={"ka": [1.0, 2.0]})), "experiment 0 has several values"),
        (lambda: one(e=Experiment([0, 1], start={"gut": [1.0, 2.0]})), "experiment 0 has several starts"),
        (lambda: one(log10=["ka"]), "log10 names 'ka'"),
        (lambda: one(observe=["brain"]), "observe names 'brain'"),
        (lambda: one(gradient="sideways"), "'forward' or 'backward'"),
        (lambda: one().values([1.0, 2.0]), r"shape \(2,\) for 1 unknown"),
        (lambda: one().backward([1.0], [1.0]), r"there are 2 values"),
        (lambda: DRUG.simulator([], ["ke"]), "needs a list of Experiment"),
    ]:
        with pytest.raises((ValueError, TypeError), match=message):
            call()


# From a table of data.

ROWS = {"id": ["b", "a", "a", "a", "b", "a", "b"], "time": [0.0, 1.0, 0.0, 4.0, 2.0, 2.0, 2.0], "dose": [5.0, np.nan, 10.0, 0.0, np.nan, 20.0, np.nan]}


@pytest.mark.parametrize("kind", ["dictionary", "pandas"])
def test_a_table_of_doses_and_measurements(kind):
    frame = ROWS if kind == "dictionary" else pytest.importorskip("pandas").DataFrame(ROWS)
    b, a = read(frame, experiment="id", time="time", amount="dose", to="dose")
    assert (b.name, b.t.tolist(), b.schedule, b.t0) == ("b", [2.0], {"dose": [(0.0, 5.0)]}, 0.0)  # Measured twice at 2.
    assert (a.name, a.t.tolist(), a.schedule, a.t0) == ("a", [1.0, 4.0], {"dose": [(0.0, 10.0), (2.0, 20.0)]}, 0.0)
    sim = DRUG.simulator([b, a], ["ke"])
    assert sim.index.experiment.tolist() == ["b", "a", "a"] and np.isfinite(sim.values([0.1])).all()


def test_mistakes_in_a_table():
    for change, options, message in [
        ({}, {"amount": "dose"}, "name both"),
        ({"time": [np.nan] * 7}, {}, "no time"),
        ({"dose": [5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]}, {"amount": "dose", "to": "dose"}, "'b' has no measurement"),
    ]:
        with pytest.raises(ValueError, match=message):
            read({**ROWS, **change}, "id", "time", **options)
