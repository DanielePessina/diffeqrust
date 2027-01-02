"""`Model.simulator`: experiments and a row of unknown numbers go in, and the plain arrays that a fit needs come out."""
import os
import subprocess
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from diffeqrust import BDF, Event, Experiment, Kvaerno5, Model, Radau5, Tsit5, _core, add, constraint, simulator
from diffeqrust.shape import inside
from diffeqrust.solvers import ALL
from diffeqrust.table import read
from tables import TIGHT, by_p, each, table, tight
from test_backward import MODELS, every_model, skip_what_it_cannot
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


def test_a_dose_that_turns_a_switch_through_a_constraint():
    # Its time does not move here, so the way back exists, although `solve(..., record=True)` has none.
    m = Model(lambda t, y, p: {"a": -p.k * y.a + np.where(y.b > 2, -1.0, 0.0), "b": constraint(y.b, p.c * y.a)}, {"a": 1.0, "b": 1.0}, {"k": 0.3, "c": 1.0}, events={"dose": Event(add("a"))})
    e = Experiment([0, 2, 4], schedule={"dose": [(1.0, 3.0)]})
    sums = lambda v: (v.sum(), np.ones(6))
    (_, one), (_, other) = (m.simulator([e], ["k", "c"], gradient=g, **TIGHT).value_and_gradient([0.3, 1.0], sums) for g in ("forward", "backward"))
    np.testing.assert_allclose(one, other, rtol=1e-5)


def test_unknowns_that_never_meet_share_a_column(monkeypatch):
    seen, own = [], Model._run
    monkeypatch.setattr(Model, "_run", lambda self, task, wanted, *a: seen.append(wanted.count) or own(self, task, wanted, *a))
    two().jacobian(X)
    assert seen == [3]  # For four unknowns: the one of the mouse shares.


# Few solves with many columns: each solve is made several times.

RING = Model(lambda t, y, p: -p.k * y * y + p.k * np.roll(y, 1), np.linspace(0.5, 1.5, 60), {"k": np.linspace(0.5, 2.0, 60), "scale": 2.0, "x": 1.0},
             events={"dose": Event(add(0))}, outputs=lambda t, y, p: {"y": p.scale * y[:7]})
# The first has a dose, the second fewer times and a number of its own.
RINGS = [Experiment([0, 1, 3], schedule={"dose": [(0.5, 2.0)]}, parameters={"x": 0.0}), Experiment([0, 2], parameters={"k": np.linspace(1.0, 2.0, 60)})]
ALL_K = ["scale", *(f"k[{i}]" for i in range(60))]


def ring(experiments=RINGS[:1], **more):
    sim = RING.simulator(experiments, ALL_K, **{**TIGHT, **more})
    return sim, np.append(2.0, np.linspace(0.5, 2.0, 60))


@pytest.mark.parametrize("experiments", [RINGS[:1], RINGS], ids=["one", "two"])
def test_a_jacobian_in_parts_is_that_of_one_solve(experiments, monkeypatch):
    sim, x = ring(experiments)
    monkeypatch.setattr(simulator, "JOBS", 1)
    whole, _ = ring(experiments)
    assert (sim._parts, whole._parts) == (2, 1)
    np.testing.assert_allclose(sim.jacobian(x), whole.jacobian(x), atol=1e-6)
    np.testing.assert_allclose(sim._values_and_jacobian(x)[0], sim.values(x), atol=1e-6)
    assert sim.errors == [None] * len(experiments)


def test_the_values_of_parts_are_as_exact_as_those_of_values():
    sim, x = ring(RINGS, solver=BDF(rtol=1e-4, atol=1e-6))
    exact = ring(RINGS)[0].values(x)
    off = [np.abs(v - exact).max() for v in (sim._values_and_jacobian(x)[0], sim.values(x))]
    assert off[0] < off[1]


def test_solves_are_made_in_parts_only_where_there_are_few_with_many_columns():
    parts = lambda count, unknown: RING.simulator([Experiment([0, 1])] * count, ALL_K[:unknown])._parts
    # `scale` is only for the outputs, and costs no column.
    assert [parts(1, 1), parts(1, 41), parts(1, 42), parts(4, 61), parts(5, 61), parts(100, 61)] == [1, 1, 2, 2, 1, 1]
    # Nor where the state costs as much as many columns.
    small = Model(lambda t, y, p: -np.array([p.k[:30].sum(), p.k[30:].sum()]) * y, [1.0, 2.0], {"k": np.ones(60)})
    assert RING.simulator(RINGS, ALL_K, solver=Tsit5())._parts == small.simulator(Experiment([0, 1]), "k")._parts == 1


def test_the_parts_of_a_failed_solve(monkeypatch):
    sim, x = ring(solver=BDF(rtol=1e-8, atol=1e-8, max_steps=25))
    values, jacobian = sim._values_and_jacobian(x)
    assert "too many steps" in sim.errors[0] and len(sim.errors) == 1
    # The same times are missing in all parts, and those before have numbers.
    gone = np.isnan(values)
    assert gone[-7:].all() and not gone[:7].any() and (np.isnan(jacobian[:, 1:]) == gone[:, None]).all()


def test_the_number_of_threads_does_not_change_a_digit():
    code = "import test_simulator as t; sim, x = t.ring(t.RINGS); v, j = sim._values_and_jacobian(x); print(v.tobytes().hex(), j.tobytes().hex())"
    one, eight = (subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).parent, env={**os.environ, "DIFFEQRUST_THREADS": n}, capture_output=True, text=True, check=True).stdout for n in ("1", "8"))
    assert one == eight and len(one) > 1000


# `gradient="auto"`, the default, goes backward for many unknown numbers.

CHAIN = Model(lambda t, y, p: -p.k * y + p.k * np.roll(y, 1), np.arange(1.0, 33.0), {"k": np.linspace(0.5, 2.0, 32), "scale": 1.0, "own": 0.1},
              outputs=lambda t, y, p: {"y": p.scale * y + p.own * y[0]})
sums = lambda values: (np.sum(values**2) / 2, values)


@pytest.fixture
def runs(monkeypatch):
    """Whether each call of the solver was recorded."""
    seen, own = [], Model._run
    monkeypatch.setattr(Model, "_run", lambda self, task, wanted, record=False: seen.append(record) or own(self, task, wanted, record))
    return seen


def chain(count, more=(), **options):
    unknown = [f"k[{i}]" for i in range(count)] + list(more)
    sim = CHAIN.simulator([Experiment([0, 1, 3])], unknown, **{"solver": BDF(rtol=1e-7, atol=1e-9), "gradient": "auto", **options})
    return sim, sim._fixed[0][[list(CHAIN._parameters).index(name) for name in unknown]]


def test_auto_goes_backward_for_many_sensitivities_of_one_solve(runs):
    for solver, most in ((BDF(), 24), (Kvaerno5(), 16), (Radau5(), 16)):
        for count, more, back in [(most, (), False), (most, ("scale", "own"), False), (most + 1, (), True)]:  # The outputs alone use the other two.
            sim, x = chain(count, more, solver=solver)
            sim.value_and_gradient(x, sums)
            assert runs.pop() == back and not runs
    sim, x = chain(32, solver=Tsit5(rtol=1e-6))  # Later with an explicit method.
    sim.value_and_gradient(x, sums)
    assert not runs.pop()
    # Twenty in all, but each solve has only one of them.
    decay = Model(lambda t, y, p: -p.k * y, 1.0, {"k": 1.0})
    decay.simulator([Experiment([0, 1], parameters={"k": f"k{i}"}) for i in range(20)], [f"k{i}" for i in range(20)], gradient="auto").value_and_gradient(np.ones(20), sums)
    assert runs == [False]


def test_auto_is_the_default(runs):
    names = [f"k[{i}]" for i in range(25)]
    for sim in (CHAIN.simulator([Experiment([0, 1])], names), simulator.Simulator(CHAIN, [Experiment([0, 1])], names)):
        sim.value_and_gradient(np.ones(25), sums)
        assert runs.pop() and not runs


def test_auto_gives_the_digits_of_the_way_it_takes():
    for count, way in ((24, "forward"), (32, "backward")):
        (value, gradient), (same, too) = (sim.value_and_gradient(x, sums) for sim, x in (chain(count), chain(count, gradient=way)))
        assert value == same
        np.testing.assert_array_equal(gradient, too)


@each(ALL)
@every_model
def test_auto_always_finds_what_forward_finds(name, method, monkeypatch):
    # Doses, delays, switches, events by the state, constraints: whatever has no way back has to go forward by itself.
    for many in ("MANY", "MANY_BDF", "MANY_EXPLICIT"):
        monkeypatch.setattr(simulator, many, 1)
    skip_what_it_cannot(name, method)
    m, times, p, plan = MODELS[name]
    one = lambda way: m.simulator([Experiment(times, schedule=plan)], unknown, gradient=way, **tight(method, 1e-7, 1e-7))
    unknown = list(m._parameters)
    x = m._values(p)
    (value, want), (same, got) = (one(way).value_and_gradient(x, sums) for way in ("forward", "auto"))
    np.testing.assert_allclose(same, value, rtol=1e-4)
    np.testing.assert_allclose(got, want, rtol=1e-3, atol=1e-3 * np.abs(want).max())


def test_auto_goes_forward_without_room_for_the_steps(runs, monkeypatch):
    (sim, x), (forward, _) = chain(32), chain(32, gradient="forward")
    monkeypatch.setattr(_core, "room", lambda: 60)
    (value, gradient), (same, too) = sim.value_and_gradient(x, sums), forward.value_and_gradient(x, sums)
    assert runs == [True, False, False] and sim.errors == [None] and value == same
    np.testing.assert_array_equal(gradient, too)


def test_auto_goes_forward_where_the_way_back_loses_a_number(monkeypatch):
    (sim, x), (forward, _), calls = chain(32), chain(32, gradient="forward"), []
    monkeypatch.setattr(simulator.Simulator, "_back", lambda self, raw, x, w: np.full(len(x), np.nan))
    gradient = sim.value_and_gradient(x, lambda values: calls.append(1) or sums(values))[1]
    assert len(calls) == 1
    np.testing.assert_allclose(gradient, forward.value_and_gradient(x, sums)[1], rtol=1e-5)


def test_auto_goes_forward_where_a_recorded_solve_needs_too_many_steps(runs, monkeypatch):
    # Explicit methods take shorter steps in a recorded solve of this model: see docs/sensitivities.md.
    monkeypatch.setattr(simulator, "MANY_EXPLICIT", 1)
    m = Model(lambda t, y, p: {"x": -p.k * (y.x - np.cos(t))}, {"x": 0.0}, {"k": 900.0})
    one = lambda way: m.simulator([Experiment([0, 5])], ["k"], solver=Tsit5(rtol=1e-4, atol=1e-6, max_steps=2500), gradient=way)
    assert one("backward").value_and_gradient([900.0], sums) and runs.pop()
    sim = one("auto")
    value, gradient = sim.value_and_gradient([900.0], sums)
    assert runs == [True, False] and sim.errors == [None] and np.isfinite([value, *gradient]).all()


def test_bdf_and_radau_go_backward_at_a_tenth_of_the_tolerance(monkeypatch):
    seen, own = [], Model._run
    monkeypatch.setattr(Model, "_run", lambda self, task, *more: seen.append(task.solver) or own(self, task, *more))
    for method, part in ((BDF, 0.1), (Radau5, 0.1), (Kvaerno5, 1)):
        for atol in (1e-7, np.full(32, 1e-7)):
            sim, x = chain(32, solver=method(rtol=1e-5, atol=atol))
            sim.value_and_gradient(x, sums), sim.values(x), sim.backward(x, np.ones(64 + 32))
            for solver, by in zip(seen, (part, 1, part), strict=True):
                np.testing.assert_allclose(solver.rtol, by * 1e-5)
                np.testing.assert_allclose(solver.atol, by * np.asarray(atol))
            seen.clear()
    # A tolerance by name, and those left out.
    m = Model(lambda t, y, p: {"a": -p.k * y.a, "b": -y.b}, {"a": np.ones(2), "b": 1.0}, {"k": 1.0})
    m.simulator([Experiment([0, 1])], "k", solver=BDF(atol={"b": 1e-4})).backward([1.0], np.ones(6))
    np.testing.assert_allclose([*seen[0].atol["a"], seen[0].atol["b"]], [1e-10, 1e-10, 1e-5])


def test_auto_goes_forward_if_only_the_tighter_tolerance_needs_too_many_steps(runs, monkeypatch):
    monkeypatch.setattr(simulator, "TIGHTER", 1e-4)
    sim, x = chain(32, solver=BDF(rtol=1e-4, atol=1e-6, max_steps=80))
    assert np.isfinite(sim.value_and_gradient(x, sums)[1]).all() and runs == [True, False] and sim.errors == [None]


def test_auto_does_not_try_a_failed_solve_again(runs, monkeypatch):
    monkeypatch.setattr(simulator, "MANY_BDF", 1)
    blow = Model(lambda t, y, p: {"x": p.k * y.x**2}, {"x": 1.0}, {"k": 1.0}).simulator([Experiment([0, 2])], ["k"], gradient="auto")
    assert np.isnan(blow.value_and_gradient([1.0], sums)[1]).all() and blow.errors[0] and runs == [True]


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
    for gradient in ("forward", "backward", "auto"):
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


@pytest.mark.parametrize("gradient", ["forward", "backward", "auto"])
def test_an_output_without_a_weight_can_have_no_value(gradient):
    # Only the second experiment measures `b`, so only that one has its scale.
    model = Model(lambda t, y, p: {"x": -p.k * y.x}, {"x": 2.0}, {"k": 1.0, "scale": np.nan}, outputs=lambda t, y, p: {"a": y.x, "b": p.scale * y.x})
    sim = model.simulator([Experiment([1.0], t0=0), Experiment([1.0], parameters={"scale": "s"}, t0=0)], ["k", "s"], gradient=gradient, **TIGHT)
    weights = np.array([1.0, 0.0, 0.0, 1.0])  # a and b of the first, then of the second.
    value, found = sim.value_and_gradient([0.5, 3.0], lambda v: (v[0] + v[3], weights))
    x = 2 * np.exp(-0.5)
    np.testing.assert_allclose([value, *found], [4 * x, -4 * x, x], rtol=1e-7)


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


def test_a_name_stands_for_the_numbers_inside_it():
    names = ["a", "a.b", "a.b[0]", "a.b[1]", "ab", "a[0, 1]", "c.a", "b", "[2]"]
    asked = ["b", "a.b", "a", "a.b[1]", "", "c", "d", "a["]
    meant = {name: [i for i, n in enumerate(names) if n == name or n.startswith((name + ".", name + "["))] for name in asked}
    assert inside(asked, names) == meant and list(inside(asked, names)) == asked


def test_each_unknown_takes_the_first_column_that_is_free():
    rng = np.random.default_rng(1)
    m = Model(lambda t, y, p: {"x": -(p.a + p.b + p.c) * y.x}, {"x": 1.0}, {"a": 1.0, "b": 1.0, "c": 1.0})
    each = [{name: f"u{u}" for name, u in zip("abc", rng.choice(12, 3, replace=False))} for _ in range(20)]
    unknown = list(rng.permutation(sorted({u for e in each for u in e.values()})))
    sim, used = m.simulator([Experiment([0, 1], parameters=e) for e in each], unknown), []
    for name, column in zip(unknown, sim._column):
        own = {i for i, e in enumerate(each) if name in e.values()}
        assert column == next((c for c, taken in enumerate(used) if not taken & own), len(used))
        if column == len(used):
            used.append(set())
        used[column] |= own
    assert sim._columns == len(used) > 3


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
        (lambda: one(gradient="sideways"), "'auto', 'forward' or 'backward'"),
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
        ({"id": [1.0, np.nan, 1.0, 1.0, 1.0, np.nan, 1.0]}, {}, "a row has no experiment in the column 'id'"),
    ]:
        with pytest.raises(ValueError, match=message):
            read({**ROWS, **change}, "id", "time", **options)
