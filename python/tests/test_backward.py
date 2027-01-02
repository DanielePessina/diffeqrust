"""`record=True` with `backward`, and `forward`: against the sensitivities, on the models of the other tests."""
import gc
import os
import subprocess
import sys

import numpy as np
import pytest
import scipy.sparse

from diffeqrust import BDF, Event, Kvaerno3, Kvaerno5, Model, Radau5, Rodas5P, SolveError, Tsit5, _core, add, constraint, sparse_dot
from diffeqrust.shape import flat
from diffeqrust.solvers import ALL, EXPLICIT, ONLY_ODES
from tables import TIGHT, by_p, each, from_matrices, moved_inputs, table, tight
from test_constraints import AT_START, BOTH, MIXED, READS_AT_START
from test_events import DOSES, GIVEN
from test_model import BOEHM
from test_outputs import MODEL
from test_sensitivities import LIFT, LIFTED, TIMES
from test_shapes import OWN, OWN_START, own_body

# The time is in the equations, next to a state and in a switch, and a matrix with few entries.
CHAIN = scipy.sparse.csc_array([[-1.0, 0.5, 0.0], [1.0, -1.0, 0.0], [0.0, 0.5, -0.2]])
FORCED = Model(lambda t, y, p: {"x": sparse_dot(CHAIN, y.x) * p.k + p.a * np.sin(p.w * t) * y.x**2 + np.where(t > p.on, y.x * y.z, 0), "z": -p.a * y.z * t},
               {"x": [1.0, 0.5, 0.2], "z": 1.0}, {"k": 0.7, "a": 0.4, "w": 2.0, "on": 1.3})
LONG = [0, 1, 2, 3, 3.7, 5, 12, 30]
MODELS = {
    "doses, a delay and a switch": (MODEL, TIMES, GIVEN, {"dose": DOSES}),
    "doses at the start": (MODEL, TIMES, {**GIVEN, "lag": 0.0}, {"dose": DOSES}),
    "events by the state": (LIFT, [0.0, 1.0, 2.5, 6.0], LIFTED, {}),
    "a constraint": (BOTH[0], LONG, None, MIXED),
    "a constraint, events at the start": (BOTH[0], LONG, None, AT_START),
    "a constraint that is read at the start": (BOTH[0], LONG, None, READS_AT_START),
    "arrays and parts": (Model(own_body, start=OWN_START, parameters=OWN), [0, 1, 3], None, {}),
    "the time and a switch": (FORCED, [0, 0.5, 2, 3], None, {}),
    "boehm": (BOEHM, [0, 2.5, 60, 240], None, {}),
}
every_model = pytest.mark.parametrize("name", MODELS)


@every_model
def test_the_function_of_a_recorded_solve_is_that_of_the_matrices(name):
    m = MODELS[name][0]
    x = moved_inputs(m)
    np.testing.assert_allclose(m._moved.code(x), from_matrices(m, x), rtol=1e-12, atol=1e-12)


def skip_what_it_cannot(name, method):
    if MODELS[name][0].constrained and method in ONLY_ODES or name == "boehm" and method in EXPLICIT:
        pytest.skip("cannot solve it, or needs a million steps, as it is stiff")


def weighted(m, r, seed=0):
    """Random weights for all that a solve gives."""
    draw = np.random.default_rng(seed).normal
    y = draw(size=table(r).shape)
    outputs = None if r.outputs is None else draw(size=table(r, "outputs").shape)
    return y, outputs


def back(m, r, y, outputs):
    return r.backward(m.shape.arrange(y), None if outputs is None else m._o_shape.arrange(outputs))


def numbers(tree, lead=0):
    return flat(tree, lead)


@each(ALL)
@every_model
@pytest.mark.parametrize("at_events", ["after", "before"])
def test_the_gradient_is_that_of_the_sensitivities(name, method, at_events):
    m, times, p, plan = MODELS[name]
    skip_what_it_cannot(name, method)
    more = dict(schedule=plan, at_events=at_events, **tight(method, 1e-7, 1e-7))
    r, all = m.solve(times, p, record=True, **more), m.solve(times, p, sensitivities=True, **more)
    np.testing.assert_allclose(table(r), table(all), atol=1e-4, rtol=1e-6)
    y, outputs = weighted(m, r)
    want = np.einsum("ts,tsp->p", y, by_p(all)) + (0 if outputs is None else np.einsum("to,top->p", outputs, by_p(all, "outputs")))
    got = numbers(back(m, r, y, outputs).parameters)
    scale = np.abs(y).sum() * np.abs(by_p(all)).max(axis=(0, 1)) + 1  # Other steps give other errors, of the size of the tolerance.
    assert np.all(np.abs(got - want) < 3e-5 * scale), (got, want)
    # Going back once more, with other weights: twice as large, from only the states.
    twice = back(m, r, 2 * y, None if outputs is None else 2 * outputs)
    np.testing.assert_allclose(numbers(twice.parameters), 2 * got, rtol=1e-9, atol=1e-12)


@each(ALL)
@every_model
def test_all_methods_find_the_same_sensitivities(name, method):
    """With a wrong second derivative, a Rosenbrock method would be consistent with itself, and far off here."""
    m, times, p, plan = MODELS[name]
    skip_what_it_cannot(name, method)
    want = by_p(m.solve(times, p, sensitivities=True, schedule=plan, **tight(Radau5, 1e-11, 1e-11)))
    got = by_p(m.solve(times, p, sensitivities=True, schedule=plan, **tight(method, 1e-7, 1e-7)))
    assert np.all(np.abs(got - want) < 6e-5 * (np.abs(want).max(axis=(0, 1)) + 1e-3))


def test_second_derivatives_are_made_when_a_method_needs_them():
    m = Model(lambda t, y, p: {"x": -p.k * y.x**2}, {"x": 1.0}, {"k": 1.0})
    m.solve([0, 1], solver=Rodas5P())
    m.solve([0, 1], record=True)
    assert "_curve" not in vars(m)
    r = m.solve([0, 1], sensitivities=True, solver=Rodas5P(rtol=1e-9))
    assert "_curve" in vars(m)
    np.testing.assert_allclose(r.sensitivities.y["x"]["k"], [0, -0.25], atol=1e-7)


@each([BDF, Kvaerno3, Radau5, Rodas5P])
@pytest.mark.parametrize("name", ["doses, a delay and a switch", "events by the state", "a constraint", "the time and a switch"])
def test_several_numbers_at_once_are_the_same_as_each_alone(name, method):
    """To the last bit: for one solve, and for many, of which one has failed."""
    m, times, p, plan = MODELS[name]
    rows = np.tile(m._values(p), (4, 1)) * np.linspace(1, 1.1, 4)[:, None]
    for given, more in ((rows[:1], {}), (rows, {}), (rows, dict(max_steps=45))):
        r = m.solve_many(times, given, schedule=plan, record=True, solver=method(rtol=1e-5, atol=1e-7, **more))
        y, outputs = (None if one is None else np.stack([one, 2 * one, one[::-1]]) for one in weighted(m, r))
        together = r._past._recorded.back(y, outputs)
        assert len(together) == 3
        for k, got in enumerate(together):
            (want,) = r._past._recorded.back(y[k:k + 1], None if outputs is None else outputs[k:k + 1])
            for a, b in zip((*got[:2], got[3], *sum(got[2].values(), [])), (*want[:2], want[3], *sum(want[2].values(), []))):
                np.testing.assert_array_equal(a, b)
            np.testing.assert_array_equal(np.isnan(got[0]).all(axis=1), ~r.ok)


def test_any_number_of_threads_finds_the_same_jacobian():
    code = """
import numpy as np
from diffeqrust import Model
k = np.linspace(0.5, 2, 40)
m = Model(lambda t, y, p: np.roll(y, 1) - p * y**2, np.ones(40), k)
r = m.solve_many(np.linspace(0, 1, 5), np.stack([k, 2 * k, 3 * k]), record=True)
print(r._past._recorded.back(np.random.default_rng(0).normal(size=(9, 3, 5, 40)), None)[7][0].tobytes().hex())
"""
    run = lambda threads: subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True, env={**os.environ, "DIFFEQRUST_THREADS": threads}).stdout
    assert run("1") == run("8") != ""


@every_model
def test_forward_and_backward_agree(name):
    m, times, p, plan = MODELS[name]
    r = m.solve(times, p, record=True, schedule=plan, **TIGHT)
    y, outputs = weighted(m, r)
    v = np.random.default_rng(1).normal(size=len(m._parameters)) * m._values(p)
    moved = r.forward(v)
    gain = (y * flat(moved.y, 1)).sum() + (0 if outputs is None else (outputs * flat(moved.outputs, 1)).sum())
    np.testing.assert_allclose(gain, v @ numbers(back(m, r, y, outputs).parameters), rtol=1e-5, atol=1e-6)


def by_changes(f, x, h=1e-4):
    x = np.asarray(x, float)
    return np.array([(8 * (f(x + e) - f(x - e)) - (f(x + 2 * e) - f(x - 2 * e))) / (12 * h) for e in h * np.eye(x.size)])


def test_start_and_schedule_by_small_changes():
    # Saved away from the doses, one of which is never given.
    times, plan = [0.0, 1.0, 5.0, 9.0, 14.0], np.array([*DOSES, (30.0, 1.0)])
    for m, p, start in [(MODEL, GIVEN, [0.5, 1.0]), (BOTH[0], {}, [8.0, 1.0, 0.0])]:
        solve = lambda start, plan, **more: m.solve(times, p, start=start, schedule={"dose": plan}, solver=BDF(rtol=1e-11, atol=1e-11), **more)
        r = solve(start, plan, record=True)
        y, outputs = weighted(m, r)
        loss = lambda start, plan: (table(one := solve(start, plan)) * y).sum() + (table(one, "outputs") * outputs).sum()
        g = back(m, r, y, outputs)
        np.testing.assert_allclose(numbers(g.start), by_changes(lambda s: loss(s, plan), start), rtol=1e-5, atol=1e-5)
        # The dose at the start can only come later, so there only its amount is tried.
        first = by_changes(lambda a: loss(start, np.concatenate([plan[:1], [[0.0, a[0]]], plan[2:]])), plan[1, 1:])
        assert g.schedule.dose.shape == (4, 2) and not g.schedule.dose[3].any()
        np.testing.assert_allclose(g.schedule.dose[1, 1], first[0], rtol=1e-5)
        others = by_changes(lambda q: loss(start, np.array([(q[0], q[1]), plan[1], (q[2], q[3]), plan[3]])), plan[[0, 2]].ravel())
        np.testing.assert_allclose(g.schedule.dose[[0, 2]].ravel(), others, rtol=1e-4, atol=1e-5)


def test_the_start_that_the_model_works_out():
    m = Model(lambda t, y, p: {"x": -y.x, "z": 0.0}, lambda p: {"x": 3 * p.a, "z": p.a**2}, {"a": 2.0})
    r = m.solve([0, 1], record=True, **TIGHT)
    g = r.backward({"x": [0.0, 1.0], "z": 1.0})
    np.testing.assert_allclose([g.start.x, g.start.z], [np.exp(-1), 2], atol=1e-7)
    np.testing.assert_allclose(g.parameters.a, 3 * np.exp(-1) + 2 * 4, atol=1e-7)
    given = m.solve([0, 1], start={"z": 1.0}, record=True, **TIGHT).backward({"x": [0.0, 1.0], "z": 1.0})
    np.testing.assert_allclose([given.start.z, given.parameters.a], [2, 3 * np.exp(-1)], atol=1e-7)


def test_times_without_an_amount():
    m = Model(lambda t, y, p: {"x": -y.x}, {"x": 1.0}, events={"wash": Event(lambda t, y, p: {"x": 0.5 * y.x + t})})
    g = m.solve([0, 3], schedule={"wash": [1.0]}, record=True, **TIGHT).backward({"x": [0, 1]})
    # x(3) = (0.5 exp(-s) + s) exp(s - 3)
    np.testing.assert_allclose(g.schedule.wash, [2 * np.exp(-2)], atol=1e-6)


@each([BDF, Kvaerno3])
def test_many_solves_equal_single_ones(method):
    p = np.tile(list(GIVEN.values()), (20, 1))
    p[:, 1] += np.linspace(0, 0.2, 20)
    plans = [{"dose": DOSES[:1 + i % 3]} for i in range(20)]
    many = MODEL.solve_many(TIMES, p, schedule=plans, solver=method(), record=True)
    y, outputs = weighted(MODEL, many)
    g = back(MODEL, many, y, outputs)
    moved = many.forward({"ke": 1.0, "rate": np.arange(20.0)})
    for i in (0, 1, 2, 19):
        one = MODEL.solve(TIMES, p[i], schedule=plans[i], solver=method(), record=True)
        np.testing.assert_array_equal(table(many)[i], table(one))
        alone = back(MODEL, one, y[i], outputs[i])
        np.testing.assert_allclose(numbers(g.parameters, 1)[i], numbers(alone.parameters), rtol=1e-9)
        np.testing.assert_allclose(numbers(g.start, 1)[i], numbers(alone.start), rtol=1e-9)
        assert g.schedule.dose[i].shape == (1 + i % 3, 2)
        np.testing.assert_allclose(g.schedule.dose[i], alone.schedule.dose, rtol=1e-9)
        np.testing.assert_allclose(moved.outputs.effect[i], one.forward({"ke": 1.0, "rate": float(i)}).outputs.effect, rtol=1e-12)


def test_solves_that_end_early_or_fail():
    m = Model(lambda t, y, p: {"x": p.k * y.x**2}, {"x": 1.0}, {"k": 1.0}, events={"high": Event(when=lambda t, y, p: y.x - 4, stop=True)}, outputs=lambda t, y, p: {"root": np.sqrt(y.x)})
    # x = 1 / (1 - k t), which is 4 at k t = 0.75.
    r = m.solve([0, 0.5, 2], record=True, **TIGHT)
    assert r.stopped
    np.testing.assert_allclose(r.backward({"x": [0, 1, 0]}).parameters.k, 0.5 / 0.5**2, rtol=1e-6)
    np.testing.assert_allclose(r.backward(outputs={"root": [0, 1, 0]}).parameters.k, 0.5 * 0.5 / 0.5**1.5, rtol=1e-6)
    with pytest.raises(SolveError, match="a weight is not finite"):
        r.backward({"x": r.y.x - 1})  # There is no state at 2.
    blow = Model(lambda t, y, p: {"x": p.k * y.x**2}, {"x": 1.0}, {"k": 1.0})
    many = blow.solve_many([0, 0.5, 2], {"k": [0.1, 1.0]}, record=True)
    assert many.ok.tolist() == [True, False]
    g = many.backward({"x": np.ones((2, 3))})
    np.testing.assert_allclose(g.parameters.k[0], 0.5 / 0.95**2 + 2 / 0.8**2, rtol=1e-3)
    assert np.isnan(g.parameters.k[1]) and np.isnan(g.start.x[1])


def test_a_long_life_and_a_short_one():
    kept = [BOEHM.solve([0, 240], record=True) for _ in range(3)]
    gradient = lambda r: numbers(r.backward({"STAT5A": [0, 1]}).parameters)
    first = gradient(kept[0])
    for _ in range(200):
        BOEHM.solve([0, 240], record=True)
    gc.collect()
    for r in kept:
        np.testing.assert_array_equal(gradient(r), first)


def turning(constrained=False, delay=None):
    """A dose turns a switch just after it, and `w` grows from then on: `w = r (t - T)`. The dose puts `z` exactly on the threshold, or turns the
    switch through a constraint. Another event follows, which does nothing."""
    z = (lambda y: constraint(y.z, y.x)) if constrained else (lambda y: 1.0)
    return Model(lambda t, y, p: {"x": 0.0, "z": z(y), "w": np.where(y.z > (2 if constrained else 3), p.r, 0)}, {"x": 0.0, "z": 0.0, "w": 0.0}, {"r": 1.5, "lag": 1.0},
                 events={"put": Event(lambda t, y, p: {"x": 3.0} if constrained else {"z": 3.0}, delay=delay),
                         "later": Event(lambda t, y, p: {"w": y.w}, when=lambda t, y, p: y.w - p.r / 2)})


LATE = turning(delay=lambda p: p.lag)


@each(ALL)
@pytest.mark.parametrize("constrained", [False, True])
def test_a_dose_that_turns_a_switch_just_after_it(constrained, method):
    if constrained and method in ONLY_ODES:
        pytest.skip("cannot solve it")
    r = turning(constrained).solve([0.5, 2.5], schedule={"put": [1.0]}, record=True, **tight(method, 1e-8, 1e-8))
    np.testing.assert_allclose(r.y["w"], [0, 2.25], atol=1e-6)
    g = r.backward({"w": [0, 1]})
    assert np.isnan(g.schedule["put"]).all()
    np.testing.assert_allclose([g.parameters["r"], g.parameters["lag"], g.start["w"]], [1.5, 0, 1], atol=1e-6)
    before = r.backward({"w": [1, 0]})  # Then the time of the dose does not count.
    assert before.schedule["put"] == [0] and before.start["w"] == 1


def test_a_dose_that_moves_with_a_parameter_and_turns_a_switch():
    """Once this was a derivative of 0 instead of -1.5, without a word."""
    more = dict(schedule={"put": [0.0]})
    with pytest.raises(SolveError, match="puts it exactly there"):
        LATE.solve([0.5, 2.5], sensitivities=["lag"], **more)
    np.testing.assert_allclose(LATE.solve([0.5, 2.5], sensitivities=["r"], **more).sensitivities.y["w"]["r"], [0, 1.5], atol=1e-6)
    many = LATE.solve_many([0.5, 2.5], {"r": [1.0, 2.0]}, record=True, **more).backward({"w": np.array([[0, 1], [1, 0]])})
    assert np.isnan(many.parameters["lag"][0]) and many.parameters["lag"][1] == 0


def test_mistakes_are_explained():
    m = Model(lambda t, y, p: {"x": -p.k * y.x}, {"x": 1.0}, {"k": 1.0})
    r, plain = m.solve([0, 1], record=True), m.solve([0, 1])
    touch = Model(lambda t, y, p: {"x": 1.0}, {"x": 0.0}, {"a": 1.0}, events={"j": Event(lambda t, y, p: {"x": 2 * y.x}, when=lambda t, y, p: (y.x - p.a)**3)})
    root = Model(lambda t, y, p: {"x": 1 - p.k * y.x**1.5}, lambda p: {"x": p.first}, {"k": 1.0, "first": 0.0})
    for call, message in [
        (lambda: plain.backward({"x": [0, 1]}), "record=True"),
        (lambda: r.backward({"y": [0, 1]}), "y has no 'y'"),
        (lambda: r.backward({"x": [0, 1, 2]}), r"y.x has the shape \(2,\), and got an array of shape \(3,\)"),
        (lambda: r.backward(outputs=[0, 1]), "no outputs"),
        (lambda: r.forward({"q": 1.0}), "no parameter 'q'"),
        (lambda: m.solve([0, 1], record=True, sensitivities=True), "not both"),
        (lambda: Model.from_function(lambda t, y: -y, [1.0]).solve([0, 1], record=True), "from a function has no derivatives"),
        (lambda: root.solve([0, 1], sensitivities=True, solver=Rodas5P()), "a second derivative of dx/dt is not finite. Rosenbrock"),
        (lambda: root.solve([0, 1], record=True, solver=Rodas5P()).backward({"x": [0, 1]}), "which only Rosenbrock methods need"),
        (lambda: touch.solve([0, 2], record=True).backward({"x": [0, 1]}), "only touch zero"),
        (lambda: LATE.solve([0, 2.5], schedule={"put": [0.0]}, record=True).backward({"w": [0, 1]}), "may turn a switch just after it"),
    ]:
        with pytest.raises((ValueError, SolveError), match=message):
            call()


@each(ALL)
def test_no_room_for_the_steps(method, monkeypatch):
    model = Model(lambda t, y, p: {"a": -p.k * y.a}, {"a": 1.0}, {"k": 1.0})
    fast = dict(solver=method(rtol=1e-8, atol=1e-8))
    with monkeypatch.context() as m:
        m.setattr(_core, "room", lambda: 60)
        with pytest.raises(SolveError, match="remembering every step"):
            model.solve([0, 5], record=True, **fast)
        # Without `record`, nothing is remembered. In a batch, only the solves that need more fail.
        assert model.solve([0, 5], **fast).ok
        many = model.solve_many([0, 5], {"k": [1.0, 0.0]}, record=True, **fast)
        assert not many.ok[0]
    r = model.solve([0, 5], record=True, **fast)
    np.testing.assert_allclose(r.backward({"a": np.array([0.0, 1.0])}).parameters["k"], -5 * np.exp(-5), rtol=1e-4)


# The steps of a recorded solve suit the derivatives too, also where these have fast parts that the state has not: heat in a rod, soon after the start.

CELLS = 40
SOON = 0.3 * np.linspace(0, 1, 31)**2
PEAK = np.exp(-50 * (np.linspace(0, 1, CELLS) - 0.5)**2)


def heat(u, k):
    flow = k * (u[1:] - u[:-1]) * CELLS**2 * 0.01
    return np.concatenate([flow[:1], flow[1:] - flow[:-1], -flow[-1:]])


ROD = Model(lambda t, y, p: heat(y, p.k), PEAK, {"k": np.ones(CELLS - 1)})
RODS = {
    "a conductivity in each cell": (ROD, None),
    "a start from parameters": (Model(lambda t, y, p: heat(y, p.k), lambda p: p.first, {"k": 1.0, "first": PEAK + 0.2}), None),
    "doses": (Model(lambda t, y, p: heat(y, p.k), PEAK, {"k": np.ones(CELLS - 1), "lag": 0.002}, events={"dose": Event(add(20), delay=lambda p: p.lag)}),
              {"dose": [(0, 1.0), (0.004, 2.0)]}),
    "an event": (Model(lambda t, y, p: heat(y, p.k) + 0.5, PEAK, {"k": np.ones(CELLS - 1), "at": 0.99},
                       events={"cut": Event(lambda t, y, p: 0.5 * y * p.k[0], when=lambda t, y, p: y[20] - p.at)}), None),
    "a constraint": (Model(lambda t, y, p: {"u": heat(y.u, p.k) - y.z * y.u, "z": constraint(y.z, p.a * np.sum(y.u) / CELLS)}, {"u": PEAK, "z": 0.0},
                        {"k": np.ones(CELLS - 1), "a": 1.0}), None),
}


def early(m, states):
    """Random weights for the first times, for every fifth cell."""
    y = np.zeros((len(SOON), states))
    y[1:9, 4:CELLS:5] = np.random.default_rng(1).normal(size=(8, 8))
    return y


def of_the_parameters(m, plan, solver, way, y):
    """For each array of parameters by itself."""
    if way == "forward":
        s = m.solve(SOON, schedule=plan, solver=solver, sensitivities=True)
        whole = np.tensordot(y, by_p(s).reshape(*y.shape, -1), 2)
    else:
        whole = numbers(m.solve(SOON, schedule=plan, solver=solver, record=True).backward(m.shape.arrange(y)).parameters)
    return np.split(whole, np.cumsum([np.size(v) for v in m.parameters.values()])[:-1])


@each([BDF, Kvaerno5, Radau5, Rodas5P, Tsit5])
@pytest.mark.parametrize("name", RODS)
def test_early_gradients_are_as_exact_as_those_of_the_sensitivities(name, method):
    m, plan = RODS[name]
    if m.constrained and method in ONLY_ODES:
        pytest.skip("not for constraints")
    y = early(m, m.shape.size)
    exact = of_the_parameters(m, plan, BDF(rtol=1e-10, atol=1e-12), "forward", y)
    for got, want in zip(of_the_parameters(m, plan, method(rtol=1e-6, atol=1e-9), "backward", y), exact):
        np.testing.assert_allclose(got, want, rtol=0, atol=3e-5 * np.abs(want).max())


@each(ALL)
def test_every_method_can_leave_out_the_check(method):
    solve = lambda **more: MODEL.solve(TIMES, GIVEN, schedule={"dose": DOSES}, record=True, solver=method(rtol=1e-6, atol=1e-9, **more))
    plain, checked = solve(check_gradient=False), solve()
    assert not np.array_equal(numbers(plain.y), numbers(checked.y))
    w = np.ones((len(TIMES), MODEL.shape.size))
    np.testing.assert_allclose(numbers(plain.backward(MODEL.shape.arrange(w)).parameters), numbers(checked.backward(MODEL.shape.arrange(w)).parameters), rtol=1e-2)


def test_without_the_check_an_early_gradient_is_wrong():
    # If this fails, the check is no longer needed.
    y = early(ROD, CELLS)
    exact, got = (of_the_parameters(ROD, None, solver, "backward", y)[0] for solver in (BDF(rtol=1e-10, atol=1e-12), BDF(rtol=1e-6, atol=1e-9, check_gradient=False)))
    assert np.abs(got - exact).max() > 1e-4 * np.abs(exact).max()


def test_check_gradient_is_true_or_false():
    with pytest.raises(ValueError, match="BDF: check_gradient is True or False, not 0"):
        BDF(check_gradient=0)


@each([BDF, Rodas5P])
def test_early_gradients_by_the_start_and_by_doses(method):
    m, plan = RODS["doses"]
    y = early(m, CELLS)
    find = lambda solver: m.solve(SOON, schedule=plan, solver=solver, record=True).backward(y)
    got, want = find(method(rtol=1e-6, atol=1e-9)), find(BDF(rtol=1e-10, atol=1e-12))
    for a, b in [(got.start, want.start), *zip(got.schedule.dose.T, want.schedule.dose.T)]:
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-4 * np.abs(b).max())


def test_parameters_that_are_zero_or_of_very_different_size():
    m = Model(lambda t, y, p: heat(y, np.concatenate([p.small * 1e12, p.large * 1e-6])) + p.off * y,
              PEAK, {"small": np.full(20, 1e-12), "large": np.full(CELLS - 21, 1e6), "off": 0.0})
    y = early(m, CELLS)
    exact = of_the_parameters(m, None, BDF(rtol=1e-10, atol=1e-12), "forward", y)
    for got, want in zip(of_the_parameters(m, None, BDF(rtol=1e-6, atol=1e-9), "backward", y), exact):
        np.testing.assert_allclose(got, want, rtol=0, atol=3e-5 * np.abs(want).max())


def test_a_recorded_solve_gives_the_same_digits_in_a_batch():
    m, plan = RODS["doses"]
    plans = [plan, {}, {"dose": [(0.001, 1.0)]}, {"dose": [(0, 1.0), (0.004, 2.0), (0.01, 1.0), (0.02, 1.0)]}]
    y = early(m, CELLS)
    many = m.solve_many(SOON, schedule=plans, record=True, solver=BDF(rtol=1e-6))
    whole = many.backward(np.broadcast_to(y, (4, *y.shape)))
    for i, own in enumerate(plans):
        one = m.solve(SOON, schedule=own, record=True, solver=BDF(rtol=1e-6))
        np.testing.assert_array_equal(one.y, many.y[i])
        np.testing.assert_array_equal(one.backward(y).parameters.k, whole.parameters.k[i])


def test_a_derivative_that_is_not_finite_spoils_only_itself():
    # d(0^n)/dn is not a number.
    m = Model(lambda t, y, p: {"x": -p.k * y.x, "z": y.z**p.n}, {"x": 1.0, "z": 0.0}, {"k": 1.0, "n": 1.0})
    r = m.solve([0, 1], record=True)
    np.testing.assert_allclose(r.backward({"x": [0.0, 1.0], "z": [0.0, 0.0]}).parameters.k, -np.exp(-1), rtol=1e-4)
