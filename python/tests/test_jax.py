"""`model.to_jax()`: inside JAX's transformations, against `Model.solve` and exact solutions."""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.test_util import check_grads

from diffeqrust import Event, Model, Radau5, add, integral
from diffeqrust.solvers import ALL
from tables import TIGHT, each, table, tight
from test_backward import turning
from test_constraints import DRUG as DAE, P as P_DAE, free
from test_events import DOSES, GIVEN
from test_outputs import MODEL
from test_sensitivities import LIFT, LIFTED, TIMES, P, changes, lifted_by_hand
from test_shapes import OWN, OWN_START, own_body

PLAN = dict(schedule={"dose": np.array(DOSES, float)}, **TIGHT)
ONE = MODEL.solve(TIMES, GIVEN, sensitivities=True, schedule={"dose": DOSES}, **TIGHT)
MANY = np.tile(P, (4, 1)) * np.linspace(1, 1.3, 4)[:, None]


@pytest.fixture
def calls(monkeypatch):
    """The number of solves and of columns in each call of the solver."""
    seen, own = [], Model._run
    monkeypatch.setattr(Model, "_run", lambda self, *a: seen.append((len(a[0].p), a[1].count)) or own(self, *a))
    return seen


def outputs(p, **more):
    return flat_jax(MODEL.to_jax().solve(TIMES, p, **{**PLAN, **more}).outputs)


def flat_jax(tree):
    return jnp.concatenate([a.reshape(len(TIMES), -1) for a in jax.tree.leaves(tree)], axis=1)


def in_order(r, solve=...):
    """The outputs of a solve, or of one of many, as `outputs` has them."""
    return np.concatenate([a[solve].reshape(len(TIMES), -1) for a in jax.tree.leaves(r.outputs)], axis=1)


def test_values_and_their_arrangement(calls):
    want = MODEL.solve(TIMES, GIVEN, schedule={"dose": DOSES}, **TIGHT)
    calls.clear()
    f = lambda p: MODEL.to_jax().solve(TIMES, p, **PLAN)
    for run in (f, jax.jit(f)):
        for p in (GIVEN, P):
            r = run(p)
            assert r.ok and set(r.y) == {"gut", "blood"} and r.outputs["both"].shape == (7, 2)
            jax.tree.map(np.testing.assert_array_equal, (r.y, r.outputs), (want.y, want.outputs))
    assert calls == [(1, 0)] * 4


def test_vmap_is_one_call(calls):
    f = jax.jit(jax.vmap(outputs))
    got = f(MANY)
    assert calls == [(4, 0)]
    for i in range(4):
        np.testing.assert_array_equal(got[i], outputs(MANY[i]))
    # Two axes, of which one is that of a single parameter, and doses for each solve.
    calls.clear()
    plans = np.array([DOSES, [(1.0, 3.0), *[(np.inf, 0.0)] * (len(DOSES) - 1)]], float)
    nested = jax.vmap(lambda plan: jax.vmap(lambda ke: outputs({**GIVEN, "ke": ke}, schedule={"dose": plan}))(jnp.array([0.2, 0.3, 0.4])))(plans)
    assert calls == [(6, 0)] and nested.shape == (2, 3, 7, 5)
    alone = MODEL.solve(TIMES, {**GIVEN, "ke": 0.4}, schedule={"dose": [(1.0, 3.0)]}, **TIGHT)
    np.testing.assert_array_equal(nested[1, 2], in_order(alone))


def test_derivatives_by_all_parameters(calls):
    weights = np.random.default_rng(0).normal(size=(7, 5))
    loss = lambda p: jnp.sum(weights * outputs(p))
    want = np.concatenate([np.stack([s[k].reshape(7, -1) for k in GIVEN], axis=-1) for s in (ONE.sensitivities.outputs[n] for n in ONE.outputs)], axis=1)
    np.testing.assert_allclose(jax.jit(jax.jacfwd(outputs))(P), want, atol=1e-13)
    np.testing.assert_allclose(jax.jacrev(outputs)(P), want, atol=1e-13)
    np.testing.assert_allclose(jax.jvp(outputs, (P,), (P,))[1], want @ P, atol=1e-12)
    np.testing.assert_allclose(jax.jit(jax.grad(loss))(P), np.einsum("to,top->p", weights, want), atol=1e-12)
    assert calls == [(1, 6)] * 4  # Each is one solve.
    calls.clear()
    each = jax.jit(jax.vmap(jax.value_and_grad(loss)))(MANY)[1]
    jacobians = jax.jit(jax.vmap(jax.jacfwd(outputs)))(MANY)
    assert calls == [(4, 6)] * 2
    np.testing.assert_allclose(each, np.einsum("to,stop->sp", weights, jacobians), atol=1e-12)
    np.testing.assert_allclose(each[2], jax.grad(loss)(MANY[2]), atol=1e-12)


def test_only_what_moves_is_solved_for(calls):
    f = lambda ke, p: MODEL.to_jax().solve(TIMES, {**p, "ke": 2 * ke}, **PLAN).y["blood"]
    got = jax.jacfwd(f)(GIVEN["ke"] / 2, GIVEN)
    assert calls == [(1, 1)]
    np.testing.assert_allclose(got, 2 * ONE.sensitivities.y["blood"]["ke"], atol=1e-6)


def test_only_what_differs_is_given(calls):
    f = lambda ke, blood: MODEL.to_jax().solve(TIMES, {"ke": ke}, start={"blood": blood}, **PLAN).y["blood"]
    np.testing.assert_array_equal(f(0.4, 2.0), MODEL.solve(TIMES, {"ke": 0.4}, start={"blood": 2.0}, **PLAN).y.blood)
    calls.clear()
    jax.jacfwd(f, argnums=(0, 1))(0.4, 2.0)
    assert calls == [(1, 2)]
    # The start that is left out is that of the model, also if it depends on a parameter.
    m = Model(lambda t, y, p: {"a": -y.a, "b": y.a}, lambda p: {"a": p.first, "b": 0.0}, {"first": 2.0})
    np.testing.assert_allclose(jax.grad(lambda first: m.to_jax().solve([0, 1], {"first": first}, start={"b": 1.0}, **TIGHT).y["b"][-1])(3.0), 1 - np.exp(-1), rtol=1e-7)


@pytest.fixture
def way_back(monkeypatch):
    """`grad` goes back through the steps, however few numbers move. Counts the recorded solves in each call."""
    import diffeqrust.jax as own

    seen, run = [], Model._run
    monkeypatch.setattr(own, "FEW", 0)
    monkeypatch.setattr(Model, "_run", lambda self, task, wanted, record=False: seen.append(len(task.p) * record) or run(self, task, wanted, record))
    return seen


def test_the_way_back(way_back):
    weights = np.random.default_rng(0).normal(size=(7, 5))

    def loss(p, y0, plan):
        r = MODEL.to_jax().solve(TIMES, p, start=y0, schedule={"dose": plan}, **TIGHT)
        return jnp.sum(weights * flat_jax(r.outputs)) + jnp.sum(r.y["gut"] ** 2)

    given = P, {"gut": 0.5, "blood": 1.0}, np.array([*DOSES, (np.inf, 0.0)])
    got = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))(*given)
    assert way_back == [0, 1]
    want = jax.jacfwd(loss, argnums=(0, 1, 2))(*given)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-5), got, want)


def test_the_way_back_for_many(way_back):
    loss = lambda p: jnp.sum(outputs(p) ** 2)
    each = jax.jit(jax.vmap(jax.grad(loss)))(MANY)
    assert way_back == [0, 4]
    np.testing.assert_allclose(each[2], jax.grad(loss)(MANY[2]), rtol=1e-12)
    # A Jacobian goes back many times, but solves once for it. With `vmap` inside and outside.
    way_back.clear()
    backwards = jax.jacrev(outputs)(P)
    assert way_back == [0, 1]
    np.testing.assert_allclose(backwards, jax.jacfwd(outputs)(P), atol=1e-5)
    all_of_them = jax.vmap(jax.jacrev(outputs))(MANY)
    np.testing.assert_allclose(all_of_them[2], jax.jacrev(outputs)(MANY[2]), atol=1e-12)
    doubled = jax.vmap(jax.vmap(jax.grad(lambda ke, ka: jnp.sum(outputs({"ke": ke, "ka": ka}) ** 2)), (0, None)), (None, 0))(jnp.array([0.2, 0.3, 0.4]), jnp.array([1.0, 1.5]))
    alone = jax.grad(lambda ke: jnp.sum(outputs({"ke": ke, "ka": 1.5}) ** 2))(0.4)
    assert doubled.shape == (2, 3)
    np.testing.assert_allclose(doubled[1, 2], alone, rtol=1e-12)


def test_the_way_back_of_a_failed_solve(way_back):
    blow = Model(lambda t, y, p: {"x": p.k * y.x**2}, {"x": 1.0}, {"k": 1.0})
    slopes = jax.vmap(jax.grad(lambda k: blow.to_jax().solve([0, 0.4, 2], {"k": k}).y["x"][-1]))(np.array([0.1, 1.0, np.nan]))
    np.testing.assert_allclose(slopes[0], 2 / 0.8**2, rtol=1e-3)
    assert np.isnan(slopes[1:]).all()


def test_the_way_back_with_a_constraint(way_back):
    f = lambda total, amount: DAE.to_jax().solve([0, 1.5, 4], start={"total": total}, schedule={"dose": [(1.0, amount)]}, **TIGHT).y["free"][-1]
    np.testing.assert_allclose(jax.grad(f, argnums=(0, 1))(8.0, 2.0), jax.jacfwd(f, argnums=(0, 1))(8.0, 2.0), rtol=1e-6)


def test_many_moving_numbers_go_back_by_themselves():
    import diffeqrust.jax as own

    decay = Model(lambda t, y, p: -p * y, start=np.ones(40), parameters=np.ones(40))
    rates = np.linspace(0.5, 2, 40)
    assert len(rates) > own.FEW
    np.testing.assert_allclose(jax.grad(lambda p: decay.to_jax().solve([0, 1], p, **TIGHT).y[1].sum())(rates), -np.exp(-rates), rtol=1e-6)


CELLS = 40


def _field(t, y, p):
    flow = np.concatenate([[0.0], p.k[1:] * (y.u[1:] - y.u[:-1]), [0.0]])
    return {"u": flow[1:] - flow[:-1] - p.loss * y.u**2, "z": -y.z}


# More numbers than `FEW`: a conductivity in each cell. The start depends on a parameter, and the outputs on both, and have an integral.
FIELD = Model(_field, lambda p: {"u": np.ones(CELLS) * p.first, "z": p.first}, {"k": np.ones(CELLS), "loss": 0.5, "first": 1.0}, events={"dose": Event(add("z"))},
              outputs=lambda t, y, p: {"some": y.u[:3] * p.k[:3] * y.z, "area": integral(y.u[0])})
START, PUT = 1 + np.sin(np.arange(CELLS) / 9), np.array([(0.5, 1.0), (1.2, 0.5)])
SPEEDS = np.random.default_rng(5).normal(size=(2, CELLS, 3)) * 0.1
FEW_NUMBERS = np.array([[0.1, -0.2, 0.3], [0.0, 0.5, 0.1]])


def field(k, u=START, first=1.0, plan=PUT):
    r = FIELD.to_jax().solve([0, 0.5, 2], {"k": k, "first": first}, start={"u": u}, schedule={"dose": plan}, **TIGHT)
    return jnp.concatenate([a.ravel() for a in jax.tree.leaves((r.y, r.outputs))])


def by_columns(f, *given):
    """The derivatives by all numbers that go in, one column for each, side by side."""
    return np.concatenate([np.asarray(by).reshape(len(by), -1) for by in jax.jacfwd(f, argnums=tuple(range(len(given))))(*given)], axis=1)


def test_many_moving_numbers_are_one_direction(calls):
    given, speeds = (np.ones(CELLS), START, 1.0), (SPEEDS[0, :, 0], SPEEDS[1, :, 0], 0.7)
    every = by_columns(field, *given)
    assert calls == [(1, 0), (1, 2 * CELLS + 1)]
    for which in ([0], [1], [0, 2], [0, 1, 2]):  # Parameters, the start, and together.
        calls.clear()
        still = lambda *some: field(*(some[which.index(i)] if i in which else given[i] for i in range(3)))
        got = jax.jvp(still, tuple(given[i] for i in which), tuple(speeds[i] for i in which))[1]
        assert calls == [(1, 0), (1, 1)]
        columns = np.split(every, [CELLS, 2 * CELLS], axis=1)
        np.testing.assert_allclose(got, sum(columns[i] @ np.ravel(speeds[i]) for i in which), atol=2e-7)


def of_three(x):
    """The field and its start from three numbers."""
    return field(jnp.exp(SPEEDS[0] @ x), START * (1 + SPEEDS[1] @ x), 1 + x[0])


def test_directions_and_vmap(calls):
    each = jax.jit(jax.vmap(jax.jacfwd(of_three)))(FEW_NUMBERS)
    assert calls == [(2, 3)]  # `jit` leaves out the solve without derivatives.
    for x, got in zip(FEW_NUMBERS, each):
        inner = np.concatenate([np.exp(SPEEDS[0] @ x)[:, None] * SPEEDS[0], START[:, None] * SPEEDS[1], [[1.0, 0.0, 0.0]]])
        want = by_columns(field, np.exp(SPEEDS[0] @ x), START * (1 + SPEEDS[1] @ x), 1 + x[0]) @ inner
        np.testing.assert_allclose(got, want, atol=2e-7)
    # `vmap` over the speeds alone, in front of and behind the one over the solves.
    calls.clear()
    along = lambda x, v: jax.jvp(of_three, (x,), (v,))[1]
    behind = jax.vmap(lambda x: jax.vmap(lambda v: along(x, v))(np.eye(3)))(FEW_NUMBERS)
    front = jax.vmap(lambda v: jax.vmap(lambda x: along(x, v))(FEW_NUMBERS))(np.eye(3))
    assert calls == [(2, 0), (2, 3)] * 2
    np.testing.assert_allclose(behind, np.swapaxes(each, 1, 2), atol=1e-12)
    np.testing.assert_allclose(front, np.moveaxis(each, 2, 0), atol=1e-12)


def test_a_direction_of_a_schedule_uses_its_columns(calls):
    k, by_k, by_plan = np.ones(CELLS), SPEEDS[0, :, 0], np.array([(0.1, 0.2), (0.3, 0.4)])
    got = jax.jvp(lambda k, plan: field(k, plan=plan), (k, PUT), (by_k, by_plan))[1]
    assert calls == [(1, 0), (1, CELLS + 4)]
    want = by_columns(lambda k, plan: field(k, plan=plan), k, PUT) @ np.concatenate([by_k, by_plan.ravel()])
    np.testing.assert_allclose(got, want, atol=1e-12)


def test_a_direction_of_a_solve_that_cannot_be_tried():
    got = jax.vmap(jax.jacfwd(of_three))(np.array([FEW_NUMBERS[0], [np.nan] * 3, FEW_NUMBERS[1]]))
    assert np.isnan(got[1]).all()
    np.testing.assert_array_equal(got[jnp.array([0, 2])], jax.vmap(jax.jacfwd(of_three))(FEW_NUMBERS))


def test_a_direction_of_large_and_small_numbers():
    # y' = g - k y, with k from 1e-6 to 1e6 and g = k: y = 1 - exp(-k t).
    k = np.logspace(-6, 6, 40)
    m = Model(lambda t, y, p: p.g - p.k * y, np.zeros(40), {"k": k, "g": k})
    f = lambda k, g: m.to_jax().solve([0.0, 0.5, 3.0], {"k": k, "g": g}, **TIGHT).y
    t = np.array([0.0, 0.5, 3.0])[:, None]
    by_g, by_k = -np.expm1(-k * t) / k, t * np.exp(-k * t) + np.expm1(-k * t) / k
    for v, w in ((k, k / 2), (np.ones(40), np.ones(40))):
        want = by_k * v + by_g * w
        np.testing.assert_allclose(jax.jvp(f, (k, k), (v, w))[1], want, atol=3e-8 * np.abs(want).max())


def test_by_jax_itself():
    check_grads(lambda p: outputs(p)[1:], (P,), order=1, modes=["fwd", "rev"], atol=1e-3, rtol=1e-3, eps=1e-4)


def test_start_values(calls):
    # The doses at the first time and the events treat a start value as any other.
    f = lambda y0: jnp.stack(list(MODEL.to_jax().solve(TIMES, GIVEN, start=y0, **PLAN).y.values()), axis=1)
    y0 = np.array([0.0, 1.0])
    exact = changes(lambda q: table(MODEL.solve(TIMES, GIVEN, start=q, solver=Radau5(rtol=1e-12, atol=1e-12), schedule={"dose": DOSES})), y0, 1e-3)
    np.testing.assert_allclose(jax.jacfwd(f)(y0), exact, atol=1e-6)
    assert calls[-1] == (1, 2)
    # Together with a parameter, and only one of the start values.
    calls.clear()
    both = jax.grad(lambda ke, blood: MODEL.to_jax().solve(TIMES, {**GIVEN, "ke": ke}, start={"gut": 0.0, "blood": blood}, **PLAN).y["blood"][3], argnums=(0, 1))(GIVEN["ke"], 1.0)
    assert calls == [(1, 2)]
    np.testing.assert_allclose(both, [changes(lambda q: MODEL.solve(TIMES, {**GIVEN, "ke": q[0]}, start=y0, solver=Radau5(rtol=1e-12, atol=1e-12), schedule={"dose": DOSES}).y["blood"][3], [GIVEN["ke"]], 1e-3)[0], exact[3, 1, 1]], atol=1e-6)


def test_start_values_at_an_event():
    times = np.array([0.0, 1.0, 2.5, 6.0])
    lift = lambda y0: LIFT.to_jax().solve(times, LIFTED, start={"x": y0}, **TIGHT).y["x"]
    h = 1e-5
    by_hand = lambda y0: np.asarray(lift(y0))
    np.testing.assert_allclose(jax.jacfwd(lift)(2.0), (by_hand(2 + h) - by_hand(2 - h)) / (2 * h), atol=1e-4)
    np.testing.assert_allclose(lift(2.0), lifted_by_hand(times, *LIFTED), atol=1e-6)


def test_arrays_and_parts():
    m = Model(own_body, start=OWN_START, parameters=OWN)
    j = jax.jacfwd(lambda p: m.to_jax().solve([0, 1, 3], p, **TIGHT).y)(m.parameters)
    want = m.solve([0, 1, 3], sensitivities=True, **TIGHT).sensitivities.y
    assert jax.tree.structure(j) == jax.tree.structure(want)
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, atol=1e-13), j, want)
    j = jax.jacfwd(lambda y0: m.to_jax().solve([0, 1, 3], start=y0, **TIGHT).y["liver"]["layers"])(OWN_START)
    np.testing.assert_allclose(j["liver"]["layers"][0], np.eye(3), atol=1e-14)
    np.testing.assert_allclose(m.to_jax().solve([0, 1, 3], **TIGHT).y["blood"], m.solve([0, 1, 3], **TIGHT).y["blood"], rtol=1e-15)
    number = Model(lambda t, y, p: -p * y, start=2.0, parameters=np.array(0.5))
    np.testing.assert_allclose(jax.grad(lambda p: number.to_jax().solve([0, 1], p, **TIGHT).y[1])(0.5), -2 * np.exp(-0.5), atol=1e-8)


def test_parameters_go_into_jax_before_to_jax():
    """In a new process, with JAX imported last: JAX looks at `m.parameters` before anything here runs."""
    code = """
from diffeqrust import Model
m = Model(lambda t, y, p: {"x": -p.k * y.x}, start={"x": 1.0}, parameters={"k": 1.0})
import jax
jax.config.update("jax_enable_x64", True)
print(jax.grad(lambda p: m.to_jax().solve([0, 1], p).y["x"][-1])(m.parameters)["k"])
"""
    out = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True).stdout
    np.testing.assert_allclose(float(out), -np.exp(-1), rtol=1e-4)


def dosed(plan, times=TIMES, p=GIVEN, model=MODEL, **more):
    """All states, with doses that JAX may differentiate by."""
    return jnp.stack(list(model.to_jax().solve(times, p, schedule={"dose": plan}, **{**TIGHT, **more}).y.values()), axis=1)


def test_times_and_amounts_of_doses(calls):
    # At the start of the solve, inside it, after its end, and not used.
    plan = np.array([(-GIVEN["lag"], 4.0), *DOSES, (np.inf, 0.0), (TIMES[-1] + 1, 3.0)], float)
    j = np.asarray(jax.jit(jax.jacfwd(dosed))(plan))
    assert calls == [(1, 2 * len(plan))]
    assert np.isfinite(j).all() and not j[:, :, [-2, -1]].any() and j[:, :, :-2].any(axis=(0, 1)).all()
    inside = plan[1:-2]
    on = lambda q: table(MODEL.solve(TIMES, GIVEN, schedule={"dose": np.concatenate([plan[:1], q.reshape(-1, 2)])}, solver=Radau5(rtol=1e-12, atol=1e-12)))
    exact = changes(on, inside.ravel(), 1e-3).reshape(len(TIMES), 2, -1, 2)
    away = [i for i, t in enumerate(TIMES) if not np.isclose(inside[:, 0] + GIVEN["lag"], t).any()]
    np.testing.assert_allclose(j[:, :, 1:-2][away], exact[away], atol=2e-6)
    # Only the amounts, in one solve with a parameter, and backward.
    calls.clear()
    f = lambda amounts, ke: dosed(list(zip(inside[:, 0], amounts)), p={**GIVEN, "ke": ke})[-1, 1]
    alone = dosed(inside)[-1, 1]
    calls.clear()
    np.testing.assert_allclose(f(inside[:, 1], GIVEN["ke"]), alone, rtol=1e-14)
    by_amounts, by_ke = jax.grad(f, argnums=(0, 1))(inside[:, 1], GIVEN["ke"])
    assert calls == [(1, 0), (1, len(inside) + 1)] and np.isfinite(by_ke)
    np.testing.assert_allclose(by_amounts, jax.jacfwd(dosed)(inside)[-1, 1, :, 1], atol=1e-7)


def test_a_batch_with_its_own_doses():
    plans = np.array([DOSES, [(1.0, 3.0), (np.inf, 0.0), (2.0, 1.0)]], float)
    each = jax.vmap(jax.jacfwd(dosed))(plans)
    for i in range(2):
        np.testing.assert_allclose(each[i], jax.jacfwd(dosed)(plans[i]), atol=1e-13)


def test_two_doses_at_one_instant():
    # x' = -x², so x(t + d) = x / (1 + d x). A dose changes x to x + a x²: then the order matters.
    m = Model(lambda t, y, p: {"x": -y.x**2}, {"x": 1.0}, events={"dose": Event(lambda t, y, p, a: {"x": y.x + a * y.x**2}, amount=True)})
    rest, give = (lambda x, d: x / (1 + d * x)), (lambda x, a: x + a * x**2)
    by_hand = lambda s1, s2: rest(give(rest(give(rest(1.0, s1), 0.5), s2 - s1), 0.8), 3 - s2)
    f = lambda times: dosed(list(zip(times, (0.5, 0.8))), np.array([0.0, 3.0]), None, m)[-1, 0]
    np.testing.assert_allclose(f(np.array([1.0, 1.0])), by_hand(1.0, 1.0), rtol=1e-7)
    h = 1e-6
    # The first one can only move to earlier and the second one to later without changing the order.
    first, second = (by_hand(1, 1) - by_hand(1 - h, 1)) / h, (by_hand(1, 1 + h) - by_hand(1, 1)) / h
    np.testing.assert_allclose(jax.grad(f)(np.array([1.0, 1.0])), [first, second], atol=1e-5)
    # Both together have one derivative.
    np.testing.assert_allclose(jax.grad(lambda s: f(jnp.stack([s, s])))(1.0), (by_hand(1 + h, 1 + h) - by_hand(1 - h, 1 - h)) / (2 * h), atol=1e-6)


def test_a_dose_at_a_saved_time():
    # One dose of `a` at `s`, which decays: x(t) = a exp(-(t - s)) from s on.
    m = Model(lambda t, y, p: -y, start=0.0, events={"dose": Event(add(0))})
    f = lambda s, at: m.to_jax().solve([0.0, 1.0, 2.0], schedule={"dose": [(s, 3.0)]}, at_events=at, **TIGHT).y
    after, before = (jax.jacfwd(f)(1.0, at) for at in ("after", "before"))
    np.testing.assert_allclose(after, [0, 3, 3 / np.e], atol=1e-6)  # As if the dose were a little earlier.
    np.testing.assert_allclose(before, [0, 0, 3 / np.e], atol=1e-6)  # As if it were a little later.
    # At the first time it is a dose like any other, and at the last one it is not given.
    np.testing.assert_allclose(jax.jacfwd(f)(0.0, "after"), [3, 3 / np.e, 3 / np.e**2], atol=1e-6)
    np.testing.assert_array_equal(jax.jacfwd(f)(2.0, "after"), 0)


def test_a_failed_solve_leaves_the_others():
    blow = Model(lambda t, y, p: {"x": p.k * y.x**2}, {"x": 1.0}, {"k": 1.0, "lag": 1.0}, outputs=lambda t, y, p: {"large": np.where(y.x > 1.1, 1.0, 0.0)}, events={"dose": Event(lambda t, y, p: {"x": y.x}, delay=lambda p: 1 / p.lag)})
    f = lambda k, lag: blow.to_jax().solve([0, 0.4, 2], {"k": k, "lag": lag}, schedule={"dose": [0.1]})
    k, lag = np.array([0.1, 1.0, np.nan, 0.1, 0.1]), np.array([1.0, 1.0, 1.0, 0.0, 1.0])
    r = jax.jit(jax.vmap(f))(k, lag)
    assert r.ok.tolist() == [True, False, False, False, True]
    np.testing.assert_allclose(r.y["x"][0], [1, 1 / 0.96, 1 / 0.8], rtol=1e-4)
    np.testing.assert_array_equal(r.y["x"][0], r.y["x"][4])
    assert np.isfinite(r.y["x"][1, :2]).all() and np.isnan(r.y["x"][1, 2]) and np.isnan(r.y["x"][2:4]).all() and np.isnan(r.outputs["large"][1, 2])
    slopes = jax.vmap(jax.jacfwd(lambda k, lag: f(k, lag).y["x"][-1]))(k, lag)
    np.testing.assert_allclose(slopes[0], 2 / 0.8**2, rtol=1e-3)
    assert np.isnan(slopes[1:4]).all()


def test_a_dose_before_the_start_is_a_failed_solve():
    times = np.array([-1.0, 1.0, np.inf])
    r = jax.vmap(lambda s: MODEL.to_jax().solve(TIMES, GIVEN, schedule={"dose": [(s, 1.0)]}))(times)
    assert r.ok.tolist() == [False, True, True] and np.isnan(r.y.blood[0]).all() and np.isfinite(r.y.blood[1:]).all()


def test_many_threads_and_a_large_batch():
    f = jax.jit(jax.grad(lambda p: jnp.sum(outputs(p))))
    want = [f(p) for p in MANY]
    with ThreadPoolExecutor(4) as pool:
        for i, got in enumerate(pool.map(lambda i: f(MANY[i % 4]), range(24))):
            np.testing.assert_array_equal(got, want[i % 4])
    decay = Model(lambda t, y, p: -p * y, start=np.ones(50), parameters=np.array(1.0))
    big = jax.jit(jax.vmap(lambda p: decay.to_jax().solve(np.linspace(0, 1, 50), p).y.sum()))
    rates = np.linspace(0.5, 2, 2000)
    np.testing.assert_allclose(big(rates), 50 * np.exp(-np.outer(rates, np.linspace(0, 1, 50))).sum(axis=1), rtol=1e-4)


def test_a_state_with_a_constraint():
    dae = dict(schedule={"dose": [(1.0, 2.0)]}, **TIGHT)
    f = lambda p, y0, plan: DAE.to_jax().solve([0, 1.5, 4], p, start=y0, schedule={"dose": plan}, **TIGHT).y
    p, y0, plan = DAE.parameters, {"total": 8.0, "free": 1.0, "gone": 0.0}, np.array([(1.0, 2.0)])
    slopes = jax.jacfwd(f, argnums=(0, 1, 2))(p, y0, plan)
    want = DAE.solve([0, 1.5, 4], sensitivities=True, **dae).sensitivities.y
    jax.tree.map(lambda a, b: np.testing.assert_allclose(a, b, atol=1e-6), {name: slopes[name][0] for name in slopes}, {name: want[name] for name in want})
    # The first `free` is only a guess, and `free` follows from `total` at once.
    assert not any(np.any(by[1]["free"]) for by in slopes.values())
    slope = lambda total: (free(total + 1e-5, *P_DAE) - free(total - 1e-5, *P_DAE)) / 2e-5
    np.testing.assert_allclose(slopes["free"][1]["total"][0], slope(8.0), rtol=1e-6)
    # By small changes of the time and of the amount.
    end = lambda time, amount: np.asarray(f(p, y0, np.array([(time, amount)]))["free"])[1:]
    h = 1e-4
    np.testing.assert_allclose(slopes["free"][2][1:, 0, 0], (end(1 + h, 2) - end(1 - h, 2)) / (2 * h), atol=1e-5)
    np.testing.assert_allclose(slopes["free"][2][1:, 0, 1], (end(1, 2 + h) - end(1, 2 - h)) / (2 * h), atol=1e-5)


def test_the_example_fits_boehm():
    import boehm2014_jax as example

    near = np.log10([0.03, 1.5e4, 9e4, 0.015, 0.006, 1.2e-5])
    value, gradient = example.minus_log_likelihood(near)
    np.testing.assert_allclose(gradient, changes(lambda x: np.array([example.minus_log_likelihood(x)[0]]), near, 1e-3)[0], rtol=1e-4, atol=1e-3)
    assert abs(example.fit(near).fun - 138.222) < 1e-2 < value - 138.222


@each(ALL)
def test_methods(calls, method):
    got = jax.jit(jax.vmap(lambda p: outputs(p, **tight(method))))(MANY)
    assert calls == [(4, 0)]
    want = MODEL.solve_many(TIMES, MANY, schedule={"dose": DOSES}, **tight(method))
    assert want.ok.all()
    for i in range(4):
        np.testing.assert_array_equal(got[i], in_order(want, i))


@pytest.mark.parametrize("constrained", [False, True])
def test_a_dose_that_turns_a_switch_just_after_it(way_back, constrained):
    m = turning(constrained)
    loss = lambda r, at: m.to_jax().solve([0.5, 2.5], {"r": r}, schedule={"put": at}, **TIGHT).y["w"][-1]
    got, by_time = jax.grad(loss, argnums=(0, 1))(1.5, np.array([1.0]))
    np.testing.assert_allclose(got, 1.5, atol=1e-6)
    assert np.isnan(by_time).all()
    np.testing.assert_allclose(jax.grad(loss)(1.5, np.array([1.0])), 1.5, atol=1e-6)


@pytest.mark.parametrize("constrained", [False, True])
def test_the_same_with_sensitivities(constrained):
    """They have no number for the time, so the solve fails and says so."""
    values = lambda at: (r := turning(constrained).to_jax().solve([0.5, 2.5], schedule={"put": at}, **TIGHT)).y["w"][-1] + jnp.where(r.ok, 0, jnp.nan)
    assert np.isnan(jax.jacfwd(values)(np.array([1.0]))).all()


@pytest.mark.parametrize("few", [0, 30])
def test_second_derivatives_are_an_error_and_not_a_wrong_number(monkeypatch, few):
    """As docs/jax-and-pytorch.md says."""
    import diffeqrust.jax as own

    monkeypatch.setattr(own, "FEW", few)
    m = Model(lambda t, y, p: {"x": -p.k * y.x}, {"x": 1.0}, {"k": 1.0}).to_jax()
    loss = lambda k: jnp.sum(m.solve([0, 1], {"k": k}).y.x ** 2)
    for second in (jax.hessian(loss), jax.grad(jax.grad(loss)), jax.jacfwd(jax.jacfwd(loss)), jax.jit(jax.hessian(loss))):
        with pytest.raises(ValueError, match="Pure callbacks do not support JVP"):
            second(1.0)
    np.testing.assert_allclose(jax.hessian(lambda c: c**2 * loss(1.0))(1.0), 2 * (1 + np.exp(-2)), rtol=1e-5)  # Not through the solve.


def test_mistakes_are_explained():
    for call, error, message in [
        (lambda: jax.jit(lambda t: MODEL.to_jax().solve(t, P).y)(TIMES), TypeError, "t has to be known"),
        (lambda: outputs({"kx": 1.0}), ValueError, "no parameter 'kx'"),
        (lambda: Model.from_function(lambda t, y: -y, [1.0]).to_jax(), ValueError, "not one from a function"),
        (lambda: MODEL.to_jax().solve_many(TIMES, P), TypeError, "jax.vmap"),
        (lambda: MODEL.to_jax().solve(TIMES, P, sensitivities=True), TypeError, "jax.jacfwd"),
        (lambda: Model(lambda t, y, p: {"x": -jnp.exp(y.x)}, {"x": 1.0}), TypeError, "symbols.Expr"),
        (lambda: MODEL.to_jax().solve(TIMES, start={"brain": 1.0}), ValueError, "no state 'brain'"),
        (lambda: outputs(P[:3]), ValueError, r"shape \(3,\) instead of \(6,\)"),
        (lambda: outputs({**GIVEN, "ke": np.ones(2)}), ValueError, r"ke has the shape \(2,\) instead of \(\)"),
        (lambda: outputs(P, schedule={"dose": [1.0, 2.0]}), ValueError, r"pairs \(time, amount\)"),
        (lambda: outputs(P, schedule={"meal": [1.0]}), ValueError, "no event 'meal'"),
        (lambda: jax.hessian(lambda p: outputs(p).sum())(P), ValueError, "JVP"),
    ]:
        with pytest.raises(error, match=message):
            call()
    try:
        jax.config.update("jax_enable_x64", False)
        with pytest.raises(ValueError, match="jax_enable_x64"):
            outputs(P)
    finally:
        jax.config.update("jax_enable_x64", True)
