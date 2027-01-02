"""`integral` in `outputs`: against formulas and SciPy, with derivatives both ways."""
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from diffeqrust import Event, Experiment, Model, SolveError, add, constraint, integral, safe_where
from diffeqrust.shape import flat
from diffeqrust.solvers import ALL, ONLY_ODES
from tables import TIGHT, by_p, each, table, tight
from test_sensitivities import changes

T = np.array([0.0, 1.0, 2.5, 4.0, 7.0])
DOSES = [(0.0, 2.0), (3.0, 1.5)]
USUAL = {"k": 0.6, "limit": 0.8, "weight": 2.0, "lag": 0.4}
P = np.array(list(USUAL.values()))


def seen(t, y, p):
    area = integral(y.x)
    return {"auc": area, "above": integral(np.where(y.x > p.limit, 1.0, 0.0)), "mean": area / p.weight, "now": np.where(y.x > 0.3, y.x, 0.0)}


DECAY = Model(lambda t, y, p: {"x": -p.k * y.x}, {"x": 0.0}, USUAL, outputs=seen, events={"dose": Event(add("x"), delay=lambda p: p.lag)})
PLAN = {"schedule": {"dose": DOSES}}


def by_hand(p, times=T, doses=DOSES):
    """The area and the time above the limit. Between doses, `x` falls as `exp(-k t)`."""
    k, limit, weight, lag = p
    stops = [(at + lag, amount) for at, amount in doses]
    rows = []
    for end in times:
        x, last, area, above = 0.0, 0.0, 0.0, 0.0
        for at, amount in [*(s for s in stops if s[0] < end), (end, 0.0)]:
            span = at - last
            area += x * (1 - np.exp(-k * span)) / k
            above += np.clip(np.log(x / limit) / k, 0, span) if x > 0 else 0
            x, last = x * np.exp(-k * span) + amount, at
        rows.append([area, above, area / weight, x if x > 0.3 else 0])
    return np.array(rows)


@each(ALL)
def test_an_area_and_the_time_above_a_limit(method):
    r = DECAY.solve(T, sensitivities=True, **PLAN, **tight(method, 1e-8, 1e-8))
    np.testing.assert_allclose(table(r, "outputs"), by_hand(P), atol=4e-6)  # The methods of order 2 need most of that.
    np.testing.assert_allclose(by_p(r, "outputs"), changes(by_hand, P), atol=2e-5)
    assert list(r.y) == ["x"] and list(r.y_end) == ["x"] and list(r.sensitivities.y) == ["x"]
    # The way back, in one number of all outputs and states.
    weights = np.random.default_rng(0).normal(size=(5, 4))
    back = DECAY.solve(T, record=True, **PLAN, **tight(method, 1e-8, 1e-8))
    g = back.backward({"x": weights[:, 0]}, DECAY._o_shape.arrange(weights))
    want = np.einsum("to,top->p", weights, by_p(r, "outputs")) + weights[:, 0] @ by_p(r)[:, 0]
    np.testing.assert_allclose(list(g.parameters.values()), want, atol=5e-5)
    v = np.array([0.1, 0.2, -0.3, 0.4])
    np.testing.assert_allclose(flat(back.forward(v).outputs, 1), by_p(r, "outputs") @ v, atol=2e-5)


def test_only_a_switch_inside_an_integral_stops_the_solver():
    states = lambda outputs: Model(lambda t, y, p: {"x": -y.x}, {"x": 1.0}, {"a": 0.5}, outputs=outputs)
    count = lambda outputs: states(outputs).solve([0, 3]).stats["condition_changes"]
    inside = lambda t, y, p: {"a": integral(np.where(y.x > p.a, 1.0, 0.0)), "b": np.where(y.x > 0.7, 1.0, 0.0), "c": np.where(y.x > 0.2, 1.0, 0.0)}
    assert count(inside) == 1 and count(lambda t, y, p: np.where(y.x > p.a, 1.0, 0.0)) == 0
    assert count(lambda t, y, p: integral(safe_where(y.x > p.a, 1.0, 0.0))) == 0
    # A switch that depends on another one, and one that `rhs` has too.
    nested = lambda t, y, p: integral(np.where(np.where(y.x > p.a, y.x, 0.0) > 0.6, 1.0, 0.0))
    assert abs(states(nested).solve([0, 3], **TIGHT).outputs[-1] + np.log(0.6)) < 1e-7
    both = Model(lambda t, y, p: {"x": -np.where(y.x > p.a, 1.0, 0.5)}, {"x": 1.0}, {"a": 0.5}, outputs=lambda t, y, p: integral(np.where(y.x > p.a, 1.0, 0.0)))
    assert len(both._at_equal) == 1 and abs(both.solve([0, 1.2]).outputs[-1] - 0.5) < 1e-9


def test_the_start_of_the_solve_and_the_other_direction():
    r = DECAY.solve([1.0, 2.0], start={"x": 2.0}, t0=0.5, **TIGHT)
    np.testing.assert_allclose(r.outputs["auc"], 2 * (1 - np.exp(-0.6 * np.array([0.5, 1.5]))) / 0.6, atol=1e-8)
    back = DECAY.solve([1.0, 0.0], start={"x": 2.0}, **TIGHT)
    np.testing.assert_allclose(back.outputs["auc"], [0, 2 * (1 - np.exp(0.6)) / 0.6], atol=1e-8)


def test_at_a_dose_the_area_has_no_jump():
    plan = {"dose": [(0.6, 1.0), (1.6, 2.0)]}  # With the lag, at 1 and 2.
    after, before = (DECAY.solve([0, 1, 2, 3], schedule=plan, at_events=which, sensitivities=["k"], **TIGHT) for which in ("after", "before"))
    assert after.y["x"][2] - before.y["x"][2] == pytest.approx(2)
    np.testing.assert_allclose(after.outputs["auc"], before.outputs["auc"], atol=1e-9)
    np.testing.assert_allclose(after.sensitivities.outputs["auc"]["k"], before.sensitivities.outputs["auc"]["k"], atol=1e-8)


def test_against_scipy_with_arrays_a_constraint_and_integrals_of_integrals():
    def outputs(t, y, p):
        area = integral(y.x)
        return {"each": area, "twice": integral(area[0]), "free": integral(y.z * np.sin(t)), "time": integral(1.0)}

    m = Model(lambda t, y, p: {"x": [-p.a * y.x[0] * y.z, y.x[0] - y.x[1]], "z": constraint(y.z**2, 1 + y.x[1])}, {"x": [1.0, 0.5], "z": 1.0}, {"a": 0.7}, outputs=outputs)
    z = lambda y: np.sqrt(1 + y[1])

    def by_scipy(p):
        f = lambda t, y: [-p[0] * y[0] * z(y), y[0] - y[1], y[0], y[1], y[2], z(y) * np.sin(t), 1.0]
        return solve_ivp(f, (0, 7), [1.0, 0.5, 0, 0, 0, 0, 0], "DOP853", T, rtol=1e-11, atol=1e-11).y.T[:, 2:]

    r = m.solve(T, sensitivities=True, **TIGHT)
    np.testing.assert_allclose(table(r, "outputs"), by_scipy([0.7]), atol=1e-6)
    np.testing.assert_allclose(by_p(r, "outputs"), changes(by_scipy, np.array([0.7])), atol=1e-5)
    for method in ALL:
        if method not in ONLY_ODES:
            np.testing.assert_allclose(table(m.solve(T, **tight(method, 1e-8, 1e-8)), "outputs"), table(r, "outputs"), atol=1e-5)


def test_many_solves_and_a_fit():
    ks = np.array([0.3, 0.6, 1.2])
    many = DECAY.solve_many(T, {"k": ks}, sensitivities=["k"], **PLAN, **TIGHT)
    for i, k in enumerate(ks):
        np.testing.assert_allclose(table(many, "outputs")[i], by_hand([k, *P[1:]]), atol=1e-6)
    experiments = [Experiment(T, schedule={"dose": DOSES}), Experiment([2.0, 5.0], schedule={"dose": [(1.0, 3.0)]}, t0=0.0)]
    want = lambda x: np.concatenate([by_hand([x[0], x[1], *P[2:]])[:, :2].ravel(), by_hand([x[0], x[1], *P[2:]], [2.0, 5.0], [(1.0, 3.0)])[:, :2].ravel()])
    fit = DECAY.simulator(experiments, ["k", "limit"], observe=["auc", "above"], **TIGHT)
    x = np.array([0.5, 0.7])
    np.testing.assert_allclose(fit.values(x), want(x), atol=1e-6)
    np.testing.assert_allclose(fit.jacobian(x), changes(want, x), atol=1e-5)
    w = np.random.default_rng(1).normal(size=14)
    np.testing.assert_allclose(fit.backward(x, w), w @ fit.jacobian(x), atol=1e-6)
    # A state and an integral together.
    assert DECAY.simulator(experiments, ["k"], observe=["x", "auc"]).values([0.5]).shape == (14,)


def test_through_jax(monkeypatch):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import diffeqrust.jax as own

    f = lambda p: flat_jax(DECAY.to_jax().solve(T, p, **PLAN, **TIGHT).outputs)
    flat_jax = lambda tree: jax.numpy.stack([tree[name] for name in ("auc", "above", "mean", "now")], axis=1)
    np.testing.assert_allclose(f(P), by_hand(P), atol=1e-6)
    exact = changes(by_hand, P)
    np.testing.assert_allclose(jax.jacfwd(f)(P), exact, atol=1e-5)
    many = jax.vmap(f)(np.array([P, P * 1.1]))
    np.testing.assert_allclose(many[1], by_hand(P * 1.1), atol=1e-6)
    monkeypatch.setattr(own, "FEW", 0)
    np.testing.assert_allclose(jax.jacrev(f)(P), exact, atol=1e-5)


def test_through_pytorch():
    torch = pytest.importorskip("torch")
    k = torch.tensor(0.6, dtype=torch.float64, requires_grad=True)
    r = DECAY.to_torch().solve(T, {"k": k}, **PLAN, **TIGHT)
    np.testing.assert_allclose(r.outputs["auc"].detach(), by_hand(P)[:, 0], atol=1e-6)
    r.outputs["auc"][-1].backward()
    np.testing.assert_allclose(k.grad, changes(by_hand, P)[-1, 0, 0], atol=1e-5)


def test_tolerances_for_each_state():
    r = DECAY.solve(T, solver=type(TIGHT["solver"])(rtol=1e-8, atol={"x": 1e-10}), **PLAN)
    np.testing.assert_allclose(r.outputs["auc"], by_hand(P)[:, 0], atol=1e-6)


def test_mistakes_are_explained():
    one = lambda **more: Model(lambda t, y, p: {"x": -y.x}, {"x": 1.0}, **more)
    for call, message in [
        (lambda: Model(lambda t, y, p: {"x": integral(y.x)}, {"x": 1.0}), "only for `outputs`"),
        (lambda: one(events={"e": Event(add("x", 1.0), when=lambda t, y, p: integral(y.x) - 1)}), "only for `outputs`"),
        (lambda: Model.from_function(lambda t, y: [integral(y[0])], [1.0]).solve([0, 1]), "one more state"),
        (lambda: one(outputs=lambda t, y, p: integral(y.x > 1)), "a condition is not a number"),
        (lambda: one(outputs=lambda t, y, p: integral(1 / (y.x - y.x**1.0 + t))).solve([0, 1]), "the rate of integral 1 in outputs"),
    ]:
        with pytest.raises((ValueError, TypeError, SolveError), match=message):
            call()
