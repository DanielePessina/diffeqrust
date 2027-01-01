"""`steady`: starts at rest, against long solves, known solutions and differences."""
import numpy as np
import pytest

from diffeqrust import (BDF, Auto, Event, Experiment, Kvaerno5, Model, Radau5, Rodas5P, SolveError, Tsit5, add, balance, integral, steady)
from diffeqrust import model as model_file

T = np.linspace(0, 20, 9)
P = {"make": 3.0, "fade": 0.2, "bind": 0.5, "leave": 0.3, "dose": 0.0, "scale": 2.0}


def _rhs(t, y, p):
    bound = p.bind * y.a * (1 + p.dose) * y.free - p.leave * y.pair
    return {"a": p.make - p.fade * y.a - bound, "free": -bound, "pair": bound}


# `free + pair` stays what it is at the start, so the equations at rest alone do not say where the model comes to rest.
MODEL = Model(_rhs, lambda p: {"a": 0.0, "free": p.make / 3, "pair": 0.5}, P, events={"pour": Event(add("a"))},
              outputs=lambda t, y, p: {"seen": p.scale * y.pair, "area": integral(y.a)})
FINE = dict(rtol=1e-9, atol=1e-12)


def at_rest(p):
    """The known state at rest."""
    p = P | p
    a, total = p["make"] / p["fade"], p["make"] / 3 + 0.5
    k = p["bind"] * (1 + p["dose"]) * a
    return np.array([a, total * p["leave"] / (k + p["leave"]), total * k / (k + p["leave"])])


def row(y):
    return np.stack([y[name] for name in ("a", "free", "pair")], axis=-1)


@pytest.mark.parametrize("solver", [BDF, Radau5, Kvaerno5, Rodas5P, Tsit5, Auto])
def test_the_solve_begins_at_rest_and_goes_on_with_its_own_parameters(solver):
    solver = solver(rtol=1e-8, atol=1e-11)
    r = MODEL.solve(T, {"dose": 4.0}, start=steady({"dose": 0.5}), solver=solver)
    np.testing.assert_allclose(row(r.y)[0], at_rest({"dose": 0.5}), rtol=1e-7)
    same = MODEL.solve(T, {"dose": 4.0}, start=dict(zip(("a", "free", "pair"), at_rest({"dose": 0.5}))), solver=solver)
    np.testing.assert_allclose(row(r.y), row(same.y), rtol=1e-6)
    assert r.outputs.area[0] == 0


def test_without_parameters_it_stays_at_rest():
    r = MODEL.solve(T, {"bind": 0.1}, start=steady())
    np.testing.assert_allclose(row(r.y), np.tile(at_rest({"bind": 0.1}), (len(T), 1)), rtol=1e-5)


def test_what_is_not_given_is_as_in_the_solve():
    r = MODEL.solve(T, {"fade": 0.7, "dose": 1.0}, start=steady({"dose": 0.0}))
    np.testing.assert_allclose(row(r.y)[0], at_rest({"fade": 0.7}), rtol=1e-5)


@pytest.fixture
def runs(monkeypatch):
    """How many solves each call of the solver makes."""
    found, once = [], model_file.Model._run_once
    monkeypatch.setattr(model_file.Model, "_run_once", lambda self, task, *more: found.append(len(task.p)) or once(self, task, *more))
    return found


def test_solves_with_the_same_run_share_it(runs):
    r = MODEL.solve_many(T, {"dose": np.linspace(0, 5, 20), "scale": np.linspace(1, 2, 20)}, start=steady({"dose": 0.0}), sensitivities=["bind", "dose"])
    assert runs == [1, 20] and r.ok.all()
    MODEL.solve_many(T, {"dose": np.linspace(0, 5, 20), "fade": np.repeat([0.1, 0.2], 10)}, start=steady({"dose": 0.0}))
    assert runs[2:] == [2, 20]
    r = MODEL.solve_many(T, start=steady({"dose": np.array([0.0, 1.0, 0.0])}))
    assert runs[4:] == [2, 3]
    np.testing.assert_allclose(row(r.y)[:, 0], [at_rest({"dose": d}) for d in (0, 1, 0)], rtol=1e-5)


# Derivatives.

def by_difference(f, x):
    steps = 1e-4 * np.maximum(np.abs(x), 1)
    return np.stack([(f(x + h) - f(x - h)) / (2 * h.sum()) for h in np.diag(steps)], axis=-1)


NAMES = ["make", "fade", "bind", "leave", "scale", "dose"]


def _seen(x, before):
    r = MODEL.solve(T, dict(zip(NAMES, x)), start=steady({"dose": before}), schedule={"pour": [(5.0, 2.0)]}, solver=Radau5(rtol=1e-11, atol=1e-13))
    return np.stack([r.y.free, r.outputs.seen, r.outputs.area], axis=1)


X = np.array([3.0, 0.2, 0.5, 0.3, 2.0, 1.5])
SOLVERS = [BDF(**FINE), Radau5(**FINE), Kvaerno5(**FINE), Rodas5P(**FINE), Tsit5(**FINE), Auto(**FINE)]


@pytest.mark.parametrize("solver", SOLVERS, ids=lambda s: type(s).__name__)
def test_derivatives_go_through_the_run(solver):
    plan, p = {"pour": [(5.0, 2.0)]}, dict(zip(NAMES, X))
    want = by_difference(lambda x: _seen(x, 0.5), X)
    r = MODEL.solve(T, p, start=steady({"dose": 0.5}), schedule=plan, solver=solver, sensitivities=NAMES)
    s = r.sensitivities
    found = np.stack([np.stack([part[name] for name in NAMES], axis=-1) for part in (s.y.free, s.outputs.seen, s.outputs.area)], axis=1)
    size = np.abs(want).max(axis=(0, 1))
    np.testing.assert_allclose(found / size, want / size, atol=2e-5)

    w = np.random.default_rng(0).normal(size=(len(T), 3))
    r = MODEL.solve(T, p, start=steady({"dose": 0.5}), schedule=plan, solver=solver, record=True)
    g = r.backward({"free": w[:, 0]}, {"seen": w[:, 1], "area": w[:, 2]})
    total = np.einsum("tk,tkp->p", w, want)
    np.testing.assert_allclose([g.parameters[name] for name in NAMES], total, atol=2e-5 * np.abs(total).max())
    # By what was given for the run itself.
    by_before = by_difference(lambda x: np.sum(w * _seen(X, x[0])), np.array([0.5]))
    np.testing.assert_allclose(g.start.dose, by_before, rtol=1e-4)
    assert g.start.make == 0 and g.schedule.pour.shape == (1, 2)
    along = r.forward({"bind": 1.0})
    np.testing.assert_allclose(along.y.free, want[:, 0, 2], atol=2e-5 * np.abs(want[..., 2]).max())


def test_many_go_back_through_one_run(runs):
    doses, w = np.array([0.0, 1.0, 4.0]), np.ones((3, len(T)))
    many = MODEL.solve_many(T, {"dose": doses}, start=steady({"dose": 0.0}), record=True)
    assert runs == [1, 3]
    together = many.backward({"free": w})
    for k, dose in enumerate(doses):
        one = MODEL.solve(T, {"dose": dose}, start=steady({"dose": 0.0}), record=True).backward({"free": w[k]})
        for name in P:
            np.testing.assert_allclose(together.parameters[name][k], one.parameters[name], rtol=1e-12)


# Fits.

def test_a_fit_with_steady_starts():
    experiments = [
        Experiment(T, parameters={"dose": 2.0}, start=steady({"dose": 0.0})),
        Experiment(T[:5], parameters={"dose": 4.0}, start=steady({"dose": "before"})),
        Experiment(T, parameters={"dose": 1.0}),
        Experiment(T, parameters={"dose": 1.0}, start=steady({"dose": 0.0, "fade": "fade_before"}, t_max=1e5)),
    ]
    sims = {way: MODEL.simulator(experiments, ["bind", "fade", "scale", "before", "fade_before"], "seen", log10=["bind"], solver=Radau5(**FINE), gradient=way)
            for way in ("forward", "backward")}
    sim = sims["forward"]
    x = np.array([np.log10(0.5), 0.25, 1.5, 0.7, 0.4])
    values = sim.values(x)
    r = MODEL.solve(T[:5], {"dose": 4.0, "fade": 0.25, "scale": 1.5}, start=steady({"dose": 0.7}), solver=Radau5(**FINE))
    np.testing.assert_allclose(values[9:14], r.outputs.seen, rtol=1e-9)
    want = by_difference(sim.values, x)
    np.testing.assert_allclose(sim.jacobian(x), want, atol=1e-5 * np.abs(want).max())
    v, w = np.array([0.3, -1.0, 0.5, 2.0, 1.0]), np.random.default_rng(1).normal(size=len(values))
    np.testing.assert_allclose(sim.forward(x, v), want @ v, atol=1e-5 * np.abs(want @ v).max())
    loss = lambda y: (w @ y, w)
    for way in sims.values():
        np.testing.assert_allclose(way.value_and_gradient(x, loss)[1], w @ want, atol=1e-5 * np.abs(w @ want).max())


def test_a_fit_gives_columns_in_several_parts():
    """A model with so many states and unknowns that each solve is made more than once."""
    n = 40
    chain = Model(lambda t, y, p: p.k * (np.concatenate([p.flow[None] if np.ndim(p.flow) else np.array([p.flow]), y[:-1]]) - y), np.zeros(n), {"k": np.linspace(1, 2, n), "flow": 1.0})
    sim = chain.simulator([Experiment([0, 1, 5], parameters={"flow": 2.0}, start=steady({"flow": 1.0}))], ["k"], solver=Radau5(**FINE))
    x = np.linspace(1, 2, n)
    jacobian = sim.jacobian(x)
    h = np.eye(n)[7] * 1e-4
    np.testing.assert_allclose(jacobian[:, 7], (sim.values(x + h) - sim.values(x - h)) / 2e-4, atol=1e-5)


# What has no rest.

PREY = Model(lambda t, y, p: {"prey": y.prey * (p.a - y.hunter), "hunter": y.hunter * (y.prey - 1)}, {"prey": 1.0, "hunter": 2.0}, {"a": 1.5})


def test_an_oscillation_is_an_error():
    with pytest.raises(SolveError, match=r"steady start did not come to rest in 2000 steps, which took it to t = .*'(prey|hunter)' still changes the most, at a rate of"):
        PREY.solve(T, start=steady(), solver=BDF(max_steps=2000))
    with pytest.raises(SolveError, match=r"did not come to rest by t_max = 30: .*give a larger t_max"):
        PREY.solve(T, start=steady(t_max=30))


def test_what_grows_or_is_slow_is_an_error():
    grows = Model(lambda t, y, p: {"still": 0 * y.still, "x": 1 + 0 * y.x}, {"still": 1.0, "x": 0.0})
    with pytest.raises(SolveError, match="by t_max = 1e[+]06: 'x' still changes the most, at a rate of 1. "):
        grows.solve(T, start=steady())
    slow = Model(lambda t, y, p: {"x": -p.k * (y.x - 2)}, {"x": 0.0}, {"k": 1e-7})
    with pytest.raises(SolveError, match="larger t_max"):
        slow.solve(T, start=steady())
    assert slow.solve(T, start=steady(t_max=1e9)).y.x[0] == pytest.approx(2, rel=1e-6)


def test_one_that_fails_does_not_stop_the_others():
    decay = Model(lambda t, y, p: {"x": p.make - p.fade * y.x}, {"x": 0.0}, {"make": 1.0, "fade": 1.0})
    for more in ({}, {"record": True}, {"sensitivities": ["make"]}):
        r = decay.solve_many(T, {"fade": np.array([1.0, 0.0, 2.0])}, start=steady(), **more)
        assert r.ok.tolist() == [True, False, True] and "did not come to rest" in r.error[1]
        assert np.isnan(r.y.x[1]).all() and r.y.x[2, 0] == pytest.approx(0.5)
        if "record" in more:
            by = r.backward({"x": np.ones((3, len(T)))}).parameters.make
            np.testing.assert_allclose(by, [9, np.nan, 4.5], rtol=1e-5)
    sim = decay.simulator([Experiment(T, parameters={"fade": f}, start=steady()) for f in (1.0, 0.0)], ["make"])
    assert np.isnan(sim.values([1.0])).tolist() == [False] * 9 + [True] * 9 and "rest" in sim.errors[1]


@pytest.mark.parametrize("t_max", [0, -1, np.inf, np.nan])
def test_a_bad_t_max(t_max):
    with pytest.raises(ValueError, match="t_max is a time above 0"):
        steady(t_max=t_max)


def test_a_parameter_that_the_model_does_not_have():
    with pytest.raises(ValueError, match="no parameter 'dosis'"):
        MODEL.solve(T, start=steady({"dosis": 1.0}))
    with pytest.raises(ValueError, match="use solve_many"):
        MODEL.solve(T, start=steady({"dose": np.zeros(3)}))


# Other kinds of models.

def test_equations_see_the_time_before_the_start():
    lamp = Model(lambda t, y, p: {"x": np.where(t >= 0, 5.0, 1.0) - y.x}, {"x": 0.0})
    r = lamp.solve(T, start=steady())
    np.testing.assert_allclose(r.y.x, 5 - 4 * np.exp(-T), rtol=1e-4)
    with pytest.raises(SolveError, match="'x' still changes the most"):  # It went on only ten units of time before the start.
        lamp.solve([10.0, 11.0], start=steady())


def test_a_model_with_a_balance():
    def rhs(t, y, p):
        return {"total": p.make - p.fade * y.free, "free": balance(y.free * (1 + p.hold), y.total)}

    held = Model(rhs, {"total": 1.0, "free": 0.5}, {"make": 1.0, "fade": 0.5, "hold": 1.0})
    r = held.solve(T, {"hold": 3.0}, start=steady({"hold": 1.0}), sensitivities=["fade", "hold"], solver=Radau5(**FINE))
    assert r.y.total[0] == pytest.approx(4) and r.y.free[0] == pytest.approx(1)
    f = lambda x: held.solve(T, {"fade": x[0], "hold": x[1]}, start=steady({"hold": 1.0}), solver=Radau5(**FINE)).y.free
    want = by_difference(f, np.array([0.5, 3.0]))
    np.testing.assert_allclose(np.stack([r.sensitivities.y.free.fade, r.sensitivities.y.free.hold], 1), want, atol=1e-5)


def test_a_model_from_a_function():
    plain = Model.from_function(lambda t, y: np.array([1 - y[0], y[0] - 2 * y[1]]), np.zeros(2))
    np.testing.assert_allclose(plain.solve(T, start=steady()).y, np.tile([1, 0.5], (len(T), 1)), rtol=1e-5)
    with pytest.raises(SolveError, match="still changes the most"):
        Model.from_function(lambda t, y: np.array([1.0]), np.zeros(1)).solve(T, start=steady())


def test_an_event_that_ends_the_run():
    ends = Model(lambda t, y, p: {"x": 1 - y.x}, {"x": 0.0}, events={"half": Event(when=lambda t, y, p: y.x - 0.5, stop=True)})
    with pytest.raises(SolveError, match="steady start: an event ended"):
        ends.solve(T, start=steady())


def test_in_jax_and_pytorch():
    jax, torch = pytest.importorskip("jax"), pytest.importorskip("torch")
    jax.config.update("jax_enable_x64", True)
    w, solver = np.arange(1.0, 10.0), Radau5(**FINE)

    def misfit(x):
        r = MODEL.solve(T, {"bind": x[0], "dose": 2.0}, start=steady({"dose": x[1]}), solver=solver)
        return np.sum(w * r.y.free)

    want = by_difference(misfit, np.array([0.5, 0.3]))
    inside = MODEL.to_jax()
    loss = lambda x: (w * inside.solve(T, {"bind": x[0], "dose": 2.0}, start=steady({"dose": x[1]}), solver=solver).y.free).sum()
    for way in (jax.grad, jax.jacfwd):
        np.testing.assert_allclose(way(loss)(np.array([0.5, 0.3])), want, rtol=1e-4)
    x = torch.tensor([0.5, 0.3], dtype=torch.float64, requires_grad=True)
    r = MODEL.to_torch().solve(T, {"bind": x[0], "dose": 2.0}, start=steady({"dose": x[1]}), solver=solver)
    (torch.tensor(w) * r.y.free).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), want, rtol=1e-4)
