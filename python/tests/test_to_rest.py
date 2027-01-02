"""Infinity as the last time: the state at rest, against known solutions and differences."""
import numpy as np
import pytest

from diffeqrust import BDF, Auto, Event, Experiment, Kvaerno5, Model, Radau5, Rodas5P, SolveError, Tsit5, add, integral, steady

P = {"make": 3.0, "fade": 0.2, "bind": 0.5, "leave": 0.3}


def _rhs(t, y, p):
    bound = p.bind * y.a * y.free - p.leave * y.pair
    return {"a": p.make - p.fade * y.a - bound, "free": -bound, "pair": bound}


# `free + pair` stays as it is at the start, which is 1.
MODEL = Model(_rhs, {"a": 0.0, "free": 1.0, "pair": 0.0}, P, events={"pour": Event(add("a")), "bring": Event(add("free"), delay=5.0)},
              outputs=lambda t, y, p: {"twice": 2 * y.pair})
# It swings, and comes to rest only with `damp`.
SWING = Model(lambda t, y, p: {"x": p.turn * y.v - p.damp * y.x, "v": -p.turn * y.x - p.damp * y.v}, {"x": 1.0, "v": 0.0}, {"turn": 1.0, "damp": 1.0})
T = [0.0, 1.0, np.inf]


def pair(fade=0.2, bind=0.5, total=1.0):
    """How much is bound at rest."""
    k = bind * P["make"] / fade
    return total * k / (k + P["leave"])


def slope(f, x):
    return (f(x + 1e-5) - f(x - 1e-5)) / 2e-5


@pytest.mark.parametrize("solver", [BDF, Radau5, Kvaerno5, Rodas5P, Auto])
def test_the_last_state_is_at_rest_and_has_derivatives(solver):
    solver = solver(rtol=1e-8, atol=1e-11)
    r = MODEL.solve(T, solver=solver, sensitivities=["fade"])
    assert r.t.tolist() == T
    np.testing.assert_allclose([r.y.pair[-1], r.outputs.twice[-1]], [pair(), 2 * pair()], rtol=1e-7)
    np.testing.assert_allclose(r.y.pair[1], MODEL.solve([0, 1], solver=solver).y.pair[-1], rtol=1e-6)
    np.testing.assert_allclose(r.sensitivities.y.pair.fade[-1], slope(pair, 0.2), rtol=1e-5)
    g = MODEL.solve(T, solver=solver, record=True).backward({"pair": np.array([0.0, 0.0, 1.0])})
    np.testing.assert_allclose([g.parameters["fade"], g.start["free"]], [slope(pair, 0.2), pair()], rtol=1e-5)


def test_many_solves_of_which_one_does_not_come_to_rest():
    r = SWING.solve_many(T, {"damp": [1.0, 0.0, 0.5]})
    assert r.ok.tolist() == [True, False, True]
    np.testing.assert_allclose(r.y.x[[0, 2], -1], 0, atol=1e-9)
    np.testing.assert_allclose(r.y.x[1, :2], [1, np.cos(1)], rtol=1e-4)
    assert np.isnan(r.y.x[1, -1])


@pytest.mark.parametrize("pour, event", [(5e6, "pour"), (2e6, "bring")])
def test_the_schedule_comes_first(pour, event):
    # It is far behind the usual length of a run to rest.
    r = MODEL.solve(T, schedule={event: [(pour, 1.0)]})
    np.testing.assert_allclose(r.y.pair[-1], pair(total=2.0 if event == "bring" else 1.0), rtol=1e-4)


def test_from_rest_to_rest():
    r = MODEL.solve([0.0, np.inf], {"bind": 0.1}, start=steady({"bind": 0.5}), sensitivities=["bind"])
    np.testing.assert_allclose(r.y.pair, [pair(), pair(bind=0.1)], rtol=1e-4)
    np.testing.assert_allclose(r.sensitivities.y.pair.bind, [0, slope(lambda b: pair(bind=b), 0.1)], rtol=1e-3, atol=1e-9)


@pytest.mark.parametrize("gradient", ["forward", "backward"])
def test_a_fit(gradient):
    # The first experiment has one measurement at rest, the second one none.
    sim = MODEL.simulator([Experiment([1.0, np.inf], t0=0.0), Experiment([2.0], t0=0.0), Experiment([np.inf], t0=0.0, parameters={"bind": 0.1})],
                          ["fade"], observe="pair", solver=BDF(rtol=1e-9, atol=1e-12), gradient=gradient)
    values = sim.values([0.2])
    np.testing.assert_allclose(values[[1, 3]], [pair(), pair(bind=0.1)], rtol=1e-6)
    np.testing.assert_allclose(values[[0, 2]], MODEL.solve([0, 1, 2], solver=BDF(rtol=1e-9, atol=1e-12)).y.pair[1:], rtol=1e-6)
    _, found = sim.value_and_gradient([0.2], lambda v: (v.sum(), np.ones(4)))
    np.testing.assert_allclose(found, [slope(lambda x: sim.values([x]).sum(), 0.2)], rtol=1e-4)
    failing = SWING.simulator([Experiment([1.0, np.inf], t0=0.0)], ["damp"])
    assert np.isnan(failing.values([0.0])).any() and "did not come to rest" in failing.errors[0]


@pytest.mark.parametrize("model, p, message", [
    (SWING, {"damp": 0.0}, "the solve to infinity did not come to rest in .* give a late time in place of infinity"),
    (Model(lambda t, y, p: {"x": p.k}, {"x": 1.0}, {"k": 1.0}), {}, r"did not come to rest by t = 2e\+06: 'x' still changes the most, at a rate of 1\."),
])
def test_a_model_without_rest_is_an_error(model, p, message):
    with pytest.raises(SolveError, match=message):
        model.solve([0.0, np.inf], p)


@pytest.mark.parametrize("t, options, message", [
    ([0, np.inf], dict(solver=Tsit5()), "Tsit5 would need too many steps"),
    ([0, -1, -np.inf], {}, "goes forwards in time"),
    ([0, np.inf, 3], {}, "one direction"),
])
def test_what_cannot_be_asked(t, options, message):
    with pytest.raises(ValueError, match=message):
        MODEL.solve(t, **options)


def test_an_integral_has_no_end():
    model = Model(lambda t, y, p: {"x": -y.x}, {"x": 1.0}, outputs=lambda t, y, p: {"area": integral(y.x)})
    with pytest.raises(ValueError, match="`integral`"):
        model.solve([0, np.inf])


def test_a_model_from_a_function():
    r = Model.from_function(lambda t, y: 1 - y, [0.0, 5.0]).solve(T)
    np.testing.assert_allclose(r.y[-1], [1, 1], rtol=1e-6)


def test_in_jax_and_pytorch():
    jax, torch = pytest.importorskip("jax"), pytest.importorskip("torch")
    jax.config.update("jax_enable_x64", True)
    inside = MODEL.to_jax()
    last = lambda fade: inside.solve(np.array(T), {"fade": fade}).y.pair[-1]
    np.testing.assert_allclose([last(0.2), jax.grad(last)(0.2), jax.jacfwd(last)(0.2)], [pair(), *[slope(pair, 0.2)] * 2], rtol=1e-4)
    fade = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
    MODEL.to_torch().solve(T, {"fade": fade}).y.pair[-1].backward()
    np.testing.assert_allclose(fade.grad.item(), slope(pair, 0.2), rtol=1e-4)
