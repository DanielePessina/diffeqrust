"""`atol="auto"`: each state gets an absolute tolerance that fits its largest value so far."""
import numpy as np
import pytest

from diffeqrust import BDF, Auto, Dopri5, Event, Experiment, Kvaerno5, Model, Radau5, Rodas5P, SolveError, Tsit5, add, integral, steady

T = np.linspace(0, 30, 13)
METHODS = [BDF, Radau5, Kvaerno5, Rodas5P, Tsit5, Dopri5, Auto]


def chain(unit):
    """Three states in a row, in a unit of any size. `last` gets a thousandth of the others."""
    def rhs(t, y, p):
        return {"gut": -p.ka * y.gut, "blood": p.ka * y.gut - p.ke * y.blood, "last": 1e-3 * p.ke * y.blood - 0.1 * y.last}
    return Model(rhs, {"gut": 0.0, "blood": 0.0, "last": 0.0}, {"ka": 1.0, "ke": 0.2}, events={"dose": Event(add("gut"))}), {"dose": [(0.0, unit), (12.0, unit / 2)]}


def rows(y):
    return np.stack([y[name] for name in ("gut", "blood", "last")], axis=-1)


def fine(model, plan, unit):
    size = np.array([1, 1, 1e-3]) * unit
    return rows(model.solve(T, schedule=plan, solver=Radau5(rtol=1e-11, atol=dict(zip(("gut", "blood", "last"), 1e-13 * size)))).y) / size


@pytest.mark.parametrize("method", METHODS)
def test_the_unit_of_a_model_hardly_matters(method):
    steps = []
    for unit in (2.0**-20, 1.0, 2.0**30):
        model, plan = chain(unit)
        r = model.solve(T, schedule=plan, solver=method(rtol=1e-6, atol="auto"))
        assert np.abs(rows(r.y) / unit / [1, 1, 1e-3] - fine(model, plan, unit)).max() < 1e-4
        steps.append(r.stats["accepted"])
    assert max(steps) < 1.3 * min(steps)


def test_it_finds_what_a_user_would_give():
    """A state of 1e-8 next to one of 1, which a fixed `atol` of 1e-9 does not see."""
    model = Model(lambda t, y, p: {"big": -0.1 * y.big, "small": 1e-8 * y.big - y.small}, {"big": 1.0, "small": 0.0})
    want = 1e-8 * (np.exp(-0.1 * T) - np.exp(-T)) / 0.9
    error = lambda atol: np.abs(model.solve(T, solver=BDF(atol=atol)).y.small - want).max() / 1e-8
    assert error("auto") < 2e-5 and error("auto") < 0.1 * error(1e-9)


def test_each_solve_of_a_batch_has_its_own():
    """Also with enough solves for four at once."""
    model, _ = chain(1.0)
    units = np.geomspace(1e-8, 1e6, 70)
    plans = [{"dose": [(0.0, u)]} for u in units]
    for solver in (Rodas5P(atol="auto"), BDF(atol="auto")):
        many = model.solve_many(T, schedule=plans, solver=solver)
        assert many.ok.all()
        for k in (0, 33, 69):
            np.testing.assert_array_equal(many.y["last"][k], model.solve(T, schedule=plans[k], solver=solver).y["last"])


def test_a_state_that_is_always_zero_and_an_integral():
    model = Model(lambda t, y, p: {"x": -y.x, "none": 0 * y.x}, {"x": 1e-9, "none": 0.0}, outputs=lambda t, y, p: {"area": integral(y.x)})
    r = model.solve(T, solver=BDF(atol="auto"))
    np.testing.assert_allclose(r.y.x, 1e-9 * np.exp(-T), atol=1e-14)
    np.testing.assert_allclose(r.outputs.area, 1e-9 * (1 - np.exp(-T)), atol=1e-14)
    assert not r.y.none.any()


@pytest.mark.parametrize("solver", [BDF, Radau5, Tsit5])
def test_derivatives_and_fits(solver):
    unit = 1e-10
    model, plan = chain(unit)
    f = lambda ke: model.solve(T, {"ke": ke}, schedule=plan, solver=Radau5(rtol=1e-11, atol=1e-30)).y.blood
    want = (f(0.2001) - f(0.1999)) / 2e-4
    r = model.solve(T, schedule=plan, solver=solver(atol="auto"), sensitivities=["ke"])
    np.testing.assert_allclose(r.sensitivities.y.blood.ke, want, atol=1e-4 * np.abs(want).max())
    w = np.ones(len(T)) / unit
    g = model.solve(T, schedule=plan, solver=solver(rtol=1e-7, atol="auto"), record=True).backward({"blood": w})
    assert g.parameters.ke == pytest.approx(w @ want, rel=1e-4)
    for way in ("forward", "backward"):
        sim = model.simulator([Experiment(T, schedule=plan), Experiment(T[:4], schedule=plan)], ["ke"], ["blood"], solver=solver(atol="auto"), gradient=way)
        _, gradient = sim.value_and_gradient([0.2], lambda y: (y[:13] @ w, np.append(w, np.zeros(4))))
        assert gradient[0] == pytest.approx(w @ want, rel=1e-3)


def test_a_start_at_rest():
    unit = 1e-10
    model = Model(lambda t, y, p: {"x": p.make - p.fade * y.x}, {"x": 0.0}, {"make": unit, "fade": 0.5})
    r = model.solve(T, {"fade": 1.0}, start=steady({"fade": 0.5}), solver=BDF(atol="auto"))
    np.testing.assert_allclose(r.y.x, unit * (1 + np.exp(-T)), atol=1e-5 * unit)


@pytest.mark.parametrize("method", [BDF, Radau5, Kvaerno5, Rodas5P])
def test_states_that_fade_are_at_rest(method):
    """`b` is large for a while, and then zero like `a`. The run to rest must not take the last digits of them for a change."""
    model = Model(lambda t, y, p: {"a": -y.a, "b": y.a - 0.3 * y.b * y.b - 0.01 * y.b, "c": 1e3 * y.b - y.c + 1}, {"a": 100.0, "b": 0.0, "c": 0.0})
    r = model.solve(T, start=steady(), solver=method(atol="auto"))
    np.testing.assert_allclose(r.y.c, 1, rtol=1e-4)


def test_a_model_from_a_function():
    model = Model.from_function(lambda t, y: np.array([-y[0], y[0] - 0.1 * y[1]]), np.array([1e-9, 0.0]))
    want = 1e-9 * (np.exp(-0.1 * T) - np.exp(-T)) / 0.9
    np.testing.assert_allclose(model.solve(T, solver=BDF(atol="auto")).y[:, 1], want, atol=1e-14)
    many = model.solve_many(T, start=np.array([[1e-9, 0], [1e3, 0]]), solver=BDF(atol="auto"))
    np.testing.assert_allclose(many.y[1, :, 1], 1e12 * want, atol=1e-2)


def test_a_solve_that_fails_still_says_why():
    with pytest.raises(SolveError, match="no step was short enough"):
        Model(lambda t, y, p: {"x": y.x**2}, {"x": 1.0}).solve([0, 2], solver=BDF(atol="auto"))


def test_what_auto_cannot_be():
    with pytest.raises(ValueError, match="'auto'"):
        BDF(atol="automatic")
    with pytest.raises(ValueError, match="rtol above 0"):
        BDF(rtol=0.0, atol="auto")
