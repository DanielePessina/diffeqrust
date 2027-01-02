"""`Auto`: an explicit method, and a stiff one from where the model is stiff."""
import numpy as np
import pytest

from diffeqrust import BDF, Auto, Dopri5, Event, Experiment, Model, Radau5, Rodas5P, Rosenbrock23, Tsit5, add, constraint

T = np.linspace(0, 10, 41)
PREY = Model(lambda t, y, p: {"prey": y.prey * (p.a - y.hunter), "hunter": y.hunter * (y.prey - 1)}, {"prey": 1.0, "hunter": 2.0}, {"a": 1.5})
# `x` follows a slow wave at `rate`.
FOLLOWS = Model(lambda t, y, p: {"x": -p.rate * (y.x - np.cos(t)), "z": y.x}, {"x": 0.0, "z": 0.0}, {"rate": 1e4}, events={"dose": Event(add("x"))})


@pytest.mark.parametrize("nonstiff", [Tsit5, Dopri5])
def test_a_model_that_is_not_stiff(nonstiff):
    r, alone = PREY.solve(T, solver=Auto(nonstiff=nonstiff)), PREY.solve(T, solver=nonstiff())
    assert r.stats["stiff_from"] is None
    np.testing.assert_array_equal(r.y["prey"], alone.y["prey"])
    assert "stiff_from" not in alone.stats


@pytest.mark.parametrize("stiff", [BDF, Radau5, Rodas5P, Rosenbrock23])
def test_a_stiff_model(stiff):
    plan = {"dose": [(0.0, 1.0), (5.0, 2.0)]}
    r = FOLLOWS.solve(T, schedule=plan, solver=Auto(rtol=1e-7, stiff=stiff))
    assert 0 < r.stats["stiff_from"] < 0.1 and r.stats["factorisations"] > 0
    exact = FOLLOWS.solve(T, schedule=plan, solver=Radau5(rtol=1e-10, atol=1e-12))
    np.testing.assert_allclose(r.y["z"], exact.y["z"], atol=1e-5)
    np.testing.assert_array_equal(r.event_times["dose"], exact.event_times["dose"])


def test_many_solves_each_choose():
    p = {"rate": np.array([1.0, 1e4, 2.0, 1e5])}
    r = FOLLOWS.solve_many(T, p, solver=Auto())
    np.testing.assert_array_equal(np.isnan(r.stats["stiff_from"]), [True, False, True, False])
    for i, rate in enumerate(p["rate"]):
        one = FOLLOWS.solve(T, {"rate": rate}, solver=Auto())
        np.testing.assert_array_equal(r.y["x"][i], one.y["x"])


def test_derivatives_come_from_the_stiff_method():
    options = dict(rtol=1e-5, atol=1e-8)
    for asked in ({"sensitivities": True}, {"record": True}):
        r, bdf = PREY.solve(T, solver=Auto(**options), **asked), PREY.solve(T, solver=BDF(**options), **asked)
        assert r.stats["stiff_from"] == T[0] and bdf.stats["accepted"] == r.stats["accepted"]
        np.testing.assert_array_equal(r.y["prey"], bdf.y["prey"])
    weights = {"prey": np.ones(len(T))}
    np.testing.assert_array_equal(PREY.solve(T, solver=Auto(), record=True).backward(weights).parameters["a"],
                                  PREY.solve(T, solver=BDF(), record=True).backward(weights).parameters["a"])
    fits = [PREY.simulator([Experiment(T)], ["a"], solver=solver) for solver in (Auto(), BDF())]
    np.testing.assert_array_equal(*(fit.jacobian([1.4]) for fit in fits))
    np.testing.assert_array_equal(*(fit.backward([1.4], np.ones(2 * len(T))) for fit in fits))


def test_a_constraint_or_a_mass_matrix_needs_the_stiff_method():
    m = Model(lambda t, y, p: {"x": -y.z, "z": constraint(y.z, 2 * y.x)}, {"x": 1.0, "z": 2.0})
    r = m.solve(T, solver=Auto())
    assert r.stats["stiff_from"] == 0.0
    np.testing.assert_allclose(r.y["x"], np.exp(-2 * T), atol=1e-4)
    with pytest.raises(ValueError, match="Rosenbrock23 cannot solve"):
        m.solve(T, solver=Auto(stiff=Rosenbrock23))
    heavy = Model.from_function(lambda t, y: np.array([-y[1], y[1] - 2 * y[0]]), [1.0, 2.0], mass=np.diag([1.0, 0.0]))
    r = heavy.solve(T, solver=Auto())
    assert r.stats["stiff_from"] == 0.0
    np.testing.assert_allclose(r.y[:, 0], np.exp(-2 * T), atol=1e-4)


def test_a_model_from_a_function():
    plain = Model.from_function(lambda t, y: -1e4 * (y - np.cos(t)), [0.0])
    assert 0 < plain.solve(T, solver=Auto()).stats["stiff_from"] < 0.1
    assert Model.from_function(lambda t, y: -y, [1.0]).solve(T, solver=Auto()).stats["stiff_from"] is None


@pytest.mark.parametrize("wrong", [{"nonstiff": BDF}, {"nonstiff": Tsit5(rtol=1e-3)}, {"stiff": Tsit5}, {"stiff": "bdf"}, {"rtol": -1.0}])
def test_wrong_choices(wrong):
    with pytest.raises(ValueError, match="Auto: "):
        Auto(**wrong)
