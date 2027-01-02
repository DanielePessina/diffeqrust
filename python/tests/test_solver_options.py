"""The options that change the steps and the accuracy: what they do, and which method has which."""
import numpy as np
import pytest

from diffeqrust import BDF, Auto, Dopri5, Event, KenCarp4, Kvaerno3, Kvaerno5, Model, Radau5, Rodas5P, Rosenbrock23, TRBDF2, Tsit5, add, constraint

T = np.linspace(0, 10, 11)
# `x` is pulled to a slow wave, and not in a linear way.
PULLED = Model(lambda t, y, p: {"x": -p.rate * (y.x - np.cos(t)) * (1 + y.x**2)}, {"x": 1.0}, {"rate": 50.0}, events={"dose": Event(add("x"))})
# `z` is `sin(t)`, through a constraint that is not straight.
BENT = Model(lambda t, y, p: {"x": np.cos(t) * (1 + 3 * p.bend * y.z**2), "z": constraint(y.z + p.bend * y.z**3, y.x)}, {"x": 0.0, "z": 0.0}, {"bend": 0.001})


def work(model, solver, p=None, **options):
    return model.solve(T, p or {}, solver=solver, **options).stats


@pytest.mark.parametrize("method", [BDF, TRBDF2, Kvaerno3, Kvaerno5, KenCarp4, Radau5])
def test_newtons_method(method):
    usual, tight, few = (work(PULLED, method(**given)) for given in ({}, {"newton_tol": 1e-4}, {"max_newton_iterations": 2}))
    assert tight["evals"] / tight["accepted"] > usual["evals"] / usual["accepted"]
    assert few != usual


@pytest.mark.parametrize("method", [Rodas5P, Kvaerno5, Radau5, Tsit5])
def test_safety(method):
    assert work(PULLED, method(safety_factor=0.5))["accepted"] > work(PULLED, method())["accepted"]
    assert work(PULLED, method(safety_factor=0.7 if method is Kvaerno5 else 0.9)) == work(PULLED, method())


def test_two_iterations_in_each_step():
    one, two = (work(BENT, BDF(rtol=1e-8, min_newton_iterations=least)) for least in (1, 2))
    assert one["evals"] < 2 * one["accepted"] and two["evals"] >= 2 * two["accepted"]


@pytest.mark.parametrize("method", [BDF, Rodas5P, Kvaerno3, Radau5, Tsit5])
def test_first_step(method):
    plan = {"dose": [(5.0, 1.0)]}
    short = PULLED.solve(T, schedule=plan, solver=method(first_step=1e-9))
    assert short.stats["accepted"] > PULLED.solve(T, schedule=plan, solver=method()).stats["accepted"]
    exact = PULLED.solve(T, schedule=plan, solver=Rodas5P(rtol=1e-10, atol=1e-12))
    np.testing.assert_allclose(short.y["x"], exact.y["x"], atol=1e-4)


@pytest.mark.parametrize("solver", [BDF(newton_tol=0.001, first_step=1e-5, max_newton_iterations=3, min_newton_iterations=2), Kvaerno3(newton_tol=0.1, safety_factor=0.5),
                                    Radau5(newton_tol=1e-3, safety_factor=0.5), Rodas5P(safety_factor=0.5, first_step=1e-5), Tsit5(safety_factor=0.5),
                                    Auto(nonstiff=Tsit5(safety_factor=0.8), stiff=Rodas5P(safety_factor=0.7), first_step=1e-5)])
def test_a_batch_and_derivatives_have_them_too(solver):
    rates = np.array([1.0, 20.0, 40.0, 60.0, 80.0])
    many = PULLED.solve_many(T, {"rate": rates}, solver=solver)
    usual = type(solver)()
    for i, rate in enumerate(rates):
        one = PULLED.solve(T, {"rate": rate}, solver=solver)
        np.testing.assert_allclose(many.y["x"][i], one.y["x"], rtol=1e-12)
        assert many.stats["accepted"][i] == one.stats["accepted"]
    for asked in ({"sensitivities": True}, {"record": True}):
        assert work(PULLED, solver, **asked) != work(PULLED, usual, **asked)
    gradient = PULLED.solve(T, solver=solver, record=True).backward({"x": np.ones(len(T))}).parameters["rate"]
    exact = PULLED.solve(T, solver=Radau5(rtol=1e-10, atol=1e-13), sensitivities=True)
    np.testing.assert_allclose(gradient, exact.sensitivities.y.x.rate.sum(), rtol=0.02)


def test_auto_gives_its_methods_their_own():
    stiff = {"rate": 1e4}
    usual = work(PULLED, Auto(), stiff)
    assert usual == work(PULLED, Auto(stiff=BDF(), nonstiff=Tsit5()), stiff)
    for other in (BDF(newton_tol=1e-4), BDF(min_newton_iterations=2), BDF(max_order=2), BDF(max_newton_iterations=1)):
        r = work(PULLED, Auto(stiff=other), stiff)
        assert r["stiff_from"] == usual["stiff_from"] and r["evals"] != usual["evals"]
    first, second = (work(PULLED, Auto(**given, stiff=Rodas5P(safety_factor=safety_factor)), stiff) for given, safety_factor in (({}, 0.6), ({"nonstiff": Dopri5(safety_factor=0.6)}, None)))
    both = work(PULLED, Auto(stiff=Rodas5P), stiff)
    assert first["stiff_from"] == both["stiff_from"] and first["accepted"] > both["accepted"]
    assert second["stiff_from"] != both["stiff_from"]
    # For derivatives the second method solves everything.
    assert work(PULLED, Auto(stiff=BDF(newton_tol=1e-4), rtol=1e-5), record=True)["evals"] == work(PULLED, BDF(newton_tol=1e-4, rtol=1e-5), record=True)["evals"]


def test_what_auto_has_itself_is_not_for_its_methods():
    for wrong in ({"stiff": BDF(rtol=1e-8)}, {"stiff": BDF(atol={"x": 1e-9})}, {"nonstiff": Tsit5(first_step=0.1)}, {"stiff": Radau5(max_step=1.0)}):
        with pytest.raises(ValueError, match="belongs to Auto itself"):
            Auto(**wrong)
    for wrong in ({"stiff": Tsit5}, {"stiff": Tsit5()}, {"nonstiff": BDF}, {"nonstiff": "tsit5"}, {"stiff": None}):
        with pytest.raises(ValueError, match="Auto: "):
            Auto(**wrong)


def test_a_method_refuses_what_it_does_not_have():
    for method, option in ((Tsit5, "newton_tol"), (Rodas5P, "max_newton_iterations"), (Kvaerno5, "min_newton_iterations"), (Radau5, "min_newton_iterations"),
                           (BDF, "safety_factor"), (Auto, "safety_factor"), (Auto, "newton_tol"), (Rosenbrock23, "newton_tol")):
        with pytest.raises(TypeError, match=option):
            method(**{option: 1})


@pytest.mark.parametrize("option, wrong", [("newton_tol", 0.0), ("newton_tol", 1.5), ("newton_tol", np.nan), ("first_step", 0.0), ("first_step", np.inf), ("first_step", np.nan),
                                           ("max_newton_iterations", 0), ("max_newton_iterations", 2.5), ("min_newton_iterations", 0), ("min_newton_iterations", 5)])
def test_wrong_values(option, wrong):
    with pytest.raises(ValueError, match=f"BDF: {option}"):
        BDF(**{option: wrong})
    with pytest.raises(ValueError, match="Tsit5: safety_factor"):
        Tsit5(safety_factor=1.1)
    with pytest.raises(ValueError, match="here 2"):
        BDF(min_newton_iterations=3, max_newton_iterations=2)
