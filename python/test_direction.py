"""`Directions`, of which the `Simulator` is made: how the state changes when many parameters move together, in one column."""
import numpy as np
import pytest

from diffeqrust import BDF, Model, Radau5, SolveError
from diffeqrust.shape import flat
from diffeqrust.task import Directions
from tables import TIGHT, by_p, lead, table
from test_events import DOSES, DRUG, GIVEN
from test_model import BOEHM, boehm
from test_outputs import MODEL
from test_sensitivities import LIFT, LIFTED, TIMES, P
from test_shapes import OWN, OWN_START, own_body


def along(model, *speeds):
    """Asks for these directions. Each is given as the parameters are; what is left out stands still."""
    return dict(sensitivities=Directions([model._p_shape.rows(one) for one in speeds]))


def rows(r, what="y"):
    """Times x numbers x directions."""
    return flat(getattr(r.sensitivities, what), 1 + lead(r), after=1)


def close(model, times, p, speeds, tol=1e-6, **extra):
    """Solves along `speeds`, and compares with the sum of the sensitivities, which have their own tests."""
    r = model.solve(times, p, **along(model, speeds), **extra, **TIGHT)
    full = model.solve(times, p, sensitivities=True, **extra, **TIGHT)
    np.testing.assert_allclose(rows(r)[..., 0], by_p(full) @ speeds, atol=tol)
    return r, full


def test_doses_delays_and_outputs():
    # Every parameter moves: also the dose, its delay, and the end of the infusion.
    speeds = np.array([0.3, -0.1, 1.0, 0.5, 0.2, -0.4])
    r, full = close(MODEL, TIMES, P, speeds, schedule={"dose": DOSES})
    np.testing.assert_allclose(rows(r, "outputs")[..., 0], by_p(full, "outputs") @ speeds, atol=1e-6)
    assert r.sensitivities.y["blood"].shape == (7, 1) and r.sensitivities.outputs["both"].shape == (7, 2, 1)
    np.testing.assert_array_equal(r.sensitivities.y["blood"], rows(r)[:, 1])


def test_two_doses_at_the_very_moment_the_infusion_ends():
    close(DRUG, [0, 2.5, 5], [1.5, 0.3, 2.0, 3.0, 0.7, 0.0], np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]), schedule={"dose": [(3.0, 5.0), (3.0, 7.0)]})


def test_a_dose_at_the_start():
    close(DRUG, TIMES, [1.5, 0.3, 2.0, 3.3, 0.7, 0.0], np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]), schedule={"dose": [(0.0, 10.0)]})


def test_a_direction_of_many_parameters_keeps_the_tolerance():
    """Diffusion with a conductivity in each of 500 cells. The error must not grow with their number."""
    n = 500

    def rhs(t, y, p):
        flow = np.concatenate([[0.0], p[1:] * (y[1:] - y[:-1]) * n * n * 0.01, [0.0]])
        return flow[1:] - flow[:-1] - 0.5 * y

    m = Model(rhs, np.exp(-50 * (np.linspace(0, 1, n) - 0.5) ** 2), np.ones(n))
    speeds, times = np.random.default_rng(0).normal(size=n), np.linspace(0, 1, 11)
    usual, exact = (m.solve(times, solver=solver, **along(m, speeds)).sensitivities.y for solver in (BDF(), BDF(rtol=1e-10, atol=1e-13)))
    np.testing.assert_allclose(usual, exact, rtol=0, atol=3e-6 * np.abs(exact).max())


def test_events_that_the_state_causes():
    close(LIFT, [0, 1, 2.5, 6], LIFTED, np.array([0.2, 0.1, 0.03, -0.1, 0.3, 0.2]), tol=1e-5)


def test_boehm_with_sizes_that_differ_by_ten_decades():
    p = np.array(list(boehm.PARAMETERS.values()))
    speeds = p * [1, -1, 0.5, 2, 1, -0.3, 0.1]
    close(BOEHM, [0, 5, 60, 240], p, speeds, tol=1e-4)
    # It is the derivative of the solution on this line, by differences without any sensitivities.
    on_line = lambda h: table(BOEHM.solve([0, 5, 60, 240], p + h * speeds, solver=Radau5(rtol=1e-12, atol=1e-11)))
    r = BOEHM.solve([0, 5, 60, 240], p, **along(BOEHM, speeds), **TIGHT)
    np.testing.assert_allclose(rows(r)[..., 0], (8 * (on_line(1e-3) - on_line(-1e-3)) - on_line(2e-3) + on_line(-2e-3)) / 12e-3, atol=1e-4)


def test_a_parameter_close_to_zero_makes_it_less_exact_but_not_wrong():
    # Its size, 1e-12, stands for the whole column in the error test. JAX will pass such directions.
    m = Model(lambda t, y, p: {"x": -(p.k + p.q) * y.x}, {"x": 1.0}, {"k": 1.0, "q": 1.0})
    times = np.linspace(0, 5, 11)
    r = m.solve(times, [1.0, 1e-12], **along(m, [1.0, 1.0]))
    np.testing.assert_allclose(r.sensitivities.y["x"][:, 0], -2 * times * np.exp(-times), atol=2e-5)


def test_one_parameter_is_its_sensitivity():
    r = DRUG.solve(TIMES, GIVEN, schedule={"dose": DOSES}, **along(DRUG, {"ke": 1.0}))
    alone = DRUG.solve(TIMES, GIVEN, schedule={"dose": DOSES}, sensitivities=["ke"])
    np.testing.assert_array_equal(rows(r), by_p(alone))


def test_parts_and_arrays():
    m = Model(own_body, start=OWN_START, parameters=OWN, outputs=lambda t, y, p: y.liver.layers * p.liver.d)
    r = m.solve([0, 1, 3], **along(m, {"liver": {"d": [1.0, 0.0, 2.0]}}), **TIGHT)
    full = m.solve([0, 1, 3], sensitivities=["liver.d"], **TIGHT)
    np.testing.assert_allclose(r.sensitivities.y["liver"]["layers"][..., 0], full.sensitivities.y["liver"]["layers"]["liver"]["d"] @ [1, 0, 2], atol=1e-7)
    np.testing.assert_allclose(r.sensitivities.outputs[..., 0], full.sensitivities.outputs["liver"]["d"] @ [1, 0, 2], atol=1e-7)


def test_a_direction_for_each_solve():
    p, speeds = np.tile(P, (5, 1)), np.zeros((5, 6))
    p[:, 1] += np.linspace(0, 0.2, 5)
    speeds[:, 1], speeds[2:, 5] = np.arange(5), 0.5  # The first solve does not move at all.
    r = MODEL.solve_many(TIMES, p, schedule={"dose": DOSES}, **along(MODEL, speeds))
    assert r.sensitivities.y["blood"].shape == (5, 7, 1) and r.sensitivities.outputs["both"].shape == (5, 7, 2, 1)
    np.testing.assert_array_equal(rows(r)[0], 0)
    for i in range(5):
        one = MODEL.solve(TIMES, p[i], schedule={"dose": DOSES}, **along(MODEL, speeds[i]))
        np.testing.assert_allclose(rows(r)[i], rows(one), rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(rows(r, "outputs")[i], rows(one, "outputs"), rtol=1e-12, atol=1e-14)
    shared = MODEL.solve_many(TIMES, p, schedule={"dose": DOSES}, **along(MODEL, {"ke": 1.0}))
    np.testing.assert_array_equal(rows(shared)[3], rows(MODEL.solve(TIMES, p[3], schedule={"dose": DOSES}, **along(MODEL, {"ke": 1.0}))))


def test_several_directions_at_once():
    p = np.tile(P, (4, 1))
    p[:, 1] += np.linspace(0, 0.2, 4)
    # They share parameters, one stands still, and the last differs between the solves.
    several = [{"ke": 1.0, "lag": 0.5}, {}, {"ka": -1.0, "ke": 2.0}, {"fraction": np.arange(4.0)}]
    r = MODEL.solve_many(TIMES, p, schedule={"dose": DOSES}, **along(MODEL, *several), **TIGHT)
    assert r.sensitivities.y["blood"].shape == (4, 7, 4) and r.sensitivities.outputs["both"].shape == (4, 7, 2, 4)
    for i, d in enumerate(several):
        one = MODEL.solve_many(TIMES, p, schedule={"dose": DOSES}, **along(MODEL, d), **TIGHT)
        np.testing.assert_allclose(rows(r)[..., i], rows(one)[..., 0], atol=1e-6)
        np.testing.assert_allclose(r.sensitivities.outputs["both"][..., i], one.sensitivities.outputs["both"][..., 0], atol=1e-6)
    alone = MODEL.solve(TIMES, p[2], schedule={"dose": DOSES}, **along(MODEL, *np.eye(6)), **TIGHT)
    full = MODEL.solve(TIMES, p[2], schedule={"dose": DOSES}, sensitivities=True, **TIGHT)
    np.testing.assert_array_equal(rows(alone), by_p(full))
    np.testing.assert_array_equal(rows(alone, "outputs"), by_p(full, "outputs"))


def test_mistakes_are_explained():
    root = Model(lambda t, y, p: {"x": -y.x}, lambda p: {"x": np.sqrt(p.a)}, {"a": 1.0})
    for call, message in [
        (lambda: root.solve([0, 2], [0.0], **along(root, {"a": 1.0})), "the derivative of x along direction 0 is inf"),
    ]:
        with pytest.raises((ValueError, SolveError), match=message):
            call()
