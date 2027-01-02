"""`Misfit`: the likelihood of measurements and its gradient, against formulas by hand."""
from dataclasses import replace

import numpy as np
import pytest

from diffeqrust import BDF, Event, Experiment, Model, add
from misfit import Measurement, Misfit


def seen(t, y, p):
    return {"scaled": {"value": p.offset + p.scale * y.x, "noise": p.sd},
            # This one reads the time and a parameter of the equations, and its noise grows with the state.
            "direct": {"value": y.x**2 + p.k * t, "noise": 0.1 + 0.2 * y.x}}


USUAL = {"k": 1.0, "first": 1.0, "other": 0.0, "scale": 1.0, "offset": 0.0, "sd": 1.0}
DECAY = Model(lambda t, y, p: {"x": -p.k * y.x}, lambda p: {"x": p.first}, USUAL, outputs=seen)
ROWS = [Measurement("scaled", 1.0, 3.0, {"scale": "scale_A", "offset": 0.5, "sd": "sd"}),
        Measurement("direct", 2.0, 0.9, {}, 1),
        Measurement("scaled", 0.0, 7.0, {"scale": "scale_B", "offset": "offset", "sd": 0.3}, 1),
        Measurement("scaled", 1.0, 2.5, {"scale": "scale_A", "offset": 0.5, "sd": "sd"}),
        Measurement("direct", 0.5, 2.0, {}, 0)]
UNKNOWN = ["sd", "k", "scale_A", "offset", "scale_B"]
LOGS = ["k", "scale_B", "sd"]
X = np.array([-0.5, -0.3, 1.4, 0.2, 0.4])
FIRST = np.array([2.0, 3.0])  # The start in each experiment.


def fit(rows=ROWS, unknown=UNKNOWN, log10=LOGS, fixed={}, **more):
    return Misfit(DECAY, [Experiment([0], parameters={"first": first, **fixed}) for first in FIRST], rows, unknown, log10, solver=BDF(rtol=1e-10, atol=1e-10), **more)


def by_hand(x):
    """What is shown, and the noise."""
    sd, k, scale_a, offset, scale_b = np.where([n in LOGS for n in UNKNOWN], 10.0**x, x)
    at = lambda experiment, t: FIRST[experiment] * np.exp(-k * t)
    shown = np.array([0.5 + scale_a * at(0, 1), at(1, 2)**2 + 2 * k, offset + scale_b * at(1, 0), 0.5 + scale_a * at(0, 1), at(0, 0.5)**2 + 0.5 * k])
    return shown, np.array([sd, 0.1 + 0.2 * at(1, 2), 0.3, sd, 0.1 + 0.2 * at(0, 0.5)])


def misfit_by_hand(x):
    shown, noise = by_hand(x)
    return np.sum(np.log(noise * np.sqrt(2 * np.pi)) + (shown - [m.value for m in ROWS])**2 / (2 * noise**2))


@pytest.mark.parametrize("gradient", ["forward", "backward"])
def test_value_and_gradient(gradient):
    m = fit(gradient=gradient)
    np.testing.assert_allclose(m.simulated(X), by_hand(X)[0], rtol=1e-8)
    value, gradient = m.value_and_gradient(X)
    np.testing.assert_allclose([m.value(X), value], misfit_by_hand(X), rtol=1e-8)
    h = 1e-5 * np.eye(5)
    np.testing.assert_allclose(gradient, [(misfit_by_hand(X + d) - misfit_by_hand(X - d)) / 2e-5 for d in h], rtol=1e-6)


@pytest.mark.parametrize("transformation, log", [("log", np.log), ("log10", np.log10)])
def test_noise_of_a_logarithm(transformation, log):
    rows = [replace(m, transformation=transformation) if k % 2 else m for k, m in enumerate(ROWS)]
    measured = np.array([m.value for m in ROWS])

    def by_logarithms(x):
        """The density of a value is that of its logarithm, times how fast the logarithm changes with it."""
        shown, noise = by_hand(x)
        off, density = (shown - measured) / noise, np.ones(len(ROWS))
        off[1::2], density[1::2] = ((log(shown) - log(measured)) / noise)[1::2], ((log(measured * (1 + 1e-6)) - log(measured * (1 - 1e-6))) / (2e-6 * measured))[1::2]
        return np.sum(np.log(noise * np.sqrt(2 * np.pi) / density) + off**2 / 2)

    value, gradient = fit(rows).value_and_gradient(X)
    np.testing.assert_allclose(value, by_logarithms(X), rtol=1e-8)
    np.testing.assert_allclose(gradient, [(by_logarithms(X + d) - by_logarithms(X - d)) / 2e-5 for d in 1e-5 * np.eye(5)], rtol=1e-6)


def test_one_solve_for_each_set_of_parameters_and_columns_only_for_the_equations(monkeypatch):
    seen, own = [], Model._run
    monkeypatch.setattr(Model, "_run", lambda self, *a: seen.append((len(a[0].p), a[1].of_the_solve(self._matters)[0].count)) or own(self, *a))
    fit().value_and_gradient(X)
    assert seen == [(2, 1)]
    # Two scales in one experiment.
    fit([*ROWS, Measurement("scaled", 2.0, 1.0, {"scale": 3.0, "offset": 0.5, "sd": "sd"})]).value_and_gradient(X)
    assert seen[1] == (3, 1)


def test_a_noise_that_belongs_to_the_measurement():
    # The same as with a parameter for it, but without another solve for each.
    rows = lambda own: [Measurement("scaled", t, 1.0, {} if own else {"sd": sd}, noise=sd if own else None) for t, sd in ((1.0, 0.1), (2.0, 0.2), (3.0, 0.3))]
    (value, gradient), (same, too) = (fit(rows(own), ["k", "scale"], []).value_and_gradient([0.5, 2.0]) for own in (True, False))
    np.testing.assert_allclose([value, *gradient], [same, *too], rtol=1e-9)
    assert [len(set(fit(rows(own), ["k"], []).simulator.index.experiment)) for own in (True, False)] == [1, 3]


def test_a_measurement_can_name_a_parameter_of_the_equations():
    # `k` is a rate, and here also the scale.
    m = fit([Measurement("scaled", 1.0, 2.0, {"scale": "k"}, 0)], ["k"], [])
    by_hand = lambda k: 0.5 * np.log(2 * np.pi) + 0.5 * (k * FIRST[0] * np.exp(-k) - 2.0) ** 2
    value, gradient = m.value_and_gradient([0.7])
    np.testing.assert_allclose([value, *gradient], [by_hand(0.7), (by_hand(0.7 + 1e-5) - by_hand(0.7 - 1e-5)) / 2e-5], rtol=1e-6)


def test_without_unknowns_in_the_equations():
    rows = [m for m in ROWS if m.observable == "scaled"]
    m = fit(rows, [n for n in UNKNOWN if n != "k"], ["scale_B", "sd"], {"k": 10**X[1]})
    x = np.delete(X, 1)
    h = 1e-5 * np.eye(4)
    np.testing.assert_allclose(m.value_and_gradient(x)[1], [(m.value(x + d) - m.value(x - d)) / 2e-5 for d in h], rtol=1e-6)


def test_each_experiment_has_its_schedule():
    m = Model(lambda t, y, p: -p.k * y, 0.0, {"k": 1.0}, events={"dose": Event(add(0))}, outputs=lambda t, y, p: {"x": {"value": y, "noise": 1.0}})
    rows = [Measurement("x", 2.0, 0.0, {}, i) for i in (1, 0)]
    found = Misfit(m, [Experiment([0], schedule={"dose": [(0, 1.0)]}), Experiment([0], schedule={"dose": [(1, 5.0)]})], rows, ["k"]).simulated([1.0])
    np.testing.assert_allclose(found, [5 * np.exp(-1), np.exp(-2)], rtol=1e-4)


def test_a_failed_solve_is_nan():
    blow = Model(lambda t, y, p: {"x": p.k * y.x**2}, {"x": 1.0}, {"k": 1.0}, outputs=lambda t, y, p: {"x": {"value": y.x, "noise": 1.0}})
    m = Misfit(blow, [Experiment([0])], [Measurement("x", 2.0, 1.0)], ["k"])
    value, gradient = m.value_and_gradient([1.0])
    assert np.isnan(value) and np.isnan(gradient).all() and np.isfinite(m.value([0.1]))


def test_mistakes_are_explained():
    for call, message in [
        (lambda: fit([]), "no measurements"),
        (lambda: fit([Measurement("mass", 1.0, 1.0)], [], []).value([]), "mass"),
        (lambda: fit(unknown=UNKNOWN[1:], log10=["k"]), "'sd', which is not unknown"),
        (lambda: fit(unknown=[*UNKNOWN, "more"]), "nothing uses the unknown 'more'"),
        (lambda: fit(log10=["more"]), "log10 names 'more'"),
        (lambda: fit([Measurement("scaled", t, 1.0) for t in (-1.0, 1.0)], ["k"], []).value([1.0]), "one direction, from the start at 0"),
        (lambda: fit([Measurement("scaled", 1.0, 1.0, {"scal": 1.0})], ["k"], []).value([1.0]), "no parameter 'scal'"),
        (lambda: fit().value(X[1:]), "4,"),
    ]:
        with pytest.raises((ValueError, KeyError), match=message):
            call()
