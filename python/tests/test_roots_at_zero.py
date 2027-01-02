"""Roots of `np.maximum(x, 0)` and other choices: below 0 nothing changes, so the slope there is 0 and not infinity times 0."""
import numpy as np
import pytest

from diffeqrust import BDF, Kvaerno5, Model, Radau5, Rodas5P, Tsit5

ROOTS = {
    "sqrt": lambda x, p: np.sqrt(np.maximum(x, 0)), "the other way round": lambda x, p: np.maximum(0.0, x) ** 0.5,
    "a parameter": lambda x, p: np.maximum(x, 0) ** p.half, "scaled": lambda x, p: np.sqrt(4 * np.maximum(x, 0)) / 2,
}


@pytest.mark.parametrize("tanks", [1, 700])  # With 700, the model has more than 2,000 steps and keeps its loops.
@pytest.mark.parametrize("name", ROOTS)
def test_a_tank_that_runs_empty(name, tanks):
    # dx/dt = -k sqrt(x): sqrt(x) falls by k / 2 each hour, and the tank is empty at 2 / k.
    model = Model(lambda t, y, p: -p.k * ROOTS[name](y, p), np.ones(tanks), {"k": 1.0, "half": 0.5})
    for solver in (BDF, Kvaerno5, Rodas5P, Radau5, Tsit5):
        r = model.solve([0.0, 1.0, 5.0], solver=solver(rtol=1e-7, atol=1e-9), sensitivities=["k"] if tanks == 1 else None)
        np.testing.assert_allclose(r.y[:, -1], [1, 0.25, 0], atol=1e-5)
        if tanks == 1:
            np.testing.assert_allclose(r.sensitivities.y.k[1], -0.5, rtol=1e-4)


@pytest.mark.parametrize("compile", ["auto", "quick"])
@pytest.mark.parametrize("cells", [3, 900])
def test_values_and_slopes(compile, cells):
    if compile == "quick" and cells > 3:
        pytest.skip("the same as with 3")
    model = Model(lambda t, y, p: np.sqrt(np.maximum(y, 0)), np.ones(cells), {"k": 1.0}, compile=compile)
    y = np.resize([-1.0, 0.25, 4.0], cells)
    np.testing.assert_allclose(model.f(0, y, [1.0]), np.resize([0.0, 0.5, 2.0], cells))
    np.testing.assert_allclose(model.f.by_y(0, y, [1.0]), np.resize([0.0, 1.0, 0.25], cells))


def test_a_root_of_a_negative_choice_is_still_nan():
    model = Model(lambda t, y, p: np.sqrt(np.maximum(y, -1.0)), [1.0])
    assert np.isnan(model.f(0, [-0.5], [])[0])
