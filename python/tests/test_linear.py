"""Who eliminates the large blocks of the matrix: `linear` of the methods."""
import sys

import numpy as np
import pytest

from diffeqrust import BDF, Event, KenCarp4, Kvaerno5, Model, Radau5, Rodas5P, _core

N = 60
rng = np.random.default_rng(3)
MIX = rng.uniform(0, 1, (N, N)) - N / 2 * np.eye(N)


def model():
    """All states act on all, so the matrix is one full block."""
    return Model(lambda t, y, p: p.k * (MIX @ y) - y**2, np.ones(N), {"k": 1.5})


@pytest.mark.parametrize("method", [BDF, Kvaerno5, Radau5, Rodas5P])
def test_accelerate_and_our_own_code_give_the_same(method):
    found = []
    for accelerate in (True, False):
        r = model().solve([0.1, 1.0], solver=method(rtol=1e-9, atol=1e-11, accelerate=accelerate), record=True)
        found.append((r.y, r.backward(np.ones_like(r.y)).parameters["k"]))
    np.testing.assert_allclose(found[0][0], found[1][0], rtol=1e-6, atol=1e-10)
    np.testing.assert_allclose(found[0][1], found[1][1], rtol=1e-5)


@pytest.mark.skipif(sys.platform != "darwin", reason="Accelerate is part of macOS")
def test_a_mac_has_the_library():
    assert len(_core.dense(BDF())) == 4 and len(_core.dense(BDF(accelerate=False))) == 0


def test_other_words_are_refused():
    with pytest.raises(ValueError, match="linear_solver"):
        BDF(linear_solver="fast")
    with pytest.raises(ValueError, match="Kvaerno5: linear_solver"):
        Kvaerno5(linear_solver="fast")
    with pytest.raises(ValueError, match="accelerate"):
        BDF(accelerate="no")


def ring(**more):
    """Heat around a ring of 150 points, which slowly gets lost."""
    around = lambda y: np.roll(y, 1) + np.roll(y, -1) - 2 * y
    return Model(lambda t, y, p: p.spread * around(y) - p.loss * y**2, 1 + np.sin(np.arange(150) / 7) ** 2, {"spread": 20.0, "loss": 0.3}, **more)


TIGHT = {"rtol": 1e-9, "atol": 1e-11}


@pytest.mark.parametrize("method", [BDF, Kvaerno5, KenCarp4])
def test_gmres_gives_the_same_as_lu(method):
    gmres, lu, auto = (ring().solve([0.0, 0.1, 1.0], solver=method(linear_solver=linear, **TIGHT)) for linear in ("gmres", "lu", "auto"))
    assert gmres.stats["products"] > 0 and gmres.stats["factorisations"] == 0
    assert lu.stats["products"] == 0 and lu.stats["factorisations"] > 0
    assert auto.stats["products"] > 0
    np.testing.assert_allclose(gmres.y, lu.y, rtol=1e-6)
    np.testing.assert_allclose(auto.y, lu.y, rtol=1e-6)


@pytest.mark.parametrize("method", [BDF, Kvaerno5])
def test_gmres_with_events_and_doses(method):
    events = {"dose": Event(lambda t, y, p: y + 1.0), "low": Event(lambda t, y, p: y + 0.5, when=lambda t, y, p: y[0] - 0.8, direction="down")}
    found = [ring(events=events).solve([0.0, 0.5, 1.0, 4.0], schedule={"dose": [0.3]}, solver=method(linear_solver=linear, **TIGHT)) for linear in ("gmres", "lu")]
    assert found[0].stats["products"] > 0 and len(found[0].event_times.low) > 0
    np.testing.assert_allclose(found[0].event_times.low, found[1].event_times.low, rtol=1e-6)
    np.testing.assert_allclose(found[0].y, found[1].y, rtol=1e-6)


def test_derivatives_use_lu_whatever_was_asked():
    r = ring().solve([0.0, 1.0], solver=BDF(linear_solver="gmres", **TIGHT), record=True)
    assert r.stats["products"] == 0
    back = r.backward(np.ones_like(r.y)).parameters
    ahead = ring().solve([0.0, 1.0], solver=BDF(linear_solver="gmres", **TIGHT), sensitivities=["loss"])
    np.testing.assert_allclose(back["loss"], ahead.sensitivities.y.loss.sum(), rtol=1e-5)


def test_other_methods_have_only_lu():
    with pytest.raises(TypeError, match="linear_solver"):
        Rodas5P(linear_solver="gmres")


def test_what_is_usual():
    assert ring().solve([0.0, 1.0], solver=BDF(**TIGHT)).stats["products"] > 0
    assert ring().solve([0.0, 1.0], solver=Kvaerno5(**TIGHT)).stats["products"] == 0


def crowd(n, rate=1.0, **more):
    """All states act on all, through a full matrix."""
    mix = np.random.default_rng(4).uniform(0, 1, (n, n)) - n / 2 * np.eye(n)
    return Model(lambda t, y, p: p.k * (mix @ y) - y * y.sum(), np.ones(n), {"k": rate}, **more)


@pytest.mark.parametrize("n", [20, 60, 150])
def test_full_matrices(n):
    """GMRES from 40 states on. A model that does not say how much work its `f` is gets products by the Jacobian."""
    found = {(linear, how): crowd(n, compile=how).solve([0.0, 0.1, 1.0], solver=BDF(linear_solver=linear, **TIGHT)) for linear in ("auto", "lu") for how in ("auto", "quick")}
    for (linear, _), r in found.items():
        assert (r.stats["products"] > 0) == (linear == "auto" and n >= 40)
        np.testing.assert_allclose(r.y, found["lu", "auto"].y, rtol=1e-6, atol=1e-10)
    assert found["auto", "quick"].stats["jacobians"] > 0


def test_all_pairs_need_no_jacobian():
    """Smoluchowski's equations: an `f` is cheaper than a product by the full Jacobian."""
    n = 200
    pairs = Model(lambda t, y, p: p.k * (np.concatenate([np.zeros(1), np.convolve(y, y)[: n - 1]]) - 2 * y * y.sum()), np.eye(1, n)[0], {"k": 1.0})
    auto, lu = (pairs.solve([0.0, 1.0, 10.0], solver=BDF(linear_solver=linear, **TIGHT)) for linear in ("auto", "lu"))
    assert auto.stats["products"] > 0 and auto.stats["jacobians"] == 0 and auto.stats["factorisations"] == 0
    np.testing.assert_allclose(auto.y, lu.y, atol=1e-9)


def test_products_by_differences_with_events_and_doses():
    events = {"dose": Event(lambda t, y, p: y + 0.1), "low": Event(lambda t, y, p: y + 0.05, when=lambda t, y, p: y[0] - 0.05, direction="down")}
    found = [crowd(150, events=events).solve([0.0, 0.05, 0.3], schedule={"dose": [0.03]}, solver=BDF(linear_solver=linear, **TIGHT)) for linear in ("auto", "lu")]
    assert found[0].stats["products"] > 0 and len(found[0].event_times.low) > 0
    np.testing.assert_allclose(found[0].event_times.low, found[1].event_times.low, rtol=1e-5)
    np.testing.assert_allclose(found[0].y, found[1].y, atol=1e-7)


def test_bdf_up_to_order_six():
    # With a rate of 1000, a change of 1e-13 moved the steps of order 6 from 430 to 670. With these, no step count moves.
    model = Model(lambda t, y, p: -p.k * (y - np.cos(t)), np.ones(3), {"k": np.array([1.0, 3.0, 10.0])})
    steps = lambda order: model.solve([0.0, 20.0], solver=BDF(max_order=order, **TIGHT))
    runs = [steps(order) for order in (2, 5, 6)]
    assert runs[0].stats["accepted"] > runs[1].stats["accepted"] > runs[2].stats["accepted"]
    np.testing.assert_allclose(runs[1].y, runs[2].y, rtol=1e-6)
    for wrong in (0, 7, 5.0):
        with pytest.raises(ValueError, match="max_order"):
            BDF(max_order=wrong)
