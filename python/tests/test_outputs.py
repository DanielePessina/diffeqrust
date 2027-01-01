"""`outputs` of a `Model`: values that follow from the state, with their sensitivities."""
import numpy as np
import pytest

from diffeqrust import Model
from tables import TIGHT, by_p, table
from test_events import DOSES, DRUG, GIVEN, drug, drug_by_hand
from test_sensitivities import TIMES, P, changes
from test_shapes import OWN, OWN_START, own_body


def seen(t, y, p):
    total = y.gut + y.blood
    return {"total": total, "effect": p.fraction * y.blood**2 / (p.ke + y.blood**2) * np.exp(-0.1 * t), "high": np.where(y.blood > 3, y.blood - 3, 0.0),
            "both": [y.gut * p.ka, np.log(total + 1)]}


MODEL = Model(drug, {"gut": 0.0, "blood": 1.0}, GIVEN, outputs=seen, events=DRUG.events)


def seen_by_hand(p, doses=DOSES):
    (gut, blood), (ka, ke, _, _, fraction, _) = drug_by_hand(TIMES, doses, *p).T, p
    return np.stack([gut + blood, fraction * blood**2 / (ke + blood**2) * np.exp(-0.1 * TIMES), np.maximum(blood - 3, 0), gut * ka, np.log(gut + blood + 1)], axis=1)


def test_outputs_and_their_sensitivities():
    r = MODEL.solve(TIMES, GIVEN, schedule={"dose": DOSES}, sensitivities=True, **TIGHT)
    np.testing.assert_allclose(table(r, "outputs"), seen_by_hand(P), atol=1e-6)
    exact = changes(seen_by_hand, P)
    np.testing.assert_allclose(by_p(r, "outputs"), exact, atol=3e-6)
    assert r.outputs["total"].shape == (7,) and r.outputs["both"].shape == (7, 2) and (r.outputs["high"] > 0).any()
    np.testing.assert_allclose(r.sensitivities.outputs["both"]["ka"], exact[:, 3:, 0], atol=3e-6)
    np.testing.assert_allclose(r.sensitivities.outputs["effect"]["lag"], exact[:, 1, 5], atol=3e-6)
    some = MODEL.solve(TIMES, GIVEN, schedule={"dose": DOSES}, sensitivities=["fraction", "ke"], **TIGHT)
    np.testing.assert_allclose(by_p(some, "outputs"), exact[:, :, [1, 4]], atol=3e-6)
    # They cost the solver nothing: it does not know of them. An `np.where` in them makes no stop.
    assert r.stats["condition_changes"] == 1
    assert MODEL.solve(TIMES, GIVEN).sensitivities is None


def test_batch():
    p = np.tile(P, (5, 1))
    p[:, 1] += np.linspace(0, 0.2, 5)
    r = MODEL.solve_many(TIMES, p, schedule={"dose": DOSES}, sensitivities=["ke"])
    assert r.outputs["both"].shape == (5, 7, 2) and r.sensitivities.outputs["both"]["ke"].shape == (5, 7, 2)
    for i in range(5):
        one = MODEL.solve(TIMES, p[i], schedule={"dose": DOSES}, sensitivities=["ke"])
        np.testing.assert_allclose(table(r, "outputs")[i], table(one, "outputs"), rtol=1e-14)
        np.testing.assert_allclose(by_p(r, "outputs")[i], by_p(one, "outputs"), rtol=1e-13)


def test_a_failed_solve_has_no_outputs():
    blow = Model(lambda t, y, p: {"x": p.k * y.x**2}, {"x": 1.0}, {"k": 1.0}, outputs=lambda t, y, p: {"large": np.where(y.x > 1.1, 1.0, 0.0)})
    r = blow.solve_many([0, 0.4, 2], {"k": [0.1, 1.0]})
    np.testing.assert_array_equal(r.outputs["large"], [[0, 0, 1], [0, 1, np.nan]])


def test_arrays_and_one_number():
    m = Model(own_body, start=OWN_START, parameters=OWN, outputs=lambda t, y, p: np.outer(y.gut.layers, p.liver.d))
    r = m.solve([0, 1, 3], sensitivities="liver.d", **TIGHT)
    assert r.outputs.shape == (3, 3, 3) and r.sensitivities.outputs["liver"]["d"].shape == (3, 3, 3, 3)
    np.testing.assert_allclose(r.outputs, r.y["gut"]["layers"][:, :, None] * OWN["liver"]["d"], rtol=1e-14)
    # `layers[i] d[j]` by `d[k]`: the product rule.
    want = np.einsum("tik,j->tijk", r.sensitivities.y["gut"]["layers"]["liver"]["d"], OWN["liver"]["d"]) + np.einsum("ti,jk->tijk", r.y["gut"]["layers"], np.eye(3))
    np.testing.assert_allclose(r.sensitivities.outputs["liver"]["d"], want, atol=1e-14)
    mass = Model(own_body, start=OWN_START, parameters=OWN, outputs=lambda t, y, p: y.blood + np.sum(y.gut.layers))
    assert mass.solve([0, 1, 3]).outputs.shape == (3,) and mass.solve_many([0, 1, 3]).outputs.shape == (1, 3)


def test_an_output_may_have_the_name_of_a_state():
    r = Model(lambda t, y, p: {"x": -y.x}, {"x": 1.0}, outputs=lambda t, y, p: {"x": 2 * y.x}).solve([0, 1])
    np.testing.assert_allclose(r.outputs["x"], 2 * r.y["x"], rtol=1e-15)


def test_mistakes_are_explained():
    with pytest.raises(TypeError, match="returned a condition for 'high'"):
        Model(lambda t, y, p: {"x": -y.x}, {"x": 0.0}, outputs=lambda t, y, p: {"high": y.x > 1})
