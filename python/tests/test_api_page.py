"""Runs the examples of docs/python.md and the few others that print nothing, so that the pages cannot say what does not work.
The pages whose programs show what they print are in test_examples_page.py."""
import re
from pathlib import Path

import numpy as np
import pytest

from diffeqrust import BDF, Event, Model, add

DOCS = Path(__file__).parents[2] / "docs"
PAGE = "\n".join((DOCS / f"{name}.md").read_text() for name in ("python", "all-methods", "fitting"))


def run(heading, known):
    """Runs all examples below a heading, one after another, and returns the names they made."""
    section = re.search(rf"^#+ {re.escape(heading)}\n(.*?)(?=^#+ [A-Z]|\Z)", re.sub(r"(?s)```python.*?```", lambda m: m[0].replace("\n#", "\n #"), PAGE), re.M | re.S)[1]
    examples = re.findall(r"```python\n(.*?)```", section, re.S)
    assert examples
    found = {"np": np, **known}
    for code in examples:
        exec(code, found)
    return found


@pytest.fixture(scope="module")
def first():
    """The model at the top of the page, from which its examples go on."""
    exec(re.search(r"(?s)```python\n(.*?)```", PAGE)[1], found := {})
    return {**found, "r": found["model"].solve(found["t"], schedule=found["plan"])}


def test_first_model(first):
    r = first["model"].solve(first["t"], schedule=first["plan"])
    np.testing.assert_allclose(r.y.lower[-1], 5.9543, atol=5e-5)
    np.testing.assert_allclose(r.y.lower[-1], sum(a * (np.exp(-0.1 * s) - np.exp(-s)) / 0.9 for a, s in ((100, 48), (50, 24))), rtol=1e-5)


def test_solve(first):
    r = run("Solve", first)["r"]
    np.testing.assert_array_equal(r.t, [1, 4, 12])  # The last example, which starts before its first time.
    np.testing.assert_allclose(r.y.lower, first["r"].y.lower[[2, 8, 24]], rtol=1e-4)


def test_results(first):
    model, t, plan = (first[name] for name in ("model", "t", "plan"))
    r = model.solve(t, schedule=plan)
    np.testing.assert_array_equal(r.y["lower"], r.y.lower)
    assert r.ok and r.error is None and r.outputs is None and r.sensitivities is None and r.event_times.pour.tolist() == [0, 24] and r.stats["accepted"] > 0
    assert r.to_pandas().shape == (97, 2)
    before = model.solve(t, schedule=plan, at_events="before")
    np.testing.assert_allclose([r.y.upper[0], before.y.upper[0], r.y.upper[48] - before.y.upper[48]], [100, 0, 50], atol=1e-6)


def test_the_solver(first):
    run("The solver", first)
    run("Options", first)
    model, t = first["model"], first["t"]
    assert model.solve(t, solver=BDF(atol={"lower": 1e-6})).ok and BDF() == BDF(rtol=1e-6, atol=1e-9)
    with pytest.raises(TypeError, match="rtoll"):
        BDF(rtoll=1)


def test_integrals(first):
    r = run("Integrals", first)["r"]
    np.testing.assert_allclose(r.outputs.area, 100 / 0.9 * ((1 - np.exp(-0.1 * r.t)) / 0.1 - (1 - np.exp(-r.t))), rtol=1e-4)
    np.testing.assert_allclose(r.outputs.average, r.outputs.area / 48)
    inside = np.diff(r.t)[0] * (r.y.lower > 30).sum()
    assert r.t[-1] == 48 and abs(r.outputs.above[-1] - inside) < 2 * np.diff(r.t)[0]


def test_parameters_that_only_outputs_use_cost_nothing(first):
    m = Model(first["rhs"], {"upper": 100.0, "lower": 0.0}, {"k1": 1.0, "k2": 0.1, "half": 5.0}, outputs=lambda t, y, p: {"signal": y.lower / (p.half + y.lower)})
    alone, both = m.solve(first["t"]), m.solve(first["t"], sensitivities=["half"])
    assert both.stats == alone.stats and not both.sensitivities.y.lower.half.any()
    np.testing.assert_allclose(both.sensitivities.outputs.signal.half, -both.y.lower / (5 + both.y.lower) ** 2, rtol=1e-12)


def test_outputs_and_sensitivities(first):
    r = run("Outputs", first)["model"].solve(first["t"], schedule=first["plan"], sensitivities=["k2"])
    np.testing.assert_allclose(r.sensitivities.outputs.signal.k2, 5 / (5 + r.y.lower) ** 2 * r.sensitivities.y.lower.k2, rtol=1e-12)


def test_models_from_other_code(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "model.c").write_text(re.search(r"(?s)```c\n(.*?)```", PAGE)[1])
    found = run("Models from other code", {"Model": Model, "Event": Event, "add": add})
    np.testing.assert_allclose(found["model"].solve([0, 1], solver=BDF(rtol=1e-9, atol=1e-9)).y[1], [np.cos(1), -np.sin(1)], atol=1e-7)
    np.testing.assert_allclose(found["in_c"].solve([0, 1], solver=BDF(rtol=1e-9, atol=1e-9)).y.upper[1], 10 * np.exp(-1), rtol=1e-6)


def test_a_model_in_sbml(tmp_path, monkeypatch):
    pytest.importorskip("libsbml")
    from test_petab import network
    monkeypatch.chdir(tmp_path)
    given = network()
    import libsbml
    assert libsbml.writeSBMLToFile(given.document, "model.xml")
    program = next(code for code in re.findall(r"(?s)```python\n(.*?)```", PAGE) if "model.xml" in code)
    exec(program, found := {})
    np.testing.assert_array_equal(found["network_model"].solve([0, 5]).y.x, given.model().solve([0, 5]).y.x)
