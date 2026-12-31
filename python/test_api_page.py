"""Runs the examples of the guides for Python from the pages themselves, so that they cannot say what does not work.
The pages whose programs also show what they print are in test_examples_page.py."""
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import sparse

from diffeqrust import BDF, Event, Model, add, balance, sparse_dot, table

DOCS = Path(__file__).parents[1] / "docs"
PAGE = "\n".join((DOCS / f"{name}.md").read_text() for name in ("getting-started", "python", "doses-and-events", "many-solves", "fitting", "jax-and-pytorch"))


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
    """The first model, from which the other pages go on."""
    return run("A first model", {})


def test_first_model(first):
    r = first["model"].solve(first["t"], schedule=first["plan"])
    np.testing.assert_allclose(r.y.blood[-1], 5.9543, atol=5e-5)
    np.testing.assert_allclose(r.y.blood[-1], sum(a * (np.exp(-0.1 * s) - np.exp(-s)) / 0.9 for a, s in ((100, 48), (50, 24))), rtol=1e-5)


def test_a_model(first):
    r = run("A model", first)["r"]
    np.testing.assert_array_equal(r.t, [1, 4, 12])  # The last example, which starts before its first time.
    np.testing.assert_allclose(r.y.blood, first["r"].y.blood[[2, 8, 24]], rtol=1e-4)


def test_results(first):
    model, t, plan = (first[name] for name in ("model", "t", "plan"))
    r = model.solve(t, schedule=plan)
    np.testing.assert_array_equal(r.y["blood"], r.y.blood)
    assert r.ok and r.error is None and r.outputs is None and r.sensitivities is None and r.event_times.dose.tolist() == [0, 24] and r.stats["accepted"] > 0
    assert r.to_pandas().shape == (97, 2)
    before = model.solve(t, schedule=plan, at_events="before")
    np.testing.assert_allclose([r.y.gut[0], before.y.gut[0], r.y.gut[48] - before.y.gut[48]], [100, 0, 50], atol=1e-6)


def test_many_solves(first):
    found = run("Parameters", first)
    r = found["r"]
    assert r.y.blood.shape == (1000, 97) and r.ok.all() and r.error == [None] * 1000
    np.testing.assert_array_equal(r.y.blood[7], found["model"].solve(found["t"], {"ke": np.linspace(0.05, 0.5, 1000)[7]}, schedule=found["plan"]).y.blood)


def test_a_start_and_doses_for_each_solve(first):
    r = run("A start or doses for each solve", first)["r"]
    alone = first["model"].solve(first["t"], start={"blood": 2.0}, schedule={"dose": [(0, 200)]})
    np.testing.assert_array_equal(r.y.blood[2], alone.y.blood)
    run("Solves that fail", {"r": r})
    pairs = first["model"].solve_many([0, 1], {"ka": np.array([1.0, 2.0]), "ke": np.array([0.1, 0.2])}, start={"gut": 1.0})
    np.testing.assert_array_equal(pairs.y.blood[1], first["model"].solve([0, 1], {"ka": 2.0, "ke": 0.2}, start={"gut": 1.0}).y.blood)


def test_doses(first):
    run("Doses", first)


def test_the_solver(first):
    run("The solver", first)
    model, t = first["model"], first["t"]
    assert model.solve(t, solver=BDF(atol={"blood": 1e-6})).ok and BDF() == BDF(rtol=1e-6, atol=1e-9)
    with pytest.raises(TypeError, match="rtoll"):
        BDF(rtoll=1)


def test_events(first):
    known = {**first, "start": {"gut": 0.0, "blood": 0.0}, "parameters": {"ka": 1.0, "ke": 0.1, "f": 0.5, "lag": 2.0, "limit": 30.0}, "Event": Event, "add": add, "p": SimpleNamespace(stop=3.0, rate=1.0)}
    known["model"] = None  # The page makes its own.
    r = run("All kinds of events", known)["model"].solve(first["t"], schedule={"dose": [(0, 100), (24, 50)], "wash": [12.0, 36.0]})
    run("Rates that switch", {"t": 1.0, "p": known["p"]})
    assert r.event_times.dose.tolist() == [2, 26] and r.event_times.wash.tolist() == [12, 36] and r.event_times.limit.size and r.event_times.refill.size
    # One that takes an amount, but does not add it.
    bound = Model(lambda t, y, p: {"bound": 0.0}, {"bound": 1.0}, {"share": 0.5}, events={"e": Event(lambda t, y, p, amount: {"bound": y.bound + amount * p.share}, amount=True)})
    assert bound.solve([0, 2], schedule={"e": [(1, 4.0)]}).y.bound.tolist() == [1, 3]


def test_integrals(first):
    known = {**first, "start": {"gut": 0.0, "blood": 0.0}, "parameters": {"ka": 1.0, "ke": 0.1, "limit": 30.0}}
    r = run("Integrals", known)["r"]
    np.testing.assert_allclose(r.outputs.area, 100 / 0.9 * ((1 - np.exp(-0.1 * r.t)) / 0.1 - (1 - np.exp(-r.t))), rtol=1e-4)
    np.testing.assert_allclose(r.outputs.average, r.outputs.area / 48)
    inside = np.diff(r.t)[0] * (r.y.blood > 30).sum()
    assert r.t[-1] == 48 and abs(r.outputs.above[-1] - inside) < 2 * np.diff(r.t)[0]


def test_outputs_and_sensitivities(first):
    # The page leaves the events out of its second `Model(...)`.
    known = {**first, "start": {"gut": 0.0, "blood": 0.0}, "parameters": {"ka": 1.0, "ke": 0.1, "ec50": 5.0}, "Model": lambda *a, **more: Model(*a, **more, events={"dose": Event(add("gut"))})}
    found = run("Outputs", known)
    found["schedule"] = found["plan"]
    r = run("Sensitivities", found)["r"]
    np.testing.assert_allclose(r.sensitivities.y.blood.ke[-1], -158.233, atol=1e-3)
    np.testing.assert_allclose(r.sensitivities.outputs.effect.ke, 5 / (5 + r.y.blood) ** 2 * r.sensitivities.y.blood.ke, rtol=1e-12)
    # A start value as a parameter.
    m = Model(first["rhs"], lambda p: {"gut": 0.0, "blood": p.first}, {"ka": 1.0, "ke": 0.1, "first": 2.0})
    np.testing.assert_allclose(m.solve([0, 5], sensitivities=["first"]).sensitivities.y.blood.first, [1, np.exp(-0.5)], rtol=1e-4)


def test_backwards(first):
    known = {**first, "data": np.zeros(97)}
    found = run("Backwards, for many parameters", known)
    r, g = found["r"], found["g"]
    full = first["model"].solve(first["t"], {"ke": 0.2}, schedule=first["plan"], sensitivities=True)
    np.testing.assert_allclose(g.parameters.ke, r.y.blood @ full.sensitivities.y.blood.ke, rtol=1e-4)
    assert g.start.gut > 0 and g.schedule.dose.shape == (2, 2)
    np.testing.assert_allclose(r.forward({"ke": 1.0}).y.blood, full.sensitivities.y.blood.ke, atol=2e-3)


def test_optimisers(first):
    m = Model(lambda t, y, p: {"gut": -p.ka * y.gut, "blood": p.ka * y.gut / p.weight - p.ke * y.blood}, {"gut": 0.0, "blood": 0.0}, {"ka": 1.0, "ke": 0.1, "weight": 1.0}, events={"dose": Event(add("gut"))})
    known = {"model": m, "t_low": np.arange(0, 9.0), "t_high": np.arange(0, 25.0, 4), "data": 0.0, "x0": np.zeros(3), "least_squares": lambda f, x, jac: (f(x), jac(x))}
    sim = run("A simulator", known)["sim"]
    assert sim.names == ["ka", "ke_mouse", "ke_human"] and sim.jacobian(np.zeros(3)).shape == (16, 3)


def test_tables(first):
    frame = {"id": [1, 1, 2, 2], "time": [0, 5, 0, 5], "dose": [10, 0, 20, 0]}
    # Without reading the files, which need the optional packages. `test_petab.py` does.
    section = PAGE.split("## From files and tables")[1]
    line = next(line for line in section.splitlines() if line.startswith("experiments = table.read"))
    exec(line, found := {"table": table, "frame": frame})
    assert [e.schedule for e in found["experiments"]] == [{"dose": [(0.0, 10.0)]}, {"dose": [(0.0, 20.0)]}]
    np.testing.assert_allclose(first["model"].simulator(found["experiments"], ["ke"], "blood").values([0.1]) @ [2, -1], 0, atol=1e-4)


def test_in_jax(first):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    known = {**first, "jax": jax, "jnp": jax.numpy, "data": np.zeros(97)}
    loss = run("In JAX", known)["loss"]
    want = first["model"].solve(first["t"], schedule=first["plan"], sensitivities=["ke"])
    np.testing.assert_allclose(jax.grad(loss)({"ke": 0.1})["ke"], 2 * want.y.blood @ want.sensitivities.y.blood.ke, rtol=1e-6)


def test_in_pytorch(first):
    torch = pytest.importorskip("torch")
    ka, ke = (torch.tensor(v, dtype=torch.float64, requires_grad=True) for v in (1.0, 0.1))
    run("In PyTorch", {**first, "torch": torch, "ka": ka, "ke": ke, "data": torch.zeros(97)})
    want = first["model"].solve(first["t"], schedule=first["plan"], sensitivities=["ke"])
    np.testing.assert_allclose(ke.grad, 2 * want.y.blood @ want.sensitivities.y.blood.ke, rtol=1e-4)


def test_parameters_that_only_outputs_use_cost_nothing(first):
    m = Model(first["rhs"], {"gut": 100.0, "blood": 0.0}, {"ka": 1.0, "ke": 0.1, "ec50": 5.0}, outputs=lambda t, y, p: {"effect": y.blood / (p.ec50 + y.blood)})
    alone, both = m.solve(first["t"]), m.solve(first["t"], sensitivities=["ec50"])
    assert both.stats == alone.stats and not both.sensitivities.y.blood.ec50.any()
    np.testing.assert_allclose(both.sensitivities.outputs.effect.ec50, -both.y.blood / (5 + both.y.blood) ** 2, rtol=1e-12)


def test_larger_models(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "model.c").write_text(re.search(r"(?s)```c\n(.*?)```", PAGE)[1])
    matrix = sparse.eye_array(20).tocsr()
    known = {"balance": balance, "Model": Model, "Event": Event, "add": add, "f": lambda t, y: [y[1], -y[0]]}
    found = run("Larger models", known)
    parts = Model(lambda t, y, p: {"blood": -y.blood, "liver": {"drug": y.blood, "layers": -sparse_dot(matrix, y.liver.layers) + y.liver.drug}}, found["start"])
    assert parts.solve([0, 1, 2]).y.liver.layers.shape == (3, 20)
    always = run("Equations that always hold", known)
    m = Model(always["rhs"], {"total": 8.0, "free": 1.0}, {"ke": 0.4, "target": 5.0, "kd": 0.1})
    r = m.solve([0, 1, 5], solver=BDF(rtol=1e-9, atol=1e-9))
    np.testing.assert_allclose(r.y.total, r.y.free + 5 * r.y.free / (0.1 + r.y.free), rtol=1e-8)
    found = run("Models from other code", known)
    np.testing.assert_allclose(found["model"].solve([0, 1], solver=BDF(rtol=1e-9, atol=1e-9)).y[1], [np.cos(1), -np.sin(1)], atol=1e-7)
    np.testing.assert_allclose(found["in_c"].solve([0, 1], solver=BDF(rtol=1e-9, atol=1e-9)).y.gut[1], 10 * np.exp(-1), rtol=1e-6)
