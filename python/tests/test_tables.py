"""`np.interp` in a model, against solves from point to point, in which every table is a straight line."""
import numpy as np
import pytest

from diffeqrust import (BDF, Auto, Event, Experiment, Kvaerno5, Model, Radau5, Rodas5P, Tsit5, add, integral, steady)

SOLVERS = [s(rtol=1e-8, atol=1e-10) for s in (BDF, Radau5, Kvaerno5, Rodas5P, Tsit5, Auto)]
names = {"ids": lambda s: type(s).__name__}
HOURS = np.array([0.0, 1.0, 2.5, 3.0, 5.0, 8.0])
WARM = np.array([20.0, 25.0, 15.0, 15.0, 30.0, 22.0])
P = {"k": 0.02, "hours": HOURS, "warm": WARM}
EXACT = Radau5(rtol=1e-12, atol=1e-14)


def _rhs(t, y, p):
    return {"x": 1.0 - p.k * np.interp(t, p.hours, p.warm) * y.x}


MODEL = Model(_rhs, {"x": 1.0}, P)
LINE = Model(lambda t, y, p: {"x": 1.0 - p.k * (p.warm + p.slope * (t - p.begin)) * y.x}, {"x": 1.0}, {"k": 0.02, "warm": 0.0, "slope": 0.0, "begin": 0.0})


def by_pieces(t, k=0.02, hours=HOURS, warm=WARM, start=1.0):
    """The state at the last of two times."""
    ends = np.unique(np.concatenate([t, hours[(min(t) < hours) & (hours < max(t))]]))
    for a, b in list(zip(ends, ends[1:])):
        (u, v) = np.interp([a, b], hours, warm)
        start = LINE.solve([a, b], {"k": k, "warm": u, "slope": (v - u) / (b - a), "begin": a}, start={"x": start}, solver=EXACT).y.x[-1]
    return start


def slope(f, x, i=None):
    """The derivative of `f` by number `i` of `x`, from differences."""
    d = 1e-4 if i is None else 1e-4 * np.eye(len(x))[i]
    return (f(x + d) - f(x - d)) / 2e-4


@pytest.mark.parametrize("solver", SOLVERS, **names)
def test_a_table_read_by_the_time(solver):
    # It goes on beyond the table, where the last value holds.
    fixed = Model(lambda t, y, p: {"x": 1.0 - p.k * np.interp(t, HOURS, WARM) * y.x}, {"x": 1.0}, {"k": 0.02})
    want = by_pieces([0.0, 12.0])
    for model in (MODEL, fixed):
        np.testing.assert_allclose(model.solve([0.0, 12.0], solver=solver).y.x[-1], want, rtol=1e-7)


@pytest.mark.parametrize("solver", SOLVERS, **names)
def test_derivatives_by_values_and_points(solver):
    t, wide = [0.0, 6.0], [(2, "warm"), (2, "hours")]
    want = [slope(lambda w: by_pieces(t, warm=w), WARM, 2), slope(lambda h: by_pieces(t, hours=h), HOURS, 2)]
    r = MODEL.solve(t, solver=solver, sensitivities=["warm", "hours"])
    np.testing.assert_allclose([r.sensitivities.y.x[name][-1, i] for i, name in wide], want, rtol=1e-5)
    g = MODEL.solve(t, solver=solver, record=True).backward({"x": np.array([0.0, 1.0])})
    np.testing.assert_allclose([g.parameters[name][i] for i, name in wide], want, rtol=1e-5)


def test_the_solver_stops_at_every_point():
    # Each slope is constant between two points, and the steps would be long. A short peak is not missed.
    model = Model(lambda t, y, p: {"x": np.interp(t, [0.0, 50.0, 50.01, 50.02], [0.0, 0.0, 1.0, 0.0])}, {"x": 0.0})
    for solver in SOLVERS:
        r = model.solve([0.0, 100.0], solver=solver)
        np.testing.assert_allclose(r.y.x[-1], 0.01, rtol=1e-7)
    assert not MODEL.solve([0.0, 12.0]).event_times


def test_each_solve_has_its_own_table():
    warm, hours = np.stack([WARM, WARM[::-1]]), np.stack([HOURS, HOURS / 2])
    r = MODEL.solve_many([0.0, 7.0], {"warm": warm, "hours": hours})
    np.testing.assert_allclose(r.y.x[:, -1], [by_pieces([0.0, 7.0], warm=w, hours=h) for w, h in zip(warm, hours)], rtol=1e-5)
    # A shorter table repeats its last point.
    short = MODEL.solve([0.0, 7.0], {"hours": np.array([0, 1, 2.5, 3, 3, 3]), "warm": np.array([20, 25, 15, 15, 15, 15])}, sensitivities=["warm"], solver=SOLVERS[3])
    np.testing.assert_allclose(short.y.x[-1], by_pieces([0.0, 7.0], hours=HOURS[:4], warm=WARM[:4]), rtol=1e-7)
    assert np.isfinite(short.sensitivities.y.x.warm).all()


def test_a_fit_of_a_table():
    sim = MODEL.simulator([Experiment([2.0, 6.0], t0=0.0), Experiment([4.0], t0=0.0, parameters={"warm": WARM[::-1]})], ["k"], solver=SOLVERS[0])
    want = lambda k: np.array([by_pieces([0.0, 2.0], k), by_pieces([0.0, 6.0], k), by_pieces([0.0, 4.0], k, warm=WARM[::-1])])
    np.testing.assert_allclose(sim.values([0.03]), want(0.03), rtol=1e-6)
    np.testing.assert_allclose(sim.jacobian([0.03])[:, 0], slope(want, 0.03), rtol=1e-4)


@pytest.mark.parametrize("solver", SOLVERS, **names)
def test_a_table_read_by_a_state(solver):
    # y.warm falls through all points, and x adds up what the table says: the integral over each straight line is exact with two points.
    model = Model(lambda t, y, p: {"warm": -p.fall, "x": np.interp(y.warm, p.hours, p.warm)}, {"warm": 9.0, "x": 0.0}, {"fall": 2.0, **{n: P[n] for n in ("hours", "warm")}})
    area = lambda warm: (np.trapezoid(np.interp(ends := np.sort([*HOURS, -1.0, 9.0]), HOURS, warm), ends)) / 2
    r = model.solve([0.0, 5.0], solver=solver, sensitivities=["warm"])
    np.testing.assert_allclose(r.y.x[-1], area(WARM), rtol=1e-7)
    np.testing.assert_allclose(r.sensitivities.y.x.warm[-1], [slope(area, WARM, i) for i in range(6)], rtol=1e-6)
    assert r.stats["condition_changes"] == 6


@pytest.mark.parametrize("compile", ["auto", "quick", "optimized"])
@pytest.mark.parametrize("cells", [4, 300])  # With 300, the model has loops.
def test_a_table_for_every_cell(compile, cells):
    if compile != "auto" and cells > 4:
        pytest.skip("takes long without loops")
    at = np.linspace(-1, 9, cells)
    model = Model(lambda t, y, p: np.interp(y, p.hours, p.warm) * np.cos(t), at, P, compile=compile)
    y, e = at + 0.01, 1e-6
    np.testing.assert_allclose(model.f(0.3, y, P), np.interp(y, HOURS, WARM) * np.cos(0.3), rtol=1e-12)
    by_y = (np.interp(y + e, HOURS, WARM) - np.interp(y - e, HOURS, WARM)) / (2 * e) * np.cos(0.3)
    assert model.f.by_y.pattern[1].tolist() == list(range(cells))  # Only the diagonal.
    np.testing.assert_allclose(model.f.by_y(0.3, y, P), by_y, atol=1e-7)
    r = model.solve([0.0, 0.2], sensitivities=["warm"])
    assert r.ok and r.stats["condition_changes"] == 0


def test_a_long_table():
    hours = np.linspace(0, 10, 1000)
    p = {"k": 0.02, "hours": hours, "warm": 20 + np.sin(hours)}
    found = Model(_rhs, {"x": 1.0}, p).solve([0.0, 10.0], solver=Rodas5P(rtol=1e-8, atol=1e-10), sensitivities=["k"])
    want = lambda k: Model(lambda t, y, p: {"x": 1.0 - p.k * (20 + np.sin(t)) * y.x}, {"x": 1.0}, {"k": k}).solve([0.0, 10.0], solver=EXACT).y.x[-1]
    np.testing.assert_allclose([found.y.x[-1], found.sensitivities.y.x.k[-1]], [want(0.02), slope(want, 0.02)], rtol=1e-4)


def test_with_other_things_that_stop():
    # A dose at a point of the table, an integral in the outputs with a table of its own, and a start at rest.
    model = Model(_rhs, {"x": 1.0}, P, events={"dose": Event(add("x"))},
                  outputs=lambda t, y, p: {"area": integral(np.interp(t, [1.0, 2.0], [0.0, 1.0])), "now": np.interp(t, p.hours, p.warm)})
    t = [0.0, 3.0, 6.0]
    r = model.solve(t, schedule={"dose": [(3.0, 2.0)]}, solver=SOLVERS[3])
    np.testing.assert_allclose(r.y.x, [1.0, (half := by_pieces(t[:2])) + 2.0, by_pieces(t[1:], start=half + 2.0)], rtol=1e-7)
    np.testing.assert_allclose(r.outputs.area, [0.0, 1.5, 4.5], rtol=1e-9)
    np.testing.assert_allclose(r.outputs.now, np.interp(t, HOURS, WARM), rtol=1e-12)
    assert r.event_times.dose.tolist() == [3.0]
    rest = MODEL.solve([0.0, 6.0, np.inf], start=steady(), solver=SOLVERS[3])
    np.testing.assert_allclose(rest.y.x, [2.5, by_pieces([0.0, 6.0], start=2.5), 1 / (0.02 * 22)], rtol=1e-6)


def test_backwards_in_time():
    there = by_pieces([0.0, 6.0])
    back = MODEL.solve([6.0, 0.0], start={"x": there}, solver=SOLVERS[4])
    np.testing.assert_allclose(back.y.x[-1], 1.0, rtol=1e-5)


def test_points_that_depend_on_a_parameter():
    late = Model(lambda t, y, p: {"x": 1.0 - 0.02 * np.interp(t, HOURS + p.lag, WARM) * y.x}, {"x": 1.0}, {"lag": 0.7})
    shifted = Model(lambda t, y, p: {"x": 1.0 - 0.02 * np.interp(t - p.lag, HOURS, WARM) * y.x}, {"x": 1.0}, {"lag": 0.7})
    want = lambda lag: by_pieces([0.0, 6.0], hours=HOURS + lag)
    for model in (late, shifted):
        r = model.solve([0.0, 6.0], solver=SOLVERS[3], sensitivities=["lag"])
        np.testing.assert_allclose([r.y.x[-1], r.sensitivities.y.x.lag[-1]], [want(0.7), slope(want, 0.7)], rtol=1e-5)


@pytest.mark.parametrize("points, values, message", [
    ([0.0, 2.0, 1.0], [1.0, 2.0, 3.0], "have to go up"), ([0.0, 1.0, 1.0], [1.0, 2.0, 3.0], "two values at 1: a jump is np.where"),
    ([0.0, 1.0], [1.0, 2.0, 3.0], "as many values as points"), ([], [], "as many values as points"),
])
def test_a_wrong_table(points, values, message):
    with pytest.raises(ValueError, match=message):
        Model(lambda t, y, p: {"x": np.interp(t, points, values)}, {"x": 0.0})


def test_what_np_interp_has_and_a_model_has_not():
    with pytest.raises(TypeError, match="no left, right or period"):
        Model(lambda t, y, p: {"x": np.interp(t, [0.0, 1.0], [1.0, 2.0], left=0.0)}, {"x": 0.0})
    with pytest.raises(ValueError, match="have to go up"):
        MODEL.solve([0.0, 1.0], {"hours": HOURS[::-1]})


def test_a_table_of_one_point_and_one_of_formulas():
    model = Model(lambda t, y, p: {"x": np.interp(t, [1.0], [3.0]), "z": np.interp(t, [0.0, p.end], [0.0, 2 * p.end])}, {"x": 0.0, "z": 0.0}, {"end": 4.0})
    r = model.solve([0.0, 2.0])
    np.testing.assert_allclose([r.y.x[-1], r.y.z[-1]], [6.0, 4.0], rtol=1e-6)


def test_in_jax():
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    inside = MODEL.to_jax()
    last = lambda warm: inside.solve(np.array([0.0, 6.0]), {"warm": warm}, solver=SOLVERS[3]).y.x[-1]
    np.testing.assert_allclose(jax.grad(last)(WARM)[2], slope(lambda w: by_pieces([0.0, 6.0], warm=w), WARM, 2), rtol=1e-5)
