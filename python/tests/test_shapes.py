"""`Model` whose state looks as `start` does: arrays, and parts with parts."""
import numpy as np
import pytest
from scipy import sparse
from scipy.integrate import solve_ivp

from diffeqrust import BDF, Event, Model, add, constraint, sparse_dot
from tables import TIGHT, end, table
from test_model import full


def by_scipy(m, times, p, y0):
    return solve_ivp(lambda t, y: m.plain(t, y, p), (times[0], times[-1]), np.ravel(y0), "Radau", times, rtol=1e-10, atol=1e-10).y.T


def by_differences(m, t, y, p):
    """df/dy with central differences."""
    out = []
    for j in range(y.size):
        step = np.zeros(y.size)
        step[j] = 1e-5
        out.append((m.plain(t, y + step, p) - m.plain(t, y - step, p)) / 2e-5)
    return np.array(out).T


def test_a_grid():
    """The Brusselator on a 5 x 4 grid: A. Goldbeter and G. Nicolis' model, with u and v as two layers."""
    def rhs(t, y, p):
        u, v = y
        spread = lambda w: p.d * (np.roll(w, 1, 0) + np.roll(w, -1, 0) + np.roll(w, 1, 1) + np.roll(w, -1, 1) - 4 * w)
        return np.stack([1 + u**2 * v - 4 * u + spread(u), 3 * u - u**2 * v + spread(v)])

    first = np.random.default_rng(3).uniform(0, 3, (2, 5, 4))
    m = Model(rhs, start=first, parameters={"d": 1.0})
    r = m.solve([0, 1, 4], [0.2], **TIGHT)
    assert r.y.shape == (3, 2, 5, 4) and r.y_end.shape == (2, 5, 4)
    np.testing.assert_allclose(table(r), by_scipy(m, [0, 1, 4], [0.2], first), atol=1e-6)
    np.testing.assert_allclose(full(m.f.by_y, 40, (0.0, first.ravel(), [0.2])), by_differences(m, 0.0, first.ravel(), [0.2]), atol=1e-7)
    assert m.f.by_y.pattern[1].size == 40 * 6
    # Other starts, for one solve and for a batch.
    np.testing.assert_array_equal(m.solve([0, 1, 4], [0.2], start=2 * first).y[0], 2 * first)
    batch = m.solve_many([0, 1, 4], [0.2], start=np.stack([first, 2 * first]), **TIGHT)
    assert batch.y.shape == (2, 3, 2, 5, 4) and batch.y_end.shape == (2, 2, 5, 4)
    np.testing.assert_array_equal(table(batch)[0], table(r))


@pytest.mark.parametrize("matrix, multiply", [(np.asarray, np.matmul), (sparse.csr_matrix, sparse_dot), (sparse.csc_array, sparse_dot)])
def test_a_large_model_without_names(matrix, multiply):
    n = 300
    a = sparse.random(n, n, 0.01, random_state=1).toarray() - 2 * np.eye(n)
    m = Model(lambda t, y, p: p.k * multiply(matrix(a), y), start=np.ones(n), parameters={"k": 1.0})
    r = m.solve([0, 0.5, 1], [0.7], **TIGHT)
    assert table(r).shape == (3, n)
    np.testing.assert_allclose(full(m.f.by_y, n, (0.0, np.ones(n), [0.7])), 0.7 * a, rtol=1e-14)
    assert m.f.by_y.pattern[1].size == np.count_nonzero(a)
    np.testing.assert_allclose(table(r), by_scipy(m, [0, 0.5, 1], [0.7], np.ones(n)), atol=1e-6)


# A drug that the blood carries through organs. An organ does not know where it is used.
def organ(t, y, p, inflow):
    clear = p.v * y.drug / (1 + y.drug)
    layers = np.concatenate([[y.drug], y.layers, [y.layers[-1]]])
    return {"drug": inflow - clear, "layers": p.d * (layers[2:] - 2 * y.layers + layers[:-2])}


def body(t, y, p):
    flow = lambda part: p.q * (y.blood - part.drug)
    return {"blood": -flow(y.gut) - flow(y.liver), "gut": organ(t, y.gut, p, flow(y.gut)), "liver": organ(t, y.liver, p, flow(y.liver))}


def organ_start(p):
    return {"drug": 0.5 * p.q, "layers": np.zeros(3)}


GIVEN = [0.8, 1.5, 0.3]
BODY = Model(body, start=lambda p: {"blood": 10.0, "gut": organ_start(p), "liver": {"drug": p.v, "layers": np.arange(3.0)}}, parameters={"q": 1.0, "v": 1.0, "d": 1.0},
             events={"dose": Event(add("blood")),
                    "flush": Event(lambda t, y, p, share: {"gut": {"layers": share * y.gut.layers}, "liver": y.gut}, amount=True)})
T = [0, 1, 3]


def body_by_hand(t, y, q, v, d):
    out = np.zeros(9)
    for k in (1, 5):
        out[0] -= q * (y[0] - y[k])
        out[k] = q * (y[0] - y[k]) - v * y[k] / (1 + y[k])
        out[k + 1] = d * (y[k + 1 + 1] - 2 * y[k + 1] + y[k])
        out[k + 2] = d * (y[k + 3] - 2 * y[k + 2] + y[k + 1])
        out[k + 3] = d * (y[k + 2] - y[k + 3])
    return out


def test_a_model_made_of_parts():
    r = BODY.solve(T, GIVEN, **TIGHT)
    first = [10, 0.4, 0, 0, 0, 1.5, 0, 1, 2]
    np.testing.assert_allclose(table(r)[0], first, atol=1e-14)
    exact = solve_ivp(body_by_hand, (0, 3), first, "Radau", T, args=GIVEN, rtol=1e-11, atol=1e-11).y.T
    np.testing.assert_allclose(table(r), exact, atol=1e-6)
    np.testing.assert_array_equal(r.y["blood"], table(r)[:, 0])
    np.testing.assert_array_equal(r.y["liver"]["layers"], table(r)[:, 6:])
    np.testing.assert_array_equal(r.y["gut"]["drug"], table(r)[:, 1])
    y = np.linspace(0.5, 2, 9)
    np.testing.assert_allclose(full(BODY.f.by_y, 9, (0.0, y, GIVEN)), by_differences(BODY, 0.0, y, GIVEN), atol=1e-8)
    assert list(BODY._states)[:3] == ["blood", "gut.drug", "gut.layers[0]"]
    # One part alone.
    alone = Model(lambda t, y, p: organ(t, y, p, 1.0), start=organ_start, parameters={"q": 1.0, "v": 1.0, "d": 1.0})
    assert alone.solve(T, GIVEN).y["layers"].shape == (3, 3)


def test_events_and_starts_of_parts():
    start = {"blood": 4.0, "gut": {"drug": 1.0, "layers": [1.0, 2.0, 3.0]}, "liver": {"drug": 0.0, "layers": 7.0}}
    r = BODY.solve([0, 1], GIVEN, start=start, schedule={"dose": [(0, 2.0)], "flush": [(0, 0.5)]})
    # Both parts of a jump see the state before it.
    np.testing.assert_array_equal(table(r)[0], [6, 1, 0.5, 1, 1.5, 1, 1, 2, 3])
    many = {"blood": [4.0, 5.0], "gut": {"drug": 1.0, "layers": np.ones((2, 3))}, "liver": {"drug": 0.0, "layers": np.zeros(3)}}
    batch = BODY.solve_many(T, GIVEN, start=many)
    np.testing.assert_array_equal(table(batch)[:, 0], [[4, 1, 1, 1, 1, 0, 0, 0, 0], [5, 1, 1, 1, 1, 0, 0, 0, 0]])
    assert batch.y["gut"]["layers"].shape == (2, 3, 3)
    np.testing.assert_array_equal(table(batch)[1], table(BODY.solve(T, GIVEN, start=table(batch)[1, 0])))


def test_the_order_of_a_returned_dictionary_does_not_matter():
    m = Model(lambda t, y, p: {"b": -y.b, "a": 0 * y.a}, start={"a": np.ones(2), "b": 1.0})
    np.testing.assert_array_equal(m.f(0, table(m.solve([0, 1]))[0], []), [0, 0, -1])


def test_filling_an_array_and_a_tolerance_for_each_part():
    def rhs(t, y, p):
        out = np.zeros_like(y.bins)
        out[1:] = y.bins[:-1] - y.bins[1:]
        out[0] = -y.bins[0]
        return {"bins": out, "sum": -y.bins[-1]}

    m = Model(rhs, start={"bins": np.array([1.0, 0, 0]), "sum": 1})
    r = m.solve([0, 2], solver=BDF(rtol=1e-9, atol={"sum": 1e-6}))
    # The first is exp(-t), then t exp(-t), then t^2/2 exp(-t).
    np.testing.assert_allclose(r.y["bins"][-1], np.exp(-2) * np.array([1, 2, 2]), atol=1e-7)
    np.testing.assert_allclose(r.y["sum"], r.y["bins"].sum(axis=1), atol=1e-5)


def test_an_array_with_a_constraint():
    # `fast` is in balance with `slow`, element by element.
    rhs = lambda t, y, p: {"a": {"slow": -y.a.fast, "fast": constraint(y.a.slow, y.a.fast + y.a.fast**3)}}
    first = np.array([0.5, 2.0, 10.0])
    r = Model(rhs, start={"a": {"slow": first, "fast": np.zeros(3)}}).solve([0, 1], **TIGHT)
    slope = lambda t, f: -f / (1 + 3 * f**2)  # The same as an equation for `fast`.
    begin = [np.roots([1, 0, 1, -s])[np.isreal(np.roots([1, 0, 1, -s]))].real[0] for s in first]
    exact = solve_ivp(slope, (0, 1), begin, "DOP853", rtol=1e-12, atol=1e-12).y[:, -1]
    np.testing.assert_allclose(r.y["a"]["fast"][-1], exact, atol=1e-6)


# The same body, where each organ has its own rates, and one for each pair of layers.
def own_organ(t, y, p, inflow):
    clear = p.v * y.drug / (1 + y.drug)
    passed = p.d * np.diff(np.concatenate([[y.drug], y.layers]))
    return {"drug": inflow - clear, "layers": np.concatenate([passed[1:] - passed[:-1], [-passed[-1]]])}


def own_body(t, y, p):
    flow = lambda part: p.q * (y.blood - part.drug)
    return {"blood": -flow(y.gut) - flow(y.liver), "gut": own_organ(t, y.gut, p.gut, flow(y.gut)), "liver": own_organ(t, y.liver, p.liver, flow(y.liver))}


OWN = {"q": 0.8, "gut": {"v": 1.5, "d": np.array([0.3, 0.2, 0.1])}, "liver": {"v": 0.5, "d": np.full(3, 0.4)}}
OWN_START = {"blood": 10.0, "gut": {"drug": 0.0, "layers": np.zeros(3)}, "liver": {"drug": 1.0, "layers": np.arange(3.0)}}


def test_parameters_made_of_parts():
    m = Model(own_body, start=OWN_START, parameters=OWN)
    assert list(m._parameters) == ["q", "gut.v", *(f"gut.d[{i}]" for i in range(3)), "liver.v", *(f"liver.d[{i}]" for i in range(3))]
    row = np.array([0.8, 1.5, 0.3, 0.2, 0.1, 0.5, 0.4, 0.4, 0.4])
    # Without `p`, with it, and in a row.
    r = m.solve(T, **TIGHT)
    for p in (OWN, row, list(row)):
        np.testing.assert_array_equal(table(m.solve(T, p, **TIGHT)), table(r))
    np.testing.assert_allclose(table(r), by_scipy(m, T, None, table(r)[0]), atol=1e-6)
    # Every df/dp against a central difference.
    y = np.linspace(0.5, 2, 9)
    exact = np.array([(m.plain(0.0, y, row + h) - m.plain(0.0, y, row - h)) / 2e-5 for h in 1e-5 * np.eye(9)]).T
    np.testing.assert_allclose(full(m.f.by_p, 9, (0.0, y, row)), exact, atol=1e-8)
    # A batch that changes one number and one array.
    many = {"q": np.array([0.8, 1.6]), "liver": {"d": np.array([[0.4] * 3, [0.1, 0.2, 0.3]])}}
    batch = m.solve_many(T, many, **TIGHT)
    np.testing.assert_array_equal(table(batch)[0], table(r))
    np.testing.assert_array_equal(table(batch)[1], table(m.solve(T, {"q": 1.6, "liver": {"d": [0.1, 0.2, 0.3]}}, **TIGHT)))
    np.testing.assert_array_equal(table(m.solve_many(T, **TIGHT))[0], table(r))


def test_equal_rates_in_all_parts_give_the_same_as_shared_ones():
    share = {"v": 1.5, "d": np.full(3, 0.3)}
    r = Model(own_body, start=OWN_START, parameters={"q": 0.8, "gut": share, "liver": share}).solve(T, **TIGHT)
    shared = BODY.solve(T, GIVEN, start=OWN_START, **TIGHT)
    np.testing.assert_allclose(table(r), by_scipy(BODY, T, GIVEN, table(shared)[0]), atol=1e-6)


def test_parameters_that_are_one_array():
    rates = np.array([[0.0, 0.5], [0.2, 0.0]])  # From row to column.
    m = Model(lambda t, y, p: y @ p - y * p.sum(axis=1), start=lambda p: np.array([1.0, p[0, 1]]), parameters=rates)
    r = m.solve([0, 1], **TIGHT)
    np.testing.assert_allclose(end(r).sum(), 1.5, atol=1e-8)
    np.testing.assert_allclose(end(r)[0], 1.5 * 2 / 7 + (1 - 3 / 7) * np.exp(-0.7), atol=1e-8)
    assert m.solve_many([0, 1], np.stack([rates, 2 * rates, 0 * rates])).y.shape == (3, 2, 2)


def test_what_a_dictionary_leaves_out_is_as_the_model_has_it():
    usual = {"k": 1.0, "a": np.arange(3.0), "organ": {"v": 5.0, "d": np.full((2, 2), 7.0), "deep": {"x": -0.0}}, "none": {}, "last": 9.0}
    m = Model(lambda t, y, p: -p.k * y, start=1.0, parameters=usual)
    row = np.array([1, 0, 1, 2, 5, 7, 7, 7, 7, -0.0, 9])
    at = lambda *changes: np.array([[dict(change).get(i, x) for i, x in enumerate(row)] for change in changes])
    for given, want in [
        ({}, at({})), ({"last": 2}, at({10: 2})), ({"last": True, "k": np.float32(0.5)}, at({0: 0.5, 10: 1})),
        # One number serves a whole array, `None` is as if left out, and the order of the names does not matter.
        ({"organ": {"deep": {"x": 4.0}, "d": 3.0}, "k": None}, at({5: 3, 6: 3, 7: 3, 8: 3, 9: 4})),
        # One more axis in front: a row for each solve, and what has none is the same for all.
        ({"last": [1.0, 2.0], "a": [4, 5, 6]}, at({1: 4, 2: 5, 3: 6, 10: 1}, {1: 4, 2: 5, 3: 6, 10: 2})),
        ({"organ": {"d": np.stack([np.zeros((2, 2)), np.ones((2, 2))])}}, at({5: 0, 6: 0, 7: 0, 8: 0}, {5: 1, 6: 1, 7: 1, 8: 1})),
        ({"k": np.empty(0)}, np.empty((0, 11))),
    ]:
        got = m._p_shape.over(given, m._usual)
        assert got.tobytes() == want.tobytes() and got.shape == want.shape, given
    np.testing.assert_array_equal(m._usual, [row])
    # And only some of many single numbers.
    flat = Model(lambda t, y, p: -p.k3 * y, start=1.0, parameters={f"k{i}": float(i) for i in range(100)})
    np.testing.assert_array_equal(flat._p_shape.over({"k7": 0.5, "k3": 2}, flat._usual), [[{7: 0.5, 3: 2}.get(i, i) for i in range(100)]])


def test_one_number():
    m = Model(lambda t, y, p: -p * y, start=2.0, parameters=np.array(0.5))
    r = m.solve([0, 1, 2], **TIGHT)
    np.testing.assert_allclose(r.y, 2 * np.exp([0, -0.5, -1]), atol=1e-8)
    np.testing.assert_allclose(m.solve_many([0, 2], [0.5, 1.0], start=[1.0, 3.0], **TIGHT).y_end, [np.exp(-1), 3 * np.exp(-2)], atol=1e-8)


def test_mistakes_in_parameters_are_explained():
    m = Model(lambda t, y, p: -p.a.k.sum() * y, start=1.0, parameters={"a": {"k": np.ones(2)}, "b": 1.0})
    for call, message in [
        (lambda: m.solve([0, 1], {"a": {"q": 1.0}}), "no parameter 'a.q'"),
        (lambda: m.solve([0, 1], {"a": {"k": np.ones(3)}, "b": 1.0}), "3 values for 2 parameters"),
        (lambda: m.solve([0, 1], {"a": {"k": np.ones((4, 2))}, "b": 1.0}), "parameters has 4: use solve_many"),
        (lambda: m.solve([0, 1], {"b": {"k": 1.0}}), "b is one number, not a dictionary"),
        (lambda: m.solve([0, 1], {"a": 1.0}), "a is a dictionary of 'k', and got an array of shape"),
        (lambda: m.solve_many([0, 1], {"b": [1.0, 2.0], "a": {"k": np.ones((3, 2))}}), "the parts of the parameter are for 2 and 3 solves"),
        # Of several mistakes, the first in the order of the model.
        (lambda: m.solve([0, 1], {"b": np.ones((2, 2)), "a": {"k": np.ones(3)}}), "3 values for 2 parameters"),
        (lambda: Model(lambda t, y, p: -p.k * y, start=1.0, parameters=["k"]), "needs a value"),
    ]:
        with pytest.raises((ValueError, TypeError), match=message):
            call()


def test_mistakes_are_explained():
    still = lambda t, y, p: {"a": 0 * y.a, "b": {"c": 0 * y.b.c}}
    start = {"a": np.zeros(3), "b": {"c": 1.0}}
    m = Model(still, start=start)
    flat = Model(lambda t, y, p: -y, start=np.ones((2, 3)))
    for call, message in [
        (lambda: Model(still, start=["a", "b"]), "needs a value"),
        (lambda: Model(lambda t, y, p: {"a": y.a}, start=start), "lacks 'b'"),
        (lambda: Model(lambda t, y, p: {"a": y.a, "b": {}}, start=start), r"lacks 'c' \(states in b\)"),
        (lambda: Model(lambda t, y, p: {"a": y.a[1:], "b": {"c": 0}}, start=start), "2 values for 3 states in a"),
        (lambda: Model(lambda t, y, p: {"a": y.a.reshape(3, 1), "b": {"c": 0}}, start=start), r"shape \(3, 1\) for a, which is an array of shape \(3,\)"),
        (lambda: Model(lambda t, y, p: y[:, 0], start=np.ones((2, 3))), r"which is an array of shape \(2, 3\)"),
        (lambda: Model(still, start=start, events={"j": Event(lambda t, y, p: {"b": {"d": 1.0}})}), "unknown 'd'"),
        (lambda: Model(still, start=start, events={"j": Event(add("a"))}), r"several numbers: name one, such as 'a\[0\]'"),
        (lambda: m.solve([0, 1], start={"b": {"d": 1.0}}), "no state 'b.d'"),
        (lambda: m.solve([0, 1], start={"a": np.zeros((2, 3)), "b": {"c": 0.0}}), "start has 2: use solve_many"),
        (lambda: m.solve_many([0, 1], start={"a": np.zeros((2, 3)), "b": {"c": np.zeros(4)}}), "2 and 4 solves"),
        (lambda: flat.solve([0, 1], start=np.ones((3, 2))), r"shape \(3, 2\)"),
        (lambda: Model(lambda t, y, p: sparse.eye_array(3).tocsr() @ y, start=np.ones(3)), "diffeqrust.sparse_dot"),
        (lambda: Model(lambda t, y, p: sparse_dot(sparse.eye_array(4), y), start=np.ones(3)), r"shape \(4, 4\)"),
        (lambda: Model(lambda t, y, p: _fill(y), start=np.ones(3)), "zeros_like"),
        (lambda: Model(lambda t, y, p: _overwrite(y), start=np.ones(3)), "read-only"),
    ]:
        with pytest.raises((ValueError, KeyError, TypeError), match=message):
            call()


def _fill(y):
    out = np.zeros(3)
    out[0] = y[0]
    return out


def _overwrite(y):
    y[0] = 1.0
    return y
