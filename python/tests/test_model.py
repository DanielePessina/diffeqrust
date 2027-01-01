"""`Model`: recording, derivatives against independent ones, and solves against SciPy."""
import gc
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import mpmath as mp
import numpy as np
import pytest
from scipy.integrate import solve_ivp

from diffeqrust import BDF, Model, Radau5, Rodas5P, Rosenbrock23, SolveError, _core
from diffeqrust.compile import formulas
from diffeqrust.solvers import EXPLICIT, STIFF
from diffeqrust.compile.symbols import Named

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import boehm2014 as boehm
from tables import each, end, table, tight


def full(function, columns, at):
    """The whole matrix, and the pattern has to be sorted and free of repeats."""
    starts, rows = (a.astype(int) for a in function.pattern)
    out = np.zeros((len(at[1]), columns))
    values = function(*at)
    assert starts[-1] == rows.size == values.size
    for j in range(columns):
        r = rows[starts[j]:starts[j + 1]]
        assert np.all(np.diff(r) > 0)
        out[r, j] = values[starts[j]:starts[j + 1]]
    return out


# A model with everything that can go wrong at zero and at a switch, and the same in high precision, by hand.
def tricky(t, y, p):
    hill = p.V * y.x**p.n / (p.K**p.n + y.x**p.n)
    inflow = np.where((t < 10) & (y.z > 1), p.k * y.z, np.sqrt(y.z + 1))
    return {"x": hill - np.maximum(y.z - y.x, 0) + inflow, "z": -hill + np.exp(-p.k * t) * np.log(y.z + 1),
            "w": abs(y.x - y.z) * np.log10(y.z + 2) - np.minimum(y.w, p.K) * y.x**2.5}


def tricky_by_hand(t, x, z, w, V, K, n, k):
    hill = V * x**n / (K**n + x**n) if x else mp.mpf(0)
    inflow = k * z if t < 10 and z > 1 else mp.sqrt(z + 1)
    return [hill - max(z - x, 0) + inflow, -hill + mp.exp(-k * t) * mp.log(z + 1), abs(x - z) * mp.log(z + 2) / mp.log(10) - min(w, K) * x**mp.mpf(2.5)]


TRICKY = Model(tricky, {"x": 0.0, "z": 0.0, "w": 0.0}, {"V": 1.0, "K": 1.0, "n": 1.0, "k": 1.0})


@pytest.mark.parametrize("point", [
    (1, 0, 2, 1, 3, 1.5, 2, 0.3), (1, 0, 0.5, 1, 3, 1.5, 1, 0.3), (1, 0, 0.5, 9, 3, 1.5, 2.7, 0.3),  # x = 0; whole and other exponents
    (9.99, 0.7, 2, 1, 3, 1.5, 2.5, 0.3), (10.01, 0.7, 2, 1, 3, 1.5, 2.5, 0.3),  # both sides of the switch in time
    (1, 0.7, 0.999, 1, 3, 1.5, 2.5, 0.3), (1, 0.7, 1.001, 1, 3, 1.5, 2.5, 0.3),  # and in a state
    (1, 2, 0.7, 1.4999, 3, 1.5, 2.5, 0.3), (1, 2, 0.7, 1.5001, 3, 1.5, 2.5, 0.3),  # maximum, minimum and abs
])
def test_every_derivative_against_high_precision(point):
    with mp.workdps(60):
        exact = np.empty((3, 8))
        h = mp.mpf(10) ** -25
        for j in range(8):
            up, down = [mp.mpf(v) for v in point], [mp.mpf(v) for v in point]
            up[j] += h
            if point[j] != 0:  # At zero, from the right.
                down[j] -= h
            exact[:, j] = [float((a - b) / (up[j] - down[j])) for a, b in zip(tricky_by_hand(*up), tricky_by_hand(*down))]
        value = [float(v) for v in tricky_by_hand(*map(mp.mpf, point))]
    at = point[0], point[1:4], point[4:]
    np.testing.assert_allclose(TRICKY.f(*at), value, rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(TRICKY.plain(*at), value, rtol=1e-14, atol=1e-15)
    np.testing.assert_allclose(TRICKY.f.by_t(*at), exact[:, 0], rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(full(TRICKY.f.by_y, 3, at), exact[:, 1:4], rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(full(TRICKY.f.by_p, 4, at), exact[:, 4:], rtol=1e-13, atol=1e-15)


def complex_step(rhs, states, parameters, t, y, p):
    """df/dy and df/dp without a subtraction: W. Squire and G. Trapp, SIAM Review 40 (1998), 110."""
    names, named = {s: i for i, s in enumerate(states)}, {s: i for i, s in enumerate(parameters)}
    x = np.concatenate([y, p]).astype(complex)
    out = []
    for j in range(x.size):
        moved = x.copy()
        moved[j] += 1e-40j
        d = rhs(t, Named(names, moved[:len(y)]), Named(named, moved[len(y):]))
        out.append([np.imag(d[s]) / 1e-40 for s in states])
    out = np.array(out).T
    return out[:, :len(y)], out[:, len(y):]


STATES = list(boehm.start(Named({name: i for i, name in enumerate(boehm.PARAMETERS)}, np.ones(7))))
BOEHM = Model(boehm.rhs, boehm.start, boehm.PARAMETERS)
P = np.array(list(boehm.PARAMETERS.values()))


@pytest.mark.parametrize("seed", range(3))
def test_boehm_derivatives(seed):
    y = np.random.default_rng(seed).uniform(0, 100, 8) * (seed > 0)  # Once all zero.
    by_y, by_p = complex_step(boehm.rhs, STATES, list(boehm.PARAMETERS), 7.0, y, P)
    np.testing.assert_allclose(full(BOEHM.f.by_y, 8, (7.0, y, P)), by_y, rtol=1e-13)
    np.testing.assert_allclose(full(BOEHM.f.by_p, 7, (7.0, y, P)), by_p, rtol=1e-12, atol=1e-15)
    # Counted by hand from the equations: 4 + 4 + 3 + 5 times 2. `ratio` matters for the start alone.
    assert BOEHM.f.by_y.pattern[1].size == 21 and BOEHM.f.by_p.pattern[0][-1] == BOEHM.f.by_p.pattern[0][-2]


def test_a_sum_in_a_product_is_differentiated_term_by_term(monkeypatch):
    seen = []
    monkeypatch.setattr(formulas, "gradient", lambda f, by, usual=formulas.gradient: seen.append(len(by)) or usual(f, by))
    w = np.arange(1.0, 41)
    model = Model(lambda t, y, p: p.k * y * (w @ y) * (y.sum() + np.exp(p.a * y[0])), np.ones(40), {"k": 2.0, "a": 0.1})
    y, k, a = np.linspace(0, 2, 40), 3.0, 0.2
    left, right, power = w @ y, y.sum() + np.exp(a * y[0]), np.exp(a * y[0])
    by_right = np.ones(40) + a * power * np.eye(40)[0]
    exact = k * (np.diag(np.full(40, left * right)) + np.outer(y, w) * right + np.outer(y, by_right) * left)
    np.testing.assert_allclose(full(model.f.by_y, 40, (0.0, y, [k, a])), exact, rtol=1e-13)
    np.testing.assert_allclose(full(model.f.by_p, 2, (0.0, y, [k, a])), np.stack([y * left * right, k * y * left * y[0] * power], 1), rtol=1e-13)
    assert max(seen, default=0) < 3  # Never a sum of all 40 at once, which takes time with the square of its length.


@each([m for m in STIFF if m is not Rosenbrock23])
def test_boehm_against_scipy(method):
    times = [0, 2.5, 5, 10, 60, 240]
    exact = solve_ivp(lambda t, y: BOEHM.plain(t, y, P), (0, 240), BOEHM.start(0, [0] * 8, P), "Radau", times, rtol=1e-11, atol=1e-11).y.T
    r = BOEHM.solve(times, boehm.PARAMETERS, **tight(method, 1e-8, 1e-8))
    np.testing.assert_allclose(table(r), exact, atol=2e-4)
    np.testing.assert_array_equal(r.y["pApB"], table(r)[:, 2])


@each(EXPLICIT)
def test_explicit_methods_against_scipy(method):
    """A model that is not stiff: hunters and prey, A. J. Lotka (1920)."""
    m = Model(lambda t, y, p: {"prey": p.a * y.prey - y.prey * y.hunters, "hunters": y.prey * y.hunters - p.b * y.hunters}, {"prey": 1.0, "hunters": 1.0}, {"a": 1.5, "b": 3.0})
    times = np.linspace(0, 10, 41)
    for t0, t1 in ((0, 10), (10, 0)):
        at = times if t1 > t0 else times[::-1]
        theirs = solve_ivp(lambda t, y: m.plain(t, y, [1.5, 3.0]), (t0, t1), [1.0, 1.0], "RK45", at, rtol=1e-12, atol=1e-12).y.T
        np.testing.assert_allclose(table(m.solve(at, **tight(method, 1e-10, 1e-10))), theirs, atol=2e-7)


def test_a_solve_does_not_remember_the_last_one():
    r = [BOEHM.solve([0, 240], P * k) for k in (1, 1.3, 1)]
    np.testing.assert_array_equal(table(r[0]), table(r[2]))
    assert r[0].stats == r[2].stats and not np.array_equal(table(r[0]), table(r[1]))
    # The same as with a new solver, and as `Model.from_function` with the same functions gives, up to rounding.
    np.testing.assert_array_equal(table(Model(boehm.rhs, boehm.start, boehm.PARAMETERS).solve([0, 240], P)), table(r[0]))
    plain = Model.from_function(lambda t, y: BOEHM.f(t, y, P), BOEHM.start(0, [0] * 8, P), jacobian=lambda t, y: full(BOEHM.f.by_y, 8, (t, y, P))).solve([0, 240])
    np.testing.assert_allclose(end(plain), end(r[0]), rtol=1e-6, atol=1e-6)


def test_many_threads():
    one = lambda k: table(BOEHM.solve([0, 60, 240], P * (1 + k % 7 / 10), solver=(BDF(), Rodas5P(), Radau5())[k % 3]))
    alone = [one(k) for k in range(21)]
    with ThreadPoolExecutor(8) as pool:
        for k, y in enumerate(pool.map(one, range(210))):
            np.testing.assert_array_equal(y, alone[k % 21])
    gc.collect()


def test_arrays_and_positions():
    # Heat in a rod: written with slices, a sum and a matrix product.
    a = np.array([[0.0, 1.0], [2.0, 0.0]])

    def rod(t, y, p):
        inner = y[2:] - 2 * y[1:-1] + y[:-2]
        ends = a @ y[[0, -1]]
        return np.concatenate([[ends[0] - np.sum(y)], p * inner * np.exp(-y[1:-1]), [ends[1] * np.where(y[0] > 0, 1.0, 2.0)]])

    m = Model(rod, np.zeros(6), 1.0, compile="optimized")
    y = np.linspace(0.1, 1, 6) ** 2
    np.testing.assert_allclose(m.f(0, y, [3.0]), rod(0, y, 3.0), rtol=1e-14)
    np.testing.assert_allclose(m.plain(0, y, [3.0]), rod(0, y, 3.0), rtol=1e-14)


@pytest.mark.parametrize("rhs, message", [
    (lambda t, y, p: {"x": y.x if y.x > 0 else 0, "z": 0}, "np.where"),
    (lambda t, y, p: {"x": np.where(y.x == 0, 1, 2), "z": 0}, "exactly equal"),
    (lambda t, y, p: {"x": np.floor(y.x), "z": 0}, "floor is not possible"),
    (lambda t, y, p: {"x": __import__("math").exp(y.x), "z": 0}, "np.exp instead"),
    (lambda t, y, p: {"x": (y.x > 0) * 2.0, "z": 0}, "not a number"),
    (lambda t, y, p: {"x": y.x > 0, "z": 0}, "returned a condition"),
    (lambda t, y, p: {"x": "text", "z": 0}, "not str"),
    (lambda t, y, p: {"x": y.x}, "lacks 'z'"),
    (lambda t, y, p: {"x": y.x, "z": 0, "u": 0}, "unknown 'u'"),
    (lambda t, y, p: [y.x], "1 values for 2 states"),
    (lambda t, y, p: {"x": y.q, "z": 0}, "there is no 'q'"),
])
def test_mistakes_in_a_model_are_explained(rhs, message):
    with pytest.raises((TypeError, ValueError, AttributeError), match=message):
        Model(rhs, {"x": 0.0, "z": 0.0}, {"k": 1.0})


def test_wrong_input_is_explained():
    for call, message in [
        (lambda: BOEHM.solve([0, 1], {"k_fos": 1}), "no parameter 'k_fos'"), (lambda: BOEHM.solve([0, 1], [1.0]), "1 values for 7 parameters"),
        (lambda: BOEHM.solve([0], P), "first and the last"), (lambda: BOEHM.solve([0, 2, 1], P), "one direction"),
        (lambda: BOEHM.solve([0, 1], P, start={"pAp": 1}), "no state 'pAp'"),
        (lambda: BOEHM.solve([0, 1], P, solver="BDF"), "BDF"), (lambda: BOEHM.solve([0, 1], P, solver=BDF), "BDF"),
    ]:
        with pytest.raises((ValueError, TypeError), match=message):
            call()


def test_an_infinite_derivative_is_named():
    leak = Model(lambda t, y, p: {"level": -np.sqrt(y.level)}, {"level": 0.0})
    np.testing.assert_allclose(end(leak.solve([0, 1], start=[1.0])), [0.25], atol=1e-6)
    with pytest.raises(SolveError, match="dlevel/dt with respect to level is -inf"):
        leak.solve([0, 1], start=[0.0])


def test_what_is_left_out_is_as_usual():
    usual = table(BOEHM.solve([0, 60]))
    for p in ({}, {"k_phos": boehm.PARAMETERS["k_phos"]}, P):
        np.testing.assert_array_equal(table(BOEHM.solve([0, 60], p)), usual)
    r = BOEHM.solve([0, 60], start={"pApA": 3.0})
    np.testing.assert_array_equal(table(r)[0, [0, 1, 3]], [*usual[0, :2], 3.0])
    assert BOEHM.parameters == boehm.PARAMETERS and BOEHM.parameters.ratio == 0.693


def test_a_start_before_the_first_time():
    late, all = BOEHM.solve([5, 60], t0=0), BOEHM.solve([0, 5, 60])
    np.testing.assert_allclose(table(late), table(all)[1:], rtol=1e-13)
    np.testing.assert_array_equal(table(BOEHM.solve([60], t0=0)), table(late)[1:])
    with pytest.raises(ValueError, match="one direction, from the start at 10"):
        BOEHM.solve([5, 60], t0=10)


def test_times_that_have_no_direction_are_an_error():
    for t, t0 in [([0, np.nan, 2], None), ([0, 1, np.nan], None), ([np.nan, 1], None), ([2, 1, 0], 1), ([0, 1], np.nan), ([np.inf, np.inf], None)]:
        with pytest.raises(ValueError, match="one direction"), np.errstate(invalid="ignore"):
            BOEHM.solve(t, t0=t0)


def test_one_solve_has_plain_numbers_and_shares_nothing_with_what_went_in():
    t, p = np.array([0.0, 1, 2]), np.array([[0.5]])
    m = Model(lambda t, y, p: {"x": -p.k * y.x}, {"x": 1.0}, {"k": 1.0})
    first, again = m.solve(t, p), m.solve(t, p)
    assert [type(v) for v in (first.ok, first.stopped, first.t_end, *first.stats.values())] == [bool, bool, float, *[int] * len(first.stats)]
    y, times = first.y.x.copy(), first.t.copy()
    t[:], p[:] = 7, 7
    again.y.x[:], again.t[:], again.y_end["x"] = 7, 7, 7
    m.solve([0, 3], {"k": 2.0})
    np.testing.assert_array_equal([first.y.x, first.t], [y, times])
    np.testing.assert_allclose(first.forward({"k": 1.0}).y.x, -times * np.exp(-0.5 * times), atol=1e-5)


def test_the_library_gets_only_arrays_that_it_can_read():
    numbers, _ = _core._array(np.float64)
    fixed = np.arange(6.0).reshape(2, 3)
    fixed.flags.writeable = False
    assert numbers.from_param(np.empty((3, 0))) is None and numbers.from_param(fixed).value == fixed.ctypes.data
    for wrong in (np.arange(6.0)[::2], np.ones((2, 3)).T, fixed.T, np.arange(3), [1.0], None):
        with pytest.raises(TypeError, match="float64 without gaps"):
            numbers.from_param(wrong)


def test_a_table_for_pandas():
    m = Model(lambda t, y, p: {"x": -y.x, "many": 0.0}, {"x": 1.0, "many": np.ones(2)}, outputs=lambda t, y, p: {"x": 2 * y.x, "seen": y.x + 1})
    one, many = m.solve([0, 1]), m.solve_many([0, 1], start={"x": [1.0, 2.0]})
    assert list(one.to_pandas().columns) == ["x", "many[0]", "many[1]", "outputs.x", "seen"] and one.to_pandas().index.name == "t"
    np.testing.assert_array_equal(many.to_pandas().loc[(1, 1.0), "outputs.x"], many.outputs.x[1, 1])


def test_the_package_works_without_the_extras():
    blocked = "import sys; [sys.modules.__setitem__(m, None) for m in ('petab', 'sympy', 'pandas', 'libsbml', 'sbmlmath', 'jax', 'scipy')]; import diffeqrust; diffeqrust.Model"
    subprocess.run([sys.executable, "-c", blocked], check=True)
