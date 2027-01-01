"""Models with loops give the same numbers as those with a formula for each value. See docs/loops.md."""
import importlib.util
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from diffeqrust import BDF, Event, Model, Rodas5P, add, balance, cache, integral, safe_where, sparse_dot, ways
from diffeqrust import tape as T
from diffeqrust.arrays import Recorder
from diffeqrust.functions import LoopFunction
from diffeqrust.machine import Loaded
from diffeqrust.reading import Reading
from diffeqrust.shape import Shape
from tables import by_p, each, table, tight

COMPARE = Path(__file__).resolve().parents[1] / "bench"


@pytest.fixture
def small(monkeypatch):
    """Loops also for small models."""
    monkeypatch.setattr(ways, "SMALL", 0)
    monkeypatch.setattr(ways, "ALIKE", 0)


def dense(function, x):
    """A matrix from its entries, or the values as they are."""
    values = function.code(x)
    if function.pattern is None:
        return values
    starts, rows = (a.astype(int) for a in function.pattern)
    out = np.zeros((len(function._model.f.code(x)), len(starts) - 1))
    out[rows, np.repeat(np.arange(len(starts) - 1), np.diff(starts))] = values
    return out


def same(rhs, start, parameters=None, points=2, tolerance=1e-12, t=0.7, **more):
    """Makes the model both ways, and compares the equations and their derivatives at random points near the start. Returns the one with loops."""
    loops, usual = Model(rhs, start, parameters, compile="auto", **more), Model(rhs, start, parameters, compile="quick", **more)
    assert isinstance(loops.f, LoopFunction) and isinstance(loops.f.code, Loaded)
    random = np.random.default_rng(0)
    p = np.array(usual._usual).ravel()
    y = usual.start.code(usual._inputs_for(p[None]))[0]
    for _ in range(points):
        at = t, y * random.uniform(0.9, 1.1, y.size) + random.uniform(0, 1e-3, y.size), p * random.uniform(0.9, 1.1, p.size), 0.0
        for part in ("f", "by_y", "by_p", "by_t"):
            mine, right = (dense(m.f if part == "f" else getattr(m.f, part), m._pack(*at)) for m in (loops, usual))
            assert np.isfinite(right).all()
            np.testing.assert_allclose(mine, right, rtol=tolerance, atol=tolerance * np.abs(right).max(initial=0), err_msg=part)
    assert loops.f.by_y.pattern[1].size == usual.f.by_y.pattern[1].size
    return loops


# ---- The models of the comparison, with fewer cells.
SMALLER = {"coagulation": ("SIZES = 500", "SIZES = 30"), "brusselator": ("SIDE = 64", "SIDE = 6"), "cahn_hilliard": ("SIDE, LENGTH = 64, 100.0", "SIDE, LENGTH = 8, 12.5"),
           "nerve": ("POINTS, LENGTH = 1000, 10.0", "POINTS, LENGTH = 40, 0.4"), "foodweb": ("SIDE = 50", "SIDE = 8"), "lorenz96": ("POINTS = 1000", "POINTS = 40"),
           "akzo": ("POINTS = 200", "POINTS = 20"), **{name: ("", "") for name in ("robertson", "drug", "boehm", "pollution", "amplifier", "astrochem", "lotka_volterra", "pleiades")}}


def of_the_comparison(name):
    """What the model in bench/models gives to `Model`."""
    if str(COMPARE) not in sys.path:
        sys.path.insert(0, str(COMPARE))
    import models

    before, after = SMALLER[name]
    text = (COMPARE / "models" / f"{name}.py").read_text()
    assert before in text
    module = importlib.util.module_from_spec(importlib.util.spec_from_loader(f"models.{name}_smaller", None))
    exec(compile(text.replace(before, after, 1) if before else text, name, "exec"), module.__dict__)
    given = []

    class Noted(Model):
        def __init__(self, *args, **more):
            given.append((args, more))
            super().__init__(*args, **more)

    module.Model = Noted
    module.case()
    (args, more), = given
    return args, more


@pytest.mark.parametrize("name", SMALLER)
def test_models_of_the_comparison(small, name):
    args, more = of_the_comparison(name)
    same(*args, **more)


# ---- Every function of NumPy that loops know, on arrays `a` (4 x 3, all positive) and `b` (3).
WEIGHTS = np.arange(1.0, 13).reshape(4, 3)
FUNCTIONS = {
    "sum": lambda a, b: a.sum(0) + a.sum() + np.sum(a, 1, keepdims=True)[:3, 0], "mean": lambda a, b: a.mean(0) + np.mean(a), "matmul": lambda a, b: a @ b + WEIGHTS @ b,
    "matrices": lambda a, b: a.T @ a, "dot": lambda a, b: np.dot(a, b) * np.dot(b, b), "inner": lambda a, b: np.inner(a, a), "outer": lambda a, b: np.outer(b, a),
    "einsum": lambda a, b: np.einsum("ij,ij->j", a, WEIGHTS) + np.einsum("ij->j", a), "convolve": lambda a, b: np.convolve(a[:, 0], b), "same": lambda a, b: np.convolve(a[:, 0], b, "same"),
    "valid": lambda a, b: np.convolve(a[:, 0], b, "valid"), "cumsum": lambda a, b: np.cumsum(a, 1) * np.cumsum(b), "prod": lambda a, b: np.prod(a, 1) * a.prod(),
    "diff": lambda a, b: np.diff(a, axis=0), "where": lambda a, b: np.where(a > b, a, 2.0), "both": lambda a, b: np.where((a > 1) & ~(b < 0.5) | (a < 0.2), b, a * a),
    "maximum": lambda a, b: np.maximum(a, 1) + np.minimum(a, b), "abs": lambda a, b: abs(a - 1) + np.abs(b), "pad": lambda a, b: np.pad(a, 1) + np.pad(a, 1, "edge"),
    "wrap": lambda a, b: np.pad(b, 2, "wrap") + np.pad(b, 2, "reflect"), "roll": lambda a, b: np.roll(a, 1, 0) - a, "stack": lambda a, b: np.stack([b, 2 * b, a[0]]),
    "concatenate": lambda a, b: np.concatenate([a.ravel(), b, np.ones(2)]), "vstack": lambda a, b: np.vstack([a, b]) * np.hstack([b, 1.0])[:3], "turned": lambda a, b: a.T + np.flip(a.T, 0),
    "slices": lambda a, b: a[1:, ::2] - a[:-1, :2], "lists": lambda a, b: a[[0, 2, 2]] * a[np.arange(3), [2, 1, 0]], "tril": lambda a, b: np.tril(a) + np.triu(a), "diag": lambda a, b: np.diag(b),
    "repeat": lambda a, b: np.repeat(b, 2) + np.tile(b, 2), "trapezoid": lambda a, b: getattr(np, "trapezoid", getattr(np, "trapz", None))(a, axis=0), "trace": lambda a, b: np.trace(a[:3]) * b,
    "like": lambda a, b: np.ones_like(a) + np.full_like(b, 2.0) + np.zeros_like(a), "exp": lambda a, b: np.exp(-a) + np.log(a) + np.expm1(b) + np.log1p(a) + np.exp2(b),
    "logs": lambda a, b: np.log2(a) + np.log10(a), "sin": lambda a, b: np.sin(a) + np.cos(a) + np.tan(a), "arcs": lambda a, b: np.arcsin(a / 9) + np.arccos(a / 9) + np.arctan(a),
    "hyperbolic": lambda a, b: np.sinh(a) + np.cosh(a) + np.tanh(a), "roots": lambda a, b: np.sqrt(a) + np.cbrt(a) + np.square(a) + np.reciprocal(a),
    "powers": lambda a, b: a ** 1.5 + a ** -0.5 + a ** -2.5 + a ** 2.7 + a ** b + a ** 9 + a ** -3.0 + 2.0 ** a, "safe_where": lambda a, b: safe_where(a > 1, np.log(a), 0.0),
    "loop": lambda a, b: [sum(a[i, j] * b[j] for j in range(3)) for i in range(4)], "minus": lambda a, b: [a[0, 0] - a[0, 1] - (a[0, 2] - b[0] - (b[1] + b[2])) + sum(b) - 1],
    "written": lambda a, b: _written(a, b), "sparse": lambda a, b: sparse_dot(_banded(), b), "constant": lambda a, b: a * 0 + 3.0,
}


def _written(a, b):
    out = np.zeros_like(a)
    out[1:] = a[:-1] * b
    out[0] += b
    before = np.exp(-out)
    out *= 2.0
    weights = np.ones(3)
    weighted = weights * b
    weights[:] = 7.0  # Must not change what was worked out before.
    out[2] = weighted
    return out + before


def _banded():
    from scipy import sparse
    return sparse.diags_array([1.0, -2.0, 1.0], offsets=[-1, 0, 1], shape=(3, 3))


@pytest.mark.parametrize("name", FUNCTIONS)
def test_numpy(small, name):
    """A sum of all numbers that the function gives, each with another weight, is the equation of `b`."""
    def rhs(t, y, p):
        found = FUNCTIONS[name](y.a, p.k * y.b)
        found = found if isinstance(found, list) else np.ravel(found)
        return {"a": -t * y.a, "b": sum(found[i] * (i + 1.0) ** 2 for i in range(len(found))) * np.ones(3)}

    same(rhs, {"a": 0.3 + 1.7 * np.random.default_rng(1).random((4, 3)), "b": np.array([0.6, 1.1, 0.4])}, {"k": 1.3})


# ---- Random models: random steps on arrays, each of which reads some that came before.
@pytest.mark.parametrize("seed", range(12))
def test_random_models(small, seed):
    random = np.random.default_rng(seed)
    n = int(random.integers(3, 12))
    steps = [
        lambda a, b: a + b, lambda a, b: a - b, lambda a, b: a * b, lambda a, b: a / (3 + b * b), lambda a, b: np.exp(-a * a), lambda a, b: np.tanh(a) * b, lambda a, b: np.roll(a, int(b.size // 2)),
        lambda a, b: a * b.sum(), lambda a, b: a[::-1] + b, lambda a, b: np.where(a > b, a, b * b), lambda a, b: np.concatenate([a[1:], b[:1]]), lambda a, b: np.convolve(np.tanh(a), np.tanh(b))[:a.size],
        lambda a, b: np.maximum(a, b), lambda a, b: np.cumsum(np.tanh(a)), lambda a, b: np.stack([a[0] * b[i] for i in range(a.size)]), lambda a, b: (1 + a * a) ** 0.5]
    plan = [(steps[random.integers(len(steps))], random.random(2), random.uniform(0.2, 1, n)) for _ in range(12)]

    def rhs(t, y, p):
        made = [y, p.k * y + t]
        for step, reads, weights in plan:
            made.append(weights * np.tanh(step(*(made[int(r * len(made))] for r in reads))))
        return made[-1] + made[-2] + made[-3] * made[2]

    same(rhs, random.uniform(-1, 1, n), {"k": random.uniform(0.5, 1, n)}, tolerance=1e-11)


# ---- What a model can have besides equations.
CELLS = 30


def everything(compile):
    """A tissue of cells with a switch, doses, a state that follows by a balance, an output with an integral, and an event."""
    def rhs(t, y, p):
        flow = p.spread * (np.roll(y.drug, 1) + np.roll(y.drug, -1) - 2 * y.drug)
        lost = p.lost * y.drug * np.where(t > 2, 2.0, 1.0) / (1 + y.bound)
        return {"drug": flow - lost + np.where(y.gut > 0.3, 0.1, 0.0) * y.gut, "gut": -p.lost * y.gut, "bound": balance(y.bound, p.binds * y.drug.sum() * y.drug)}

    events = {"dose": Event(add("gut")), "wash": Event(lambda t, y, p: {"drug": y.drug * p.stays}, when=lambda t, y, p: y.gut - 0.2)}
    outputs = lambda t, y, p: {"mean": y.drug.mean(), "area": integral(y.drug.sum())}
    start = lambda p: {"drug": p.first * np.linspace(0, 1, CELLS), "gut": 1.0, "bound": np.zeros(CELLS)}
    return Model(rhs, start, {"spread": 0.3, "lost": 0.5, "binds": 0.05, "stays": 0.7, "first": 1.0}, events=events, outputs=outputs, compile=compile)


@pytest.fixture
def both(small):
    return everything("auto"), everything("quick")


PLAN = {"dose": [(1.0, 0.5), (3.0, 0.8)]}
TIMES = np.linspace(0, 6, 13)


@each([BDF, Rodas5P])
def test_solves_and_sensitivities(both, method):
    mine, right = (m.solve(TIMES, schedule=PLAN, sensitivities=True, **tight(method)) for m in both)
    assert mine.stats["condition_changes"] == right.stats["condition_changes"] > 0
    for what in ("y", "outputs"):
        np.testing.assert_allclose(table(mine, what), table(right, what), atol=1e-7)
        np.testing.assert_allclose(by_p(mine, what), by_p(right, what), atol=1e-6)


@each([BDF, Rodas5P])  # The steps of Rodas5P need second derivatives.
def test_gradients(both, method):
    found = []
    for m in both:
        r = m.solve(TIMES, schedule=PLAN, record=True, **tight(method))
        found.append(r.backward({"drug": np.ones((13, CELLS))}).parameters)
    assert all(isinstance(f, LoopFunction) for f in (both[0].f, both[0].f.along()))
    for name in found[0]:
        np.testing.assert_allclose(found[0][name], found[1][name], rtol=1e-6)


def test_many_threads_at_once(both):
    p = {"lost": np.linspace(0.3, 0.9, 40)}
    once = both[0].solve_many(TIMES, p, schedule=PLAN)
    with ThreadPoolExecutor(4) as pool:
        for r in pool.map(lambda _: both[0].solve_many(TIMES, p, schedule=PLAN), range(4)):
            np.testing.assert_array_equal(table(r), table(once))


# ---- When there are no loops.
def lines_of(caught):
    return [(Path(w.filename).name, w.lineno, str(w.message)) for w in caught if "without loops" in str(w.message)]


def test_an_unknown_function_is_named_with_its_line():
    here = test_an_unknown_function_is_named_with_its_line.__code__.co_firstlineno
    def rhs(t, y, p):
        return -np.linalg.norm(y[:3]) * y
    with pytest.warns(UserWarning, match="without loops") as caught:
        Model(rhs, np.ones(300), compile="auto")
    (file, line, message), = lines_of(caught)
    assert (file, line) == ("test_loops.py", here + 3) and "norm" in message


def test_a_long_recurrence_goes_the_slow_way(monkeypatch):
    here = test_a_long_recurrence_goes_the_slow_way.__code__.co_firstlineno
    def rhs(t, y, p):
        found = [y[0]]
        for i in range(1, 1500):
            found.append(np.sin(found[-1]) + y[i % 300])
        return np.array(found[-300:])
    monkeypatch.setattr(ways.BySymbols, "function", lambda *_, **more: None)  # What follows is not of interest, and slow.
    with pytest.warns(UserWarning, match="that need each other") as caught, pytest.raises(AttributeError):
        Model(rhs, np.ones(300), compile="auto")
    assert lines_of(caught)[0][:2] == ("test_loops.py", here + 5)


def test_small_models_have_no_loops_and_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = Model(lambda t, y, p: -np.exp(y), np.ones(5), compile="auto")
    assert not isinstance(m.f, LoopFunction) and m._levels == ways.SOON


@pytest.mark.parametrize("compile", ["quick", "optimized"])
def test_a_choice_of_the_user_counts(compile):
    m = Model(lambda t, y, p: -np.exp(y), np.ones(500 if compile == "optimized" else 2500), compile=compile)
    assert not isinstance(m.f, LoopFunction)


# ---- On disk.
def test_steps_are_looked_up_in_any_order():
    tape = Recorder()
    y = tape.values(tape.inputs(T.STATE, 6))
    # Arrays and single numbers in turns, so that there are many pieces, and single ones that are no piece yet.
    for k in range(30):
        y[k % 6] = y[k % 5] * 2.5 + k
        if k % 3 == 0:
            y = np.sin(y) * np.arange(6)
    y[0] + 77.0
    rows = np.random.default_rng(1).integers(0, tape.count, 500)
    found = tape.look(rows)
    np.testing.assert_array_equal(found, [column[rows] for column in tape.table()[:3]])
    assert tape.look(rows[:0]).shape == (3, 0)


def test_one_wrong_result_among_many_is_found():
    """A condition or a balance where a number has to be, with loops, where no formula is looked at alone."""
    n = 50
    ok, zero = (lambda t, y, p: -p.k * y.x), lambda t, y, p: y.x[3] - p.k
    change = lambda t, y, p: {"x": 2 * y.x}

    def read(rhs=lambda t, y, p: {"x": ok(t, y, p)}, start=None, events=None, outputs=None):
        return Reading(ways.ByLoops(), rhs, start or {"x": np.ones(n)}, Shape({"k": 1.0}, "parameter"), events or {}, outputs)

    def put(at, wrong):
        """All results as they are, and one wrong one."""
        def rhs(t, y, p):
            out = list(ok(t, y, p))
            out[at] = wrong(y)
            return {"x": out}
        return rhs

    flag, held = (lambda y: y.x[2] > 0.5), lambda y: balance(y.x[2], 1.0)
    for at in (0, 17, n - 1):
        with pytest.raises(TypeError, match=rf"rhs returned a condition for 'x\[{at}\]': write np.where"):
            read(put(at, flag))
        assert read(put(at, held)).balanced == {f"x[{at}]": at}
        with pytest.raises(TypeError, match=rf"event 'e' returned a condition for 'x\[{at}\]'"):
            read(events={"e": Event(put(at, flag), when=zero)})
        with pytest.raises(TypeError, match="not Balance"):
            read(events={"e": Event(put(at, held), when=zero)})
        with pytest.raises(ValueError, match=rf"event 'e' changes 'x\[{at}\]', which has a balance"):
            read(put(at, held), events={"e": Event(put(at, lambda y: y.x[at] + 1), when=zero)})
        with pytest.raises(TypeError, match=rf"outputs returned a condition for 'x\[{at}\]'"):
            read(outputs=put(at, flag))
        with pytest.raises(TypeError, match="not Balance"):
            read(outputs=put(at, held))
    with pytest.raises(TypeError, match="`when` of event 'late' has to cross zero: write y.x - p.limit"):
        read(events={"soon": Event(change, when=zero), "late": Event(change, when=lambda t, y, p: flag(y))})
    with pytest.raises(TypeError, match="not Balance"):
        read(events={"e": Event(change, when=lambda t, y, p: held(y))})
    with pytest.raises(TypeError):
        read(put(3, lambda y: "text"))


def test_loops_are_saved(small, tmp_path, monkeypatch):
    monkeypatch.setenv("DIFFEQRUST_CACHE", str(tmp_path))
    monkeypatch.setattr(cache, "WORTH", 0.0)
    y, p = np.linspace(0, 1, 50), [0.5]
    make = lambda rate=1.0: Model(lambda t, y, p: -rate * p.k * y * np.roll(y, 1) * y.sum(), np.ones(50), {"k": 1.0}, compile="auto")
    first = make()
    values = first.f(0, y, p), first.f.by_y(0, y, p)
    cache.loaded.clear(), cache.recent.clear()
    again = make()
    np.testing.assert_array_equal(again.f(0, y, p), values[0])
    np.testing.assert_array_equal(again.f.by_y(0, y, p), values[1])
    assert len(cache.loaded) >= 2
    np.testing.assert_allclose(make(2.0).f(0, y, p), 2 * values[0], rtol=1e-14)  # Another model.
