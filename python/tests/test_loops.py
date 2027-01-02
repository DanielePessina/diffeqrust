"""Models with loops give the same numbers as those with a formula for each value. See docs/loops.md."""
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import symengine as se
from scipy import sparse

from diffeqrust import BDF, Event, Model, Rodas5P, add, constraint, cache, integral, safe_where, sparse_dot
from diffeqrust.compile import formulas, machine, ways, written
from diffeqrust.compile import notes as N
from diffeqrust.compile.arrays import Recorder
from diffeqrust.compile.formulas import gradient
from diffeqrust.compile.functions import TracedFunction
from diffeqrust.compile.machine import Loaded
from diffeqrust.compile.reading import Reading
from diffeqrust.shape import Shape
import loop_models
from tables import by_p, each, table, tight, from_matrices, moved_inputs


@pytest.fixture
def small(monkeypatch):
    """Loops also for small models."""
    monkeypatch.setattr(ways, "SMALL", 0)
    monkeypatch.setattr(ways, "ALIKE", 0)


@pytest.fixture(params=["loops", "each step once"])
def either(request, small, monkeypatch):
    """Both kinds of code that are made from the notes."""
    if request.param != "loops":
        monkeypatch.setattr(ways, "ALIKE", np.inf)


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
    assert isinstance(loops.f, TracedFunction) and isinstance(loops.f.code, Loaded)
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


def test_choices_in_shared_formulas_are_looked_at_once(monkeypatch):
    """Each formula has the one before twice. Written out, the last would have 2^40 parts."""
    looked, usual = [], formulas._without_empty_choices
    monkeypatch.setattr(formulas, "_without_empty_choices", lambda f, done: (looked.append(f), usual(f, done))[1])
    a, x = se.symbols("a x")
    work = []
    for depth in (20, 40):
        f = x
        for _ in range(depth):
            f = se.sin(f) + a * se.Piecewise((f, 0 < f), (0, True))
        looked.clear()
        gradient(f, [a, x])
        work.append(len(looked))
    assert 0 < work[1] < 3 * work[0] < 6000


def test_pairs_with_weights(small, monkeypatch):
    """Particles on a grid of sizes that stick together: two make one, shared between the two nearest sizes (fixed pivots, S. Kumar and D. Ramkrishna, Chemical
    Engineering Science 51 (1996), 1311). `f` has long sums over pairs that follow no rule, and df/dy many short ones."""
    monkeypatch.setattr(written, "MOST", 0)  # As for more sizes, where the passes are too many to write out.
    volume = (np.arange(60) + 0.5) ** 3
    i, j = np.triu_indices(60)
    low = np.searchsorted(volume, volume[i] + volume[j], side="right") - 1
    i, j, low = (a[low < 59] for a in (i, j, low))
    up = (volume[i] + volume[j] - volume[low]) / (volume[low + 1] - volume[low])
    joins = sparse.csr_array((np.r_[1 - up, up], (np.r_[low, low + 1], np.tile(np.arange(len(i)), 2))), (60, len(i)))
    same(lambda t, n, p: p.k * (sparse_dot(joins, n[i] * n[j]) - n * n.sum()), np.linspace(0.1, 1, 60), {"k": 0.5})


def test_a_choice_by_what_is_not_in_it():
    """SymEngine's derivative of `max(x, 0)` by another symbol is a choice between 0 and 0."""
    a, b, x = se.symbols("a b x")
    above = se.Piecewise((x, 0 < x), (0, True))
    inside = se.Piecewise((above * b, a < 1), (0, True))
    assert gradient(a * b * above**2, [a, b]) == [b * above**2, a * above**2]
    assert gradient(a + inside, [a]) == [1]
    assert gradient(a * above**b, [a]) == [above**b]


@pytest.mark.parametrize("model", loop_models.ALL, ids=lambda f: f.__name__)
def test_models(either, model):
    rhs, start, parameters, *more = model()
    same(rhs, start, parameters, **(more[0] if more else {}))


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
    return sparse.diags_array([1.0, -2.0, 1.0], offsets=[-1, 0, 1], shape=(3, 3))


@pytest.mark.parametrize("name", FUNCTIONS)
def test_numpy(either, name):
    """A sum of all numbers that the function gives, each with another weight, is the equation of `b`."""
    def rhs(t, y, p):
        found = FUNCTIONS[name](y.a, p.k * y.b)
        found = found if isinstance(found, list) else np.ravel(found)
        return {"a": -t * y.a, "b": sum(found[i] * (i + 1.0) ** 2 for i in range(len(found))) * np.ones(3)}

    same(rhs, {"a": 0.3 + 1.7 * np.random.default_rng(1).random((4, 3)), "b": np.array([0.6, 1.1, 0.4])}, {"k": 1.3})


# ---- Random models: random steps on arrays, each of which reads some that came before.
@pytest.mark.parametrize("seed", range(12))
def test_random_models(either, seed):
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
    """A tissue of cells with a switch, doses, a state that follows by a constraint, an output with an integral, and an event."""
    def rhs(t, y, p):
        flow = p.spread * (np.roll(y.drug, 1) + np.roll(y.drug, -1) - 2 * y.drug)
        lost = p.lost * y.drug * np.where(t > 2, 2.0, 1.0) / (1 + y.bound)
        return {"drug": flow - lost + np.where(y.gut > 0.3, 0.1, 0.0) * y.gut, "gut": -p.lost * y.gut, "bound": constraint(y.bound, p.binds * y.drug.sum() * y.drug)}

    events = {"dose": Event(add("gut")), "wash": Event(lambda t, y, p: {"drug": y.drug * p.stays}, when=lambda t, y, p: y.gut - 0.2)}
    outputs = lambda t, y, p: {"mean": y.drug.mean(), "area": integral(y.drug.sum())}
    start = lambda p: {"drug": p.first * np.linspace(0, 1, CELLS), "gut": 1.0, "bound": np.zeros(CELLS)}
    return Model(rhs, start, {"spread": 0.3, "lost": 0.5, "binds": 0.05, "stays": 0.7, "first": 1.0}, events=events, outputs=outputs, compile=compile)


@pytest.fixture
def both(either):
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
    assert all(isinstance(f, TracedFunction) for f in (both[0].f, both[0].f.along()))
    for name in found[0]:
        np.testing.assert_allclose(found[0][name], found[1][name], rtol=1e-6)


def test_what_a_recorded_solve_asks_for(both):
    """In one function with loops, the same as from the matrices."""
    loops = both[0]._moved
    assert isinstance(loops, TracedFunction)
    x = moved_inputs(both[0])
    np.testing.assert_allclose(loops.code(x), from_matrices(both[0], x), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(both[1]._moved.code(x), loops.code(x), rtol=1e-12, atol=1e-12)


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


def test_small_models_have_no_loops_and_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = Model(lambda t, y, p: -np.exp(y), np.ones(5), compile="auto")
    assert not isinstance(m.f, TracedFunction) and m._levels == ways.SOON


@pytest.mark.parametrize("compile", ["quick", "optimized"])
def test_a_choice_of_the_user_counts(compile):
    m = Model(lambda t, y, p: -np.exp(y), np.ones(500 if compile == "optimized" else 2500), compile=compile)
    assert not isinstance(m.f, TracedFunction)


# ---- On disk.
def test_steps_are_looked_up_in_any_order():
    notes = Recorder()
    y = notes.values(notes.inputs(N.STATE, 6))
    # Arrays and single numbers in turns, so that there are many pieces, and single ones that are no piece yet.
    for k in range(30):
        y[k % 6] = y[k % 5] * 2.5 + k
        if k % 3 == 0:
            y = np.sin(y) * np.arange(6)
    y[0] + 77.0
    rows = np.random.default_rng(1).integers(0, notes.count, 500)
    found = notes.look(rows)
    np.testing.assert_array_equal(found, [column[rows] for column in notes.table()[:3]])
    assert notes.look(rows[:0]).shape == (3, 0)


def test_one_wrong_result_among_many_is_found():
    """A condition or a constraint where a number has to be, with loops, where no formula is looked at alone."""
    n = 50
    ok, zero = (lambda t, y, p: -p.k * y.x), lambda t, y, p: y.x[3] - p.k
    change = lambda t, y, p: {"x": 2 * y.x}

    def read(rhs=lambda t, y, p: {"x": ok(t, y, p)}, start=None, events=None, outputs=None):
        return Reading(ways.ByNotes(), rhs, start or {"x": np.ones(n)}, Shape({"k": 1.0}, "parameter"), events or {}, outputs)

    def put(at, wrong):
        """All results as they are, and one wrong one."""
        def rhs(t, y, p):
            out = list(ok(t, y, p))
            out[at] = wrong(y)
            return {"x": out}
        return rhs

    flag, held = (lambda y: y.x[2] > 0.5), lambda y: constraint(y.x[2], 1.0)
    for at in (0, 17, n - 1):
        with pytest.raises(TypeError, match=rf"rhs returned a condition for 'x\[{at}\]': write np.where"):
            read(put(at, flag))
        assert read(put(at, held)).constrained == {f"x[{at}]": at}
        with pytest.raises(TypeError, match=rf"event 'e' returned a condition for 'x\[{at}\]'"):
            read(events={"e": Event(put(at, flag), when=zero)})
        with pytest.raises(TypeError, match="not Constraint"):
            read(events={"e": Event(put(at, held), when=zero)})
        with pytest.raises(ValueError, match=rf"event 'e' changes 'x\[{at}\]', which has a constraint"):
            read(put(at, held), events={"e": Event(put(at, lambda y: y.x[at] + 1), when=zero)})
        with pytest.raises(TypeError, match=rf"outputs returned a condition for 'x\[{at}\]'"):
            read(outputs=put(at, flag))
        with pytest.raises(TypeError, match="not Constraint"):
            read(outputs=put(at, held))
    with pytest.raises(TypeError, match="`when` of event 'late' has to cross zero: write y.x - p.limit"):
        read(events={"soon": Event(change, when=zero), "late": Event(change, when=lambda t, y, p: flag(y))})
    with pytest.raises(TypeError, match="not Constraint"):
        read(events={"e": Event(change, when=lambda t, y, p: held(y))})
    with pytest.raises(TypeError):
        read(put(3, lambda y: "text"))


def test_loops_are_saved(small, tmp_path, monkeypatch):
    y, p = np.linspace(0, 1, 50), [0.5]
    make = lambda rate=1.0: Model(lambda t, y, p: -rate * p.k * y * np.roll(y, 1) * y.sum(), np.ones(50), {"k": 1.0}, compilation_cache=tmp_path)
    first = make()
    values = first.f(0, y, p), first.f.by_y(0, y, p)
    saved = len(list(tmp_path.iterdir()))
    cache.recent.clear()
    with monkeypatch.context() as patch:
        patch.setattr(machine, "_compiled", None)  # Nothing is compiled now.
        again = make()
        np.testing.assert_array_equal(again.f(0, y, p), values[0])
        np.testing.assert_array_equal(again.f.by_y(0, y, p), values[1])
    assert len(list(tmp_path.iterdir())) == saved >= 2
    np.testing.assert_allclose(make(2.0).f(0, y, p), 2 * values[0], rtol=1e-14)  # Another model.
