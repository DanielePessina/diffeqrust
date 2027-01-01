"""`exp` and others as plain arithmetic give what the system's functions give. See lanes.py."""
import math

import mpmath
import numpy as np
import pytest

from diffeqrust import BDF, Event, Model, Tsit5, lanes, machine, ways

SPECIAL = np.resize([0.0, -0.0, 1, -1, 2, -2, 3, -3, 0.5, -0.5, 2.5, np.inf, -np.inf, np.nan, 5e-324, -5e-324, 1e-310, 2.0**-1022, np.nextafter(2.0**-1022, 0), 1.7e308, -1.7e308,
                    709.782712893384, 709.7827128933841, -708.3964185322641, -745.1332191019411, -745.1332191019413, -745.2, 710, 746, -746, 1e-20, 2.0**48 - 1, 2.0**48, 1e16, 1e22, 1e300,
                    20, -20.5, 127.9, 128, 2.0**53, 2.0**60, -2.0**61, 1e-300, math.pi, math.pi / 2, np.nextafter(1, 0), np.nextafter(1, 2)], 50)
SYSTEM = {"exp": math.exp, "log": math.log, "sin": math.sin, "cos": math.cos, "tanh": math.tanh, "pow": math.pow}
SIZE = 2000  # So many numbers that there are lanes.


@pytest.fixture(autouse=True)
def loops(monkeypatch):
    monkeypatch.setattr(ways, "SMALL", 0)


@pytest.fixture
def seen(monkeypatch):
    """The text of each function that LLVM compiles."""
    texts, usual = [], machine._compiled
    monkeypatch.setattr(machine, "_compiled", lambda text, **more: (texts.append(text), usual(text, **more))[1])
    return texts


def system(name, *args):
    """The function of the C library, which Python calls. Where C gives infinity or NaN, Python raises an error."""
    def one(*a):
        try:
            return SYSTEM[name](*a)
        except (ValueError, OverflowError):
            with np.errstate(all="ignore"):
                return float(getattr(np, {"pow": "power"}.get(name, name))(*a))
    return np.array([one(*a) for a in zip(*(a.tolist() for a in args))])


def of_a_model(name, *args):
    """The function as a loop of a model has it."""
    rhs = (lambda t, y, p: {"a": y.a**y.b, "b": y.b}) if name == "pow" else (lambda t, y, p: {"a": getattr(np, name)(y.a)})
    m = Model(rhs, dict(zip("ab", (np.ones(SIZE), np.ones(SIZE))[:len(args)])), {})
    args = [np.resize(a, (-(-len(a) // SIZE), SIZE)) for a in args]
    x = np.repeat(m._pack(0.0, np.ones(SIZE * len(args)), [], 0.0)[None], len(args[0]), 0)
    x[:, 1:1 + SIZE * len(args)] = np.hstack(args)
    return m.f.code(x)[:, :SIZE].ravel(), *(a.ravel() for a in args)


def steps_apart(a, b):
    """How many numbers are between them, at most a million. NaN is equal to NaN."""
    whole = lambda v: np.where(v.view(np.int64) < 0, -(v.view(np.int64) & (2**63 - 1)), v.view(np.int64))
    near = abs(whole(a).astype(float) - whole(b).astype(float)) < 1e6
    apart = np.where(near, abs(whole(a) - whole(b)), 1e6)
    return np.where(np.isnan(a) & np.isnan(b), 0, apart)


def arguments(name):
    """Those that are rare are together, as one of them sends its whole row of the matrix to the system's function."""
    g, n = np.random.default_rng(1), 20_000
    any_size = lambda low, high: 10 ** g.uniform(low, high, n) * g.choice([-1, 1], n)
    bits = g.integers(0, 2**64, n, np.uint64).view(float)
    if name == "pow":
        pairs = np.meshgrid(SPECIAL, SPECIAL)
        base = g.uniform(0.3, 3, n)
        return [np.concatenate(some) for some in ((np.resize(pairs[0], 2 * SIZE), 10 ** g.uniform(-3, 3, n), base, -base, abs(any_size(-323, 308))),
                                                  (np.resize(pairs[1], 2 * SIZE), g.uniform(-10, 10, n), g.uniform(-127, 127, n), g.integers(-9, 9, n).astype(float), g.uniform(-2, 2, n)))]
    usual = {"exp": g.uniform(-746, 710, n), "log": abs(any_size(-323, 308)), "tanh": g.uniform(-22, 22, n)}.get(name, g.integers(1, 2**47, n) * (math.pi / 2))
    return [np.concatenate([np.resize(SPECIAL, SIZE), usual, any_size(-20, 3), any_size(0, 14), g.uniform(-3, 3, n), any_size(15, 20), bits])]


@pytest.mark.parametrize("name", SYSTEM)
def test_the_same_as_the_system_gives(name):
    mine, *args = of_a_model(name, *arguments(name))
    far = steps_apart(mine, system(name, *args))
    at = far.argmax()
    assert far[at] <= 4, (*(a[at] for a in args), mine[at])


@pytest.mark.parametrize("name", ["sin", "pow"])
def test_one_rare_argument_sends_all_to_the_system(name):
    """Also if the loop adds to something, which must not be added twice."""
    rhs = lambda t, y, p: {"a": np.sin(y.a - y.a[:, None]).sum(0) if name == "sin" else (y.a + y.a[:, None]) ** p.n @ np.ones(40)}
    m = Model(rhs, {"a": np.ones(40)}, {"n": 3.0})
    for rare in (1e17, np.nan) if name == "sin" else (-5.0, np.nan):
        y = np.linspace(0, 1, 40)
        y[7] = rare
        with np.errstate(all="ignore"):
            right = np.sin(y - y[:, None]).sum(0) if name == "sin" else ((y + y[:, None]) ** 3.0).sum(1)
        np.testing.assert_allclose(m.f(0, y, [3.0]), right, rtol=1e-12)


def test_a_processor_without_fma_gets_the_system_s_functions(monkeypatch, seen):
    make = lambda: Model(lambda t, y, p: np.exp(-y) + np.sin(y), np.ones(100), {})
    a = make().f(0, np.linspace(0, 1, 100), [])
    assert any("own_exp" in text and "llvm.fma" in text for text in seen)
    monkeypatch.setattr(lanes, "fits", lambda: False)
    seen.clear()
    b = make().f(0, np.linspace(0, 1, 100), [])
    assert not any("own_" in text or "llvm.fma" in text for text in seen)
    np.testing.assert_allclose(a, b, rtol=1e-15)


def test_only_loops_that_read_neighbours(seen):
    """Elsewhere LLVM does one pass at a time in any case, and our steps would only take longer to compile."""
    for step, ours in ((1, True), (2, True), (4, False)):
        seen.clear()
        m = Model(lambda t, y, p: {"a": np.exp(-y.b[::step]) - y.a, "b": -y.b}, {"a": np.ones(100), "b": np.ones(100 * step)}, {})
        a, b = np.linspace(1, 2, 100), np.linspace(0, 1, 100 * step)
        np.testing.assert_allclose(m.f(0, np.append(a, b), []), np.append(np.exp(-b[::step]) - a, -b), rtol=1e-14)
        assert any("own_exp" in text for text in seen) == ours


def every(y, p):
    return p.a * np.exp(-y / p.b) + np.log(y + p.b) * np.sin(y * p.a) - np.cos(y) ** 2 + np.tanh(y - p.a) + (y / p.b) ** p.n


def test_derivatives_events_and_outputs():
    """All that the solver asks for, with all functions in it, against the way without loops."""
    def rhs(t, y, p):
        return {"x": 0.1 * every(y.x, p) + 0.01 * (np.roll(y.x, 1) - y.x) - y.x}

    refill = Event(lambda t, y, p: {"x": y.x + np.exp(-y.x)}, when=lambda t, y, p: np.exp(y.x).sum() - 60 * np.exp(p.b / 2), way="down")
    more = dict(events={"refill": refill}, outputs=lambda t, y, p: {"o": every(y.x, p), "s": np.sin(y.x).sum()})
    start, parameters = {"x": np.linspace(0.5, 1.5, 60)}, {"a": 0.7, "b": 1.3, "n": 2.3}
    ours, usual = (Model(rhs, start, parameters, compile=how, **more) for how in ("auto", "quick"))
    x, p = np.linspace(0.3, 2, 60), np.array([0.8, 1.2, 1.9])
    for part in ("f", "by_y", "by_p", "by_t"):
        mine, right = ((m.f if part == "f" else getattr(m.f, part)) for m in (ours, usual))
        if part in ("by_y", "by_p"):
            np.testing.assert_array_equal(mine.pattern[1], right.pattern[1])
        np.testing.assert_allclose(mine(0.0, x, p), right(0.0, x, p), rtol=1e-12, atol=1e-14)
    for solver in (Tsit5(rtol=1e-9, atol=1e-9), BDF(rtol=1e-9, atol=1e-9)):
        a, b = (m.solve([0, 1, 3], solver=solver, sensitivities=["a", "n"]) for m in (ours, usual))
        np.testing.assert_allclose(a.y.x, b.y.x, rtol=1e-7)
        np.testing.assert_allclose(a.outputs.o, b.outputs.o, rtol=1e-7)
        np.testing.assert_allclose(a.event_times["refill"], b.event_times["refill"], rtol=1e-7)
        assert len(a.event_times["refill"]) > 0


def test_the_polynomials():
    """Worked out again in 40 digits: each goes through the exact function at the Chebyshev points of its range."""
    def through(f, low, high, count):
        x = [(low + high) / 2 + (high - low) / 2 * mpmath.cos(mpmath.pi * (2 * i + 1) / (2 * count)) for i in range(count)]
        return [float(c) for c in mpmath.lu_solve(mpmath.matrix([[v**k for k in range(count)] for v in x]), mpmath.matrix([f(v) for v in x]))]

    with mpmath.workdps(40):
        sqrt, a_bit_more = mpmath.sqrt, mpmath.mpf("1.001")
        half = a_bit_more * mpmath.log(2) / 2
        assert lanes.EXP == through(lambda r: (mpmath.exp(r) - 1 - r) / r**2, -half, half, 10)
        s = (sqrt(2) - 1) / (sqrt(2) + 1)
        assert lanes.LOG == through(lambda z: (2 * mpmath.atanh(sqrt(z)) - 2 * sqrt(z)) / sqrt(z) ** 3, 0, a_bit_more * s**2, 8)
        most = a_bit_more * (mpmath.pi / 4) ** 2
        assert lanes.SIN == through(lambda z: (mpmath.sin(sqrt(z)) / sqrt(z) - 1) / z, 0, most, 6)
        assert lanes.COS == through(lambda z: (mpmath.cos(sqrt(z)) - 1 + z / 2) / z**2, 0, most, 6)
