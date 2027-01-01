"""Neighbouring sums that are added up together give what NumPy gives. See neighbours.py."""
import numpy as np
import pytest

from diffeqrust import BDF, Event, Model, Tsit5
from diffeqrust.compile import machine, neighbours, ways

WIDE = np.arange(1, 131) ** 0.5


@pytest.fixture(autouse=True)
def loops(monkeypatch):
    monkeypatch.setattr(ways, "SMALL", 0)


@pytest.fixture
def seen(monkeypatch):
    """The text of each function that LLVM compiles."""
    texts, usual = [], machine._compiled
    monkeypatch.setattr(machine, "_compiled", lambda text, **more: (texts.append(text), usual(text, **more))[1])
    return texts


def left(a, n):
    """As many numbers as the state has."""
    return np.concatenate([a[:n], np.zeros(max(0, n - len(a)))])


SUMS = {
    "full": (lambda y: left(np.convolve(y, y), 130), True),
    "the end": (lambda y: np.convolve(y, y)[129:], True),  # From long sums to short ones.
    "same": (lambda y: np.convolve(y, WIDE[:40], "same"), True),
    "valid": (lambda y: left(np.convolve(y, WIDE[:40], "valid"), 130), True),
    "two products": (lambda y: np.convolve(WIDE * y, y / WIDE)[:130] + np.convolve(y, y)[:130], True),
    "powers and a division": (lambda y: np.convolve(y**2, 1 / (1 + y))[:130], True),
    "backwards": (lambda y: np.convolve(y[::-1], WIDE)[:130][::-1], True),
    "a full matrix": (lambda y: np.outer(WIDE, 1 / WIDE) @ y, False),  # The rows are not neighbours.
    "a function": (lambda y: np.exp(y - y[:, None]).sum(0), False),
    "short sums": (lambda y: np.convolve(y, WIDE[:8], "same"), False),
}


@pytest.mark.parametrize("name", SUMS)
def test_the_same_as_numpy(name, seen):
    f, together = SUMS[name]
    y = np.random.default_rng(3).uniform(0.1, 1, 130)
    m = Model(lambda t, y, p: f(y) * p.k, y, {"k": 1.5})
    np.testing.assert_allclose(m.f(0.0, y, [1.5]), 1.5 * f(y), rtol=1e-13)
    assert any("<32 x double>" in text for text in seen) == together


@pytest.mark.parametrize("seed", range(20))
def test_every_term_once(seed):
    """Sums with any number of terms, and some that read elsewhere."""
    g = np.random.default_rng(seed)
    lengths = np.clip(40 + np.cumsum(g.integers(-3, 4, 150)), 1, 90)
    jump = np.cumsum(g.random(150) < 0.02) * 1000
    runs = [np.stack([np.full(n, k), np.arange(n), k + jump[k] + 500 - np.arange(n)]) for k, n in enumerate(lengths)]
    places, starts = np.hstack(runs), np.append(0, np.cumsum(lengths)[:-1])
    found = neighbours.blocks(places, np.array([0, 1, -1]), starts)
    if found is None:
        return
    first, shared, moves, rest = found
    together = [places[:, starts[k] + i] + moves * r for k, n in zip(first, shared) for i in range(n) for r in range(neighbours.MANY)]
    terms = np.hstack([np.transpose(together), places[:, rest]])
    np.testing.assert_array_equal(terms[:, np.lexsort(terms)], places[:, np.lexsort(places)])


def test_a_dose_outputs_and_sensitivities():
    """Coagulation, against the way without loops."""
    def rhs(t, n, p):
        return p.k * (np.concatenate([np.zeros(1), np.convolve(n, n)[:69]]) - 2 * n * n.sum())

    more = dict(events={"dose": Event(lambda t, n, p, amount: np.concatenate([n[:1] + amount, n[1:]]), amount=True)}, outputs=lambda t, n, p: {"pairs": np.convolve(n, n)[:70]})
    ours, usual = (Model(rhs, np.eye(1, 70)[0], {"k": 1.0}, compile=how, **more) for how in ("auto", "quick"))
    for solver in (Tsit5(rtol=1e-9, atol=1e-12), BDF(rtol=1e-9, atol=1e-12)):
        a, b = (m.solve([0, 1, 3], solver=solver, schedule={"dose": [(1.5, 0.5)]}, sensitivities=True) for m in (ours, usual))
        np.testing.assert_allclose(a.y, b.y, atol=1e-9)
        np.testing.assert_allclose(a.outputs.pairs, b.outputs.pairs, atol=1e-9)
        np.testing.assert_allclose(a.sensitivities.y.k, b.sensitivities.y.k, atol=1e-7)
