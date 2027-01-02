"""Models that read here and there, such as networks, have every pass of their loops written out. The numbers stay the same. See docs/loops.md."""
import numpy as np
import pytest

from diffeqrust import BDF, Event, Model, Rodas5P, Tsit5, add, cache
from diffeqrust.compile import functions, ways
from diffeqrust.compile.loops import values
from diffeqrust.compile.machine import Machine
from diffeqrust.compile.reading import Reading
from diffeqrust.shape import Shape
from diffeqrust.compile.together import share_sums
from diffeqrust.compile.written import Written, irregular
from test_loops import same

SPECIES, REACTIONS = 60, 500


def network():
    """Random reactions A + B <-> C, with rates that several reactions share."""
    random = np.random.default_rng(5)
    a, b, c = np.array([random.choice(SPECIES, 3, replace=False) for _ in range(REACTIONS)]).T
    kind = random.integers(0, 7, REACTIONS)

    def rhs(t, y, p):
        out = [[] for _ in range(SPECIES)]
        for i, j, k, r in zip(a.tolist(), b.tolist(), c.tolist(), kind.tolist()):
            there, back = p.there[r] * y[i] * y[j], p.back[r] * y[k]
            for s in (i, j):
                out[s] += [-there, back]
            out[k] += [there, -back]
        return [sum(some) if some else 0.0 for some in out]

    return rhs, random.uniform(0.1, 1, SPECIES), {"there": random.uniform(0.5, 2, 7), "back": random.uniform(0.5, 2, 7)}


@pytest.fixture
def one_loop(monkeypatch):
    """Without written code, as another way to the same numbers."""
    def off():
        monkeypatch.setattr(functions, "irregular", lambda loops: False)
        cache.recent.clear()  # It has the same model, written out.
    return off


def is_written(function):
    """Written code has no tables."""
    return len(function.code._kept[0].ints) == 1


def test_a_network_is_written_out_and_gives_the_same_numbers():
    m = same(*network())
    assert is_written(m.f) and is_written(m.f.by_y) and is_written(m.f.by_p)


def test_a_grid_keeps_its_loops():
    """In two dimensions, as the loops of one need no table either."""
    def rhs(t, y, p):
        return p.spread * (np.roll(y, 1, 0) + np.roll(y, -1, 0) + np.roll(y, 1, 1) + np.roll(y, -1, 1) - 4 * y) - y**3

    m = Model(rhs, np.ones((50, 60)), {"spread": 8.0})
    assert not irregular(values(m.f._trace)) and not is_written(m.f)


def test_long_formulas_keep_their_loops():
    """The Jacobian of a limiter in both directions takes its places from tables too, but works far more with each number than it looks up."""
    def rhs(t, y, p):
        h, change = y.reshape(20, 20), 0
        for turn in (lambda a: a, np.transpose):
            q = np.pad(turn(h), ((0, 0), (2, 2)), mode="edge")
            d = q[:, 1:] - q[:, :-1]
            edge = q[:, 1:-2] + np.maximum(0.0, np.minimum(d[:, :-2], d[:, 1:-1])) / 2
            flow = p.speed * edge**2 / (1 + edge)
            change = change + turn(flow[:, 1:] - flow[:, :-1])
        return -np.ravel(change)

    m = Model(rhs, np.random.default_rng(3).uniform(1, 2, 400), {"speed": 2.0})
    assert not is_written(m.f.by_y)
    assert len(m.f.by_y.code._kept[0].code) < 100_000  # Bytes. Written out, it has more for each entry of the matrix.


def test_terms_that_come_together_are_added_once():
    """`a - b` is in three equations, once times -2. That is 6 terms, or 2 and 3 with a sum of its own."""
    def rhs(t, y, p):
        a, b = y[0] * y[1], p.back * y[2]
        return [sum([y[0], y[1], -a, b]), sum([y[1], y[2], -a, b]), sum([y[0], y[2], 2 * a, -2 * b])]

    read = Reading(ways.ByNotes(), rhs, np.ones(3), Shape({"back": 0.5}, "parameter"), {}, None)
    trace = read.way.trace(read.equations)
    assert len(trace.term) == 12
    assert share_sums(trace)
    assert len(trace.term) == 6 + 2 + 3


def test_more_inputs_than_steps():
    """The place of an input in the array can be larger than the number of steps."""
    read = Reading(ways.ByNotes(), lambda t, y, p: [p.k * y[0], -p.k * y[0]], np.ones(2), Shape({"unused": np.ones(50), "k": 0.5}, "parameter"), {}, None)
    assert not share_sums(read.way.trace(read.equations))


def test_functions_conditions_and_numbers(monkeypatch):
    """Rates with more operations than places to look up would keep their loops, so this asks for written code."""
    monkeypatch.setattr(functions, "irregular", lambda loops: True)
    cache.recent.clear()
    random = np.random.default_rng(1)
    i, j, k = (random.integers(0, 300, 3000) for _ in range(3))
    weight = random.choice([1.0, -1.0, 2.5, -0.5], 3000)

    def rhs(t, y, p):
        rate = np.where(y[i] > p.limit, np.exp(-y[j]), y[j] ** 1.5) * y[i] ** 2 / (p.half + np.sqrt(y[j]))
        table = np.zeros((300, 3000))
        np.add.at(table, (k, np.arange(3000)), weight)
        return table @ rate - np.sin(t) * y * p.half

    m = same(rhs, random.uniform(0.2, 1, 300), {"limit": 0.5, "half": 0.3})
    assert is_written(m.f)


@pytest.mark.parametrize("solver", [Tsit5(), BDF(), Rodas5P()])
def test_solves_with_doses_events_batches_and_derivatives(solver, one_loop):
    def both(rhs, start, p):
        events = {"dose": Event(add(0)), "low": Event(lambda t, y, p: y * np.where(np.arange(SPECIES) == 1, 1.1, 1.0), when=lambda t, y, p: y[1] - 0.45)}
        m = Model(rhs, start, p, events=events)
        ask = dict(schedule={"dose": [(0.1, 0.5), (0.2, 0.25)]}, solver=type(solver)(rtol=1e-9, atol=1e-9))
        t = np.linspace(0, 0.5, 6)
        once, many = m.solve(t, sensitivities=True, **ask), m.solve_many(t, {"back": np.outer([0.9, 1.0, 1.1], p["back"])}, **ask)
        back = m.solve(t, record=True, **ask).backward(np.ones((6, SPECIES))).parameters
        return m, [once.y, once.sensitivities.y.there, once.sensitivities.y.back, many.y, back.there, back.back]

    written, mine = both(*network())
    assert is_written(written.f)
    one_loop()
    loops, right = both(*network())
    assert not is_written(loops.f)
    for a, b in zip(mine, right):
        np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-9)


def test_the_same_code_every_time():
    rhs, start, p = network()
    codes = []
    for _ in range(2):
        trace = Model(rhs, start, p).f._trace
        share_sums(trace)
        machine = Machine(trace, values(trace, written=True), SPECIES, Written)
        codes.append(machine.code)
    assert codes[0] == codes[1]
