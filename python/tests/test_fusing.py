"""Loops with the same passes become one, in the order of memory. See "Fewer loops" in docs/loops.md."""
import numpy as np
import pytest

from diffeqrust import Model
from diffeqrust.compile import loops, machine
from diffeqrust.compile.fusing import fused
from diffeqrust.compile.loops import values
from diffeqrust.compile.machine import _places, _runs
from test_loops import same, small  # noqa: F401

SIDE = 24


def waves(t, y, p):
    """Two fields on a square that flow along both axes, with a limiter. The second direction works on `q.T`, as users write it."""
    h, m = y.reshape(SIDE, SIDE, 2)[..., 0], y.reshape(SIDE, SIDE, 2)[..., 1]
    change = []
    for turn in (lambda a: a, np.transpose):
        edges = []
        for q in (turn(h), turn(m)):
            q = np.pad(q, ((0, 0), (2, 2)), mode="edge")
            d = q[:, 1:] - q[:, :-1]
            half = (np.maximum(0.0, np.minimum(d[:, :-1], d[:, 1:])) + np.minimum(0.0, np.maximum(d[:, :-1], d[:, 1:]))) / 2
            edges.append((q[:, 1:-2] + half[:, :-1], q[:, 2:-1] - half[:, 1:]))
        (a, b), (c, d) = edges
        u, v = c / a, d / b
        fast = np.maximum(np.maximum(u, -u) + np.sqrt(p.g * a), np.maximum(v, -v) + np.sqrt(p.g * b))
        flow = [(c + d) / 2 - fast * (b - a) / 2, (c * u + d * v) / 2 - fast * (d - c) / 2]
        change.append([turn(f[:, 1:] - f[:, :-1]) for f in flow])
    return -np.stack([x + y for x, y in zip(*change)], axis=-1).reshape(-1)


def start():
    return np.random.default_rng(2).uniform(1, 2, 2 * SIDE**2)


def test_the_same_numbers_as_numpy():
    p = Model(waves, start(), {"g": 9.8})
    given = type("Given", (), {"g": 9.8})
    np.testing.assert_allclose(np.ravel(p.f(0.0, start(), [9.8])), waves(0.0, start(), given), rtol=1e-11)


def test_the_same_derivatives(small):
    """A simpler model, as the formulas of `waves` take long to differentiate one by one."""
    def rhs(t, y, p):
        h, change = y.reshape(12, 12), 0
        for turn in (lambda a: a, np.transpose):
            d = turn(h)[:, 1:] - turn(h)[:, :-1]
            flow = turn(h)[:, 1:-1] * p.g + np.maximum(0.0, np.minimum(d[:, :-1], d[:, 1:]))
            change = change + turn(np.pad(flow[:, 1:] - flow[:, :-1], ((0, 0), (1, 2))))
        return -np.ravel(change) - y

    same(rhs, np.random.default_rng(3).uniform(1, 2, 144), {"g": 2.0})


def test_only_stores_are_left_out(monkeypatch):
    """The same bits, if LLVM may not make one instruction of `a * b + c`, which rounds once instead of twice."""
    monkeypatch.setattr(machine, "FAST", ())
    monkeypatch.setattr(machine, "SUMS", ())
    trace = Model(waves, start(), {"g": 9.8}).f._trace
    x = np.concatenate([[0.0], start(), [9.8], np.zeros(8)])
    before, after = (machine.Loaded(machine.Machine(trace, loops, len(trace.out)))(x) for loops in (values(trace), fused(values(trace), len(trace.op))))
    np.testing.assert_array_equal(before, after)


def test_few_loops_without_tables():
    """A count, as a time would depend on the machine."""
    trace = Model(waves, start(), {"g": 9.8}).f._trace
    before = values(trace)
    after = fused(before, len(trace.op))
    assert len(after) <= len(before) / 2
    stored = lambda loops: (_places(loops, "stored", len(trace.op)) >= 0).sum()
    assert stored(after) < stored(before) / 2
    place = _places(after, "stored", len(trace.op))
    for loop in after:
        targets = [place[target] if loop.base == "stored" else target for target, _ in loop.statements]
        columns = np.array([*targets, *(place[column] if array == "stored" else column for array, column in loop.slots.columns.values())])
        assert len(loop) >= 4 * len(_runs(columns)[1])


def test_nothing_is_set_to_zero_that_is_written_anyway(monkeypatch):
    cleared = []
    monkeypatch.setattr(machine._Writer, "clear", lambda self, base, first, count: cleared.append(base))
    trace = Model(waves, start(), {"g": 9.8}).f._trace
    machine.Machine(trace, fused(values(trace), len(trace.op)), len(trace.out))
    assert not cleared


def test_values_that_each_round_reads_twice(small):
    """Formulas are not put into each other: after 30 rounds that would be 2^30 parts. Each round also has shared parts of its own."""
    def rhs(t, y, p):
        x = y
        for _ in range(30):
            x = x - ((x * x + 1) * np.sqrt(x * x + 1) - y) / (40 + (x * x + 1) ** 2)
        return -x

    first = np.linspace(1, 2, 300)
    found = Model(rhs, first, {}).f(0.0, first, [])
    np.testing.assert_allclose(np.ravel(found), rhs(0.0, first, None), rtol=1e-13)


def test_what_several_passes_read_is_stored(small):
    """A flux between two cells is read by both."""
    def rhs(t, y, p):
        flux = np.exp(y[1:] - y[:-1]) * y[1:]
        return np.concatenate([flux[:1], flux[1:] - flux[:-1], -flux[-1:]])

    trace = same(rhs, np.linspace(0, 1, 100)).f._trace
    assert (_places(fused(values(trace), len(trace.op)), "stored", len(trace.op)) >= 0).sum() == 99


@pytest.mark.parametrize("turn", [lambda a: a, np.transpose, lambda a: a.transpose(1, 0)[::-1]])
def test_the_order_of_an_array_changes_no_number(small, turn):
    same(lambda t, y, p: np.ravel(np.exp(-turn(y.reshape(20, 30))) * turn(np.roll(y, 1).reshape(20, 30)) + np.arange(20 if turn(np.ones((20, 30))).shape[1] == 20 else 30)), np.linspace(0, 1, 600))


def test_loops_with_exp_stay_as_they_are():
    """Joined to a loop that writes every fourth number, `exp` would not be ours any more, but one call of the system for each pass."""
    def rhs(t, y, p):
        a, b, c, d = y.reshape(-1, 4).T
        k = np.exp(-(np.append(a[:1], a[:-1]) + a) / 2)
        return np.stack([k * b - a, c - k * b, k * c - d * k, d - k * a], axis=1).ravel()

    trace = Model(rhs, np.linspace(1, 2, 2000), {}).f._trace
    with_exp = lambda loops: [loop for loop in loops if any("exp" in str(f) for _, f, *_ in [*loop.statements, *loop.own])]
    before, after = values(trace), fused(values(trace), len(trace.op))
    assert [loop.slots.columns.keys() for loop in with_exp(after)] == [loop.slots.columns.keys() for loop in with_exp(before)] != []


@pytest.mark.parametrize("shape", [(50, 2), (9, 2), (12, 13, 2), (6, 5, 7, 2), (40, 3, 2), (2, 40, 2)])
def test_grids_with_edges(small, shape):
    """Periodic grids with two states in a cell: a loop for the inside, one for the edges, and few tables."""
    def mixed(t, y, p):
        a, b = np.moveaxis(y.reshape(shape), -1, 0)
        flow = lambda u: sum(np.roll(u, by, axis) for axis in range(u.ndim) for by in (1, -1)) - 2 * u.ndim * u
        made = a * b**2
        return np.stack([p.fast * flow(a) - made + p.feed * (1 - a), p.slow * flow(b) + made - p.feed * b], axis=-1).ravel()

    y, p = np.random.default_rng(1).random(np.prod(shape)), {"fast": 0.3, "slow": 0.1, "feed": 0.04}
    same(mixed, y, p)
    trace = Model(mixed, y, p).f._trace
    assert len(machine.Machine(trace, fused(values(trace), len(trace.op)), len(y)).ints) < 4 * len(y)


def test_the_derivatives_of_a_flux_share_one_loop(monkeypatch):
    """Each flux reads six numbers, and all its derivatives need the same limiters. Joined, they are worked out once, and nothing changes."""
    f = Model(waves, start(), {"g": 9.8}).f._trace
    joined = loops.Slopes(f, 1, 2 * SIDE**2)
    monkeypatch.setattr(loops, "_side_by_side", lambda found: found)
    apart = loops.Slopes(f, 1, 2 * SIDE**2)
    assert len(joined.loops) < len(apart.loops) / 5
    x = np.concatenate([[0.0], start(), [9.8], np.zeros(50)])
    one, other = (machine.Loaded(machine.Machine(f, slopes.loops, len(slopes.pattern[1])))(x) for slopes in (joined, apart))
    np.testing.assert_allclose(one, other, rtol=1e-12, atol=1e-13)


def test_loops_of_other_passes_stay_apart():
    """As many passes, but no number that one pass of each reads: there is nothing to share."""
    def rhs(t, y, p):
        a, b = np.split(y, 2)
        return np.concatenate([-p.k * a**3, -p.k * b**2])

    slopes = loops.Slopes(Model(rhs, np.ones(4000), {"k": 1.0}).f._trace, 1, 4000)
    assert len(slopes.loops) == 2
