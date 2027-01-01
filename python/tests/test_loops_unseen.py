"""Models as a scientist would write them, that nobody had in mind when the loops were made. `python test_loops_unseen.py` also takes the time."""
import sys
import time

import numpy as np
import pytest

from diffeqrust import BDF, Model


def plate(rows=40, columns=60):
    """A chemical that spreads, drifts and reacts on a plate, and its temperature. Left: given values. Right: an open end. Below: no flux.
    Above: heat is lost to the air."""
    h, x = 1 / rows, np.linspace(0, 1, columns)

    def rhs(t, y, p):
        c, T = y.c, y.T
        # One more row or column of points on every side.
        left, right = np.full((rows, 1), 1.0) * p.inflow, c[:, -1:]
        wide = np.hstack([left, c, right])
        across = (wide[:, 2:] - 2 * c + wide[:, :-2]) / h**2
        drift = p.speed * 4 * (np.arange(rows) + 0.5)[:, None] / rows * (c - wide[:, :-2]) / h
        tall = np.vstack([c[:1], c, c[-1:]])
        up = (tall[2:] - 2 * c + tall[:-2]) / h**2
        hot = np.pad(T, 1, "edge")
        hot[-1, 1:-1] = T[-1] - h * p.loss * (T[-1] - p.outside)
        heat = (hot[1:-1, 2:] + hot[1:-1, :-2] + hot[2:, 1:-1] + hot[:-2, 1:-1] - 4 * T) / h**2
        rate = p.k * c * np.exp(-p.energy / T)
        return {"c": p.D * (across + up) - drift - rate, "T": p.alpha * heat + p.heat * rate}

    start = {"c": np.zeros((rows, columns)), "T": 300 + 20 * np.exp(-50 * (x - 0.5) ** 2) * np.ones((rows, 1))}
    parameters = {"D": 1e-3, "alpha": 2e-3, "speed": 0.02, "k": 2e4, "energy": 3000.0, "heat": 40.0, "inflow": 1.0, "loss": 5.0, "outside": 290.0}
    return rhs, start, parameters


def network(species=120, reactions=400):
    """Mass action from two tables, as a textbook has it: how many of each species go into a reaction, and how many come out."""
    random = np.random.default_rng(3)
    into, out = np.zeros((species, reactions)), np.zeros((species, reactions))
    for r in range(reactions):
        for table, count in ((into, random.integers(1, 3)), (out, random.integers(1, 3))):
            np.add.at(table, (random.integers(species, size=count), r), 1)
    S = out - into

    def rhs(t, y, p):
        v = p.k * np.prod(y[:, None] ** into, axis=0)
        return S @ v

    return rhs, random.uniform(0.1, 1, species), {"k": random.lognormal(0, 1, reactions)}


MODELS = {"plate": (plate, (5, 7), (40, 60)), "network": (network, (12, 30), (120, 400))}


@pytest.mark.parametrize("name", MODELS)
def test_they_get_loops_and_the_same_numbers(name, monkeypatch):
    from diffeqrust.compile import ways
    from test_loops import same

    monkeypatch.setattr(ways, "SMALL", 0)
    monkeypatch.setattr(ways, "ALIKE", 0)
    make, size, _ = MODELS[name]
    same(*make(*size))


if __name__ == "__main__":
    for name in sys.argv[1:] or MODELS:
        make, _, size = MODELS[name]
        solved = {}
        for compile in ("auto", "quick"):
            begin = time.perf_counter()
            m = Model(*make(*size), compile=compile)
            prepared, times = time.perf_counter() - begin, []
            for _ in range(5):
                begin = time.perf_counter()
                r = m.solve(np.linspace(0, 2, 11), solver=BDF(rtol=1e-8, atol=1e-8))
                times.append(time.perf_counter() - begin)
            solved[compile] = np.concatenate([np.ravel(v) for v in (r.y.values() if isinstance(r.y, dict) else [r.y])])
            print(f"{name:8} {m.shape.size:5} states, {type(m.f).__name__:12} prepared {prepared:6.2f} s, solve {min(times) * 1e3:7.1f} ms, {r.stats}", flush=True)
        print(f"         largest difference {np.abs(solved['auto'] - solved['quick']).max() / np.abs(solved['quick']).max():.0e} of the largest value")
