"""The models of the timings. TREE names the checkout whose package is used."""
import os, sys
from dataclasses import dataclass
sys.dont_write_bytecode = True
sys.path[:0] = [os.environ["TREE"] + "/bench", os.environ["TREE"] + "/python"]
os.environ["DIFFEQRUST_CACHE"] = "off"
import numpy as np
from diffeqrust import Model


@dataclass
class Own:
    model: object
    times: np.ndarray
    size: float = 1.0


def grid(N=1000):
    def rhs(t, y, p):
        u, T = y.u, y.T
        lap = lambda a: np.concatenate([a[:1], a[:-1]]) - 2 * a + np.concatenate([a[1:], a[-1:]])
        r = p.k * u * np.exp(-p.E / T)
        return {"u": p.D * lap(u) - r, "T": p.D * lap(T) + p.q * r}
    x = np.linspace(0, 1, N)
    return Own(Model(rhs, {"u": np.ones(N), "T": 1 + 0.5 * np.exp(-100 * (x - .3)**2)}, dict(D=1.0, k=5e3, E=10.0, q=1.0)), np.linspace(.5, 10, 20))


def kuramoto(N):
    def rhs(t, y, p):
        return {"x": p.w + p.K / N * np.sin(y.x[None, :] - y.x[:, None]).sum(1)}
    g = np.random.default_rng(3)
    return Own(Model(rhs, {"x": g.uniform(-3, 3, N)}, dict(w=g.normal(0, 1, N), K=2.0)), np.linspace(.5, 10, 20))


def neural(N=64, H=128):
    g = np.random.default_rng(4)
    A, B = g.normal(0, 1 / 8, (H, N)), g.normal(0, 1 / 11, (N, H))
    return Own(Model(lambda t, y, p: {"x": p.B @ np.tanh(p.A @ y.x) - .5 * y.x}, {"x": g.normal(0, 1, N)}, dict(A=A, B=B)), np.linspace(.5, 10, 20))


def coag(N):
    w = np.arange(1, N + 1)**(1 / 3)
    v = 1 / w
    def rhs(t, n, p):
        pairs = np.convolve(n, n) + np.convolve(w * n, v * n)
        lost = n * (2 * n.sum() + w * (v * n).sum() + v * (w * n).sum())
        return p.rate / 4 * (np.concatenate([np.zeros(1), pairs[:N - 1]]) - lost)
    return Own(Model(rhs, np.eye(1, N)[0], {"rate": 1.0}), np.linspace(2.5, 50, 20), 1e-3)


def breakage(N=300):
    s = np.linspace(0, 1, N)**.5
    def rhs(t, n, p):
        larger = np.convolve((s * n)[::-1], np.ones(N))[:N][::-1]
        return p.b * (2 * larger / N - s * n) + p.a * (.5 * np.concatenate([np.zeros(1), np.convolve(n, n)[:N - 1]]) - n * n.sum())
    return Own(Model(rhs, np.exp(-np.linspace(0, 8, N)), {"b": 1.0, "a": .02}), np.linspace(.5, 10, 20))


def field(N=400):
    x = np.linspace(-4, 4, 81)
    K = (np.exp(-x * x) - .4 * np.exp(-x * x / 4)) * .3
    return Own(Model(lambda t, u, p: -u + np.convolve(u * u / (1 + u * u), K, "same") * p.g + p.h, np.exp(-np.linspace(-6, 6, N)**2) * 2, {"g": 1.5, "h": .1}), np.linspace(.5, 10, 20))


def net(n, m):
    """n substances and m reactions of one or two, each with its own rate."""
    g = np.random.default_rng(1)
    first, second = g.integers(0, n, m), np.where(g.random(m) < .6, g.integers(0, n, m), -1)
    change = []
    for r in range(m):
        c = {}
        for i in (first[r], second[r]):
            if i >= 0: c[int(i)] = c.get(int(i), 0) - 1
        for i in g.integers(0, n, g.integers(1, 3)): c[int(i)] = c.get(int(i), 0) + 1
        change.append({i: v for i, v in c.items() if v})
    def rhs(t, y, p):
        terms = [[] for _ in range(n)]
        for r in range(m):
            v = p[r] * y[first[r]]
            if second[r] >= 0: v = v * y[second[r]]
            for i, c in change[r].items(): terms[i].append(c * v)
        return [sum(a) if a else 0.0 for a in terms]
    return Own(Model(rhs, np.random.default_rng(2).uniform(.5, 1.5, n), 10**g.uniform(-1, 1, m)), np.linspace(.05, 1, 20))


def get(name):
    kind, *sizes = name.split("-")
    own = {"grid": grid, "kuramoto": kuramoto, "neural": neural, "coag": coag, "breakage": breakage, "field": field, "net": net}
    if kind in own:
        return own[kind](*map(int, sizes))
    from models import load
    return load(name)
