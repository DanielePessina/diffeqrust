"""Models with few cells, for test_loops.py: each uses arrays in another way. A function for each gives the arguments of `Model`."""
import sys
from pathlib import Path

import numpy as np

from diffeqrust import Event, add, constraint

sys.path.insert(0, str(Path(__file__).parents[1] / "examples"))
import boehm2014


def _flow(w):
    """What comes from the four neighbours on a periodic grid, less four times the own cell."""
    return np.roll(w, 1, 0) + np.roll(w, -1, 0) + np.roll(w, 1, 1) + np.roll(w, -1, 1) - 4 * w


def robertson():
    """Three reactions whose rates differ by nine powers of ten."""
    def rhs(t, y, p):
        first, second, third = p.k1 * y.a, p.k2 * y.b**2, p.k3 * y.b * y.c
        return {"a": third - first, "b": first - second - third, "c": second}

    return rhs, {"a": 1.0, "b": 0.0, "c": 0.0}, {"k1": 0.04, "k2": 3e7, "k3": 1e4}


def boehm():
    """Proteins that pair up and enter the nucleus. The start depends on a parameter."""
    return boehm2014.rhs, boehm2014.start, boehm2014.PARAMETERS


def amplifier():
    """An amplifier with two transistors, whose currents balance at three points at every time: a DAE."""
    def rhs(t, y, p):
        y1, y4, y7 = y.over1 + y.y2, y.over3 + y.y5, y.over5 + y.y8
        transistor = lambda volts: p.current * (np.exp(volts / p.thermal) - 1)
        first, second = transistor(y.y2 - y.y3), transistor(y.y5 - y.y6)
        into1, from2 = (p.signal * np.sin(200 * np.pi * t) - y1) / p.source, (p.supply - 2 * y.y2) / p.resistor - (1 - p.gain) * first
        into4, from5 = (p.supply - y4) / p.resistor - p.gain * first, (p.supply - 2 * y.y5) / p.resistor - (1 - p.gain) * second
        into7, from8 = (p.supply - y7) / p.resistor - p.gain * second, -y.y8 / p.resistor
        return {"over1": into1 / 1e-6, "y2": constraint(into1 + from2, 0.0), "y3": (first - y.y3 / p.resistor) / 2e-6, "over3": into4 / 3e-6,
                "y5": constraint(into4 + from5, 0.0), "y6": (second - y.y6 / p.resistor) / 4e-6, "over5": into7 / 5e-6, "y8": constraint(into7 + from8, 0.0)}

    start = {"over1": -3.0, "y2": 3.0, "y3": 3.0, "over3": 3.0, "y5": 3.0, "y6": 3.0, "over5": 6.0, "y8": 0.0}
    return rhs, start, {"supply": 6.0, "source": 1000.0, "resistor": 9000.0, "thermal": 0.026, "current": 1e-6, "gain": 0.99, "signal": 0.1}


def akzo(points=20):
    """Antibodies go into a tissue: arrays and single numbers in one state, and an event that changes one of them."""
    behind = np.arange(1, points + 1) / points - 1
    spread, drift = behind**4 * points**2, behind**3 * points

    def rhs(t, y, p):
        free, tissue = y.layer.T
        before, after = np.concatenate([[y.inflow], free[:-1]]), np.concatenate([free[1:], free[-1:]])
        bound = p.bind * free * tissue
        moved = (spread * (before - 2 * free + after) + drift * (after - before)) / p.stretch**2
        return {"layer": np.stack([moved - bound, -bound], axis=-1), "inflow": 0.0}

    return rhs, {"layer": np.tile([0.0, 1.0], (points, 1)), "inflow": 2.0}, {"bind": 100.0, "stretch": 4.0}, {"events": {"dose": Event(add("inflow"))}}


def pleiades():
    """Seven stars pull at each other: a loop in Python over lists of numbers."""
    def rhs(t, y, p):
        x, z, u, v = y
        pull_x, pull_z = [], []
        for i in range(7):
            others = [j for j in range(7) if j != i]
            dx, dz, mass = x[others] - x[i], z[others] - z[i], np.array([p[j] for j in others])
            cube = (dx**2 + dz**2) ** 1.5
            pull_x.append((mass * dx / cube).sum())
            pull_z.append((mass * dz / cube).sum())
        return np.stack([u, v, np.array(pull_x), np.array(pull_z)])

    start = np.array([[3, 3, -1, -3, 2, -2, 2], [3, -3, 2, 0, 0, -4, 4], [0, 0, 0, 0, 0, 1.75, -1.5], [0, 0, 0, -1.25, 1, 0, 0]])
    return rhs, start, {f"mass{i}": float(i) for i in range(1, 8)}


def lorenz96(points=40):
    """Weather on a circle: each point reads three neighbours."""
    return (lambda t, x, p: (np.roll(x, -1) - np.roll(x, 2)) * np.roll(x, 1) - x + p.force), np.sin(np.arange(points) ** 2 % 997), {"force": 8.0}


def coagulation(sizes=30):
    """Particles that meet and stick together: convolutions and sums over all states, so the Jacobian is full."""
    wide = np.arange(1, sizes + 1) ** (1 / 3)
    narrow = 1 / wide

    def rhs(t, n, p):
        pairs = np.convolve(n, n) + np.convolve(wide * n, narrow * n)
        lost = n * (2 * n.sum() + wide * (narrow * n).sum() + narrow * (wide * n).sum())
        return p.rate / 4 * (np.concatenate([np.zeros(1), pairs[:sizes - 1]]) - lost)

    return rhs, np.eye(1, sizes)[0], {"rate": 1.0}


def brusselator(side=6):
    """Two chemicals react and spread on a periodic grid."""
    def rhs(t, y, p):
        u, v = y[..., 0], y[..., 1]
        spread = p.spread * (side - 1) ** 2
        return np.stack([p.a - (p.b + 1) * u + u**2 * v + spread * _flow(u), p.b * u - u**2 * v + spread * _flow(v)], axis=-1)

    x = np.arange(side) / (side - 1)
    u, v = 22 * (x * (1 - x)) ** 1.5, 27 * (x * (1 - x)) ** 1.5
    return rhs, np.stack([np.tile(u, (side, 1)), np.tile(v[:, None], (1, side))], axis=-1), {"a": 1.0, "b": 3.4, "spread": 0.01}


def cahn_hilliard(side=8):
    """An alloy separates: a flow of a flow, so each cell reads the neighbours of its neighbours."""
    def rhs(t, c, p):
        pull = 2 * p.barrier * (c - p.low) * (p.high - c) * (p.low + p.high - 2 * c)
        return p.mobility * 0.41 * _flow(pull - p.gradient * 0.41 * _flow(c))

    x, y = np.meshgrid(*2 * [(np.arange(side) + 0.5) * 1.5625], indexing="ij")
    return rhs, 0.5 + 0.01 * np.cos(0.105 * x) * np.cos(0.11 * y), {"mobility": 5.0, "barrier": 5.0, "gradient": 2.0, "low": 0.3, "high": 0.7}


def nerve(points=40):
    """A pulse runs along a nerve, after Hodgkin and Huxley: many parameters, exponentials, and two ends."""
    def rhs(t, y, p):
        v, m, h, n = y.T
        ends = np.concatenate([v[:1], v, v[-1:]])  # Nothing flows out of the two ends.
        along = 1000 * p.radius / (2 * p.resistance) * 1e4 * (ends[2:] - 2 * v + ends[:-2])
        warm = 3 ** ((p.celsius - 6.3) / 10)
        current = p.sodium * m**3 * h * (v - p.at_sodium) + p.potassium * n**4 * (v - p.at_potassium) + p.leak * (v - p.at_leak)
        gate = lambda x, opens, closes: warm * (opens * (1 - x) - closes * x)
        return np.stack([(along - current) / p.capacity, gate(m, 0.1 * (25 - v) / (np.exp((25 - v) / 10) - 1), 4 * np.exp(-v / 18)),
                         gate(h, 0.07 * np.exp(-v / 20), 1 / (np.exp((30 - v) / 10) + 1)), gate(n, 0.01 * (10 - v) / (np.exp((10 - v) / 10) - 1), 0.125 * np.exp(-v / 80))], axis=-1)

    start = np.column_stack([np.where(np.arange(points) < 20, 50.0, 0.0), np.tile([0.053, 0.596, 0.318], (points, 1))])
    return rhs, start, {"sodium": 120.0, "potassium": 36.0, "leak": 0.3, "at_sodium": 115.0, "at_potassium": -12.0, "at_leak": 10.613, "capacity": 1.0, "radius": 0.0238, "resistance": 35.4, "celsius": 18.5}


def foodweb(side=8):
    """Prey, and predators that are in balance with them, between walls that are mirrors: a DAE on a grid."""
    x, z = np.meshgrid(*2 * [np.arange(side) / (side - 1)], indexing="ij")
    corner, waves = x * z, np.sin(4 * np.pi * x) * np.sin(4 * np.pi * z)
    behind = np.pad(np.arange(side), 1, "reflect")
    before, after = behind[:-2], behind[2:]

    def rhs(t, y, p):
        flow = lambda w: (side - 1.0) ** 2 * (w[before] + w[after] + w[:, before] + w[:, after] - 4 * w)
        prey, predators = y[..., 0], y[..., 1]
        food = p.grow * (1 + p.slope * corner + p.high * waves)
        return np.stack([p.prey_spread * flow(prey) + prey * (food - p.crowd * prey - p.eaten * predators),
                         constraint(p.predator_spread * flow(predators) + predators * (p.eat * prey - food - p.crowd * predators), 0.0)], axis=-1)

    prey = 10 + (16 * x * (1 - x) * z * (1 - z)) ** 2
    return rhs, np.stack([prey, 1e4 * prey], axis=-1), {"crowd": 1.0, "eat": 1e4, "eaten": 0.5e-6, "grow": 1.0, "prey_spread": 1.0, "predator_spread": 0.05, "slope": 50.0, "high": 1000.0}


ALL = (robertson, boehm, amplifier, akzo, pleiades, lorenz96, coagulation, brusselator, cahn_hilliard, nerve, foodweb)
