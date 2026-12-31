"""A pulse runs along the nerve fibre of a squid: the equations of Hodgkin and Huxley at 1,000 points of 10 cm.

Milliseconds, centimetres and millivolts above rest. The paper counts its voltages the other way round.
"""
import numpy as np

from diffeqrust import Model

from .case import Case
from .cells import grid_code
from .network import _sparse

POINTS, LENGTH = 1000, 10.0
PER_AREA = (POINTS / LENGTH) ** 2
PARAMETERS = {"sodium": 120.0, "potassium": 36.0, "leak": 0.3, "at_sodium": 115.0, "at_potassium": -12.0, "at_leak": 10.613, "capacity": 1.0, "radius": 0.0238,
              "resistance": 35.4, "celsius": 18.5}


def membrane(v, m, h, n, p, exp):
    """The current through the membrane, and how the three gates change."""
    sodium, potassium, leak, at_sodium, at_potassium, at_leak, *_, celsius = p
    warm = 3 ** ((celsius - 6.3) / 10)
    current = sodium * m**3 * h * (v - at_sodium) + potassium * n**4 * (v - at_potassium) + leak * (v - at_leak)
    gate = lambda x, opens, closes: warm * (opens * (1 - x) - closes * x)
    return (current, gate(m, 0.1 * (25 - v) / (exp((25 - v) / 10) - 1), 4 * exp(-v / 18)), gate(h, 0.07 * exp(-v / 20), 1 / (exp((30 - v) / 10) + 1)),
            gate(n, 0.01 * (10 - v) / (exp((10 - v) / 10) - 1), 0.125 * exp(-v / 80)))


def rhs(t, y, p):
    v, m, h, n = y.T
    ends = np.concatenate([v[:1], v, v[-1:]])  # Nothing flows out of the two ends.
    along = 1000 * p.radius / (2 * p.resistance) * PER_AREA * (ends[2:] - 2 * v + ends[:-2])
    current, *gates = membrane(v, m, h, n, list(p), np.exp)
    return np.stack([(along - current) / p.capacity, *gates], axis=-1)


def cell(y, _, p):
    import symengine as se

    v, m, h, n, before, after = y
    current, *gates = membrane(v, m, h, n, p, se.exp)
    return [(1000 * p[7] / (2 * p[8]) * PER_AREA * (before - 2 * v + after) - current) / p[6], *gates]


def start():
    """The first 2 mm are 50 mV above rest. The gates are at rest."""
    v = np.where(np.arange(POINTS) < 20, 50.0, 0.0)
    opens, closes = np.array([0.1 * 25 / np.expm1(2.5), 0.07, 0.1 / np.expm1(1.0)]), np.array([4, 1 / (np.exp(3) + 1), 0.125])
    return np.column_stack([v, np.tile(opens / (opens + closes), (POINTS, 1))])


def diffsl():
    """All voltages, then all of each gate."""
    own = np.arange(POINTS)
    beside = _sparse("L", np.tile(own, 3), np.concatenate([own, np.maximum(own - 1, 0), np.minimum(own + 1, POINTS - 1)]), PER_AREA * np.repeat([-2.0, 1, 1], POINTS), (POINTS, POINTS))
    v0, gates = start()[:, 0], start()[0, 1:]
    inputs = ", ".join(f"{name.replace('_', '')} = {value}" for name, value in PARAMETERS.items())
    same = lambda name, value: f"{name}_i {{ (0:{POINTS}): {float(value)!r} }}\n"
    return (f"in_i {{ {inputs} }}\n{beside}s_i {{ {', '.join(map(repr, v0.tolist()))} }}\n" + "".join(map(same, "abc", gates))
            + "u_i { v = s_i, m = a_i, h = b_i, n = c_i }\nwarm { pow(3.0, (celsius - 6.3) / 10.0) }\nl_i { L_ij * v_j }\n"
            + "i_i { sodium * m_i * m_i * m_i * h_i * (v_i - atsodium) + potassium * n_i * n_i * n_i * n_i * (v_i - atpotassium) + leak * (v_i - atleak) }\n"
            + "F_i {\n  (1000.0 * radius / (2.0 * resistance) * l_i - i_i) / capacity,\n"
            + "  warm * (0.1 * (25.0 - v_i) / (exp((25.0 - v_i) / 10.0) - 1.0) * (1.0 - m_i) - 4.0 * exp(-v_i / 18.0) * m_i),\n"
            + "  warm * (0.07 * exp(-v_i / 20.0) * (1.0 - h_i) - h_i / (exp((30.0 - v_i) / 10.0) + 1.0)),\n"
            + "  warm * (0.01 * (10.0 - v_i) / (exp((10.0 - v_i) / 10.0) - 1.0) * (1.0 - n_i) - 0.125 * exp(-v_i / 80.0) * n_i)\n}\n")


def case():
    own = 4 * np.arange(POINTS)
    near = np.stack([own, own + 1, own + 2, own + 3, np.maximum(own - 4, 0), np.minimum(own + 4, own[-1])], axis=1)
    return Case(name="nerve", model=Model(rhs, start(), PARAMETERS), parameters=PARAMETERS, times=np.linspace(0.4, 8, 20), size=1.0,
                c=grid_code(cell, near, [], len(PARAMETERS), start().ravel()), diffsl=diffsl, diffsl_order=np.arange(4 * POINTS).reshape(-1, 4).T.ravel())
