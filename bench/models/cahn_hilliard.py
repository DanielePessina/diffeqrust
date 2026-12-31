"""An alloy separates into two phases, on a periodic grid of 64 by 64: the Cahn-Hilliard equation, as in PFHub's benchmark 1a."""
import numpy as np
from scipy import sparse

from diffeqrust import Model

from .case import Case
from .cells import around, grid_code
from .network import _sparse

SIDE, LENGTH = 64, 100.0
PER_AREA = (SIDE / LENGTH) ** 2
PARAMETERS = {"mobility": 5.0, "barrier": 5.0, "gradient": 2.0, "low": 0.3, "high": 0.7}


def pull(c, barrier, low, high):
    """The derivative of the energy barrier (c - low)^2 (high - c)^2."""
    return 2 * barrier * (c - low) * (high - c) * (low + high - 2 * c)


def rhs(t, c, p):
    flow = lambda w: PER_AREA * (np.roll(w, 1, 0) + np.roll(w, -1, 0) + np.roll(w, 1, 1) + np.roll(w, -1, 1) - 4 * w)
    return p.mobility * flow(pull(c, p.barrier, p.low, p.high) - p.gradient * flow(c))


def cell(c, _, p):
    """`c` has the 13 cells of `NEAR`: the own one, the four next to it, and those next to these."""
    mobility, barrier, gradient, low, high = p
    flow = lambda values, own: PER_AREA * (sum(values) - 4 * own)
    # Twice the four neighbours of the four neighbours: the own cell comes back four times, those at a corner twice.
    twice = 4 * c[0] + sum(c[5:9]) + 2 * sum(c[9:13])
    pulls = flow([pull(v, barrier, low, high) for v in c[1:5]], pull(c[0], barrier, low, high))
    return [mobility * (pulls - gradient * PER_AREA**2 * (twice - 8 * sum(c[1:5]) + 16 * c[0]))]


RHS = f"""
/* First the potential of every cell, then its flow. One row more at both ends, so the loops have no conditions but at the sides. */
static inline double flow(const double *w, int j) {{
    return w[j - {SIDE}] + w[j + {SIDE}] + w[j - 1] + w[j + 1] - 4 * w[j];
}}
static void sides(const double *restrict from, double *restrict w) {{
    /* w has rows of {SIDE} and a row above and below. */
    memcpy(w + {SIDE}, from, sizeof(double) * STATES);
    memcpy(w, from + STATES - {SIDE}, sizeof(double) * {SIDE});
    memcpy(w + {SIDE} + STATES, from, sizeof(double) * {SIDE});
}}
static void flows(const double *restrict from, double *restrict out) {{
    double w[STATES + 2 * {SIDE}];
    sides(from, w);
    for (int i = 0; i < {SIDE}; i++) {{
        const double *row = w + {SIDE} * (i + 1);
        double *to = out + {SIDE} * i;
        for (int j = 1; j < {SIDE - 1}; j++) to[j] = flow(row, j);
        to[0] = row[-{SIDE}] + row[{SIDE}] + row[{SIDE - 1}] + row[1] - 4 * row[0];
        to[{SIDE - 1}] = row[-1] + row[{2 * SIDE - 1}] + row[{SIDE - 2}] + row[0] - 4 * row[{SIDE - 1}];
    }}
}}
void model_rhs(GIVEN, double *restrict dy) {{
    double potential[STATES];
    flows(y, dy);
    for (int i = 0; i < STATES; i++)
        potential[i] = 2 * p[1] * (y[i] - p[3]) * (p[4] - y[i]) * (p[3] + p[4] - 2 * y[i]) - p[2] * {PER_AREA!r} * dy[i];
    flows(potential, dy);
    for (int i = 0; i < STATES; i++) dy[i] *= p[0] * {PER_AREA!r};
}}
"""


def start():
    x, y = np.meshgrid(*2 * [(np.arange(SIDE) + 0.5) * LENGTH / SIDE], indexing="ij")
    waves = np.cos(0.105 * x) * np.cos(0.11 * y) + (np.cos(0.13 * x) * np.cos(0.087 * y)) ** 2 + np.cos(0.025 * x - 0.15 * y) * np.cos(0.07 * x - 0.02 * y)
    return 0.5 + 0.01 * waves


def near():
    i, j = np.divmod(np.arange(SIDE**2), SIDE)
    steps = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1), (-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    return np.stack([(i + a) % SIDE * SIDE + (j + b) % SIDE for a, b in steps], axis=1)


def diffsl():
    """With the matrix of the flow and its square. pydiffsol compiles this faster than one flow after the other, but still needs about a minute."""
    n, own = SIDE**2, np.arange(SIDE**2)
    flow = sparse.csr_array((PER_AREA * np.repeat([-4.0, 1, 1, 1, 1], n), (np.tile(own, 5), np.concatenate([own, *around(SIDE)]))), (n, n))
    write = lambda name, m: _sparse(name, m.row, m.col, m.data, (n, n))
    inputs = ", ".join(f"{name} = {value}" for name, value in PARAMETERS.items())
    return (f"in_i {{ {inputs} }}\n" + write("L", flow.tocoo()) + write("B", (flow @ flow).tocoo())
            + f"u_i {{ {', '.join(repr(float(v)) for v in start().ravel())} }}\n"
            + "m_i { 2.0 * barrier * (u_i - low) * (high - u_i) * (low + high - 2.0 * u_i) }\n"
            + "f_i { L_ij * m_j }\ng_i { B_ij * u_j }\nF_i { mobility * (f_i - gradient * g_i) }\n")


def case():
    code = grid_code(cell, near(), [], 5, start().ravel(), rhs=RHS)
    return Case(name="cahn_hilliard", model=Model(rhs, start(), PARAMETERS), parameters=PARAMETERS, times=np.geomspace(1, 1e3, 20), size=1.0, c=code, diffsl=diffsl)
