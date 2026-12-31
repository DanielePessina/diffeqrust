"""Two chemicals that react and spread on a grid of 64 by 64, periodic: the Brusselator."""
import numpy as np

from diffeqrust import Model

from .case import Case
from .cells import around, grid_code
from .formulas import _array
from .network import _sparse

SIDE = 64
PARAMETERS = {"a": 1.0, "b": 3.4, "spread": 0.01}


def rhs(t, y, p):
    u, v = y[..., 0], y[..., 1]
    spread = lambda w: p.spread * (SIDE - 1) ** 2 * (np.roll(w, 1, 0) + np.roll(w, -1, 0) + np.roll(w, 1, 1) + np.roll(w, -1, 1) - 4 * w)
    return np.stack([p.a - (p.b + 1) * u + u**2 * v + spread(u), p.b * u - u**2 * v + spread(v)], axis=-1)


def cell(y, c, p):
    u, v = y[0], y[1]
    spread = p[2] * (SIDE - 1) ** 2
    return [p[0] - (p[1] + 1) * u + u**2 * v + spread * (sum(y[2:6]) - 4 * u), p[1] * u - u**2 * v + spread * (sum(y[6:10]) - 4 * v)]


def start():
    x = np.arange(SIDE) / (SIDE - 1)
    u, v = 22 * (x * (1 - x)) ** 1.5, 27 * (x * (1 - x)) ** 1.5
    return np.stack([np.tile(u, (SIDE, 1)), np.tile(v[:, None], (1, SIDE))], axis=-1)


def diffsl():
    """All of the first chemical, then all of the second: DiffSL works on whole vectors."""
    n, own = SIDE**2, np.arange(SIDE**2)
    rows, columns = np.tile(own, 5), np.concatenate([own, *around(SIDE)])
    write = lambda name, values: f"{name}_i {{ {', '.join(repr(float(v)) for v in values)} }}\n"
    y0 = start().reshape(-1, 2)
    return ("in_i { a = 1.0, b = 3.4, spread = 0.01 }\n" + _sparse("L", rows, columns, (SIDE - 1.0) ** 2 * np.repeat([-4.0, 1, 1, 1, 1], n), (n, n))
            + write("g", y0[:, 0]) + write("h", y0[:, 1])
            + "u_i { x = g_i, z = h_i }\nw_i { x_i * x_i * z_i }\nc_i { L_ij * x_j }\nd_i { L_ij * z_j }\n"
            + "F_i { a - (b + 1.0) * x_i + w_i + spread * c_i, b * x_i - w_i + spread * d_i }\n")


PYTHON = f"""import numpy as np

SIDE = {SIDE}
own = np.arange(SIDE * SIDE)
i, j = np.divmod(own, SIDE)
near = np.array([own, (i - 1) % SIDE * SIDE + j, (i + 1) % SIDE * SIDE + j, i * SIDE + (j - 1) % SIDE, i * SIDE + (j + 1) % SIDE])
# The entries of the Jacobian: each chemical by its five neighbours, and by the other one in its cell.
columns = np.concatenate([(2 * near).ravel(), (2 * near + 1).ravel(), 2 * own + 1, 2 * own])
rows = np.concatenate([np.tile(2 * own, 5), np.tile(2 * own + 1, 5), 2 * own, 2 * own + 1])
order = np.lexsort((rows, columns))
starts, rows, mass = np.searchsorted(columns[order], np.arange(2 * SIDE**2 + 1)), rows[order], [1] * (2 * SIDE**2)
neighbours = np.repeat([-4.0, 1, 1, 1, 1], SIDE**2) * (SIDE - 1) ** 2
"""
PYTHON += """

def rhs(du, u, p, t):
    x, z = np.asarray(u).reshape(SIDE, SIDE, 2).transpose(2, 0, 1)
    a, b, spread = np.asarray(p).reshape(3, 1, 1)  # Arrays, so that NumPy does the products, also with symbols.
    flow = lambda w: spread * (SIDE - 1) ** 2 * (np.roll(w, 1, 0) + np.roll(w, -1, 0) + np.roll(w, 1, 1) + np.roll(w, -1, 1) - 4 * w)
    made = x**2 * z
    du[:] = np.stack([a - (b + 1) * x + made + flow(x), b * x - made + flow(z)], axis=-1).ravel()


def jacobian(u, p, t):
    x, z = np.asarray(u).reshape(-1, 2).T
    a, b, spread = p
    of_x, of_z = spread * neighbours, spread * neighbours
    of_x[own] += 2 * x * z - (b + 1)
    of_z[own] -= x**2
    return np.concatenate([of_x, of_z, x**2, b - 2 * x * z])[order]


def by_time(u, p, t):
    return np.zeros(len(u))
"""


def case():
    own, near = 2 * np.arange(SIDE**2), 2 * around(SIDE)
    code = grid_code(cell, np.stack([own, own + 1, *near, *(near + 1)], axis=1), [], 3, start().ravel())
    return Case(name="brusselator", model=Model(rhs, start(), PARAMETERS), parameters=PARAMETERS, times=np.linspace(0.5, 10, 20), size=1.0, c=code, diffsl=diffsl,
                diffsl_order=np.r_[0:2 * SIDE**2:2, 1:2 * SIDE**2:2], python=lambda: PYTHON)
