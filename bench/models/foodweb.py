"""Prey and predators on a square of 50 by 50 points. The predators are so fast that they are in balance with the prey at every time: a DAE."""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from diffeqrust import Model, balance

from .case import Case
from .cells import around, grid_code
from .network import _sparse

SIDE = 50
PER_AREA = (SIDE - 1.0) ** 2
PARAMETERS = {"crowd": 1.0, "eat": 1e4, "eaten": 0.5e-6, "grow": 1.0, "prey_spread": 1.0, "predator_spread": 0.05, "slope": 50.0, "waves": 1000.0}
X, Y = np.meshgrid(*2 * [np.arange(SIDE) / (SIDE - 1)], indexing="ij")
CORNER, WAVES = X * Y, np.sin(4 * np.pi * X) * np.sin(4 * np.pi * Y)


def equations(prey, predators, flow, corner, waves, p):
    """`flow` has what comes from the four neighbours, less four times the own cell, for both."""
    crowd, eat, eaten, grow, prey_spread, predator_spread, slope, high = p
    food = grow * (1 + slope * corner + high * waves)
    return (prey_spread * PER_AREA * flow[0] + prey * (food - crowd * prey - eaten * predators),
            predator_spread * PER_AREA * flow[1] + predators * (eat * prey - food - crowd * predators))


def rhs(t, y, p):
    behind = np.pad(np.arange(SIDE), 1, "reflect")  # Behind a wall is a mirror.
    before, after = behind[:-2], behind[2:]
    flow = lambda w: w[before] + w[after] + w[:, before] + w[:, after] - 4 * w
    prey, predators = y[..., 0], y[..., 1]
    more_prey, more_predators = equations(prey, predators, (flow(prey), flow(predators)), CORNER, WAVES, list(p))
    return np.stack([more_prey, balance(more_predators, 0.0)], axis=-1)


def cell(y, c, p):
    flow = sum(y[2:6]) - 4 * y[0], sum(y[6:10]) - 4 * y[1]
    return equations(y[0], y[1], flow, *c, p)


def flows():
    """The matrix that `flow` in `rhs` is."""
    n, own = SIDE**2, np.arange(SIDE**2)
    return sparse.coo_array((np.repeat([-4.0, 1, 1, 1, 1], n), (np.tile(own, 5), np.concatenate([own, *around(SIDE, mirror=True)]))), (n, n)).tocsr()


def start():
    """The prey of SUNDIALS, and the predators that are in balance with them, by Newton's method: so no engine has to find these."""
    prey = (10 + (16 * X * (1 - X) * Y * (1 - Y)) ** 2).ravel()
    p, flow = list(PARAMETERS.values()), flows()
    corner, waves = CORNER.ravel(), WAVES.ravel()
    predators = 1e4 * prey
    for _ in range(20):
        off = equations(prey, predators, (0, flow @ predators), corner, waves, p)[1]
        food = 1 + 50 * corner + 1000 * waves
        predators = predators - spsolve((0.05 * PER_AREA * flow + sparse.diags_array(1e4 * prey - food - 2 * predators)).tocsc(), off)
    return np.column_stack([prey, predators])


def diffsl():
    """All prey, then all predators."""
    n = SIDE**2
    flow = flows().tocoo()
    write = lambda name, values: f"{name}_i {{ {', '.join(repr(float(v)) for v in np.ravel(values))} }}\n"
    inputs = ", ".join(f"{name.replace('_', '')} = {value}" for name, value in PARAMETERS.items())
    first = start()
    return (f"in_i {{ {inputs} }}\n" + _sparse("L", flow.row, flow.col, PER_AREA * flow.data, (n, n)) + write("a", CORNER) + write("b", WAVES)
            + write("g", first[:, 0]) + write("h", first[:, 1]) + "u_i { x = g_i, z = h_i }\n" + f"dudt_i {{ (0:{n}): dx = 0.0, ({n}:{2 * n}): dz = 0.0 }}\n"
            + f"M_i {{ dx_i, (0:{n}): 0.0 }}\n".replace(f"(0:{n})", f"({n}:{2 * n})")
            + "f_i { grow * (1.0 + slope * a_i + waves * b_i) }\nc_i { L_ij * x_j }\nd_i { L_ij * z_j }\n"
            + "F_i {\n  preyspread * c_i + x_i * (f_i - crowd * x_i - eaten * z_i),\n  predatorspread * d_i + z_i * (eat * x_i - f_i - crowd * z_i)\n}\n")


def case():
    first, own, near = start(), 2 * np.arange(SIDE**2), 2 * around(SIDE, mirror=True)
    code = grid_code(cell, np.stack([own, own + 1, *near, *(near + 1)], axis=1), [CORNER.ravel(), WAVES.ravel()], len(PARAMETERS), first.ravel(), balanced=[1])
    return Case(name="foodweb", model=Model(rhs, first.reshape(SIDE, SIDE, 2), PARAMETERS), parameters=PARAMETERS, times=np.geomspace(1e-3, 1, 20), size=10.0, c=code,
                diffsl=diffsl, diffsl_order=np.r_[own, own + 1])
