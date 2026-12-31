"""Antibodies go into a tissue with a tumour and bind there: the Medical Akzo Nobel problem, 200 points of a layer without end.

The paper's inflow of 2 stops at t = 5. Here the inflow is one more state, the last, that never changes but for a jump of -2 at that time. So every
engine meets the same jump, in the same way as a dose.
"""
import numpy as np

from diffeqrust import Event, Model, add

from .case import Case
from .cells import grid_code
from .network import _sparse

POINTS = 200
PARAMETERS = {"bind": 100.0, "stretch": 4.0}
# The layer is squeezed into 0 to 1. This is how its points spread and drift, without the division by the square of `stretch`.
BEHIND = np.arange(1, POINTS + 1) / POINTS - 1
SPREAD, DRIFT = BEHIND**4 * POINTS**2, 2 * BEHIND**3 * POINTS / 2


def rhs(t, y, p):
    free, tissue = y.layer.T
    before, after = np.concatenate([[y.inflow], free[:-1]]), np.concatenate([free[1:], free[-1:]])
    bound = p.bind * free * tissue
    moved = (SPREAD * (before - 2 * free + after) + DRIFT * (after - before)) / p.stretch**2
    return {"layer": np.stack([moved - bound, -bound], axis=-1), "inflow": 0.0}


def rhs_jax(t, y, p):
    import jax.numpy as jnp

    free, tissue = y[:-1:2], y[1::2]
    before, after = jnp.append(y[-1], free[:-1]), jnp.append(free[1:], free[-1])
    bound = p[0] * free * tissue
    moved = (SPREAD * (before - 2 * free + after) + DRIFT * (after - before)) / p[1] ** 2
    return jnp.append(jnp.stack([moved - bound, -bound], axis=1).ravel(), 0.0)


def cell(y, c, p):
    free, tissue, before, after = y
    bound = p[0] * free * tissue
    return [(c[0] * (before - 2 * free + after) + c[1] * (after - before)) / p[1] ** 2 - bound, -bound]


def diffsl():
    """The free antibodies, then the tissue, then the inflow."""
    own, m = np.arange(POINTS), POINTS
    rows, columns = np.concatenate([own, own[1:], own[:-1]]), np.concatenate([own, own[1:] - 1, own[:-1] + 1])
    values = np.concatenate([-2 * SPREAD, (SPREAD - DRIFT)[1:], (SPREAD + DRIFT)[:-1]])
    first = [float((SPREAD - DRIFT)[0])]
    return (f"in_i {{ bind = 100.0, stretch = 4.0 }}\n{_sparse('L', rows, columns, values, (m, m))}"
            + f"e_i {{ (0:1): {first[0]!r}, (1:{m}): 0.0 }}\nu_i {{ (0:{m}): x = 0.0, ({m}:{2 * m}): z = 1.0, ({2 * m}:{2 * m + 1}): w = 2.0 }}\n"
            + "b_i { bind * x_i * z_i }\nl_i { L_ij * x_j }\nF_i { (l_i + e_i * w) / (stretch * stretch) - b_i, -b_i, 0.0 * w }\n")


def case():
    start = {"layer": np.tile([0.0, 1.0], (POINTS, 1)), "inflow": 2.0}
    own = 2 * np.arange(POINTS)
    near = np.stack([own, own + 1, np.r_[2 * POINTS, own[:-1]], np.r_[own[1:], own[-1]]], axis=1)
    return Case(name="akzo", model=Model(rhs, start, PARAMETERS, events={"dose": Event(add("inflow"))}), parameters=PARAMETERS, times=np.linspace(0.8, 20, 20), size=1.0,
                doses=[(5.0, 2 * POINTS, -2.0)], c=grid_code(cell, near, [SPREAD, DRIFT], 2, np.r_[np.tile([0.0, 1.0], POINTS), 2.0]), rhs_jax=rhs_jax,
                diffsl=diffsl, diffsl_order=np.r_[own, own + 1, 2 * POINTS])
