"""Weather on a circle of latitude, made as simple as possible: 1,000 points, chaotic. Not stiff."""
import numpy as np

from diffeqrust import Model

from .case import Case
from .cells import grid_code
from .network import _sparse

POINTS = 1000
# Errors grow some hundred times in two units of time. Until here, DOP853 and LSODA of SciPy, both at 1e-13, agree to 1e-11.
END = 1.5
PARAMETERS = {"force": 8.0}


def rhs(t, x, p):
    return (np.roll(x, -1) - np.roll(x, 2)) * np.roll(x, 1) - x + p.force


def rhs_jax(t, x, p):
    import jax.numpy as jnp

    return (jnp.roll(x, -1) - jnp.roll(x, 2)) * jnp.roll(x, 1) - x + p[0]


def cell(x, _, p):
    own, after, before, before2 = x
    return [(after - before2) * before - own + p[0]]


def start():
    """Between -1 and 1, without a pattern that repeats."""
    return np.sin(np.arange(POINTS) ** 2 % 997)


def near():
    return np.stack([(np.arange(POINTS) + k) % POINTS for k in (0, 1, -1, -2)], axis=1)


def diffsl():
    n, one = POINTS, np.ones(POINTS)
    own, after, before, before2 = near().T
    return ("in_i { force = 8.0 }\n" + _sparse("A", np.r_[own, own], np.r_[after, before2], np.r_[one, -one], (n, n)) + _sparse("B", own, before, one, (n, n))
            + f"u_i {{ {', '.join(repr(float(v)) for v in start())} }}\na_i {{ A_ij * u_j }}\nb_i {{ B_ij * u_j }}\nF_i {{ a_i * b_i - u_i + force }}\n")


def case():
    return Case(name="lorenz96", model=Model(rhs, start(), PARAMETERS), parameters=PARAMETERS, times=np.linspace(END / 20, END, 20), size=1.0,
                c=grid_code(cell, near(), [], 1, start()), rhs_jax=rhs_jax, diffsl=diffsl)
