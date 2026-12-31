"""Seven stars in a plane pull at each other, and pass each other closely. Not stiff. The states: x and y of all stars, then their speeds."""
import numpy as np

from diffeqrust import Model

from .case import Case
from .formulas import c_code, diffsl_code, python_code

PARAMETERS = {f"mass{i}": float(i) for i in range(1, 8)}
START = np.array([[3, 3, -1, -3, 2, -2, 2], [3, -3, 2, 0, 0, -4, 4], [0, 0, 0, 0, 0, 1.75, -1.5], [0, 0, 0, -1.25, 1, 0, 0]])
OTHERS = ~np.eye(7, dtype=bool)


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


def rhs_jax(t, y, p):
    import jax.numpy as jnp

    x, z, u, v = y.reshape(4, 7)
    dx, dz = x[None] - x[:, None], z[None] - z[:, None]
    square = jnp.where(OTHERS, dx**2 + dz**2, 1.0)  # The distance of a star to itself is never used: dx and dz are 0 there.
    pull = p / (square * jnp.sqrt(square))
    return jnp.concatenate([u, v, (pull * dx).sum(1), (pull * dz).sum(1)])


def case():
    model = Model(rhs, START, PARAMETERS)
    return Case(name="pleiades", model=model, parameters=PARAMETERS, times=np.linspace(0.15, 3, 20), size=1.0, c=c_code(model), rhs_jax=rhs_jax,
                diffsl=lambda: diffsl_code(model), python=lambda: python_code(model))
