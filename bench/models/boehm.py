"""STAT5A and STAT5B pair up and enter the nucleus after a dose of Epo. The equations are those of python/examples/boehm2014.py."""
import sys

import numpy as np

from diffeqrust import Model

from .case import HERE, Case
from .formulas import c_code, diffsl_code, python_code, sbml_code

sys.path.append(str(HERE.parents[1] / "python/examples"))
from boehm2014 import CYTOPLASM, NUCLEUS, PARAMETERS, rhs, start  # noqa: E402


def rhs_jax(t, y, p):
    import jax.numpy as jnp

    decay, phosphate, in_same, in_mixed, out_same, out_mixed, _ = p
    a, b = y[0], y[1]
    pairs = phosphate * 1.25e-7 * jnp.exp(-decay * t) * jnp.stack([a * b, a * a, b * b])  # AB, AA, BB
    enter = jnp.stack([in_mixed, in_same, in_same]) * y[2:5]
    leave = jnp.stack([out_mixed, out_same, out_same]) * y[5:8][jnp.array([1, 0, 2])]
    back = NUCLEUS / CYTOPLASM * leave
    into = (CYTOPLASM / NUCLEUS * enter - leave)[jnp.array([1, 0, 2])]  # AA, AB, BB
    free = jnp.stack([2 * (back[1] - pairs[1]) + back[0] - pairs[0], 2 * (back[2] - pairs[2]) + back[0] - pairs[0]])
    return jnp.concatenate([free, pairs - enter, into])


def case():
    model = Model(rhs, start, PARAMETERS)
    return Case(name="boehm", model=model, parameters=PARAMETERS, times=np.linspace(12, 240, 20), size=1.0, c=c_code(model), rhs_jax=rhs_jax,
                diffsl=lambda: diffsl_code(model), sbml=lambda: sbml_code(model), python=lambda: python_code(model))
