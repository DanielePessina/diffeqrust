"""Robertson's three reactions. The rates differ by nine powers of ten."""
import numpy as np

from diffeqrust import Model

from .case import Case
from .formulas import c_code, diffsl_code, python_code, sbml_code

PARAMETERS = {"k1": 0.04, "k2": 3e7, "k3": 1e4}


def rhs(t, y, p):
    first, second, third = p.k1 * y.a, p.k2 * y.b**2, p.k3 * y.b * y.c
    return {"a": third - first, "b": first - second - third, "c": second}


def rhs_jax(t, y, p):
    import jax
    import jax.numpy as jnp

    # The barrier keeps XLA from fusing the products with the sums: then the three equations no longer add up to 0, and some solves never end.
    first, second, third = jax.lax.optimization_barrier((p[0] * y[0], p[1] * y[1] ** 2, p[2] * y[1] * y[2]))
    return jnp.stack([third - first, first - second - third, second])


def case():
    model = Model(rhs, {"a": 1.0, "b": 0.0, "c": 0.0}, PARAMETERS)
    return Case(name="robertson", model=model, parameters=PARAMETERS, times=np.geomspace(1e-2, 1e11, 20), size=1e-6, c=c_code(model), rhs_jax=rhs_jax,
                diffsl=lambda: diffsl_code(model), sbml=lambda: sbml_code(model), python=lambda: python_code(model))
